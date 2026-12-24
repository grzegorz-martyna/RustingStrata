//! EXL3 runtime: per-module loader (trellis + suh/svh + markers + legacy su/sv), manifest validation,
//! host/device residency with cold-expert offload, and honest RAM/VRAM reporting.
//!
//! The CPU forward is the reference math; device dispatch is selected separately (see the CUDA seam). Weights are
//! decoded in place from the mmap (no dense weight materialization), matching `EXL3_RUNTIME_AND_TESTS.md`.

use crate::exl3::codebook::{Codebook, LUT_BYTES};
use crate::exl3::format::{ragged_experts_for_layer, Exl3Manifest, KRate, RaggedExperts};
use crate::exl3::safetensors::{Dtype, TensorStore};
use crate::exl3::trellis::{forward_cpu, reconstruct_exl3, TrellisView};
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// `AUTO_RECONSTRUCT_THRESHOLD` from `EXL3_RUNTIME_AND_TESTS.md`: rows at or below this use fused dequant-GEMV,
/// above it a reconstructed dense GEMM is cheaper.
pub const AUTO_RECONSTRUCT_THRESHOLD: usize = 144;
/// `MAX_RECONSTRUCT_SLICE_N`: cap on the output columns materialized at once by the reconstruct path.
pub const MAX_RECONSTRUCT_SLICE_N: usize = 32_768;

/// Derived metadata of one stored EXL3 linear, readable from safetensors headers without reading payload bytes.
#[derive(Clone, Debug)]
pub struct LinearMeta {
    pub key: String,
    pub k: usize,
    pub n: usize,
    pub trellis_shape: [usize; 3],
    pub rate: KRate,
    pub codebook: Codebook,
    pub has_bias: bool,
    pub legacy_su: bool,
    pub legacy_sv: bool,
}

/// Unpack a legacy `su`/`sv` sign bitfield (`int16` words, bit `b` of word `j` is the sign of `16*j+b`):
/// `0 -> +1.0`, `1 -> -1.0`, exactly the reference's `1.0 - expanded * 2.0`.
pub fn unpack_sign_bitfield(words: &[i16], out_features: usize) -> Result<Vec<f32>> {
    if out_features % 16 != 0 {
        bail!("legacy sign bitfield length {out_features} is not a multiple of 16");
    }
    let need = out_features / 16;
    if words.len() != need {
        bail!("legacy sign bitfield has {} words, expected {need}", words.len());
    }
    let mut out = Vec::with_capacity(out_features);
    for &w in words {
        let bits = w as u16;
        for b in 0..16 {
            out.push(if (bits >> b) & 1 == 0 { 1.0 } else { -1.0 });
        }
    }
    Ok(out)
}

fn marker_present(store: &TensorStore, name: &str) -> bool {
    store.contains(name)
}

/// Inspect one module's EXL3 headers without decoding the trellis.
pub fn inspect_linear(store: &TensorStore, key: &str) -> Result<LinearMeta> {
    let tname = format!("{key}.trellis");
    let info = store.info(&tname).ok_or_else(|| anyhow::anyhow!("missing EXL3 tensor {tname}"))?;
    if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
        bail!("{tname}: expected I16 (raw u16 ring words), got {:?}", info.dtype);
    }
    if info.shape.len() != 3 {
        bail!("{tname}: trellis must be 3-D (k/16, n/16, 16*K), got {:?}", info.shape);
    }
    let (tiles_k, tiles_n, words) = (info.shape[0], info.shape[1], info.shape[2]);
    let mcg = marker_present(store, &format!("{key}.mcg"));
    let mul1 = marker_present(store, &format!("{key}.mul1"));
    let codebook = Codebook::from_markers(mcg, mul1).map_err(anyhow::Error::msg)?;
    let rate = KRate::from_trellis_last_dim(words, codebook)?;
    let has_suh = store.contains(&format!("{key}.suh"));
    let has_su = store.contains(&format!("{key}.su"));
    let has_svh = store.contains(&format!("{key}.svh"));
    let has_sv = store.contains(&format!("{key}.sv"));
    match (has_suh, has_su) {
        (true, false) | (false, true) => {}
        (true, true) => bail!("{key}: both suh and legacy su present"),
        (false, false) => bail!("{key}: missing suh (or legacy su)"),
    }
    match (has_svh, has_sv) {
        (true, false) | (false, true) => {}
        (true, true) => bail!("{key}: both svh and legacy sv present"),
        (false, false) => bail!("{key}: missing svh (or legacy sv)"),
    }
    Ok(LinearMeta {
        key: key.to_string(),
        k: tiles_k * 16,
        n: tiles_n * 16,
        trellis_shape: [tiles_k, tiles_n, words],
        rate,
        codebook,
        has_bias: store.contains(&format!("{key}.bias")),
        legacy_su: has_su,
        legacy_sv: has_sv,
    })
}

/// One loaded EXL3 linear layer. `trellis` stays in rotated tile form; forward decodes on the fly.
#[derive(Clone, Debug)]
pub struct Exl3Linear {
    pub key: String,
    pub k: usize,
    pub n: usize,
    pub cb: Codebook,
    pub rate: KRate,
    pub trellis_shape: [usize; 3],
    pub trellis: Vec<i16>,
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub mcg_marker: bool,
    pub mul1_marker: bool,
}

impl Exl3Linear {
    /// Load one `{key}` module from a safetensors store; markers are presence-only and mutually exclusive.
    pub fn from_store(store: &TensorStore, key: &str) -> Result<Self> {
        let meta = inspect_linear(store, key)?;
        let trellis = store.read_i16(&format!("{key}.trellis"))?;
        let expand = |suffix: &str, legacy_suffix: &str, base: f32, out_features: usize| -> Result<Vec<f32>> {
            let name = format!("{key}.{suffix}");
            if store.contains(&name) {
                let info = store.info(&name).unwrap();
                if info.dtype != Dtype::F16 && info.dtype != Dtype::F32 {
                    bail!("{name}: expected F16/F32, got {:?}", info.dtype);
                }
                let v = store.read_f32(&name)?;
                if v.len() != out_features {
                    bail!("{name}: length {} != {out_features}", v.len());
                }
                let _ = base;
                Ok(v)
            } else {
                let lname = format!("{key}.{legacy_suffix}");
                let info = store.info(&lname).ok_or_else(|| anyhow::anyhow!("{key}: missing {suffix}/{legacy_suffix}"))?;
                if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
                    bail!("{lname}: expected I16 sign bitfield, got {:?}", info.dtype);
                }
                let words = store.read_i16(&lname)?;
                unpack_sign_bitfield(&words, out_features)
            }
        };
        let suh = expand("suh", "su", 1.0, meta.k)?;
        let svh = expand("svh", "sv", 1.0, meta.n)?;
        let bias = if meta.has_bias {
            let bname = format!("{key}.bias");
            let info = store.info(&bname).unwrap();
            if info.dtype != Dtype::F16 && info.dtype != Dtype::F32 {
                bail!("{bname}: expected F16/F32, got {:?}", info.dtype);
            }
            let v = store.read_f32(&bname)?;
            if v.len() != meta.n {
                bail!("{bname}: length {} != {}", v.len(), meta.n);
            }
            Some(v)
        } else {
            None
        };
        let linear = Self {
            key: meta.key,
            k: meta.k,
            n: meta.n,
            cb: meta.codebook,
            rate: meta.rate,
            trellis_shape: meta.trellis_shape,
            trellis,
            suh,
            svh,
            bias,
            mcg_marker: meta.codebook == Codebook::Mcg,
            mul1_marker: meta.codebook == Codebook::Mul1,
        };
        linear.validate()?;
        Ok(linear)
    }

    pub fn validate(&self) -> Result<()> {
        if self.k == 0 || self.n == 0 {
            bail!("{}: zero dimension k={} n={}", self.key, self.k, self.n);
        }
        if self.k % 128 != 0 || self.n % 128 != 0 {
            bail!("{}: fused EXL3 forward requires k {} and n {} divisible by 128", self.key, self.k, self.n);
        }
        if self.suh.len() != self.k {
            bail!("{}: suh length {} != k {}", self.key, self.suh.len(), self.k);
        }
        if self.svh.len() != self.n {
            bail!("{}: svh length {} != n {}", self.key, self.svh.len(), self.n);
        }
        if let Some(b) = &self.bias {
            if b.len() != self.n {
                bail!("{}: bias length {} != n {}", self.key, b.len(), self.n);
            }
        }
        self.rate.require_codebook(self.cb)?;
        if self.mcg_marker && self.mul1_marker {
            bail!("{}: both mcg and mul1 markers set", self.key);
        }
        let view = self.view()?;
        if view.words_per_tile != self.rate.words_per_tile() {
            bail!(
                "{}: trellis words {} != rate {} words {}",
                self.key, view.words_per_tile, self.rate.as_f32(), self.rate.words_per_tile()
            );
        }
        Ok(())
    }

    pub fn view(&self) -> Result<TrellisView<'_>> {
        TrellisView::new(&self.trellis_shape, &self.trellis)
    }

    /// Bytes stored for this module (trellis words + f32 scales/bias at runtime).
    pub fn bytes(&self) -> usize {
        self.trellis.len() * 2
            + self.suh.len() * 4
            + self.svh.len() * 4
            + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    /// Materialize the dense original-basis weight (tests / large-batch path).
    pub fn reconstruct(&self) -> Result<Vec<f32>> {
        let view = self.view()?;
        reconstruct_exl3(&view, &self.suh, &self.svh, self.cb, self.rate)
    }

    /// Reference CPU forward: `y[m, n] = x[m, k] * W` (row-major, fused decode; no dense materialization).
    pub fn forward(&self, x: &[f32], m: usize) -> Result<Vec<f32>> {
        let view = self.view()?;
        forward_cpu(x, m, &view, &self.suh, &self.svh, self.bias.as_deref(), self.cb, self.rate)
    }
}

/// Placement tier for a resident module (cold experts stay on host RAM and are uploaded on demand).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Host,
    Device,
}

/// Where a device upload would go; the actual copy belongs to the backend adapter (CUDA seam).
#[derive(Clone, Debug)]
pub struct UploadPlan {
    pub key: String,
    pub bytes: usize,
    pub evicted: Vec<String>,
    pub placement: Placement,
}

#[derive(Clone, Debug)]
struct Resident {
    bytes: usize,
    placement: Placement,
    hot: bool,
    last_use: u64,
}

/// Host/device residency manager with a fixed device budget and LRU demotion of cold experts back to host RAM.
/// Device weights always have a host backing copy here (the safetensors mmap), so eviction is a free of the device
/// allocation, never a loss of data.
pub struct ResidencyManager {
    budget_bytes: usize,
    fixed_device_bytes: usize,
    clock: u64,
    residents: HashMap<String, Resident>,
}

impl ResidencyManager {
    /// `budget_bytes` is the device memory available for module weights; `fixed_device_bytes` is pre-subtracted
    /// (decode workspace, CUDA-graph capture, profiler reserve) so reported capacity never over-promises.
    pub fn new(budget_bytes: usize, fixed_device_bytes: usize) -> Self {
        Self {
            budget_bytes: budget_bytes.saturating_sub(fixed_device_bytes),
            fixed_device_bytes,
            clock: 0,
            residents: HashMap::new(),
        }
    }

    pub fn budget(&self) -> usize { self.budget_bytes }
    pub fn fixed_device_bytes(&self) -> usize { self.fixed_device_bytes }

    pub fn register(&mut self, key: impl Into<String>, bytes: usize, hot: bool, on_device: bool) {
        let key = key.into();
        let placement = if on_device { Placement::Device } else { Placement::Host };
        if on_device {
            self.clock += 1;
        }
        self.residents.insert(key, Resident { bytes, placement, hot, last_use: self.clock });
    }

    pub fn placement(&self, key: &str) -> Option<Placement> {
        self.residents.get(key).map(|r| r.placement)
    }

    pub fn device_bytes(&self) -> usize {
        self.residents.values().filter(|r| r.placement == Placement::Device).map(|r| r.bytes).sum()
    }

    pub fn host_bytes(&self) -> usize {
        self.residents.values().filter(|r| r.placement == Placement::Host).map(|r| r.bytes).sum()
    }

    pub fn resident_count(&self) -> usize { self.residents.len() }

    /// Plan moving `key` to the device, demoting least-recently-used non-hot modules first. Fails if the module
    /// can never fit even in an empty device budget; pins currently hot modules. Does not mutate residency until
    /// the caller applies the plan.
    pub fn plan_upload(&self, key: &str) -> Result<UploadPlan> {
        let r = self.residents.get(key).ok_or_else(|| anyhow::anyhow!("unknown module {key}"))?;
        if r.placement == Placement::Device {
            return Ok(UploadPlan { key: key.to_string(), bytes: r.bytes, evicted: Vec::new(), placement: Placement::Device });
        }
        if r.bytes > self.budget_bytes {
            bail!("module {key} ({} bytes) cannot fit the device weight budget ({} bytes)", r.bytes, self.budget_bytes);
        }
        let mut used = self.device_bytes();
        let mut candidates: Vec<(&String, &Resident)> = self
            .residents
            .iter()
            .filter(|(k, x)| k.as_str() != key && x.placement == Placement::Device && !x.hot)
            .collect();
        candidates.sort_by_key(|(_, x)| x.last_use);
        let mut evicted = Vec::new();
        for (cand_key, cand) in candidates {
            if used.saturating_add(r.bytes) <= self.budget_bytes { break; }
            used = used.saturating_sub(cand.bytes);
            evicted.push(cand_key.clone());
        }
        if used.saturating_add(r.bytes) > self.budget_bytes {
            bail!(
                "uploading {key} ({} bytes) exceeds device budget {} bytes after evicting cold modules (hot modules pinned)",
                r.bytes, self.budget_bytes
            );
        }
        Ok(UploadPlan { key: key.to_string(), bytes: r.bytes, evicted, placement: Placement::Device })
    }

    /// Apply a plan from [`plan_upload`] and mark the module most-recently-used.
    pub fn apply_upload(&mut self, plan: &UploadPlan) {
        self.clock += 1;
        for ev in &plan.evicted {
            if let Some(r) = self.residents.get_mut(ev) {
                r.placement = Placement::Host;
            }
        }
        if let Some(r) = self.residents.get_mut(&plan.key) {
            r.placement = Placement::Device;
            r.last_use = self.clock;
        }
    }

    pub fn touch(&mut self, key: &str) {
        self.clock += 1;
        if let Some(r) = self.residents.get_mut(key) {
            r.last_use = self.clock;
        }
    }

    /// Demote one module to host RAM (used when dropping a loaded layer or shrinking the hot set).
    pub fn demote(&mut self, key: &str) -> bool {
        match self.residents.get_mut(key) {
            Some(r) if r.placement == Placement::Device => {
                r.placement = Placement::Host;
                true
            }
            _ => false,
        }
    }
}

/// Loader/placement options. `0` device budget keeps everything on host RAM (pure CPU mode).
#[derive(Clone, Debug)]
pub struct OpenOptions {
    /// Device VRAM available to EXL3 weights after fixed allocations (bytes). `0` = host only.
    pub device_budget_bytes: usize,
    /// Decode/prefill workspace and graph capture reserved on device before weights.
    pub fixed_device_bytes: usize,
    /// Message/activation scratch budget on host reported honestly.
    pub host_workspace_bytes: usize,
    /// Module keys that stay hot (device preferred when a budget is set).
    pub hot_keys: HashSet<String>,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            device_budget_bytes: 0,
            fixed_device_bytes: 0,
            host_workspace_bytes: 0,
            hot_keys: HashSet::new(),
        }
    }
}

/// Honest memory accounting: every byte is a real allocation (or a documented reservation), and device workspace
/// and overhead are reported separately from weight residency.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    pub host_weights_bytes: usize,
    pub host_codebook_bytes: usize,
    pub host_aux_bytes: usize,
    pub host_workspace_bytes: usize,
    pub device_weights_bytes: usize,
    pub device_workspace_bytes: usize,
    pub device_overhead_bytes: usize,
    pub total_ram_bytes: usize,
    pub total_vram_bytes: usize,
    pub budget_vram_bytes: usize,
}

impl MemoryReport {
    /// Compact human-readable summary (also used by the `exl3` inspect CLI and server startup logs).
    pub fn summary(&self) -> String {
        format!(
            "exl3 memory: ram {:.1} MiB (weights {:.1}, codebooks {:.1}, aux {:.1}, workspace {:.1}) | \
             vram {:.1} / {:.1} MiB (weights {:.1}, workspace {:.1}, overhead {:.1})",
            self.total_ram_bytes as f64 / (1 << 20) as f64,
            self.host_weights_bytes as f64 / (1 << 20) as f64,
            self.host_codebook_bytes as f64 / (1 << 20) as f64,
            self.host_aux_bytes as f64 / (1 << 20) as f64,
            self.host_workspace_bytes as f64 / (1 << 20) as f64,
            self.total_vram_bytes as f64 / (1 << 20) as f64,
            self.budget_vram_bytes as f64 / (1 << 20) as f64,
            self.device_weights_bytes as f64 / (1 << 20) as f64,
            self.device_workspace_bytes as f64 / (1 << 20) as f64,
            self.device_overhead_bytes as f64 / (1 << 20) as f64,
        )
    }
}

/// An EXL3 checkpoint opened from a directory or single shard: manifest validation plus on-demand module loading,
/// mixed-K expert tables and residency accounting.
pub struct Exl3Model {
    pub root: std::path::PathBuf,
    pub manifest: Exl3Manifest,
    pub store: TensorStore,
    /// Sorted keys of every `*.trellis` module in the checkpoint.
    pub linear_keys: Vec<String>,
    /// Distinct codebooks observed across module headers (for codebook LUT accounting).
    pub codebooks_used: HashSet<u8>,
}

impl Exl3Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        if root.is_file() {
            bail!("EXL3 model needs a checkpoint directory with a manifest, got file {}", root.display());
        }
        let manifest = Exl3Manifest::open(&root)?;
        let store = TensorStore::open(&root).with_context(|| format!("opening EXL3 shards in {}", root.display()))?;
        let mut linear_keys = Vec::new();
        let mut codebooks_used = HashSet::new();
        for name in store.names() {
            if let Some(key) = name.strip_suffix(".trellis") {
                let meta = inspect_linear(&store, key).with_context(|| format!("inspecting {key}"))?;
                manifest.check_module(key, &meta.trellis_shape, meta.codebook, meta.rate)?;
                codebooks_used.insert(meta.codebook.id());
                linear_keys.push(key.to_string());
            }
        }
        if linear_keys.is_empty() {
            bail!("{}: no EXL3 .trellis tensors found", root.display());
        }
        linear_keys.sort();
        Ok(Self { root, manifest, store, linear_keys, codebooks_used })
    }

    pub fn linear(&self, key: &str) -> Result<Exl3Linear> {
        Exl3Linear::from_store(&self.store, key)
    }

    /// Number of stored modules and total raw tensor bytes (headers only; nothing decoded).
    pub fn module_count(&self) -> usize { self.linear_keys.len() }

    pub fn tensor_bytes(&self) -> usize { self.store.total_bytes() }

    /// Check a layer's ragged mixed-K table against the actual per-expert headers: every expert keeps its own
    /// rate/codebook/stride and the table must not describe uniform padding to the widest rate.
    pub fn validate_ragged_layer(&self, layer: &str, expert_keys: &[String]) -> Result<Option<RaggedExperts>> {
        let Some(ragged) = ragged_experts_for_layer(&self.manifest, layer)?.or_else(|| self.manifest.ragged_experts.clone()) else {
            return Ok(None);
        };
        if ragged.len() != expert_keys.len() {
            bail!(
                "ragged table for layer {layer} has {} entries but {expert_keys:?} has {} experts",
                ragged.len(), expert_keys.len()
            );
        }
        for (i, key) in expert_keys.iter().enumerate() {
            let meta = inspect_linear(&self.store, key)?;
            let entry = ragged.get(i).unwrap();
            if entry.rate()? != meta.rate {
                bail!(
                    "layer {layer} expert {i} ({key}): ragged k_rate {} != tensor rate {}",
                    entry.rate()?.as_f32(), meta.rate.as_f32()
                );
            }
            if entry.codebook()? != meta.codebook {
                bail!(
                    "layer {layer} expert {i} ({key}): ragged codebook {} != markers {}",
                    entry.codebook()?.name(), meta.codebook.name()
                );
            }
        }
        if ragged.host_payload_bytes() > ragged.padded_payload_bytes() {
            bail!("layer {layer}: ragged payload accounting exceeds padded estimate");
        }
        Ok(Some(ragged))
    }

    /// Build a residency plan for all modules: hot modules first, then the rest while device budget allows; cold
    /// modules remain host-resident (mmap) and can be planned in on demand.
    pub fn plan_residency(&self, opts: &OpenOptions) -> Result<(ResidencyManager, MemoryReport)> {
        let mut mgr = ResidencyManager::new(opts.device_budget_bytes, opts.fixed_device_bytes);
        let mut aux_bytes = 0usize;
        for key in &self.linear_keys {
            let meta = inspect_linear(&self.store, key)?;
            let bytes = meta.trellis_shape.iter().product::<usize>() * 2
                + (meta.k + meta.n) * 4
                + if meta.has_bias { meta.n * 4 } else { 0 };
            let is_hot = opts.hot_keys.contains(key);
            mgr.register(key.clone(), bytes, is_hot, false);
            // Scale/bias are read on load; count them as host aux only when not already in weights.
            let _ = &mut aux_bytes;
        }
        // Promote hot modules first, then any remaining modules that fit without demoting.
        let mut order: Vec<&String> = self.linear_keys.iter().collect();
        order.sort_by_key(|k| (!opts.hot_keys.contains(*k), k.as_str()));
        for key in order {
            if mgr.placement(key) == Some(Placement::Device) { continue; }
            let Ok(plan) = mgr.plan_upload(key) else { continue };
            if plan.evicted.is_empty() {
                mgr.apply_upload(&plan);
            } else {
                break; // never demote a hot module just to fit a cold one
            }
        }
        let report = self.memory_report(&mgr, opts);
        Ok((mgr, report))
    }

    /// Compute honest RAM/VRAM totals from the current residency map.
    pub fn memory_report(&self, mgr: &ResidencyManager, opts: &OpenOptions) -> MemoryReport {
        let codebook_bytes = self.codebooks_used.len() * LUT_BYTES;
        // Auxiliary host tables: manifest + tensor metadata (bounded estimate) plus ragged descriptor tables.
        let metadata_bytes = std::fs::metadata(self.manifest.source_path.as_deref().unwrap_or(&self.root))
            .map(|m| m.len() as usize).unwrap_or(0);
        let ragged_bytes = self.manifest.ragged_experts.as_ref().map_or(0, |r| r.len() * 16);
        let host_aux_bytes = metadata_bytes + ragged_bytes;
        let host_weights_bytes = mgr.host_bytes();
        let device_weights_bytes = mgr.device_bytes();
        let host_workspace_bytes = opts.host_workspace_bytes;
        let device_workspace_bytes = opts.fixed_device_bytes.min(device_workspace_share(opts));
        let device_overhead_bytes = opts.fixed_device_bytes.saturating_sub(device_workspace_bytes);
        MemoryReport {
            host_weights_bytes,
            host_codebook_bytes: codebook_bytes,
            host_aux_bytes,
            host_workspace_bytes,
            device_weights_bytes,
            device_workspace_bytes,
            device_overhead_bytes,
            total_ram_bytes: host_weights_bytes + codebook_bytes + host_aux_bytes + host_workspace_bytes,
            total_vram_bytes: device_weights_bytes + device_workspace_bytes + device_overhead_bytes,
            budget_vram_bytes: opts.device_budget_bytes,
        }
    }
}

fn device_workspace_share(opts: &OpenOptions) -> usize {
    // The graph/reserve clamp is overhead, not workspace; split any explicit fixed bytes by the documented
    // KVarN profiler reserve (64 MiB) when present, keeping the remainder as workspace.
    let reserve = crate::kvarn::pool::profiler_reserve();
    opts.fixed_device_bytes.saturating_sub(reserve)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::safetensors::Dtype;
    use crate::exl3::trellis::{pack_windows_u16, tensor_core_perm};
    use half::f16;

    fn write_safetensors_mode(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dtype_s = match dtype {
                Dtype::F32 => "F32", Dtype::F16 => "F16", Dtype::I16 => "I16", Dtype::U16 => "U16",
                Dtype::BF16 => "BF16", Dtype::F64 => "F64", Dtype::I32 => "I32", Dtype::U32 => "U32",
                Dtype::I64 => "I64", Dtype::U64 => "U64", Dtype::I8 => "I8", Dtype::U8 => "U8",
                Dtype::Bool => "BOOL", Dtype::Other(s) => s.as_str(),
            };
            header.insert(name.to_string(), serde_json::json!({
                "dtype": dtype_s, "shape": shape, "data_offsets": [start, end]
            }));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&data).unwrap();
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("strata-exl3-{tag}-{}-{}", std::process::id(), unique(tag)));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn unique(tag: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        tag.hash(&mut h);
        std::time::SystemTime::now().hash(&mut h);
        h.finish()
    }

    fn f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect()
    }

    /// Build a synthetic 128x128 EXL3 linear with random ring words and suh/svh of ±1/scales.
    fn synthetic_linear(dir: &Path, key: &str, rate: KRate, cb: Codebook) {
        let (tk, tn) = (8usize, 8usize);
        let words = rate.words_per_tile();
        let mut state = 0x1234_5678u64;
        let mut next = || {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17; state as u16
        };
        let perm = tensor_core_perm();
        let _ = perm;
        let mut trellis = Vec::with_capacity(tk * tn * words);
        for _ in 0..tk * tn {
            let mut windows = [0u16; 256];
            for w in windows.iter_mut() { *w = next(); }
            let packed = pack_windows_u16(&windows, rate).unwrap();
            trellis.extend(packed.iter().map(|&w| w as i16));
        }
        let mut bytes = Vec::with_capacity(trellis.len() * 2);
        for w in &trellis { bytes.extend_from_slice(&w.to_le_bytes()); }
        let suh: Vec<f32> = (0..128).map(|i| if i % 2 == 0 { 0.5 } else { -0.25 }).collect();
        let svh: Vec<f32> = (0..128).map(|i| if i % 3 == 0 { 0.75 } else { -0.125 }).collect();
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (format!("{key}.trellis"), Dtype::I16, vec![tk, tn, words], bytes),
            (format!("{key}.suh"), Dtype::F16, vec![128], f16_bytes(&suh)),
            (format!("{key}.svh"), Dtype::F16, vec![128], f16_bytes(&svh)),
        ];
        match cb {
            Codebook::Inst3 => {}
            Codebook::Mcg => tensors.push((format!("{key}.mcg"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec())),
            Codebook::Mul1 => tensors.push((format!("{key}.mul1"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec())),
        }
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = tensors.iter().map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone())).collect();
        let path = dir.join("model.safetensors");
        if path.exists() {
            // Append: create a new shard so multiple layers can be written.
            let shard = dir.join(format!("shard-{}.safetensors", key.replace('.', "_")));
            write_safetensors_mode(&shard, &refs);
        } else {
            write_safetensors_mode(&path, &refs);
        }
    }

    fn write_manifest(dir: &Path, codebook: &str, ragged: Option<serde_json::Value>) {
        let mut m = serde_json::json!({
            "quant_method": "exl3",
            "version": "1.7.4",
            "bits": 4.0,
            "head_bits": 6,
            "codebook": codebook,
        });
        if let Some(r) = ragged { m["exl3_kfc"] = r; }
        std::fs::write(dir.join("quantization_config.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    }

    #[test]
    fn loader_reads_trellis_markers_and_forward() {
        let dir = temp_dir("load");
        for &(rate, cb) in &[
            (KRate::new(4, false).unwrap(), Codebook::Inst3),
            (KRate::new(2, false).unwrap(), Codebook::Mcg),
            (KRate::new(3, true).unwrap(), Codebook::Mul1),
        ] {
            let key = format!("model.layers.0.mlp.{}.{}", cb.name(), rate.x2());
            let case_dir = dir.join(format!("{}-{}", cb.name(), rate.x2()));
            std::fs::create_dir_all(&case_dir).unwrap();
            write_manifest(&case_dir, cb.name(), None);
            synthetic_linear(&case_dir, &key, rate, cb);
            let model = Exl3Model::open(&case_dir).unwrap();
            assert_eq!(model.manifest.codebook, Some(cb));
            assert_eq!(model.linear_keys, vec![key.clone()]);
            assert!(model.codebooks_used.contains(&cb.id()));
            let lin = model.linear(&key).unwrap();
            assert_eq!((lin.k, lin.n, lin.cb, lin.rate), (128, 128, cb, rate));
            // Manifest validation catches bogus recorded bitrate.
            let mut bad = serde_json::from_slice::<serde_json::Value>(&std::fs::read(case_dir.join("quantization_config.json")).unwrap()).unwrap();
            bad["tensor_storage"] = serde_json::json!({ key.clone(): {
                "stored_tensors": { "trellis": { "shape": [8, 8, rate.words_per_tile()] } },
                "quant_format": "exl3", "bits_per_weight": 7.0
            }});
            std::fs::write(case_dir.join("quantization_config.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(Exl3Model::open(&case_dir).is_err(), "manifest bpw mismatch must be rejected");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn legacy_sign_bitfields_expand_and_validate() {
        assert_eq!(unpack_sign_bitfield(&[0xFFFFu16 as i16], 16).unwrap(), vec![-1.0f32; 16]);
        assert_eq!(unpack_sign_bitfield(&[0x0000], 16).unwrap(), vec![1.0f32; 16]);
        // Mixed: bit 0 set -> -1 then +1s.
        let v = unpack_sign_bitfield(&[1], 16).unwrap();
        assert_eq!(v[0], -1.0);
        assert!(v[1..].iter().all(|&x| x == 1.0));
        assert!(unpack_sign_bitfield(&[0], 15).is_err());
        assert!(unpack_sign_bitfield(&[0], 32).is_err());

        // End-to-end legacy su/sv through the loader.
        let dir = temp_dir("legacy");
        write_manifest(&dir, "3inst", None);
        let key = "model.layers.0.self_attn.q_proj";
        let rate = KRate::new(2, false).unwrap();
        let words = rate.words_per_tile();
        let mut trellis = Vec::with_capacity(8 * 8 * words * 2);
        for _ in 0..64 { for w in pack_windows_u16(&[0u16; 256], rate).unwrap() { trellis.extend_from_slice(&(w as i16).to_le_bytes()); } }
        let su: Vec<u8> = (0..8).flat_map(|_| (0xFFFFu16 as i16).to_le_bytes()).collect();
        let sv: Vec<u8> = (0..8).flat_map(|_| 0i16.to_le_bytes()).collect();
        write_safetensors_mode(&dir.join("model.safetensors"), &[
            (format!("{key}.trellis").as_str(), Dtype::I16, vec![8, 8, words], trellis),
            (format!("{key}.su").as_str(), Dtype::I16, vec![8], su.clone()),
            (format!("{key}.sv").as_str(), Dtype::I16, vec![8], sv.clone()),
        ]);
        let model = Exl3Model::open(&dir).unwrap();
        let lin = model.linear(key).unwrap();
        assert!(lin.suh.iter().all(|&x| x == -1.0));
        assert!(lin.svh.iter().all(|&x| x == 1.0));
        let y = lin.forward(&vec![0.0f32; 128], 1).unwrap();
        assert!(y.iter().all(|&v| v == 0.0));
        // Both suh and su present is rejected.
        let dir2 = temp_dir("both");
        write_manifest(&dir2, "3inst", None);
        let mut with_both: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
            (format!("{key}.trellis"), Dtype::I16, vec![8, 8, words], vec![0u8; 64 * words * 2]),
            (format!("{key}.su").as_str().to_string(), Dtype::I16, vec![8], su.clone()),
            (format!("{key}.suh"), Dtype::F16, vec![128], vec![0u8; 256]),
            (format!("{key}.sv").as_str().to_string(), Dtype::I16, vec![8], sv.clone()),
        ];
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = with_both.drain(..).map(|(n, d, s, b)| (Box::leak(n.into_boxed_str()) as &str, d, s, b)).collect();
        write_safetensors_mode(&dir2.join("model.safetensors"), &refs);
        let store = TensorStore::open(&dir2).unwrap();
        assert!(Exl3Linear::from_store(&store, key).is_err());
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&dir2).ok();
    }

    #[test]
    fn residency_budget_demotes_cold_experts_and_reports_honestly() {
        let mut mgr = ResidencyManager::new(1000, 200); // 800 bytes usable
        mgr.register("hot", 300, true, true);
        mgr.register("cold1", 250, false, true);
        mgr.register("cold2", 250, false, true);
        mgr.register("new", 500, false, false);
        assert_eq!(mgr.device_bytes(), 800);
        // new needs 500; evicting both cold modules (500) fits with hot pinned.
        let plan = mgr.plan_upload("new").unwrap();
        assert_eq!(plan.evicted.len(), 2);
        assert_eq!(plan.evicted[0], "cold1");
        assert_eq!(plan.evicted[1], "cold2");
        mgr.apply_upload(&plan);
        assert_eq!(mgr.device_bytes(), 800);
        assert_eq!(mgr.placement("hot"), Some(Placement::Device));
        assert_eq!(mgr.placement("new"), Some(Placement::Device));
        assert_eq!(mgr.placement("cold1"), Some(Placement::Host));
        // A module larger than the whole usable budget can never fit.
        mgr.register("huge", 900, false, false);
        assert!(mgr.plan_upload("huge").is_err());
        // Demoting frees device bytes.
        assert!(mgr.demote("new"));
        assert_eq!(mgr.device_bytes(), 300);
        assert!(!mgr.demote("cold1"));

        // Reporting: host weights, codebook LUTs, workspace and overhead are distinct and summed honestly.
        let dir = temp_dir("report");
        write_manifest(&dir, "mul1", None);
        for (i, (rate, cb)) in [
            (KRate::new(4, false).unwrap(), Codebook::Mul1),
            (KRate::new(2, true).unwrap(), Codebook::Mul1),
        ].iter().enumerate() {
            synthetic_linear(&dir, &format!("model.layers.{i}.mlp.experts.{i}"), *rate, *cb);
        }
        let model = Exl3Model::open(&dir).unwrap();
        let mut opts = OpenOptions::default();
        opts.device_budget_bytes = 1 << 30;
        opts.fixed_device_bytes = (64 << 20) + 4096; // reserve + 4 KiB graph workspace
        opts.host_workspace_bytes = 8192;
        opts.hot_keys.insert("model.layers.0.mlp.experts.0".into());
        let (mgr, report) = model.plan_residency(&opts).unwrap();
        assert_eq!(report.host_codebook_bytes, LUT_BYTES); // one distinct codebook
        assert_eq!(report.device_workspace_bytes, 4096);
        assert_eq!(report.device_overhead_bytes, 64 << 20);
        assert_eq!(report.device_weights_bytes, mgr.device_bytes());
        assert_eq!(report.host_weights_bytes, mgr.host_bytes());
        assert_eq!(report.total_vram_bytes, report.device_weights_bytes + report.device_workspace_bytes + report.device_overhead_bytes);
        assert_eq!(report.total_ram_bytes, report.host_weights_bytes + report.host_codebook_bytes + report.host_aux_bytes + report.host_workspace_bytes);
        assert_eq!(mgr.placement("model.layers.0.mlp.experts.0"), Some(Placement::Device));
        assert!(report.device_weights_bytes > 0);
        assert!(report.summary().contains("exl3 memory"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ragged_layer_validation_checks_each_experts_rate_and_codebook() {
        let dir = temp_dir("ragged");
        let experts = [
            ("model.layers.0.mlp.experts.0", KRate::new(2, false).unwrap(), Codebook::Inst3, "3inst"),
            ("model.layers.0.mlp.experts.1", KRate::new(3, true).unwrap(), Codebook::Mul1, "mul1"),
        ];
        let ragged = serde_json::json!({ "layers": { "0": [
            { "expert_ptr": 0, "k_rate": 2, "codebook_id": "3inst", "shape_stride": 64 },
            { "expert_ptr": 64, "k_rate": 3.5, "codebook_id": 2, "shape_stride": 64 },
        ]}});
        write_manifest(&dir, "mul1", Some(ragged));
        for (key, rate, cb, _) in &experts {
            synthetic_linear(&dir, key, *rate, *cb);
        }
        let model = Exl3Model::open(&dir).unwrap();
        let keys: Vec<String> = experts.iter().map(|(k, _, _, _)| k.to_string()).collect();
        let r = model.validate_ragged_layer("0", &keys).unwrap().unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r.get(1).unwrap().rate().unwrap().as_f32(), 3.5);
        // Trading rates between experts must fail.
        let mut bad = serde_json::from_slice::<serde_json::Value>(&std::fs::read(dir.join("quantization_config.json")).unwrap()).unwrap();
        bad["exl3_kfc"]["layers"]["0"][1]["k_rate"] = serde_json::json!(2.5);
        std::fs::write(dir.join("quantization_config.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
        let model = Exl3Model::open(&dir).unwrap();
        assert!(model.validate_ragged_layer("0", &keys).is_err());
        // Mixed-K bytes are strictly less than uniform padding to the widest rate.
        assert!(r.host_payload_bytes() < r.padded_payload_bytes());
        std::fs::remove_dir_all(&dir).ok();
    }
}
