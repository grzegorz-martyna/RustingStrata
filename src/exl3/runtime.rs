//! EXL3 runtime: per-module loader (trellis + suh/svh + markers + legacy su/sv), manifest validation,
//! host/device residency with cold-expert offload, and honest RAM/VRAM reporting.
//!
//! The CPU forward is the reference math; device dispatch is selected separately (see the CUDA seam). Weights are
//! decoded in place from the mmap (no dense weight materialization), matching `EXL3_RUNTIME_AND_TESTS.md`.

use crate::exl3::codebook::{Codebook, LUT_BYTES};
use crate::exl3::format::{ragged_experts_for_layer, Exl3Manifest, KRate, RaggedExperts};
use crate::exl3::safetensors::{Dtype, Sidecars, TensorStore};
use crate::exl3::trellis::{forward_cpu, reconstruct_exl3, TrellisView};
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

/// Marker tensors (`.mul1`/`.mcg`) exist as optional integer/codebook-modifier metadata (`.mul1` is uint32 or
/// packed words in EXL3-KFC). Presence selects the codebook; validate the dtype without decoding the payload.
fn marker_present(store: &TensorStore, name: &str) -> Result<bool> {
    let Some(info) = store.info(name) else { return Ok(false) };
    match info.dtype {
        Dtype::I16 | Dtype::U16 | Dtype::I32 | Dtype::U32 | Dtype::I64 | Dtype::U64 => Ok(true),
        ref other => bail!("{name}: marker tensor must be integer metadata, got {other:?}"),
    }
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
    let mcg = marker_present(store, &format!("{key}.mcg"))?;
    let mul1 = marker_present(store, &format!("{key}.mul1"))?;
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

/// Storage for a module's trellis words: either a mapped zero-copy view into a shared safetensors store, or an
/// owned copy (unaligned mappings, big-endian hosts, synthetic/test data).
#[derive(Clone)]
pub enum TrellisBacking {
    Owned(Vec<i16>),
    Mapped { store: Arc<TensorStore>, tensor: String, words: usize },
}

impl std::fmt::Debug for TrellisBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(v) => f.debug_tuple("Owned").field(&v.len()).finish(),
            Self::Mapped { tensor, words, .. } => {
                f.debug_struct("Mapped").field("tensor", tensor).field("words", words).finish()
            }
        }
    }
}

impl From<Vec<i16>> for TrellisBacking {
    fn from(v: Vec<i16>) -> Self { Self::Owned(v) }
}

impl TrellisBacking {
    /// Build backing for `tensor` without copying when the mmap mapping is aligned little-endian.
    pub fn from_store(store: &Arc<TensorStore>, tensor: &str) -> Result<Self> {
        let info = store.info(tensor).ok_or_else(|| anyhow::anyhow!("missing tensor {tensor}"))?;
        if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
            bail!("{tensor}: expected I16/U16, got {:?}", info.dtype);
        }
        let words = info.nbytes() / 2;
        if store.i16_slice_opt(tensor)?.is_some() {
            Ok(Self::Mapped { store: store.clone(), tensor: tensor.to_string(), words })
        } else {
            Ok(Self::Owned(store.read_i16(tensor)?))
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Mapped { words, .. } => *words,
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn as_slice(&self) -> &[i16] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped { store, tensor, .. } => {
                store.i16_slice(tensor).expect("mapped trellis tensor remains aligned and mapped")
            }
        }
    }

    /// Whether this backing is a zero-copy mmap view.
    pub fn is_mapped(&self) -> bool { matches!(self, Self::Mapped { .. }) }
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
    pub trellis: TrellisBacking,
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub mcg_marker: bool,
    pub mul1_marker: bool,
}

impl Exl3Linear {
    /// Load one `{key}` module from a safetensors store (copies trellis); markers are presence-only and mutually
    /// exclusive.
    pub fn from_store(store: &TensorStore, key: &str) -> Result<Self> {
        let meta = inspect_linear(store, key)?;
        let trellis = store.read_i16(&format!("{key}.trellis"))?;
        Self::from_parts(store, meta, TrellisBacking::Owned(trellis))
    }

    /// Load one `{key}` module from a shared store, mapping trellis words zero-copy when alignment allows.
    pub fn from_store_shared(store: &Arc<TensorStore>, key: &str) -> Result<Self> {
        let meta = inspect_linear(store, key)?;
        let tensor = format!("{key}.trellis");
        let trellis = TrellisBacking::from_store(store, &tensor)?;
        Self::from_parts(store, meta, trellis)
    }

    fn from_parts(store: &TensorStore, meta: LinearMeta, trellis: TrellisBacking) -> Result<Self> {
        let key = meta.key.as_str();
        let expand = |suffix: &str, legacy_suffix: &str, base: f32, out_features: usize| -> Result<Vec<f32>> {
            let name = format!("{key}.{suffix}");
            if store.contains(&name) {
                let info = store.info(&name).unwrap();
                if info.dtype != Dtype::F16 && info.dtype != Dtype::F32 && info.dtype != Dtype::BF16 {
                    bail!("{name}: expected F16/BF16/F32, got {:?}", info.dtype);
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
            if info.dtype != Dtype::F16 && info.dtype != Dtype::F32 && info.dtype != Dtype::BF16 {
                bail!("{bname}: expected F16/BF16/F32, got {:?}", info.dtype);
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

    /// Trellis payload words (zero-copy when mapped).
    pub fn trellis(&self) -> &[i16] { self.trellis.as_slice() }

    pub fn view(&self) -> Result<TrellisView<'_>> {
        TrellisView::new(&self.trellis_shape, self.trellis())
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

/// Name of the Qwen4-style per-layer token embedding table which EXL3-KFC may pad beyond `config.json`.
pub const PLE_TENSOR: &str = "per_layer_token_embd.weight";

/// Header-derived metadata for `per_layer_token_embd.weight`. EXL3-KFC may pad this tensor beyond the size declared
/// in `config.json`, so the safetensors header shape is authoritative for allocation/iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleTable {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub nbytes: usize,
    /// Shape declared in `config.json` when it could be located; informational only, never used to allocate.
    pub declared_shape: Option<Vec<usize>>,
    pub padded_beyond_config: bool,
}

fn ngram_tensor_info(info: &crate::exl3::safetensors::TensorInfo) -> NgramTensorInfo {
    NgramTensorInfo {
        name: info.name.clone(),
        dtype: info.dtype.clone(),
        shape: info.shape.clone(),
        nbytes: info.nbytes(),
    }
}

fn ngram_shard_prefix(name: &str) -> Option<String> {
    let rest = name.strip_suffix(".trellis")?;
    let (prefix, _) = rest.rsplit_once(".shard_")?;
    ngram_shard_index(name)?;
    Some(prefix.to_string())
}

fn ngram_shard_index(name: &str) -> Option<usize> {
    let rest = name.strip_suffix(".trellis")?;
    let (_, idx) = rest.rsplit_once(".shard_")?;
    idx.parse::<usize>().ok()
}

fn parse_shape_value(v: &serde_json::Value) -> Option<Vec<usize>> {
    if let Some(arr) = v.as_array() {
        if arr.iter().all(|x| x.is_u64()) {
            return Some(arr.iter().filter_map(|x| x.as_u64().map(|d| d as usize)).collect());
        }
        return None;
    }
    if let Some(o) = v.as_object() {
        if let Some(shape) = o.get("shape") {
            return parse_shape_value(shape);
        }
    }
    None
}

fn find_declared_shape(v: &serde_json::Value, tensor: &str) -> Option<Vec<usize>> {
    let obj = v.as_object()?;
    if let Some(x) = obj.get(tensor) {
        if let Some(s) = parse_shape_value(x) { return Some(s); }
    }
    if tensor == PLE_TENSOR {
        if let Some(x) = obj.get("per_layer_token_embd") {
            if let Some(s) = parse_shape_value(x) { return Some(s); }
        }
    }
    // Architecture configs often nest text-model hyperparameters.
    for key in ["text_config", "llm_config", "language_config", "model_config", "config"] {
        if let Some(child) = obj.get(key) {
            if let Some(s) = find_declared_shape(child, tensor) { return Some(s); }
        }
    }
    None
}

fn declared_shape_from_config(root: &Path, tensor: &str) -> Option<Vec<usize>> {
    let bytes = std::fs::read(root.join("config.json")).ok()?;
    let cfg: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    find_declared_shape(&cfg, tensor)
}

/// One head/metadata tensor in an EXL3-KFC n-gram/PLE sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramTensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub nbytes: usize,
}

/// One packed trellis table shard in an EXL3-KFC n-gram/PLE sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramShardInfo {
    pub name: String,
    pub rows: usize,
    pub row_words: usize,
    pub dtype: Dtype,
    pub nbytes: usize,
}

/// Header-derived model of an EXL3-KFC offloaded n-gram/PLE sidecar (`ngram_embedding.safetensors`,
/// metadata `format=exl3_ngram_trellis`). Its `.trellis` tensors are host-resident lookup-table shards, not
/// EXL3 linear modules, and are excluded from linear discovery. Dimensions always come from the safetensors
/// headers; metadata rows/row_dim are reported separately.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramEmbedding {
    pub path: PathBuf,
    pub format: Option<String>,
    pub version: Option<String>,
    /// `K` metadata parsed as a rate (`8` -> 8 bpw).
    pub k_rate: Option<KRate>,
    pub codebook: Option<Codebook>,
    /// Metadata `row_dim` (e.g. 128).
    pub row_dim: Option<usize>,
    /// Metadata `rows` (informational; actual rows are the header sum in `rows`).
    pub declared_rows: Option<usize>,
    /// Metadata `shard_rows`.
    pub shard_rows: Option<usize>,
    /// Actual row count summed from the shard tensor headers (authoritative).
    pub rows: usize,
    /// Packed words per row from the shard headers (all shards must agree).
    pub row_words: Option<usize>,
    pub shards: Vec<NgramShardInfo>,
    pub table_bytes: usize,
    pub head_bias: Option<NgramTensorInfo>,
    pub head_offsets: Option<NgramTensorInfo>,
    pub head_vocab_sizes: Option<NgramTensorInfo>,
    pub layer_multipliers: Option<NgramTensorInfo>,
    pub head_offsets_values: Option<Vec<i64>>,
    pub head_vocab_sizes_values: Option<Vec<i64>>,
    pub layer_multipliers_values: Option<Vec<i64>>,
    pub head_bytes: usize,
    /// All tensor payload bytes in the sidecar file (table shards + head tensors).
    pub total_bytes: usize,
    pub prefix: Option<String>,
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

/// Fixed group width for token-embedding ring-codec tables (`GROUP_DIM = 256` in EXL3 docs).
pub const TOKEN_EMBEDDING_GROUP_DIM: usize = 256;

/// Header-derived metadata of a token-embedding ring-codec table (`<key>.trellis` + `<key>.signs`).
/// Token embeddings use the separate `mul1` ring codec (one fp16 scale word + `group_dim * K / 16` LSB-first
/// packed words per group), not 3-D linear tiles, so they are excluded from linear module discovery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenEmbedding {
    pub key: String,
    pub trellis_name: String,
    pub signs_name: String,
    pub vocab_size: usize,
    pub row_words: usize,
    pub groups: usize,
    pub group_dim: usize,
    pub hidden_dim: usize,
    pub k_rate: KRate,
    pub codebook: Codebook,
    pub trellis_dtype: Dtype,
    pub signs_dtype: Dtype,
    pub trellis_bytes: usize,
    pub signs_bytes: usize,
    pub total_bytes: usize,
}

/// Inspect a 2-D token-embedding `.trellis` table and its companion `.signs` header without decoding payloads.
pub fn inspect_token_embedding(store: &TensorStore, key: &str) -> Result<TokenEmbedding> {
    let trellis_name = format!("{key}.trellis");
    let signs_name = format!("{key}.signs");
    let trellis = store.info(&trellis_name)
        .ok_or_else(|| anyhow::anyhow!("missing EXL3 tensor {trellis_name}"))?;
    if trellis.dtype != Dtype::I16 && trellis.dtype != Dtype::U16 {
        bail!("{trellis_name}: token embedding trellis must be I16/U16, got {:?}", trellis.dtype);
    }
    if trellis.shape.len() != 2 {
        bail!("{trellis_name}: token embedding trellis must be 2-D [vocab, row_words], got {:?}", trellis.shape);
    }
    let (vocab_size, row_words) = (trellis.shape[0], trellis.shape[1]);
    if vocab_size == 0 || row_words == 0 {
        bail!("{trellis_name}: token embedding trellis dimensions must be non-zero, got {:?}", trellis.shape);
    }
    let signs = store.info(&signs_name).ok_or_else(|| anyhow::anyhow!(
        "{trellis_name}: missing companion token embedding signs tensor {signs_name}"
    ))?;
    match signs.dtype {
        Dtype::F16 | Dtype::BF16 | Dtype::F32 => {}
        ref other => bail!("{signs_name}: expected F16/BF16/F32, got {other:?}"),
    }
    if signs.shape.len() != 2 {
        bail!("{signs_name}: token embedding signs must be 2-D [groups, group_dim], got {:?}", signs.shape);
    }
    let (groups, group_dim) = (signs.shape[0], signs.shape[1]);
    if groups == 0 {
        bail!("{signs_name}: token embedding groups must be > 0");
    }
    if group_dim != TOKEN_EMBEDDING_GROUP_DIM {
        bail!(
            "{signs_name}: token embedding group_dim {group_dim} unsupported (expected {TOKEN_EMBEDDING_GROUP_DIM})"
        );
    }
    let hidden_dim = groups.checked_mul(group_dim)
        .ok_or_else(|| anyhow::anyhow!("{signs_name}: token embedding hidden dimension overflow"))?;
    if row_words % groups != 0 {
        bail!("{trellis_name}: row_words {row_words} not divisible by groups {groups} from {signs_name}");
    }
    let group_words = row_words / groups;
    if group_words < 2 {
        bail!("{trellis_name}: group_words {group_words} must include a scale word plus payload words");
    }
    let payload_words = group_words - 1;
    let x2_numer = payload_words.checked_mul(32)
        .ok_or_else(|| anyhow::anyhow!("{trellis_name}: token embedding rate overflow"))?;
    if x2_numer % group_dim != 0 {
        bail!(
            "{trellis_name}: row_words {row_words} does not encode an integer or half-integer K for group_dim {group_dim}"
        );
    }
    let x2 = u32::try_from(x2_numer / group_dim)
        .map_err(|_| anyhow::anyhow!("{trellis_name}: token embedding rate out of range"))?;
    let k_rate = KRate::from_x2(x2).ok_or_else(|| anyhow::anyhow!(
        "{trellis_name}: token embedding group_words {group_words} imply unsupported K rate (x2={x2}, expected 1..8 bits or 1.5/2.5/3.5)"
    ))?;
    if k_rate.half {
        bail!(
            "{trellis_name}: token embedding ring codec requires an integer K in 1..=8, got {:.1}",
            k_rate.as_f32()
        );
    }
    let codebook = Codebook::Mul1;
    k_rate.require_codebook(codebook)?;
    let trellis_bytes = trellis.nbytes();
    let signs_bytes = signs.nbytes();
    Ok(TokenEmbedding {
        key: key.to_string(),
        trellis_name,
        signs_name,
        vocab_size,
        row_words,
        groups,
        group_dim,
        hidden_dim,
        k_rate,
        codebook,
        trellis_dtype: trellis.dtype.clone(),
        signs_dtype: signs.dtype.clone(),
        trellis_bytes,
        signs_bytes,
        total_bytes: trellis_bytes.saturating_add(signs_bytes),
    })
}

/// An EXL3 checkpoint opened from a directory or single shard: manifest validation plus on-demand module loading,
/// mixed-K expert tables and residency accounting.
pub struct Exl3Model {
    pub root: std::path::PathBuf,
    pub manifest: Exl3Manifest,
    pub store: Arc<TensorStore>,
    /// Sorted keys of every `*.trellis` module in the checkpoint.
    pub linear_keys: Vec<String>,
    /// Distinct codebooks observed across module headers (for codebook LUT accounting).
    pub codebooks_used: HashSet<u8>,
    /// Token-embedding ring-codec table (`embed_tokens.trellis` + `.signs`) when present.
    pub token_embedding: Option<TokenEmbedding>,
}

impl Exl3Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        if root.is_file() {
            bail!("EXL3 model needs a checkpoint directory with a manifest, got file {}", root.display());
        }
        let manifest_result = Exl3Manifest::open(&root);
        let store = Arc::new(TensorStore::open(&root).with_context(|| format!("opening EXL3 shards in {}", root.display()))?);
        let manifest = match manifest_result {
            Ok(m) => m,
            Err(err) => match Exl3Manifest::from_safetensors_metadata(&store, None)? {
                Some(m) => m,
                None => return Err(err),
            },
        };
        let mut linear_keys = Vec::new();
        let mut codebooks_used = HashSet::new();
        let mut token_embedding = None;
        for name in store.names() {
            if store.is_ngram_tensor(name) { continue; }
            if let Some(key) = name.strip_suffix(".trellis") {
                let is_2d = store.info(name).is_some_and(|info| info.shape.len() == 2);
                if is_2d {
                    let emb = inspect_token_embedding(&store, key)
                        .with_context(|| format!("inspecting token embedding {key}"))?;
                    manifest.check_token_embedding(key, &[emb.vocab_size, emb.row_words], &[emb.groups, emb.group_dim])
                        .with_context(|| format!("validating token embedding {key}"))?;
                    if token_embedding.is_some() {
                        bail!("{}: multiple token embedding tables found (second: {key})", root.display());
                    }
                    token_embedding = Some(emb);
                    continue;
                }
                let meta = inspect_linear(&store, key).with_context(|| format!("inspecting {key}"))?;
                manifest.check_module(key, &meta.trellis_shape, meta.codebook, meta.rate)?;
                manifest.check_module_scales(key, meta.k, meta.n, meta.has_bias)?;
                codebooks_used.insert(meta.codebook.id());
                linear_keys.push(key.to_string());
            }
        }
        if linear_keys.is_empty() {
            bail!("{}: no EXL3 .trellis tensors found", root.display());
        }
        linear_keys.sort();
        Ok(Self { root, manifest, store, linear_keys, codebooks_used, token_embedding })
    }

    /// Header-derived metadata for the token-embedding ring-codec table when present.
    pub fn token_embedding(&self) -> Option<&TokenEmbedding> { self.token_embedding.as_ref() }

    pub fn linear(&self, key: &str) -> Result<Exl3Linear> {
        Exl3Linear::from_store_shared(&self.store, key)
    }

    /// Standardized EXL3-KFC sidecar files found beside the backbone shards (MTP, vision, n-gram/PLE).
    pub fn sidecars(&self) -> &Sidecars { self.store.sidecars() }

    /// Header-authoritative metadata for `per_layer_token_embd.weight` when present. Padding beyond `config.json`
    /// is reported, never used to size buffers: use `self.store.read_f32(PLE_TENSOR)` (length = header numel) or
    /// iterate by `shape`.
    pub fn ple_table(&self) -> Result<Option<PleTable>> {
        let Some(info) = self.store.info(PLE_TENSOR) else { return Ok(None) };
        match info.dtype {
            Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64 => {}
            ref other => bail!("{PLE_TENSOR}: expected F16/BF16/F32, got {other:?}"),
        }
        let declared_shape = declared_shape_from_config(&self.root, PLE_TENSOR);
        let padded_beyond_config = declared_shape.as_ref().is_some_and(|d| d != &info.shape);
        Ok(Some(PleTable {
            name: PLE_TENSOR.to_string(),
            dtype: info.dtype.clone(),
            shape: info.shape.clone(),
            nbytes: info.nbytes(),
            declared_shape,
            padded_beyond_config,
        }))
    }

    /// Header-derived metadata for the EXL3-KFC offloaded n-gram/PLE sidecar when present. The sidecar's
    /// `.trellis` shard tensors are `exl3_ngram_trellis` lookup tables (no `suh`/`svh`), not linear modules.
    pub fn ngram_embedding(&self) -> Result<Option<NgramEmbedding>> {
        let ngram_path = self.store.sidecars().ngram_embedding.as_deref();
        let shard = self.store.shards().iter().find(|s| {
            ngram_path == Some(s.path())
                || s.metadata().get("format").is_some_and(|f| f == "exl3_ngram_trellis")
        });
        let Some(shard) = shard else { return Ok(None) };
        let meta = shard.metadata();
        let is_ngram = meta.get("format").is_some_and(|f| f == "exl3_ngram_trellis")
            || shard.names().any(|n| self.store.is_ngram_tensor(n));
        if !is_ngram { return Ok(None); }

        let parse_usize = |key: &str| -> Result<Option<usize>> {
            match meta.get(key) {
                None => Ok(None),
                Some(raw) => raw.trim().parse::<usize>().map(Some)
                    .map_err(|e| anyhow::anyhow!("ngram_embedding.safetensors metadata {key}={raw:?}: {e}")),
            }
        };
        let k_rate = match meta.get("K") {
            None => None,
            Some(raw) => {
                let k: f32 = raw.trim().parse()
                    .map_err(|e| anyhow::anyhow!("ngram_embedding.safetensors metadata K={raw:?}: {e}"))?;
                Some(KRate::from_f32(k).ok_or_else(|| anyhow::anyhow!("ngram_embedding.safetensors: invalid K={raw:?}"))?)
            }
        };
        let codebook = match meta.get("codebook") {
            None => None,
            Some(raw) => Some(Codebook::parse(raw)
                .ok_or_else(|| anyhow::anyhow!("ngram_embedding.safetensors: unknown codebook {raw:?}"))?),
        };
        let row_dim = parse_usize("row_dim")?;
        let declared_rows = parse_usize("rows")?;
        let shard_rows = parse_usize("shard_rows")?;

        let mut names: Vec<&str> = shard.names().collect();
        names.sort_unstable();
        let mut ngram = NgramEmbedding {
            path: shard.path().to_path_buf(),
            format: meta.get("format").cloned(),
            version: meta.get("version").cloned(),
            k_rate,
            codebook,
            row_dim,
            declared_rows,
            shard_rows,
            rows: 0,
            row_words: None,
            shards: Vec::new(),
            table_bytes: 0,
            head_bias: None,
            head_offsets: None,
            head_vocab_sizes: None,
            layer_multipliers: None,
            head_offsets_values: None,
            head_vocab_sizes_values: None,
            layer_multipliers_values: None,
            head_bytes: 0,
            total_bytes: 0,
            prefix: None,
        };
        for name in names {
            let info = shard.info(name).unwrap();
            ngram.total_bytes = ngram.total_bytes.saturating_add(info.nbytes());
            let leaf = name.rsplit('.').next().unwrap_or(name);
            if name.ends_with(".trellis") && self.store.is_ngram_tensor(name) {
                if info.dtype != Dtype::I16 && info.dtype != Dtype::U16 {
                    bail!("{name}: ngram trellis shard must be I16/U16, got {:?}", info.dtype);
                }
                if info.shape.len() != 2 {
                    bail!("{name}: ngram trellis shard must be 2-D [rows, packed_words], got {:?}", info.shape);
                }
                let (rows, words) = (info.shape[0], info.shape[1]);
                if let Some(prev) = ngram.row_words {
                    if prev != words {
                        bail!("{name}: ngram row_words {words} != previous shard row_words {prev}");
                    }
                } else {
                    ngram.row_words = Some(words);
                }
                if ngram.prefix.is_none() { ngram.prefix = ngram_shard_prefix(name); }
                ngram.rows = ngram.rows.checked_add(rows)
                    .ok_or_else(|| anyhow::anyhow!("{name}: ngram row count overflow"))?;
                ngram.table_bytes = ngram.table_bytes.saturating_add(info.nbytes());
                ngram.shards.push(NgramShardInfo {
                    name: name.to_string(),
                    rows,
                    row_words: words,
                    dtype: info.dtype.clone(),
                    nbytes: info.nbytes(),
                });
            } else if leaf == "head_bias" {
                ngram.head_bias = Some(ngram_tensor_info(info));
                ngram.head_bytes = ngram.head_bytes.saturating_add(info.nbytes());
            } else if leaf == "head_offsets" {
                ngram.head_offsets_values = Some(self.store.read_i64(name)?);
                ngram.head_offsets = Some(ngram_tensor_info(info));
                ngram.head_bytes = ngram.head_bytes.saturating_add(info.nbytes());
            } else if leaf == "head_vocab_sizes" {
                ngram.head_vocab_sizes_values = Some(self.store.read_i64(name)?);
                ngram.head_vocab_sizes = Some(ngram_tensor_info(info));
                ngram.head_bytes = ngram.head_bytes.saturating_add(info.nbytes());
            } else if leaf == "layer_multipliers" {
                ngram.layer_multipliers_values = Some(self.store.read_i64(name)?);
                ngram.layer_multipliers = Some(ngram_tensor_info(info));
                ngram.head_bytes = ngram.head_bytes.saturating_add(info.nbytes());
            }
        }
        // Shards are stored as shard_0..shard_N; row addressing follows the numeric index, not
        // lexicographic order (where shard_10 would sort before shard_2).
        ngram.shards.sort_by_key(|s| ngram_shard_index(&s.name));
        Ok(Some(ngram))
    }

    /// Build a ragged per-expert table strictly from the actual per-expert trellis headers (shapes, rates,
    /// codebook markers). This is the EXL3_MIX discovery path when no JSON table is supplied.
    pub fn ragged_experts_from_headers(&self, expert_keys: &[String]) -> Result<RaggedExperts> {
        if expert_keys.is_empty() { bail!("cannot derive ragged table from empty expert list"); }
        let mut entries = Vec::with_capacity(expert_keys.len());
        let mut ptr = 0usize;
        for key in expert_keys {
            let meta = inspect_linear(&self.store, key).with_context(|| format!("inspecting expert {key}"))?;
            let tiles = meta.trellis_shape[0].checked_mul(meta.trellis_shape[1])
                .ok_or_else(|| anyhow::anyhow!("{key}: tile count overflow"))?;
            let tiles32 = u32::try_from(tiles).with_context(|| format!("{key}: tile count too large"))?;
            let ptr32 = u32::try_from(ptr).with_context(|| format!("{key}: cumulative tile offset too large"))?;
            entries.push(crate::exl3::format::ExpertEntry::new(ptr32, meta.rate, meta.codebook, tiles32));
            ptr = ptr.checked_add(tiles).ok_or_else(|| anyhow::anyhow!("{key}: cumulative tile count overflow"))?;
        }
        RaggedExperts::from_entries(entries)
    }

    /// Discover MoE expert groups (`.experts.<n>`) from headers and build one ragged table per projection group.
    /// No manifest metadata is required; mixed-K/half-bit layouts are read from each expert's own tensor shape.
    pub fn header_ragged_experts(&self) -> Result<Vec<(String, RaggedExperts)>> {
        let mut groups: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
        for key in &self.linear_keys {
            let Some(rest) = key.split_once(".experts.").map(|(_, r)| r) else { continue };
            let Some((idx, proj)) = rest.split_once('.') else { continue };
            let Ok(expert_idx) = idx.parse::<usize>() else { continue };
            let group = key.replacen(&format!(".experts.{idx}."), ".experts.*.", 1);
            let _ = proj;
            groups.entry(group).or_default().push((expert_idx, key.clone()));
        }
        let mut out = Vec::with_capacity(groups.len());
        for (group, mut experts) in groups {
            experts.sort_by_key(|(i, _)| *i);
            let keys: Vec<String> = experts.into_iter().map(|(_, k)| k).collect();
            let ragged = self.ragged_experts_from_headers(&keys)
                .with_context(|| format!("deriving ragged table for {group}"))?;
            out.push((group, ragged));
        }
        Ok(out)
    }

    /// Number of stored modules and total raw tensor bytes (headers only; nothing decoded).
    pub fn module_count(&self) -> usize { self.linear_keys.len() }

    pub fn tensor_bytes(&self) -> usize { self.store.total_bytes() }

    /// Check a layer's ragged mixed-K table against the actual per-expert headers: every expert keeps its own
    /// rate/codebook/stride and the table must not describe uniform padding to the widest rate.
    pub fn validate_ragged_layer(&self, layer: &str, expert_keys: &[String]) -> Result<Option<RaggedExperts>> {
        if expert_keys.is_empty() { return Ok(None); }
        let explicit = ragged_experts_for_layer(&self.manifest, layer)?.or_else(|| self.manifest.ragged_experts.clone());
        let Some(ragged) = explicit else {
            // No JSON table: derive EXL3_MIX metadata directly from each expert's safetensors headers.
            return Ok(Some(self.ragged_experts_from_headers(expert_keys)?));
        };
        if ragged.len() != expert_keys.len() {
            bail!(
                "ragged table for layer {layer} has {} entries but {expert_keys:?} has {} experts",
                ragged.len(), expert_keys.len()
            );
        }
        let mut ptr = 0usize;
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
            let tiles = meta.trellis_shape[0].checked_mul(meta.trellis_shape[1])
                .ok_or_else(|| anyhow::anyhow!("{key}: tile count overflow"))?;
            if usize::try_from(entry.expert_ptr)? != ptr {
                bail!(
                    "layer {layer} expert {i} ({key}): ragged expert_ptr {} != header cumulative tile offset {ptr}",
                    entry.expert_ptr
                );
            }
            if usize::try_from(entry.shape_stride)? != tiles {
                bail!(
                    "layer {layer} expert {i} ({key}): ragged shape_stride {} != header tiles_k*tiles_n {tiles}",
                    entry.shape_stride
                );
            }
            ptr = ptr.checked_add(tiles).ok_or_else(|| anyhow::anyhow!("layer {layer}: tile count overflow"))?;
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
        // Offloaded n-gram/PLE sidecar tables are host-resident auxiliary memory, as is a standalone PLE tensor.
        let ngram_path = self.store.sidecars().ngram_embedding.as_deref();
        let ngram_bytes = ngram_path.map_or(0, |p| self.store.shard_file_bytes(p));
        let ple_bytes = self.ple_table().ok().flatten()
            .filter(|p| ngram_path != self.store.shard_path(&p.name))
            .map_or(0, |p| p.nbytes);
        let embedding_bytes = self.token_embedding.as_ref().map_or(0, |e| e.total_bytes);
        let host_aux_bytes = metadata_bytes
            .saturating_add(ragged_bytes)
            .saturating_add(ngram_bytes)
            .saturating_add(ple_bytes)
            .saturating_add(embedding_bytes);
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

    #[test]
    fn bf16_aux_tensors_and_header_derived_exl3_mix_and_uint32_mul1() {
        use crate::exl3::trellis::pack_windows_u16;
        let dir = temp_dir("bf16mix");
        write_manifest(&dir, "mul1", None);
        let keys = [
            ("model.layers.2.mlp.experts.0.gate_proj", KRate::new(1, true).unwrap(), Codebook::Mul1),
            ("model.layers.2.mlp.experts.1.gate_proj", KRate::new(3, false).unwrap(), Codebook::Inst3),
        ];
        let bf16 = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
        };
        for (key, rate, cb) in &keys {
            let words = rate.words_per_tile();
            let mut trellis = Vec::new();
            for _ in 0..64 {
                let packed = pack_windows_u16(&[0u16; 256], *rate).unwrap();
                trellis.extend(packed.iter().map(|&w| w as i16));
            }
            let tbytes: Vec<u8> = trellis.iter().flat_map(|w| w.to_le_bytes()).collect();
            let suh: Vec<f32> = (0..128).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let svh: Vec<f32> = vec![0.5; 128];
            let bias: Vec<f32> = vec![0.25; 128];
            let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
                (format!("{key}.trellis"), Dtype::I16, vec![8, 8, words], tbytes),
                (format!("{key}.suh"), Dtype::BF16, vec![128], bf16(&suh)),
                (format!("{key}.svh"), Dtype::BF16, vec![128], bf16(&svh)),
                (format!("{key}.bias"), Dtype::BF16, vec![128], bf16(&bias)),
            ];
            match cb {
                Codebook::Inst3 => {}
                Codebook::Mcg => owned.push((format!("{key}.mcg"), Dtype::U32, vec![1], 1u32.to_le_bytes().to_vec())),
                // EXL3-KFC .mul1 may be uint32 or packed words; allow multi-word payload.
                Codebook::Mul1 => owned.push((format!("{key}.mul1"), Dtype::U32, vec![2], [1u32, 2].iter().flat_map(|x| x.to_le_bytes()).collect())),
            }
            let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = owned.iter()
                .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone())).collect();
            let shard = dir.join(format!("shard-{}.safetensors", key.replace('.', "_")));
            write_safetensors_mode(&shard, &refs);
        }
        let model = Exl3Model::open(&dir).unwrap();
        assert!(!model.manifest.exl3_mix);
        // Header discovery builds a per-projection mixed-K table with no JSON ragged metadata.
        let groups = model.header_ragged_experts().unwrap();
        assert_eq!(groups.len(), 1);
        let (group, ragged) = &groups[0];
        assert!(group.contains("experts.*"));
        assert_eq!(ragged.len(), 2);
        assert_eq!(ragged.get(0).unwrap().rate().unwrap().as_f32(), 1.5);
        assert_eq!(ragged.get(1).unwrap().rate().unwrap().as_f32(), 3.0);
        assert_eq!(ragged.get(0).unwrap().expert_ptr, 0);
        assert_eq!(ragged.get(1).unwrap().expert_ptr, 64);
        assert!(ragged.host_payload_bytes() < ragged.padded_payload_bytes());
        // validate_ragged_layer falls back to headers when no table exists.
        let expert_keys: Vec<String> = keys.iter().map(|(k, _, _)| k.to_string()).collect();
        let validated = model.validate_ragged_layer("2", &expert_keys).unwrap().unwrap();
        assert_eq!(validated.len(), 2);
        // BF16 suh/svh/bias decode correctly and the uint32 multi-word .mul1 marker selects mul1.
        let lin = model.linear(&expert_keys[0]).unwrap();
        assert_eq!(lin.cb, Codebook::Mul1);
        assert_eq!(lin.rate.as_f32(), 1.5);
        assert_eq!(lin.suh[0], 1.0);
        assert_eq!(lin.suh[1], -1.0);
        assert_eq!(lin.svh[0], 0.5);
        assert_eq!(lin.bias.as_ref().unwrap()[0], 0.25);
        assert_eq!(lin.forward(&vec![0.0; 128], 1).unwrap().len(), 128);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn padded_ple_shape_comes_from_safetensors_header_and_sidecar_loads() {
        use crate::exl3::safetensors::{SIDECAR_NGRAM, TensorStore};
        let dir = temp_dir("ple");
        write_manifest(&dir, "3inst", None);
        synthetic_linear(&dir, "model.layers.0.self_attn.q_proj", KRate::new(2, false).unwrap(), Codebook::Inst3);
        // Config declares [4, 8] but the header/table is padded to [8, 8] in the bundled ngram sidecar.
        std::fs::write(dir.join("config.json"), serde_json::json!({
            "model_type": "qwen4", "text_config": { "per_layer_token_embd.weight": [4, 8] }
        }).to_string()).unwrap();
        let bf16 = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
        };
        let table: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
        write_safetensors_mode(&dir.join("model.safetensors"), &[
            ("model.layers.0.self_attn.q_proj.trellis", Dtype::I16, vec![8, 8, 32], vec![0u8; 64 * 32 * 2]),
            ("model.layers.0.self_attn.q_proj.suh", Dtype::BF16, vec![128], bf16(&vec![1.0; 128])),
            ("model.layers.0.self_attn.q_proj.svh", Dtype::BF16, vec![128], bf16(&vec![1.0; 128])),
        ]);
        // Re-open store after adding sidecar (the helper above overwrote model.safetensors with valid EXL3 linear).
        write_safetensors_mode(&dir.join(SIDECAR_NGRAM), &[
            (PLE_TENSOR, Dtype::BF16, vec![8, 8], bf16(&table)),
        ]);
        // Add an index listing the backbone shard so sidecar discovery through index path is exercised.
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::json!({
            "weight_map": { "model.layers.0.self_attn.q_proj.trellis": "model.safetensors" }
        }).to_string()).unwrap();
        let model = Exl3Model::open(&dir).unwrap();
        assert_eq!(model.sidecars().ngram_embedding.as_deref(), Some(dir.join(SIDECAR_NGRAM).as_path()));
        let ple = model.ple_table().unwrap().unwrap();
        assert_eq!(ple.shape, vec![8, 8]);
        assert_eq!(ple.declared_shape.as_deref(), Some(&[4usize, 8][..]));
        assert!(ple.padded_beyond_config);
        assert_eq!(ple.nbytes, 64 * 2);
        let vals = model.store.read_f32(PLE_TENSOR).unwrap();
        assert_eq!(vals.len(), 64);
        assert_eq!(vals[3], 1.5);
        // Loader reports PLE bytes in host aux accounting using the header shape.
        let (_, report) = model.plan_residency(&OpenOptions::default()).unwrap();
        assert!(report.host_aux_bytes >= ple.nbytes);
        let _ = TensorStore::open(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    fn write_safetensors_meta(
        path: &Path,
        metadata: serde_json::Value,
        tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)],
    ) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_string(), metadata);
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dtype_s = match dtype {
                Dtype::F32 => "F32", Dtype::F16 => "F16", Dtype::BF16 => "BF16", Dtype::F64 => "F64",
                Dtype::I16 => "I16", Dtype::U16 => "U16", Dtype::I32 => "I32", Dtype::U32 => "U32",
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

    #[test]
    fn ngram_sidecar_is_excluded_from_linears_parsed_and_counted_in_host_aux() {
        let dir = temp_dir("ngram");
        write_manifest(&dir, "mul1", None);
        let linear_key = "model.layers.0.self_attn.q_proj";
        synthetic_linear(&dir, linear_key, KRate::new(4, false).unwrap(), Codebook::Mul1);

        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let shard_bytes = vec![0u8; 3 * 65 * 2];
        let bias_bytes = vec![0u8; 16 * 128 * 2];
        let i64_bytes = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let names = [
            (format!("{prefix}.shard_0.trellis"), Dtype::I16, vec![3usize, 65], shard_bytes.clone()),
            (format!("{prefix}.shard_1.trellis"), Dtype::I16, vec![3usize, 65], shard_bytes.clone()),
            (format!("{prefix}.head_bias"), Dtype::F16, vec![16usize, 128], bias_bytes.clone()),
            (format!("{prefix}.head_offsets"), Dtype::I64, vec![16usize], i64_bytes(&(0..16).map(|i| i * 10).collect::<Vec<_>>())),
            (format!("{prefix}.head_vocab_sizes"), Dtype::I64, vec![16usize], i64_bytes(&(0..16).map(|i| 100 + i).collect::<Vec<_>>())),
            (format!("{prefix}.layer_multipliers"), Dtype::I64, vec![3usize], i64_bytes(&[7, 8, 9])),
        ];
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = names.iter()
            .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone())).collect();
        write_safetensors_meta(
            &dir.join(crate::exl3::safetensors::SIDECAR_NGRAM),
            serde_json::json!({
                "format": "exl3_ngram_trellis",
                "version": "1",
                "K": "8",
                "codebook": "mul1",
                "row_dim": "128",
                "rows": "6",
                "shard_rows": "3",
            }),
            &refs,
        );

        let model = Exl3Model::open(&dir).unwrap();
        // Ngram `.trellis` shards have no suh/svh and must not be treated as linear modules.
        assert_eq!(model.linear_keys, vec![linear_key.to_string()]);
        let n = model.ngram_embedding().unwrap().expect("ngram embedding");
        assert_eq!(n.format.as_deref(), Some("exl3_ngram_trellis"));
        assert_eq!(n.k_rate, Some(KRate::new(8, false).unwrap()));
        assert_eq!(n.codebook, Some(Codebook::Mul1));
        assert_eq!(n.row_dim, Some(128));
        assert_eq!(n.declared_rows, Some(6));
        assert_eq!(n.shard_rows, Some(3));
        assert_eq!(n.rows, 6);
        assert_eq!(n.row_words, Some(65));
        assert_eq!(n.shards.len(), 2);
        assert_eq!(n.table_bytes, 2 * 3 * 65 * 2);
        assert_eq!(n.head_bias.as_ref().unwrap().shape, vec![16, 128]);
        assert_eq!(n.head_offsets_values.as_ref().unwrap().len(), 16);
        assert_eq!(n.head_vocab_sizes_values.as_ref().unwrap()[1], 101);
        assert_eq!(n.layer_multipliers_values.as_deref(), Some(&[7i64, 8, 9][..]));
        assert_eq!(n.head_bytes, 16 * 128 * 2 + 16 * 8 + 16 * 8 + 3 * 8);
        assert_eq!(n.total_bytes, n.table_bytes + n.head_bytes);
        assert_eq!(n.prefix.as_deref(), Some(prefix));
        // The offloaded sidecar table is counted honestly in host aux memory.
        let (_, report) = model.plan_residency(&OpenOptions::default()).unwrap();
        assert!(report.host_aux_bytes >= n.total_bytes, "aux {} < ngram {}", report.host_aux_bytes, n.total_bytes);
        assert!(report.host_aux_bytes >= n.total_bytes + 64);
        // A ngram sidecar without ngram metadata/table (e.g. standalone padded PLE) is not reported as ngram.
        let plain = temp_dir("ngramplain");
        write_manifest(&plain, "mul1", None);
        synthetic_linear(&plain, linear_key, KRate::new(4, false).unwrap(), Codebook::Mul1);
        write_safetensors_mode(&plain.join(crate::exl3::safetensors::SIDECAR_NGRAM), &[
            (PLE_TENSOR, Dtype::BF16, vec![2usize, 2], vec![0u8; 8]),
        ]);
        let plain_model = Exl3Model::open(&plain).unwrap();
        assert!(plain_model.ngram_embedding().unwrap().is_none());
        assert!(plain_model.ple_table().unwrap().is_some());
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&plain).ok();
    }

    fn synthetic_token_embedding(
        dir: &Path,
        key: &str,
        vocab: usize,
        groups: usize,
        rate: KRate,
    ) -> (usize, usize) {
        let group_dim = TOKEN_EMBEDDING_GROUP_DIM;
        let row_words = groups * (1 + group_dim * rate.x2() as usize / 32);
        let trellis = vec![0u8; vocab * row_words * 2];
        let signs = f16_bytes(&vec![1.0f32; groups * group_dim]);
        let owned = vec![
            (format!("{key}.trellis"), Dtype::I16, vec![vocab, row_words], trellis),
            (format!("{key}.signs"), Dtype::F16, vec![groups, group_dim], signs),
        ];
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = owned.iter()
            .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone()))
            .collect();
        write_safetensors_mode(&dir.join("embed.safetensors"), &refs);
        (row_words, group_dim)
    }

    #[test]
    fn token_embedding_ring_table_is_excluded_parsed_and_counted() {
        let dir = temp_dir("embedding");
        let linear_key = "model.layers.0.self_attn.q_proj";
        synthetic_linear(&dir, linear_key, KRate::new(4, false).unwrap(), Codebook::Mul1);
        let emb_key = "model.language_model.embed_tokens";
        let rate = KRate::new(6, false).unwrap();
        let (vocab, groups) = (4usize, 2usize);
        let (row_words, group_dim) = synthetic_token_embedding(&dir, emb_key, vocab, groups, rate);
        let mut manifest = serde_json::json!({
            "quant_method": "exl3",
            "version": "1.6.9",
            "bits": 3.17,
            "codebook": "mul1",
            "tensor_storage": {},
        });
        manifest["tensor_storage"][emb_key] = serde_json::json!({
            "stored_tensors": {
                format!("{emb_key}.trellis"): { "shape": [vocab, row_words] },
                format!("{emb_key}.signs"): { "shape": [groups, group_dim] },
            }
        });
        std::fs::write(dir.join("quantization_config.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();

        let model = Exl3Model::open(&dir).unwrap();
        assert_eq!(model.linear_keys, vec![linear_key.to_string()]);
        let emb = model.token_embedding().expect("token embedding metadata");
        assert_eq!(emb.key, emb_key);
        assert_eq!(emb.trellis_name, format!("{emb_key}.trellis"));
        assert_eq!(emb.signs_name, format!("{emb_key}.signs"));
        assert_eq!(emb.vocab_size, vocab);
        assert_eq!(emb.row_words, row_words);
        assert_eq!(emb.groups, groups);
        assert_eq!(emb.group_dim, group_dim);
        assert_eq!(emb.hidden_dim, groups * group_dim);
        assert_eq!(emb.k_rate, rate);
        assert_eq!(emb.codebook, Codebook::Mul1);
        assert_eq!(emb.trellis_dtype, Dtype::I16);
        assert_eq!(emb.signs_dtype, Dtype::F16);
        assert_eq!(emb.trellis_bytes, vocab * row_words * 2);
        assert_eq!(emb.signs_bytes, groups * group_dim * 2);
        assert_eq!(emb.total_bytes, emb.trellis_bytes + emb.signs_bytes);
        let manifest_bytes = std::fs::metadata(dir.join("quantization_config.json")).unwrap().len() as usize;
        let (_, report) = model.plan_residency(&OpenOptions::default()).unwrap();
        assert!(report.host_aux_bytes >= emb.total_bytes + manifest_bytes);

        // Manifest stored_tensors shapes are validated against headers.
        manifest["tensor_storage"][emb_key]["stored_tensors"][format!("{emb_key}.signs")]["shape"] =
            serde_json::json!([groups, group_dim / 2]);
        std::fs::write(dir.join("quantization_config.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        let err = Exl3Model::open(&dir).err().expect("shape mismatch rejected");
        let err = format!("{err:#}");
        assert!(err.contains("signs shape"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn token_embedding_rejects_missing_signs_and_unsupported_layouts() {
        let dir = temp_dir("embedbad");
        write_manifest(&dir, "mul1", None);
        synthetic_linear(&dir, "model.layers.0.self_attn.q_proj", KRate::new(4, false).unwrap(), Codebook::Mul1);
        let bad = dir.join("bad-embed.safetensors");
        let key = "model.language_model.embed_tokens";
        let err_of = |dir: &Path| {
            let err = Exl3Model::open(dir).err().expect("bad embedding must fail");
            format!("{err:#}")
        };

        // 2-D trellis without the companion signs tensor.
        write_safetensors_mode(&bad, &[
            (&format!("{key}.trellis"), Dtype::I16, vec![2, 33], vec![0u8; 2 * 33 * 2]),
        ]);
        let err = err_of(&dir);
        assert!(err.contains("signs"), "{err}");

        // Unsupported group width.
        write_safetensors_mode(&bad, &[
            (&format!("{key}.trellis"), Dtype::I16, vec![2, 33], vec![0u8; 2 * 33 * 2]),
            (&format!("{key}.signs"), Dtype::F16, vec![1, 128], vec![0u8; 128 * 2]),
        ]);
        let err = err_of(&dir);
        assert!(err.contains("group_dim 128"), "{err}");

        // Row words that do not encode an integer/half-integer K.
        write_safetensors_mode(&bad, &[
            (&format!("{key}.trellis"), Dtype::I16, vec![2, 2], vec![0u8; 2 * 2 * 2]),
            (&format!("{key}.signs"), Dtype::F16, vec![1, 256], vec![0u8; 256 * 2]),
        ]);
        let err = err_of(&dir);
        assert!(err.contains("row_words"), "{err}");

        // K above 8 bits.
        write_safetensors_mode(&bad, &[
            (&format!("{key}.trellis"), Dtype::I16, vec![2, 9 * 16 + 1], vec![0u8; 2 * (9 * 16 + 1) * 2]),
            (&format!("{key}.signs"), Dtype::F16, vec![1, 256], vec![0u8; 256 * 2]),
        ]);
        let err = err_of(&dir);
        assert!(err.contains("unsupported K rate"), "{err}");

        // Wrong sign dtype.
        write_safetensors_mode(&bad, &[
            (&format!("{key}.trellis"), Dtype::I16, vec![2, 33], vec![0u8; 2 * 33 * 2]),
            (&format!("{key}.signs"), Dtype::I16, vec![1, 256], vec![0u8; 256 * 2]),
        ]);
        let err = err_of(&dir);
        assert!(err.contains("expected F16/BF16/F32"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn quantization_metadata_in_safetensors_header_is_accepted_without_config() {
        use crate::exl3::trellis::pack_windows_u16;
        let dir = temp_dir("metaonly");
        let key = "model.layers.0.self_attn.q_proj";
        let rate = KRate::new(2, false).unwrap();
        let words = rate.words_per_tile();
        let packed = pack_windows_u16(&[0u16; 256], rate).unwrap();
        let mut trellis = Vec::new();
        for _ in 0..64 { trellis.extend(packed.iter().map(|&w| w as i16)); }
        let tbytes: Vec<u8> = trellis.iter().flat_map(|w| w.to_le_bytes()).collect();
        let header = serde_json::json!({
            "__metadata__": {
                "quant_method": "exl3",
                "codebook": "3inst",
                "bits": "2.0"
            },
            format!("{key}.trellis"): { "dtype": "I16", "shape": [8, 8, words], "data_offsets": [0, tbytes.len()] },
            format!("{key}.suh"): { "dtype": "BF16", "shape": [128], "data_offsets": [tbytes.len(), tbytes.len() + 256] },
            format!("{key}.svh"): { "dtype": "BF16", "shape": [128], "data_offsets": [tbytes.len() + 256, tbytes.len() + 512] },
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut data = tbytes;
        data.extend(std::iter::repeat_n(0u8, 512));
        let mut file = Vec::new();
        file.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        file.extend_from_slice(&hb);
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let model = Exl3Model::open(&dir).unwrap();
        assert_eq!(model.manifest.codebook, Some(Codebook::Inst3));
        assert_eq!(model.manifest.bits, Some(2.0));
        assert_eq!(model.linear_keys, vec![key.to_string()]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
