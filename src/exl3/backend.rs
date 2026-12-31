//! EXL3 compute seam: kernel metadata planning for mixed-K / half-bit expert tables, CPU fallback dispatch, and the
//! backend trait implemented by the CPU reference path and the CUDA fused trellis dequant-GEMV/GEMM adapter.
//!
//! The ragged expert table row is `[expert_ptr, k_rate, codebook_id, shape_stride]`:
//! - `expert_ptr` is the expert's cumulative starting tile-record index in the packed payload,
//! - `k_rate` is `2 * K` (`3` = 1.5 bpw, `8` = 4 bpw),
//! - `codebook_id` is `0 = 3inst`, `1 = mcg`, `2 = mul1`,
//! - `shape_stride` is the number of `(tile_k, tile_n)` tile records for that expert (`tiles_k * tiles_n`).
//!
//! Payload word offsets are derived from the table in entry order: an expert's tile records have that expert's own
//! `words_per_tile`, so mixed-K experts are never padded to the widest rate.

use crate::exl3::codebook::Codebook;
use crate::exl3::format::{KRate, RaggedExperts};
use crate::exl3::runtime::Exl3Linear;
use crate::exl3::trellis::{forward_cpu, TrellisView};
use anyhow::{bail, Result};
use half::f16;

/// Validation and dispatch metadata for one EXL3 linear/expert call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelPlan {
    pub k: usize,
    pub n: usize,
    pub tiles_k: usize,
    pub tiles_n: usize,
    /// Raw `[expert_ptr, k_rate, codebook_id, shape_stride]` rows uploaded to the kernel.
    pub table: Vec<[u32; 4]>,
    pub expert_idx: usize,
    /// Starting offset of this expert's tile payload in `Exl3Linear::trellis`, in little-endian `u16` words.
    pub word_offset: usize,
    pub words_per_tile: usize,
    /// Tile records of this expert (`tiles_k * tiles_n`).
    pub shape_stride: usize,
    pub rate: KRate,
    pub codebook: Codebook,
}

impl KernelPlan {
    /// Whether a single-row fused GEMV kernel applies (`m == 1`; larger batches use the fused GEMM kernel).
    pub fn uses_gemv(&self, m: usize) -> bool { m == 1 }

    /// Expert payload words needed by this plan (`word_offset + shape_stride * words_per_tile`).
    pub fn needed_words(&self) -> usize {
        self.word_offset + self.shape_stride.saturating_mul(self.words_per_tile)
    }

    /// Little-endian bytes of the metadata table, matching its device layout.
    pub fn meta_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.table.len() * 16);
        for row in &self.table {
            for &v in row { out.extend_from_slice(&v.to_le_bytes()); }
        }
        out
    }
}

fn validate_linear_common(linear: &Exl3Linear, ragged: bool) -> Result<()> {
    if linear.k == 0 || linear.n == 0 {
        bail!("{}: zero dimension k={} n={}", linear.key, linear.k, linear.n);
    }
    if linear.k % 128 != 0 || linear.n % 128 != 0 {
        bail!("{}: fused EXL3 forward requires k {} and n {} divisible by 128", linear.key, linear.k, linear.n);
    }
    if linear.suh.len() != linear.k {
        bail!("{}: suh length {} != k {}", linear.key, linear.suh.len(), linear.k);
    }
    if linear.svh.len() != linear.n {
        bail!("{}: svh length {} != n {}", linear.key, linear.svh.len(), linear.n);
    }
    if let Some(b) = &linear.bias {
        if b.len() != linear.n {
            bail!("{}: bias length {} != n {}", linear.key, b.len(), linear.n);
        }
    }
    linear.rate.require_codebook(linear.cb)?;
    if linear.rate.words_per_tile() != linear.trellis_shape[2] {
        bail!(
            "{}: trellis words {} != rate {} words {}",
            linear.key, linear.trellis_shape[2], linear.rate.as_f32(), linear.rate.words_per_tile()
        );
    }
    if linear.trellis_shape[0] * 16 != linear.k || linear.trellis_shape[1] * 16 != linear.n {
        bail!("{}: trellis shape {:?} does not match k={} n={}", linear.key, linear.trellis_shape, linear.k, linear.n);
    }
    if !ragged { linear.validate()?; }
    Ok(())
}

/// Resolve the kernel metadata table and expert payload offset for `linear`, optionally from a ragged mixed-K table.
/// `expert_idx` selects the row when `ragged` is given (`0` for a uniform linear).
pub fn plan_kernel(linear: &Exl3Linear, ragged: Option<&RaggedExperts>, expert_idx: usize) -> Result<KernelPlan> {
    validate_linear_common(linear, ragged.is_some())?;
    let tiles_k = linear.trellis_shape[0];
    let tiles_n = linear.trellis_shape[1];
    let shape_stride = tiles_k.checked_mul(tiles_n).ok_or_else(|| anyhow::anyhow!("{}: tile shape overflow", linear.key))?;
    let (table, word_offset, rate, codebook) = match ragged {
        None => {
            if expert_idx != 0 {
                bail!("{}: expert_idx {expert_idx} needs a ragged expert table", linear.key);
            }
            let entry = [0u32, linear.rate.x2(), u32::from(linear.cb.id()), shape_stride as u32];
            (vec![entry], 0usize, linear.rate, linear.cb)
        }
        Some(ragged) => {
            if expert_idx >= ragged.len() {
                bail!("{}: expert_idx {expert_idx} out of range for {} ragged entries", linear.key, ragged.len());
            }
            let mut prefix_tiles = 0usize;
            let mut word_offset = 0usize;
            let mut selected = None;
            for (i, e) in ragged.entries().iter().enumerate() {
                let e_rate = e.rate()?;
                let e_cb = e.codebook()?;
                e_rate.require_codebook(e_cb)?;
                let stride = usize::try_from(e.shape_stride).unwrap_or(0);
                if stride == 0 { bail!("{}: ragged entry {i} has shape_stride 0", linear.key); }
                if usize::try_from(e.expert_ptr)? != prefix_tiles {
                    bail!(
                        "{}: ragged entry {i} expert_ptr {} != cumulative tile offset {prefix_tiles}",
                        linear.key, e.expert_ptr
                    );
                }
                let wpt = e_rate.words_per_tile();
                if i == expert_idx {
                    if stride != shape_stride {
                        bail!(
                            "{}: ragged entry {i} shape_stride {stride} != tiles_k*tiles_n {shape_stride}",
                            linear.key
                        );
                    }
                    if e_rate != linear.rate || e_cb != linear.cb {
                        bail!(
                            "{}: ragged entry {i} ({}, {}) != linear ({} , {})",
                            linear.key, e_rate.as_f32(), e_cb.name(), linear.rate.as_f32(), linear.cb.name()
                        );
                    }
                    selected = Some((word_offset, wpt, e_rate, e_cb));
                }
                prefix_tiles = prefix_tiles.checked_add(stride)
                    .ok_or_else(|| anyhow::anyhow!("{}: ragged tile count overflow", linear.key))?;
                word_offset = word_offset.checked_add(stride.checked_mul(wpt)
                    .ok_or_else(|| anyhow::anyhow!("{}: ragged payload size overflow", linear.key))?)
                    .ok_or_else(|| anyhow::anyhow!("{}: ragged payload size overflow", linear.key))?;
            }
            let (word_offset, _wpt, e_rate, e_cb) = selected
                .ok_or_else(|| anyhow::anyhow!("{}: missing ragged entry {expert_idx}", linear.key))?;
            (ragged.entries().iter().map(|e| e.raw()).collect(), word_offset, e_rate, e_cb)
        }
    };
    let wpt = rate.words_per_tile();
    if wpt != linear.rate.words_per_tile() {
        bail!("{}: expert rate {} words {wpt} != trellis rate {} words {}", linear.key, rate.as_f32(), linear.rate.as_f32(), linear.rate.words_per_tile());
    }
    let plan = KernelPlan {
        k: linear.k,
        n: linear.n,
        tiles_k,
        tiles_n,
        table,
        expert_idx,
        word_offset,
        words_per_tile: wpt,
        shape_stride,
        rate,
        codebook,
    };
    if linear.trellis().len() < plan.needed_words() {
        bail!(
            "{}: trellis payload has {} words, expert {} needs {} (offset {} + {} tiles x {} words)",
            linear.key, linear.trellis().len(), expert_idx, plan.needed_words(), word_offset, shape_stride, wpt
        );
    }
    Ok(plan)
}

/// Slice one expert's tile payload out of `linear.trellis` and slice the matching `TrellisView`.
pub fn expert_trellis<'a>(linear: &'a Exl3Linear, plan: &KernelPlan) -> Result<TrellisView<'a>> {
    let start = plan.word_offset;
    let end = start.checked_add(plan.shape_stride.checked_mul(plan.words_per_tile)
        .ok_or_else(|| anyhow::anyhow!("{}: expert payload overflow", linear.key))?)
        .ok_or_else(|| anyhow::anyhow!("{}: expert payload overflow", linear.key))?;
    if end > linear.trellis().len() {
        bail!("{}: expert payload range {start}..{end} exceeds {} trellis words", linear.key, linear.trellis().len());
    }
    TrellisView::new(&[plan.tiles_k, plan.tiles_n, plan.words_per_tile], &linear.trellis()[start..end])
}


/// Dense linear weight storage in its checkpoint precision, row-major `[n, k]` (HF orientation).
#[derive(Clone, Debug)]
pub enum DenseWeight {
    F32(Vec<f32>),
    /// Raw little-endian IEEE half bit patterns.
    F16(Vec<u16>),
    /// Raw bfloat16 bit patterns.
    BF16(Vec<u16>),
}

impl DenseWeight {
    /// Load a dense weight from a safetensors tensor, keeping F16/BF16 in their checkpoint bit patterns
    /// (raw little-endian `u16` words) and F32 as-is; F64 is converted to F32.
    pub fn from_store(store: &crate::exl3::safetensors::TensorStore, name: &str) -> Result<Self> {
        let info = store.info(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let bytes = store.bytes(name)?;
        Self::from_le_bytes(name, &info.dtype, info.numel(), bytes)
    }

    /// Decode a little-endian dense tensor payload of `numel` elements into its native storage.
    pub fn from_le_bytes(
        name: &str,
        dtype: &crate::exl3::safetensors::Dtype,
        numel: usize,
        bytes: &[u8],
    ) -> Result<Self> {
        use crate::exl3::safetensors::Dtype;
        let want = numel.checked_mul(dtype.elem_bytes()?)
            .ok_or_else(|| anyhow::anyhow!("{name}: dense tensor byte size overflow"))?;
        if bytes.len() != want {
            bail!("{name}: dense tensor has {} bytes, expected {want} for {numel} elements of {dtype:?}", bytes.len());
        }
        let words = |bytes: &[u8]| -> Vec<u16> {
            bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        };
        Ok(match dtype {
            Dtype::F32 => Self::F32(
                bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            ),
            Dtype::F16 => Self::F16(words(bytes)),
            Dtype::BF16 => Self::BF16(words(bytes)),
            Dtype::F64 => Self::F32(
                bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            ),
            other => bail!("{name}: expected F16/BF16/F32/F64 dense weight, got {other:?}"),
        })
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) | Self::BF16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// Element dtype code shared with the CUDA dense kernels: `0 = F32`, `1 = F16`, `2 = BF16`.
    pub fn dtype_code(&self) -> u8 {
        match self {
            Self::F32(_) => 0,
            Self::F16(_) => 1,
            Self::BF16(_) => 2,
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::F16(v) | Self::BF16(v) => v.len() * 2,
        }
    }

    /// Little-endian byte payload as uploaded to the device (F32 words or raw F16/BF16 bit patterns).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        match self {
            Self::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::F16(v) | Self::BF16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    /// Materialize as f32 (CPU fallback / reference).
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::F16(v) => v.iter().map(|&b| f16::from_bits(b).to_f32()).collect(),
            Self::BF16(v) => v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect(),
        }
    }

    /// Row-major `[n, k]` dot-product forward on the CPU.
    pub fn forward_cpu(&self, key: &str, k: usize, n: usize, x: &[f32], m: usize) -> Result<Vec<f32>> {
        if k == 0 || n == 0 {
            bail!("{key}: zero dense dimension k={k} n={n}");
        }
        if self.len() != k.checked_mul(n).ok_or_else(|| anyhow::anyhow!("{key}: dense size overflow"))? {
            bail!("{key}: dense weight has {} values, expected {n}x{k}", self.len());
        }
        if x.len() != m.checked_mul(k).ok_or_else(|| anyhow::anyhow!("{key}: x shape overflow"))? {
            bail!("{key}: x has {} values, expected {m}x{k}", x.len());
        }
        let mut y = vec![0f32; m * n];
        match self {
            Self::F32(w) => {
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let yr = &mut y[r * n..(r + 1) * n];
                    for j in 0..n {
                        let wr = &w[j * k..(j + 1) * k];
                        let mut s = 0f32;
                        for i in 0..k {
                            s += xr[i] * wr[i];
                        }
                        yr[j] = s;
                    }
                }
            }
            Self::F16(w) => {
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let yr = &mut y[r * n..(r + 1) * n];
                    for j in 0..n {
                        let wr = &w[j * k..(j + 1) * k];
                        let mut s = 0f32;
                        for i in 0..k {
                            s += xr[i] * f16::from_bits(wr[i]).to_f32();
                        }
                        yr[j] = s;
                    }
                }
            }
            Self::BF16(w) => {
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let yr = &mut y[r * n..(r + 1) * n];
                    for j in 0..n {
                        let wr = &w[j * k..(j + 1) * k];
                        let mut s = 0f32;
                        for i in 0..k {
                            s += xr[i] * f32::from_bits((wr[i] as u32) << 16);
                        }
                        yr[j] = s;
                    }
                }
            }
        }
        Ok(y)
    }
}

/// Runtime statistics for a backend's device weight cache (CUDA; `None` for the CPU reference).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendStats {
    /// Bytes of EXL3 and dense weights resident on the device (pinned + LRU).
    pub resident_bytes: usize,
    /// Total device byte budget for the weight cache.
    pub budget_bytes: usize,
    /// Bytes of pinned/resident weights that are never evicted.
    pub pinned_bytes: usize,
    /// Number of cached EXL3 modules/experts (excluding dense weights).
    pub cached_modules: usize,
    /// Number of cached dense linear weights.
    pub cached_dense: usize,
    pub hits: u64,
    pub misses: u64,
    /// Total bytes uploaded to the device for weights.
    pub upload_bytes: u64,
    /// Number of cache entries evicted to make room.
    pub evictions: u64,
}

/// Compute backend seam: the CPU implementation is the bit-exact reference; CUDA implements the same trait.
pub trait Exl3Backend {
    /// `"cpu"` or `"cuda"`.
    fn name(&self) -> &'static str;

    /// `y[m, n] = x[m, k] * W` for `linear` (or `expert_idx` of `ragged` when a ragged table is given).
    fn forward(
        &self,
        linear: &Exl3Linear,
        ragged: Option<&RaggedExperts>,
        expert_idx: usize,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>>;

    /// Dense `[n, k]` linear forward (`y[m, n] = x[m, k] * W^T`). The CPU reference uses the checkpoint dtype
    /// directly; CUDA uploads and caches the dense weight on the device.
    fn forward_dense(&self, key: &str, k: usize, n: usize, w: &DenseWeight, x: &[f32], m: usize) -> Result<Vec<f32>> {
        w.forward_cpu(key, k, n, x, m)
    }

    /// Fused MoE expert SwiGLU: `down(silu(gate(x)) * up(x))`. The CPU reference runs the three linears; CUDA
    /// keeps the intermediate activations on the device and does one host upload/download.
    fn forward_swiglu(&self, gate: &Exl3Linear, up: &Exl3Linear, down: &Exl3Linear, x: &[f32]) -> Result<Vec<f32>> {
        let g = self.forward(gate, None, 0, x, 1)?;
        let u = self.forward(up, None, 0, x, 1)?;
        if g.len() != u.len() {
            bail!("{}: fused SwiGLU gate/up outputs {} / {} differ", gate.key, g.len(), u.len());
        }
        let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| {
            let s = a / (1.0 + (-a).exp());
            s * b
        }).collect();
        self.forward(down, None, 0, &act, 1)
    }

    /// Keep one EXL3 module resident on the device (never evicted by the expert LRU). Returns `true` when the
    /// module is pinned or already pinned, `false` when the device cache cannot admit it (a refused absent
    /// module is not uploaded). No-op on CPU, which always returns `true`.
    fn pin_linear(&self, _linear: &Exl3Linear) -> Result<bool> { Ok(true) }

    /// Hint that `linear` will be used soon, so the device backend may start uploading it asynchronously
    /// (e.g. the routed experts of the previous token). Best-effort: a backend without async upload, or with
    /// prefetching disabled, does nothing and returns `Ok(())`. Callers must treat an error as non-fatal.
    fn prefetch_linear(&self, _linear: &Exl3Linear) -> Result<()> { Ok(()) }

    /// Keep one dense linear weight resident on the device. No-op on CPU.
    fn pin_dense(&self, _key: &str, _k: usize, _n: usize, _w: &DenseWeight) -> Result<()> { Ok(()) }

    /// Device weight cache statistics, when the backend has one.
    fn stats(&self) -> Option<BackendStats> { None }
}

/// CPU reference dispatch; honours the ragged table by slicing the selected expert's payload (no padding).
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExl3Backend;

impl Exl3Backend for CpuExl3Backend {
    fn name(&self) -> &'static str { "cpu" }

    fn forward(
        &self,
        linear: &Exl3Linear,
        ragged: Option<&RaggedExperts>,
        expert_idx: usize,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>> {
        let plan = plan_kernel(linear, ragged, expert_idx)?;
        if m == 0 {
            if !x.is_empty() { bail!("{}: x has {} values, expected 0x{}", linear.key, x.len(), plan.k); }
            return Ok(Vec::new());
        }
        let view = expert_trellis(linear, &plan)?;
        forward_cpu(x, m, &view, &linear.suh, &linear.svh, linear.bias.as_deref(), plan.codebook, plan.rate)
    }
}

/// Requested EXL3 compute backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl3BackendKind {
    /// CUDA when a handle is available and the EXL3 module compiles/loads, else CPU.
    Auto,
    Cpu,
    Cuda,
}

impl Exl3BackendKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" | "host" => Some(Self::Cpu),
            "cuda" | "gpu" => Some(Self::Cuda),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self { Self::Auto => "auto", Self::Cpu => "cpu", Self::Cuda => "cuda" }
    }
}

/// Resolve a backend choice. `Auto` uses CUDA when `gpu` is given and the EXL3 kernel module loads, otherwise falls
/// back to CPU. `Cuda` without a usable handle returns a clear "CUDA unavailable" error; CPU never needs a GPU.
pub fn resolve_backend<'a>(
    kind: Exl3BackendKind,
    gpu: Option<&'a crate::cuda::Gpu>,
) -> Result<Box<dyn Exl3Backend + 'a>> {
    match kind {
        Exl3BackendKind::Cpu => Ok(Box::new(CpuExl3Backend)),
        Exl3BackendKind::Auto => {
            if let Some(gpu) = gpu {
                match crate::cuda::Exl3CudaBackend::new(gpu) {
                    Ok(b) => return Ok(Box::new(b)),
                    Err(e) => crate::detail!("EXL3 CUDA unavailable, falling back to CPU: {e:#}"),
                }
            }
            Ok(Box::new(CpuExl3Backend))
        }
        Exl3BackendKind::Cuda => {
            let gpu = gpu.ok_or_else(|| anyhow::anyhow!(
                "CUDA unavailable for EXL3 backend: no CUDA device handle (open a GPU first, or use --backend cpu)"
            ))?;
            let b = crate::cuda::Exl3CudaBackend::new(gpu)
                .map_err(|e| anyhow::anyhow!("CUDA unavailable for EXL3 backend: {e:#}"))?;
            Ok(Box::new(b))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::codebook::Codebook;
    use crate::exl3::format::ExpertEntry;
    use crate::exl3::trellis::{forward_cpu, pack_windows_u16, tensor_core_perm};

    fn linear(key: &str, rate: KRate, cb: Codebook, tiles_k: usize, tiles_n: usize, trellis: Vec<i16>) -> Exl3Linear {
        let k = tiles_k * 16;
        let n = tiles_n * 16;
        Exl3Linear {
            key: key.to_string(),
            k,
            n,
            cb,
            rate,
            trellis_shape: [tiles_k, tiles_n, rate.words_per_tile()],
            trellis: trellis.into(),
            suh: vec![1.0; k],
            svh: vec![1.0; n],
            bias: None,
            mcg_marker: cb == Codebook::Mcg,
            mul1_marker: cb == Codebook::Mul1,
        }
    }

    fn packed_tiles(rate: KRate, tiles: usize, seed: u64) -> Vec<i16> {
        let mut s = seed;
        let mut out = Vec::with_capacity(tiles * rate.words_per_tile());
        let perm = tensor_core_perm();
        let _ = perm;
        for _ in 0..tiles {
            let mut windows = [0u16; 256];
            for w in windows.iter_mut() {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                *w = s as u16;
            }
            let packed = pack_windows_u16(&windows, rate).unwrap();
            out.extend(packed.iter().map(|&w| w as i16));
        }
        out
    }

    #[test]
    fn uniform_plan_has_one_entry_and_all_rates_and_codebooks_validate() {
        let cases: Vec<(KRate, Codebook)> = (1..=8)
            .flat_map(|k| [Codebook::Inst3, Codebook::Mcg, Codebook::Mul1].map(|cb| (KRate::new(k, false).unwrap(), cb)))
            .chain((1..=3).map(|k| (KRate::new(k, true).unwrap(), Codebook::Mul1)))
            .collect();
        for (rate, cb) in cases {
            let tile_count = 8 * 8;
            let lin = linear("m", rate, cb, 8, 8, vec![0i16; tile_count * rate.words_per_tile()]);
            let plan = plan_kernel(&lin, None, 0).unwrap();
            assert_eq!(plan.table, vec![[0, rate.x2(), u32::from(cb.id()), tile_count as u32]]);
            assert_eq!(plan.word_offset, 0);
            assert_eq!(plan.words_per_tile, rate.words_per_tile());
            assert_eq!(plan.shape_stride, tile_count);
            assert_eq!(plan.needed_words(), tile_count * rate.words_per_tile());
            assert!(plan.uses_gemv(1));
            assert!(!plan.uses_gemv(2));
            let bytes = plan.meta_bytes();
            assert_eq!(bytes.len(), 16);
            assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), rate.x2());
            // Wrong expert_idx needs a ragged table.
            assert!(plan_kernel(&lin, None, 1).is_err());
        }
        // Half-bit requires mul1.
        let bad = linear("h", KRate::new(2, false).unwrap(), Codebook::Inst3, 8, 8, vec![0i16; 64 * 32]);
        let _ = bad;
        let half_wpt = KRate::new(2, true).unwrap().words_per_tile();
        let bad = linear("h", KRate::new(2, true).unwrap(), Codebook::Inst3, 8, 8, vec![0i16; 64 * half_wpt]);
        assert!(plan_kernel(&bad, None, 0).is_err());
    }

    #[test]
    fn ragged_plan_uses_per_expert_rates_without_padding_and_cpu_fallback_matches() {
        let experts = [
            (KRate::new(2, false).unwrap(), Codebook::Inst3),
            (KRate::new(4, false).unwrap(), Codebook::Mcg),
            (KRate::new(3, true).unwrap(), Codebook::Mul1),
        ];
        let tiles = 64usize; // 128 x 128 tensors
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        let mut tile_ptr = 0u32;
        for (i, (rate, cb)) in experts.iter().enumerate() {
            entries.push(ExpertEntry::new(tile_ptr, *rate, *cb, tiles as u32));
            tile_ptr += tiles as u32;
            payload.extend(packed_tiles(*rate, tiles, 0x1234 + i as u64));
        }
        let ragged = RaggedExperts::from_entries(entries).unwrap();
        let total_words: usize = experts.iter().map(|(r, _)| tiles * r.words_per_tile()).sum();
        assert_eq!(payload.len(), total_words);
        // The table's actual payload is smaller than padding every expert to the widest rate (8 bit would be 4x).
        assert_eq!(ragged.host_payload_bytes(), total_words * 2);
        assert!(ragged.host_payload_bytes() < ragged.padded_payload_bytes());

        let mut state = 0x9e3779b97f4a7c15u64;
        let x: Vec<f32> = (0..128).map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        }).collect();

        let mut word_off = 0usize;
        for (i, (rate, cb)) in experts.iter().enumerate() {
            let mut lin = linear("layer.mlp.experts", *rate, *cb, 8, 8, payload.clone());
            // Mixed-K packed payload has extra words beyond this expert; common validation allows it for a ragged table.
            let _ = &mut lin;
            let plan = plan_kernel(&lin, Some(&ragged), i).unwrap();
            assert_eq!(plan.words_per_tile, rate.words_per_tile());
            assert_eq!(plan.word_offset, word_off);
            assert_eq!(plan.expert_idx, i);
            assert_eq!(plan.table.len(), experts.len());
            assert_eq!(plan.table[i], ragged.get(i).unwrap().raw());
            assert_eq!(plan.needed_words(), word_off + tiles * rate.words_per_tile());

            // CPU fallback via the trait must equal forward_cpu on the sliced expert payload.
            let backend = CpuExl3Backend;
            let got = backend.forward(&lin, Some(&ragged), i, &x, 1).unwrap();
            let view = expert_trellis(&lin, &plan).unwrap();
            let want = forward_cpu(&x, 1, &view, &lin.suh, &lin.svh, None, *cb, *rate).unwrap();
            assert_eq!(got.len(), 128);
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(got.iter().all(|v| v.is_finite()));
            word_off += tiles * rate.words_per_tile();
        }
        // Out-of-range expert, wrong rate/codebook, and a non-cumulative expert_ptr are rejected.
        let lin = linear("layer.mlp.experts", experts[0].0, experts[0].1, 8, 8, payload.clone());
        assert!(plan_kernel(&lin, Some(&ragged), 3).is_err());
        let wrong = linear("layer.mlp.experts", experts[1].0, experts[1].1, 8, 8, payload.clone());
        assert!(plan_kernel(&wrong, Some(&ragged), 0).is_err());
        let mut bad_entries = ragged.entries().to_vec();
        bad_entries[1].expert_ptr += 1;
        let bad = RaggedExperts::from_entries(bad_entries).unwrap();
        assert!(plan_kernel(&lin, Some(&bad), 1).is_err());
        // Payload shorter than the table claims is rejected.
        let short = linear("layer.mlp.experts", experts[0].0, experts[0].1, 8, 8, payload[..tiles * experts[0].0.words_per_tile()].to_vec());
        assert!(plan_kernel(&short, Some(&ragged), 1).is_err());
    }

    #[test]
    fn backend_kind_parsing_and_cpu_fallback_errors_clearly_without_cuda() {
        assert_eq!(Exl3BackendKind::parse("auto"), Some(Exl3BackendKind::Auto));
        assert_eq!(Exl3BackendKind::parse("CPU"), Some(Exl3BackendKind::Cpu));
        assert_eq!(Exl3BackendKind::parse("cuda"), Some(Exl3BackendKind::Cuda));
        assert_eq!(Exl3BackendKind::parse("vulkan"), None);
        assert_eq!(resolve_backend(Exl3BackendKind::Cpu, None).unwrap().name(), "cpu");
        assert_eq!(resolve_backend(Exl3BackendKind::Auto, None).unwrap().name(), "cpu");
        let err = resolve_backend(Exl3BackendKind::Cuda, None).err().unwrap().to_string();
        assert!(err.contains("CUDA unavailable"), "{err}");
    }

    fn dense_case() -> (usize, usize, Vec<f32>, Vec<f32>) {
        // Values exactly representable in F16 and BF16 so every storage dtype must produce identical f32 math.
        let k = 4;
        let n = 3;
        let w = vec![
            0.5, -1.25, 2.0, 0.75,
            -0.5, 1.5, 0.25, -2.0,
            1.0, 0.0, -0.5, 1.25,
        ];
        let x = vec![1.0, 2.0, -1.0, 0.5, 0.5, -1.0, 1.5, 2.0];
        (k, n, w, x)
    }

    fn f16_bits(vals: &[f32]) -> Vec<u16> {
        vals.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect()
    }

    fn bf16_bits(vals: &[f32]) -> Vec<u16> {
        vals.iter().map(|&v| (v.to_bits() >> 16) as u16).collect()
    }

    #[test]
    fn dense_weight_forward_cpu_is_bit_exact_across_storage_dtypes() {
        let (k, n, w, x) = dense_case();
        let want = DenseWeight::F32(w.clone()).forward_cpu("w", k, n, &x, 2).unwrap();
        assert_eq!(want.len(), 2 * n);
        for weight in [DenseWeight::F16(f16_bits(&w)), DenseWeight::BF16(bf16_bits(&w))] {
            let got = weight.forward_cpu("w", k, n, &x, 2).unwrap();
            assert_eq!(got, want, "dtype code {}", weight.dtype_code());
            assert_eq!(weight.bytes(), w.len() * 2);
            assert_eq!(weight.to_f32(), w);
        }
        let f32w = DenseWeight::F32(w.clone());
        assert_eq!(f32w.dtype_code(), 0);
        assert_eq!(f32w.bytes(), w.len() * 4);
        assert_eq!(DenseWeight::F16(vec![]).is_empty(), true);
        // Shape errors name the key and the expected size.
        let err = f32w.forward_cpu("bad", k, n + 1, &x, 2).unwrap_err().to_string();
        assert!(err.contains("bad") && err.contains("expected"), "{err}");
        let err = f32w.forward_cpu("badx", k, n, &x[..4], 2).unwrap_err().to_string();
        assert!(err.contains("badx") && err.contains("expected 2x4"), "{err}");
        let err = DenseWeight::F16(vec![0; 4]).forward_cpu("zero", 0, 3, &[], 1).unwrap_err().to_string();
        assert!(err.contains("zero dense dimension"), "{err}");
    }

    #[test]
    fn dense_weight_from_le_bytes_keeps_native_precision_and_validates() {
        use crate::exl3::safetensors::Dtype;
        let vals = [1.5f32, -2.0, 0.25, 4.0];
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let got = DenseWeight::from_le_bytes("w", &Dtype::F32, vals.len(), &f32_bytes).unwrap();
        assert!(matches!(got, DenseWeight::F32(_)));
        assert_eq!(got.to_f32(), vals);
        let f16_bytes: Vec<u8> = f16_bits(&vals).iter().flat_map(|b| b.to_le_bytes()).collect();
        let got = DenseWeight::from_le_bytes("w", &Dtype::F16, vals.len(), &f16_bytes).unwrap();
        assert!(matches!(got, DenseWeight::F16(_)));
        assert_eq!(got.to_f32(), vals);
        assert_eq!(got.to_le_bytes(), f16_bytes, "F16 upload bytes keep the original bit patterns");
        let bf16_bytes: Vec<u8> = bf16_bits(&vals).iter().flat_map(|b| b.to_le_bytes()).collect();
        let got = DenseWeight::from_le_bytes("w", &Dtype::BF16, vals.len(), &bf16_bytes).unwrap();
        assert!(matches!(got, DenseWeight::BF16(_)));
        assert_eq!(got.to_f32(), vals);
        let f64_bytes: Vec<u8> = vals.iter().flat_map(|v| (*v as f64).to_le_bytes()).collect();
        let got = DenseWeight::from_le_bytes("w", &Dtype::F64, vals.len(), &f64_bytes).unwrap();
        assert_eq!(got.to_f32(), vals);
        let err = DenseWeight::from_le_bytes("short", &Dtype::F16, vals.len(), &f16_bytes[..4]).unwrap_err().to_string();
        assert!(err.contains("short") && err.contains("expected"), "{err}");
        let err = DenseWeight::from_le_bytes("int", &Dtype::I16, vals.len(), &f16_bytes).unwrap_err().to_string();
        assert!(err.contains("int") && err.contains("expected F16/BF16/F32/F64"), "{err}");
    }

    #[test]
    fn cpu_backend_prefetch_is_a_silent_noop() {
        let backend = CpuExl3Backend;
        let rate = KRate::new(4, false).unwrap();
        let lin = linear("prefetch", rate, Codebook::Inst3, 8, 8, packed_tiles(rate, 64, 0xfeed));
        backend.prefetch_linear(&lin).unwrap();
        assert_eq!(backend.stats(), None);
        // Prefetch never changes the CPU backend's decisions: pinning still admits every module.
        assert!(backend.pin_linear(&lin).unwrap());
    }

    #[test]
    fn cpu_backend_defaults_cover_dense_and_fused_swiglu() {
        let (k, n, w, x) = dense_case();
        let weight = DenseWeight::F16(f16_bits(&w));
        let backend = CpuExl3Backend;
        let got = backend.forward_dense("dense", k, n, &weight, &x, 2).unwrap();
        assert_eq!(got, weight.forward_cpu("dense", k, n, &x, 2).unwrap());
        assert_eq!(backend.stats(), None);
        backend.pin_dense("dense", k, n, &weight).unwrap();

        let rate = KRate::new(4, false).unwrap();
        let cb = Codebook::Inst3;
        let payload = packed_tiles(rate, 64, 0x51ed);
        let gate = linear("gate", rate, cb, 8, 8, payload.clone());
        let up = linear("up", rate, cb, 8, 8, payload.clone());
        let down = linear("down", rate, cb, 8, 8, payload);
        assert!(backend.pin_linear(&gate).unwrap(), "CPU pin_linear admits every module");
        let mut state = 0x1234_u64;
        let act_in: Vec<f32> = (0..128).map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        }).collect();
        let got = backend.forward_swiglu(&gate, &up, &down, &act_in).unwrap();
        let g = backend.forward(&gate, None, 0, &act_in, 1).unwrap();
        let u = backend.forward(&up, None, 0, &act_in, 1).unwrap();
        let act: Vec<f32> = g.iter().zip(u.iter())
            .map(|(&a, &b)| a / (1.0 + (-a).exp()) * b)
            .collect();
        let want = backend.forward(&down, None, 0, &act, 1).unwrap();
        assert_eq!(got.len(), 128);
        assert!(got.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));

        // A gate/up width mismatch is reported instead of producing a truncated activation.
        let wide_up = linear("wide_up", rate, cb, 8, 16, packed_tiles(rate, 128, 0x77));
        let err = backend.forward_swiglu(&gate, &wide_up, &down, &act_in).unwrap_err().to_string();
        assert!(err.contains("fused SwiGLU gate/up outputs 128 / 256 differ"), "{err}");
    }
}
