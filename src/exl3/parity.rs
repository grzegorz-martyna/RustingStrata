//! CUDA/CPU numeric parity tests for the EXL3 backend (skipped when no CUDA device is available).
//!
//! Every test builds its own tiny synthetic EXL3 checkpoint in `target/tmp` and removes it on drop, so the
//! module needs no external model or fixture files. GPU tests attempt `Gpu::new(0)`; on a host without a CUDA
//! driver (or without usable NVRTC) they print a `skipping ...` line and pass. Run with
//! `cargo test --lib --profile dev exl3::parity -- --nocapture` to see the per-case max relative errors.

use crate::exl3::backend::{CpuExl3Backend, DenseWeight, Exl3Backend, expert_trellis, plan_kernel};
use crate::exl3::codebook::Codebook;
use crate::exl3::format::{ExpertEntry, KRate, RaggedExperts};
use crate::exl3::runtime::{Exl3Linear, Exl3Model};
use crate::exl3::safetensors::Dtype;
use crate::exl3::trellis::{forward_cpu, pack_windows_u16};
use anyhow::{bail, Context, Result};
use half::f16;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const K: usize = 128;
const N: usize = 128;
const TILES_K: usize = 8;
const TILES_N: usize = 8;
const TILE_COUNT: usize = TILES_K * TILES_N;

const Q_PROJ: &str = "model.layers.0.self_attn.q_proj";
const K_PROJ: &str = "model.layers.0.self_attn.k_proj";
const V_PROJ: &str = "model.layers.0.self_attn.v_proj";
const GATE: &str = "model.layers.0.mlp.gate_proj";
const UP: &str = "model.layers.0.mlp.up_proj";
const DOWN: &str = "model.layers.0.mlp.down_proj";
const DENSE_F32: &str = "model.layers.0.mlp.dense_f32.weight";
const DENSE_F16: &str = "model.layers.0.mlp.dense_f16.weight";
const DENSE_BF16: &str = "model.layers.0.mlp.dense_bf16.weight";

/// Relative error below this floor is measured against the floor instead of a near-zero reference value.
const REL_FLOOR: f32 = 1e-2;
const EXL3_TOLERANCE: f32 = 1e-3;
const DENSE_TOLERANCE: f32 = 1e-3;
/// Fused SwiGLU adds the device `expf` vs host `exp` difference on top of the projection sums.
const SWIGLU_TOLERANCE: f32 = 2e-3;

/// Compare two backends' outputs with a per-element relative error (floored at `REL_FLOOR`). Returns the worst
/// relative error so callers can print it.
fn assert_parity(label: &str, got: &[f32], want: &[f32], tolerance: f32) -> Result<f32> {
    if got.len() != want.len() {
        bail!("{label}: got {} values, CPU reference has {}", got.len(), want.len());
    }
    let (mut worst, mut worst_idx) = (0.0f32, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            bail!("{label}: non-finite value at index {i}: got {g}, CPU reference {w}");
        }
        let rel = (g - w).abs() / g.abs().max(w.abs()).max(REL_FLOOR);
        if rel > worst {
            worst = rel;
            worst_idx = i;
        }
    }
    if worst > tolerance {
        bail!(
            "{label}: max relative error {worst:.3e} exceeds tolerance {tolerance:.1e} at index {worst_idx} \
             (got {}, CPU reference {})",
            got[worst_idx], want[worst_idx]
        );
    }
    Ok(worst)
}

/// Deterministic xorshift generator for fixture weights and activations.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self { Self(seed | 1) }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x as u32
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [-1, 1).
        let u = (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
        u * 2.0 - 1.0
    }
}

fn input(rows: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..rows * K).map(|_| rng.next_f32() * 0.5).collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn i16_bytes(words: &[i16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn packed_tiles(rate: KRate, tiles: usize, seed: u64) -> Result<Vec<i16>> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(tiles * rate.words_per_tile());
    for _ in 0..tiles {
        let mut windows = [0u16; 256];
        for w in windows.iter_mut() {
            *w = rng.next_u32() as u16;
        }
        let packed = pack_windows_u16(&windows, rate)?;
        out.extend(packed.into_iter().map(|w| w as i16));
    }
    Ok(out)
}

type Tensor = (String, Dtype, Vec<usize>, Vec<u8>);

fn exl3_module_tensors(key: &str, rate: KRate, cb: Codebook, seed: u64, bias: bool) -> Result<Vec<Tensor>> {
    let trellis = packed_tiles(rate, TILE_COUNT, seed)?;
    let mut rng = Rng::new(seed ^ 0x5a5a_5a5a_5a5a_5a5a);
    let suh: Vec<f32> = (0..K).map(|_| rng.next_f32() * 0.5).collect();
    let svh: Vec<f32> = (0..N).map(|_| rng.next_f32() * 0.5).collect();
    let mut tensors = vec![
        (
            format!("{key}.trellis"),
            Dtype::I16,
            vec![TILES_K, TILES_N, rate.words_per_tile()],
            i16_bytes(&trellis),
        ),
        (format!("{key}.suh"), Dtype::F16, vec![K], f16_bytes(&suh)),
        (format!("{key}.svh"), Dtype::BF16, vec![N], bf16_bytes(&svh)),
    ];
    match cb {
        Codebook::Inst3 => {}
        Codebook::Mcg => tensors.push((format!("{key}.mcg"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec())),
        Codebook::Mul1 => tensors.push((format!("{key}.mul1"), Dtype::I32, vec![], 0i32.to_le_bytes().to_vec())),
    }
    if bias {
        let vals: Vec<f32> = (0..N).map(|_| rng.next_f32() * 0.1).collect();
        tensors.push((format!("{key}.bias"), Dtype::F32, vec![N], f32_bytes(&vals)));
    }
    Ok(tensors)
}

fn dense_tensor(name: &str, dtype: Dtype, seed: u64) -> Tensor {
    let mut rng = Rng::new(seed);
    let vals: Vec<f32> = (0..K * N).map(|_| rng.next_f32() * 0.5).collect();
    let bytes = match &dtype {
        Dtype::F32 => f32_bytes(&vals),
        Dtype::F16 => f16_bytes(&vals),
        Dtype::BF16 => bf16_bytes(&vals),
        other => unreachable!("dense fixture dtype must be F32/F16/BF16, got {other:?}"),
    };
    (name.to_string(), dtype, vec![N, K], bytes)
}

fn dtype_name(dtype: &Dtype) -> String {
    match dtype {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::F64 => "F64",
        Dtype::I16 => "I16",
        Dtype::U16 => "U16",
        Dtype::I32 => "I32",
        Dtype::U32 => "U32",
        Dtype::I64 => "I64",
        Dtype::U64 => "U64",
        Dtype::I8 => "I8",
        Dtype::U8 => "U8",
        Dtype::Bool => "BOOL",
        Dtype::Other(s) => s,
    }
    .to_string()
}

fn write_safetensors(path: &Path, tensors: &[Tensor]) -> Result<()> {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype_name(dtype),
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut f = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(&(header.len() as u64).to_le_bytes())?;
    f.write_all(&header)?;
    f.write_all(&data)?;
    f.flush()?;
    Ok(())
}

fn fixture_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("tmp")
        .join(format!("exl3-parity-{tag}-{}-{nanos}-{n}", std::process::id()))
}

/// Synthetic EXL3 checkpoint; removes its directory when dropped (including on a failed assertion).
struct Fixture {
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.dir); }
}

fn build_fixture(tag: &str) -> Result<Fixture> {
    let fixture = Fixture { dir: fixture_dir(tag) };
    std::fs::create_dir_all(&fixture.dir)
        .with_context(|| format!("creating fixture directory {}", fixture.dir.display()))?;
    let rate4 = KRate::new(4, false).ok_or_else(|| anyhow::anyhow!("4-bit rate"))?;
    let rate3h = KRate::new(3, true).ok_or_else(|| anyhow::anyhow!("3.5-bit rate"))?;
    let rate2 = KRate::new(2, false).ok_or_else(|| anyhow::anyhow!("2-bit rate"))?;
    let mut tensors = Vec::new();
    // Regular EXL3 linears: plain 4-bit with bias, half-bit mul1 without bias, and 2-bit mcg.
    tensors.extend(exl3_module_tensors(Q_PROJ, rate4, Codebook::Inst3, 0x1001, true)?);
    tensors.extend(exl3_module_tensors(K_PROJ, rate3h, Codebook::Mul1, 0x1002, false)?);
    tensors.extend(exl3_module_tensors(V_PROJ, rate2, Codebook::Mcg, 0x1003, false)?);
    // Fused SwiGLU modules: mixed rates/codebooks plus bias on gate and down.
    tensors.extend(exl3_module_tensors(GATE, rate4, Codebook::Inst3, 0x2001, true)?);
    tensors.extend(exl3_module_tensors(UP, rate3h, Codebook::Mul1, 0x2002, false)?);
    tensors.extend(exl3_module_tensors(DOWN, rate4, Codebook::Inst3, 0x2003, true)?);
    // Dense linears in every supported checkpoint precision.
    tensors.push(dense_tensor(DENSE_F32, Dtype::F32, 0x3001));
    tensors.push(dense_tensor(DENSE_F16, Dtype::F16, 0x3002));
    tensors.push(dense_tensor(DENSE_BF16, Dtype::BF16, 0x3003));
    write_safetensors(&fixture.dir.join("model.safetensors"), &tensors)?;
    let manifest = serde_json::json!({
        "quant_method": "exl3",
        "version": "1.7.4",
        "bits": 4.0,
        "head_bits": 6,
        "codebook": "3inst",
    });
    std::fs::write(fixture.dir.join("quantization_config.json"), serde_json::to_vec(&manifest)?)?;
    Ok(fixture)
}

/// Returns a loaded CUDA backend, or `None` after printing a clear skip line when no usable CUDA device/NVRTC
/// exists. A backend build failure on a working device is a real test failure, not a skip.
fn cuda_backend(test: &str) -> Option<crate::cuda::Exl3CudaBackend<'static>> {
    let gpu = match crate::cuda::Gpu::new(0) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("skipping {test} (no CUDA device: {e:#})");
            return None;
        }
    };
    match crate::cuda::Exl3CudaBackend::new_owned(std::sync::Arc::new(gpu)) {
        Ok(backend) => Some(backend),
        Err(e) => {
            let msg = format!("{e:#}");
            if msg.contains("NVRTC library is not installed") {
                eprintln!("skipping {test} (no CUDA NVRTC: {msg})");
                None
            } else {
                panic!("{test}: CUDA device present but EXL3 backend init failed: {msg}");
            }
        }
    }
}

/// Mixed-rate ragged expert table shared by the CPU self-check and the CUDA parity test. Each expert has the
/// same 128x128 shape but a different payload rate/codebook, so the table layout is the only thing selecting
/// its words.
struct RaggedFixture {
    payload: Vec<i16>,
    ragged: RaggedExperts,
    experts: [(KRate, Codebook); 3],
    suh: Vec<f32>,
    svh: Vec<f32>,
}

impl RaggedFixture {
    fn new() -> Result<Self> {
        let experts = [
            (KRate::new(2, false).ok_or_else(|| anyhow::anyhow!("2-bit rate"))?, Codebook::Inst3),
            (KRate::new(4, false).ok_or_else(|| anyhow::anyhow!("4-bit rate"))?, Codebook::Mcg),
            (KRate::new(3, true).ok_or_else(|| anyhow::anyhow!("3.5-bit rate"))?, Codebook::Mul1),
        ];
        let mut payload = Vec::new();
        let mut entries = Vec::with_capacity(experts.len());
        let mut tile_ptr = 0u32;
        for (i, (rate, cb)) in experts.iter().enumerate() {
            entries.push(ExpertEntry::new(tile_ptr, *rate, *cb, TILE_COUNT as u32));
            tile_ptr += TILE_COUNT as u32;
            payload.extend(packed_tiles(*rate, TILE_COUNT, 0x7a11_0000 + i as u64)?);
        }
        let ragged = RaggedExperts::from_entries(entries)?;
        let mut rng = Rng::new(0x7a11_9999);
        let suh = (0..K).map(|_| rng.next_f32() * 0.5).collect();
        let svh = (0..N).map(|_| rng.next_f32() * 0.5).collect();
        Ok(Self { payload, ragged, experts, suh, svh })
    }

    fn linear(&self, idx: usize) -> Exl3Linear {
        let (rate, cb) = self.experts[idx];
        Exl3Linear {
            key: "model.layers.0.mlp.experts".to_string(),
            k: K,
            n: N,
            cb,
            rate,
            trellis_shape: [TILES_K, TILES_N, rate.words_per_tile()],
            trellis: self.payload.clone().into(),
            suh: self.suh.clone(),
            svh: self.svh.clone(),
            bias: None,
            mcg_marker: cb == Codebook::Mcg,
            mul1_marker: cb == Codebook::Mul1,
        }
    }

    fn cpu_self_check(&self) -> Result<()> {
        let cpu = CpuExl3Backend;
        let mut expected_offset = 0usize;
        for (idx, (rate, _)) in self.experts.iter().enumerate() {
            let linear = self.linear(idx);
            let plan = plan_kernel(&linear, Some(&self.ragged), idx)?;
            assert_eq!(plan.word_offset, expected_offset, "expert {idx} payload offset");
            assert_eq!(plan.words_per_tile, rate.words_per_tile(), "expert {idx} words per tile");
            assert_eq!(plan.expert_idx, idx);
            let view = expert_trellis(&linear, &plan)?;
            let x = input(2, 0xabcd + idx as u64);
            let expected = forward_cpu(&x, 2, &view, &linear.suh, &linear.svh, None, plan.codebook, plan.rate)?;
            let got = cpu.forward(&linear, Some(&self.ragged), idx, &x, 2)?;
            assert_eq!(got, expected, "ragged expert {idx}: CPU backend must slice the selected expert payload");
            expected_offset += TILE_COUNT * rate.words_per_tile();
        }
        assert_eq!(expected_offset, self.payload.len(), "ragged payload must contain every expert's tiles");
        Ok(())
    }
}

#[test]
fn parity_helper_accepts_matching_outputs_and_rejects_divergence() {
    let want = [1.0f32, 2.0, -3.0];
    assert_eq!(assert_parity("identical", &want, &want, 1e-3).unwrap(), 0.0);
    // A 1e-3 relative perturbation is within tolerance; the helper reports the worst relative error.
    let close = [1.001f32, 2.0, -3.0];
    let err = assert_parity("close", &close, &want, 1e-3).unwrap();
    assert!((err - 0.001 / 1.001).abs() < 1e-6, "unexpected reported error {err}");
    // Divergence names the label, index and both values.
    let bad = [1.0f32, 2.5, -3.0];
    let msg = assert_parity("dense probe", &bad, &want, 1e-3).unwrap_err().to_string();
    assert!(msg.contains("dense probe") && msg.contains("exceeds tolerance") && msg.contains("index 1"), "{msg}");
    // Length mismatches and non-finite values are rejected even when the numeric values would match.
    assert!(assert_parity("short", &want[..2], &want, 1e-3).unwrap_err().to_string().contains("got 2 values"));
    let nan = [1.0f32, f32::NAN, -3.0];
    let msg = assert_parity("nan probe", &nan, &want, 1e-3).unwrap_err().to_string();
    assert!(msg.contains("non-finite") && msg.contains("index 1"), "{msg}");
    // A near-zero reference is judged against the floor, not an unbounded ratio.
    assert!(assert_parity("zero", &[1e-5], &[0.0], 1e-3).is_ok());
}

#[test]
fn synthetic_checkpoint_fixture_cpu_self_check() -> Result<()> {
    let fixture = build_fixture("cpu-self-check")?;
    let model = Exl3Model::open(&fixture.dir).context("opening synthetic EXL3 checkpoint")?;
    for key in [Q_PROJ, K_PROJ, V_PROJ, GATE, UP, DOWN] {
        assert!(model.linear_keys.iter().any(|k| k == key), "fixture missing module {key}");
    }
    let q = model.linear(Q_PROJ)?;
    assert_eq!(q.k, K);
    assert_eq!(q.n, N);
    assert_eq!((q.cb, q.rate), (Codebook::Inst3, KRate::new(4, false).unwrap()));
    assert_eq!(q.trellis_shape, [TILES_K, TILES_N, q.rate.words_per_tile()]);
    assert!(q.bias.is_some(), "q_proj must exercise the bias epilogue");
    assert_eq!(q.suh.len(), K);
    assert_eq!(q.svh.len(), N);
    let half = model.linear(K_PROJ)?;
    assert_eq!((half.cb, half.rate), (Codebook::Mul1, KRate::new(3, true).unwrap()));
    assert!(half.bias.is_none());
    let mcg = model.linear(V_PROJ)?;
    assert_eq!((mcg.cb, mcg.rate), (Codebook::Mcg, KRate::new(2, false).unwrap()));

    let cpu = CpuExl3Backend;
    let x = input(3, 0x0f0f_0f0f);
    for key in [Q_PROJ, K_PROJ, V_PROJ] {
        let linear = model.linear(key)?;
        let direct = linear.forward(&x, 3)?;
        let backend = cpu.forward(&linear, None, 0, &x, 3)?;
        assert_eq!(backend, direct, "{key}: CpuExl3Backend must match Exl3Linear::forward");
    }

    // Dense weights keep their checkpoint precision, and the CPU backend agrees with the reference.
    for (name, code) in [(DENSE_F32, 0u8), (DENSE_F16, 1u8), (DENSE_BF16, 2u8)] {
        let w = DenseWeight::from_store(&model.store, name)?;
        assert_eq!(w.dtype_code(), code, "{name}: loaded dense dtype");
        assert_eq!(w.len(), K * N, "{name}: dense element count");
        let direct = w.forward_cpu(name, K, N, &x, 3)?;
        let backend = cpu.forward_dense(name, K, N, &w, &x, 3)?;
        assert_eq!(backend, direct, "{name}: CPU dense backend must match DenseWeight::forward_cpu");
    }

    // CPU fused SwiGLU must equal the explicit three-projection composition.
    let gate = model.linear(GATE)?;
    let up = model.linear(UP)?;
    let down = model.linear(DOWN)?;
    assert_eq!((gate.cb, gate.rate), (Codebook::Inst3, KRate::new(4, false).unwrap()));
    assert_eq!((up.cb, up.rate), (Codebook::Mul1, KRate::new(3, true).unwrap()));
    assert_eq!((down.cb, down.rate), (Codebook::Inst3, KRate::new(4, false).unwrap()));
    assert!(gate.bias.is_some() && down.bias.is_some() && up.bias.is_none());
    let sx = input(1, 0x5151);
    let fused = cpu.forward_swiglu(&gate, &up, &down, &sx)?;
    let g = cpu.forward(&gate, None, 0, &sx, 1)?;
    let u = cpu.forward(&up, None, 0, &sx, 1)?;
    let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| a / (1.0 + (-a).exp()) * b).collect();
    let manual = cpu.forward(&down, None, 0, &act, 1)?;
    assert_eq!(fused, manual, "CPU fused SwiGLU must match the explicit composition");
    assert_eq!(fused.len(), N);

    RaggedFixture::new()?.cpu_self_check()?;
    Ok(())
}

#[test]
fn cuda_matches_cpu_on_exl3_linears() -> Result<()> {
    let Some(cuda) = cuda_backend("cuda_matches_cpu_on_exl3_linears") else { return Ok(()); };
    let fixture = build_fixture("linears")?;
    let model = Exl3Model::open(&fixture.dir)?;
    let cpu = CpuExl3Backend;
    for (key, m) in [(Q_PROJ, 1), (Q_PROJ, 3), (K_PROJ, 1), (K_PROJ, 3), (V_PROJ, 1), (V_PROJ, 3)] {
        let linear = model.linear(key)?;
        let x = input(m, 0x1111 ^ ((m as u64) << 8) ^ (key.len() as u64));
        let want = cpu.forward(&linear, None, 0, &x, m)?;
        let got = cuda.forward(&linear, None, 0, &x, m)?;
        let err = assert_parity(&format!("linear {key} m={m}"), &got, &want, EXL3_TOLERANCE)?;
        eprintln!("parity EXL3 linear {key} m={m}: max_rel={err:.3e}");
    }
    Ok(())
}

#[test]
fn cuda_matches_cpu_on_ragged_mixed_rate_experts() -> Result<()> {
    let Some(cuda) = cuda_backend("cuda_matches_cpu_on_ragged_mixed_rate_experts") else { return Ok(()); };
    let fixture = RaggedFixture::new()?;
    let cpu = CpuExl3Backend;
    for idx in 0..fixture.experts.len() {
        let (rate, cb) = fixture.experts[idx];
        let linear = fixture.linear(idx);
        for m in [1, 3] {
            let x = input(m, 0x2222 ^ ((idx as u64) << 12) ^ (m as u64));
            let want = cpu.forward(&linear, Some(&fixture.ragged), idx, &x, m)?;
            let got = cuda.forward(&linear, Some(&fixture.ragged), idx, &x, m)?;
            let label = format!("ragged expert {idx} rate {} codebook {} m={m}", rate.as_f32(), cb.name());
            let err = assert_parity(&label, &got, &want, EXL3_TOLERANCE)?;
            eprintln!("parity EXL3 {label}: max_rel={err:.3e}");
        }
    }
    Ok(())
}

#[test]
fn cuda_matches_cpu_on_dense_weights() -> Result<()> {
    let Some(cuda) = cuda_backend("cuda_matches_cpu_on_dense_weights") else { return Ok(()); };
    let fixture = build_fixture("dense")?;
    let model = Exl3Model::open(&fixture.dir)?;
    let cpu = CpuExl3Backend;
    for (name, code) in [(DENSE_F32, 0u8), (DENSE_F16, 1u8), (DENSE_BF16, 2u8)] {
        let w = DenseWeight::from_store(&model.store, name)?;
        assert_eq!(w.dtype_code(), code, "{name}: loaded dense dtype");
        for m in [1, 3] {
            let x = input(m, 0x3333 ^ ((code as u64) << 8) ^ (m as u64));
            let want = cpu.forward_dense(name, K, N, &w, &x, m)?;
            let got = cuda.forward_dense(name, K, N, &w, &x, m)?;
            let err = assert_parity(&format!("dense {name} m={m}"), &got, &want, DENSE_TOLERANCE)?;
            eprintln!("parity dense {name} m={m}: max_rel={err:.3e}");
        }
    }
    Ok(())
}

#[test]
fn cuda_matches_cpu_on_fused_swiglu() -> Result<()> {
    let Some(cuda) = cuda_backend("cuda_matches_cpu_on_fused_swiglu") else { return Ok(()); };
    let fixture = build_fixture("swiglu")?;
    let model = Exl3Model::open(&fixture.dir)?;
    let gate = model.linear(GATE)?;
    let up = model.linear(UP)?;
    let down = model.linear(DOWN)?;
    assert_eq!((gate.k, gate.n), (K, N), "gate fixture shape");
    assert_eq!((up.k, up.n), (K, N), "up fixture shape");
    assert_eq!((down.k, down.n), (N, N), "down fixture shape");
    assert!(gate.bias.is_some() && up.bias.is_none() && down.bias.is_some(), "fused bias coverage");
    let x = input(1, 0x4444);
    let cpu = CpuExl3Backend;
    let want = cpu.forward_swiglu(&gate, &up, &down, &x)?;
    let got = cuda.forward_swiglu(&gate, &up, &down, &x)?;
    let err = assert_parity("fused swiglu", &got, &want, SWIGLU_TOLERANCE)?;
    eprintln!("parity fused swiglu: max_rel={err:.3e}");
    Ok(())
}
