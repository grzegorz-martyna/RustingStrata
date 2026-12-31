//! EXL3 Qwen4 text runtime: HF weight names, ExLlamaV3 math (GatedResidual hyper-connections, PLE n-gram
//! injection, GatedDeltaNet, QSA sparse full attention, MoE + shared expert, final stream mixer), zero-copy
//! trellis weights, and KVarN-backed full-attention KV cache with cancellation.

use crate::cancel::{Boundary, CancellationToken};
use crate::exl3::backend::{BackendStats, CpuExl3Backend, DenseWeight, Exl3Backend, Exl3BackendKind};
use crate::exl3::embedding::NgramEmbeddingTable;
use crate::exl3::runtime::{
    Exl3Linear, Exl3Model, TokenEmbedding, inspect_token_embedding,
};
use crate::exl3::safetensors::TensorStore;
use crate::exl3::format::Exl3Manifest;
use crate::kvarn::pool::{PrefixHandle, TilePool};
use crate::kvarn::spec::{self, KvarnSpec};
use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Parsed Qwen4 text configuration (HF `text_config` or top-level for text-only checkpoints).
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub full_attention_interval: usize,
    /// Per-layer `"linear_attention"` or `"full_attention"`.
    pub layer_types: Vec<String>,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub rms_norm_eps: f32,
    /// 1-based layer ids carrying a PLE layer before the block.
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub output_gate_type: String,
    pub vocab_size: usize,
    pub eos_token_id: usize,
    pub max_position_embeddings: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
}

fn v_usize(v: &Value, key: &str, default: Option<usize>) -> Result<usize> {
    match v.get(key) {
        Some(x) => x
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| anyhow!("config {key}: expected a non-negative integer, got {x}")),
        None => default.ok_or_else(|| anyhow!("config: missing {key}")),
    }
}

fn v_f32(v: &Value, key: &str, default: Option<f32>) -> Result<f32> {
    match v.get(key) {
        Some(x) => x
            .as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| anyhow!("config {key}: expected a number, got {x}")),
        None => default.ok_or_else(|| anyhow!("config: missing {key}")),
    }
}

/// Read and validate a Qwen4 checkpoint config from `config.json`. Accepts a multimodal top-level config
/// (`text_config`) and text-only Qwen4 configs.
pub fn probe(root: &Path) -> Result<Qwen4Config> {
    let path = root.join("config.json");
    let raw: Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
    )
    .with_context(|| format!("parse {}", path.display()))?;
    let text = raw.get("text_config").filter(|x| x.is_object()).unwrap_or(&raw);
    let model_type = text.get("model_type").and_then(Value::as_str).unwrap_or("");
    let arch_ok = raw
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().filter_map(Value::as_str).any(|s| s.to_ascii_lowercase().contains("qwen4")));
    if !model_type.to_ascii_lowercase().contains("qwen4") && !arch_ok {
        bail!(
            "{}: not a Qwen4 checkpoint (model_type={model_type:?})",
            root.display()
        );
    }
    let hidden_size = v_usize(text, "hidden_size", None)?;
    let num_hidden_layers = v_usize(text, "num_hidden_layers", None)?;
    let num_attention_heads = v_usize(text, "num_attention_heads", None)?;
    let num_key_value_heads = v_usize(text, "num_key_value_heads", Some(num_attention_heads))?;
    let head_dim = v_usize(text, "head_dim", None)?;
    let full_attention_interval = v_usize(text, "full_attention_interval", Some(4))?;
    let layer_types = match text.get("layer_types") {
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| anyhow!("config layer_types: entries must be strings"))
            })
            .collect::<Result<Vec<_>>>()?,
        Some(Value::Null) | None => (0..num_hidden_layers)
            .map(|i| {
                if full_attention_interval > 0 && (i + 1) % full_attention_interval == 0 {
                    "full_attention".to_string()
                } else {
                    "linear_attention".to_string()
                }
            })
            .collect(),
        Some(x) => bail!("config layer_types: expected an array, got {x}"),
    };
    if layer_types.len() != num_hidden_layers {
        bail!(
            "config layer_types has {} entries for {num_hidden_layers} layers",
            layer_types.len()
        );
    }
    for (i, t) in layer_types.iter().enumerate() {
        if t != "linear_attention" && t != "full_attention" {
            bail!("config layer_types[{i}] = {t:?}: expected linear_attention or full_attention");
        }
    }
    let hc_count = v_usize(text, "hc_count", Some(4))?;
    let hc_lowrank = v_usize(text, "hc_lowrank", Some(256))?;
    let linear_num_key_heads = v_usize(text, "linear_num_key_heads", Some(num_attention_heads))?;
    let linear_num_value_heads = v_usize(text, "linear_num_value_heads", Some(linear_num_key_heads))?;
    let linear_key_head_dim = v_usize(text, "linear_key_head_dim", Some(128))?;
    let linear_value_head_dim = v_usize(text, "linear_value_head_dim", Some(128))?;
    let linear_conv_kernel_dim = v_usize(text, "linear_conv_kernel_dim", Some(4))?;
    let moe_intermediate_size = v_usize(text, "moe_intermediate_size", Some(0))?;
    let shared_expert_intermediate_size =
        v_usize(text, "shared_expert_intermediate_size", Some(moe_intermediate_size))?;
    let num_experts = v_usize(text, "num_experts", Some(0))?;
    let num_experts_per_tok = v_usize(text, "num_experts_per_tok", Some(1))?;
    let rms_norm_eps = v_f32(text, "rms_norm_eps", Some(1e-6))?;
    let ple_layer_ids = match text.get("ple_layer_ids") {
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| anyhow!("config ple_layer_ids: entries must be integers"))
            })
            .collect::<Result<Vec<_>>>()?,
        Some(Value::Null) | None => vec![],
        Some(x) => bail!("config ple_layer_ids: expected an array, got {x}"),
    };
    for &id in &ple_layer_ids {
        if id == 0 || id > num_hidden_layers {
            bail!("config ple_layer_ids contains {id}, outside 1..={num_hidden_layers}");
        }
    }
    let ple_embed_dim = v_usize(text, "ple_embed_dim", Some(hidden_size))?;
    let ple_conv_kernel_size = v_usize(text, "ple_conv_kernel_size", Some(4))?;
    let ngram_size = v_usize(text, "ngram_size", Some(3))?;
    let heads_per_ngram = v_usize(text, "heads_per_ngram", Some(8))?;
    let indexer_n_heads = v_usize(text, "indexer_n_heads", Some(4))?;
    let indexer_kv_heads = v_usize(text, "indexer_kv_heads", Some(1))?;
    let indexer_head_dim = v_usize(text, "indexer_head_dim", Some(256))?;
    let indexer_budget = v_usize(text, "indexer_budget", Some(2048))?;
    let indexer_compress_ratio = v_usize(text, "indexer_compress_ratio", Some(4))?;
    let rope = text.get("rope_parameters").filter(|x| x.is_object());
    let rope_theta = match rope {
        Some(r) => v_f32(r, "rope_theta", Some(1e7))?,
        None => v_f32(text, "rope_theta", Some(1e7))?,
    };
    let partial_rotary_factor = match rope {
        Some(r) => v_f32(r, "partial_rotary_factor", Some(0.25))?,
        None => v_f32(text, "partial_rotary_factor", Some(0.25))?,
    };
    let output_gate_type = text
        .get("output_gate_type")
        .and_then(Value::as_str)
        .unwrap_or("silu")
        .to_string();
    let vocab_size = v_usize(text, "vocab_size", None)?;
    let eos_token_id = match text.get("eos_token_id") {
        Some(Value::Array(a)) => a
            .first()
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .ok_or_else(|| anyhow!("config eos_token_id: empty or non-integer array"))?,
        Some(x) => x
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| anyhow!("config eos_token_id: expected an integer, got {x}"))?,
        None => bail!("config: missing eos_token_id"),
    };
    let max_position_embeddings = v_usize(text, "max_position_embeddings", Some(32768))?;
    let routed_scaling_factor = v_f32(text, "routed_scaling_factor", Some(1.0))?;
    let norm_topk_prob = text
        .get("norm_topk_prob")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if num_attention_heads == 0 || num_key_value_heads == 0 || num_attention_heads % num_key_value_heads != 0 {
        bail!("config: num_attention_heads {num_attention_heads} must be divisible by num_key_value_heads {num_key_value_heads}");
    }
    if hc_count == 0 || hidden_size == 0 || head_dim == 0 {
        bail!("config: zero hidden_size/hc_count/head_dim");
    }
    if indexer_compress_ratio == 0 {
        bail!("config: indexer_compress_ratio must be > 0");
    }
    if ngram_size < 2 && !ple_layer_ids.is_empty() {
        bail!("config: ngram_size must be >= 2 for PLE");
    }
    let use_moe = num_experts > 0;
    if !use_moe && moe_intermediate_size == 0 {
        bail!("config: Qwen4 dense member is not supported (need num_experts > 0)");
    }
    let _ = (linear_num_key_heads, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim);
    Ok(Qwen4Config {
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        full_attention_interval,
        layer_types,
        hc_count,
        hc_lowrank,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        num_experts,
        num_experts_per_tok,
        rms_norm_eps,
        ple_layer_ids,
        ple_embed_dim,
        ple_conv_kernel_size,
        ngram_size,
        heads_per_ngram,
        indexer_n_heads,
        indexer_kv_heads,
        indexer_head_dim,
        indexer_budget,
        indexer_compress_ratio,
        rope_theta,
        partial_rotary_factor,
        output_gate_type,
        vocab_size,
        eos_token_id,
        max_position_embeddings,
        routed_scaling_factor,
        norm_topk_prob,
    })
}

// ---------------------------------------------------------------------------
// Small math helpers
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn softmax_in_place(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

fn rms_norm_row(x: &[f32], weight: &[f32], add_one: bool, eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        let w = if add_one { weight[i] + 1.0 } else { weight[i] };
        out[i] = x[i] * inv * w;
    }
}

/// Partial NeoX RoPE on the first `rope_dim` channels of one head.
fn apply_rope(x: &mut [f32], pos: usize, rope_dim: usize, theta: f32) {
    let half = rope_dim / 2;
    if half == 0 || rope_dim > x.len() {
        return;
    }
    for i in 0..half {
        let freq = theta.powf(-2.0 * i as f32 / rope_dim as f32);
        let ang = pos as f32 * freq;
        let (s, c) = ang.sin_cos();
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

fn round_f16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

// ---------------------------------------------------------------------------
// Linear weights (EXL3 trellis or plain dense HF `.weight`)
// ---------------------------------------------------------------------------

pub enum LinearW {
    Exl3(Exl3Linear),
    /// Row-major `[n, k]` (HF dense weight orientation), kept in checkpoint precision.
    Dense { key: String, k: usize, n: usize, w: DenseWeight },
}

impl LinearW {
    fn load(store: &Arc<TensorStore>, key: &str) -> Result<Self> {
        if store.contains(&format!("{key}.trellis")) {
            return Ok(LinearW::Exl3(Exl3Linear::from_store_shared(store, key)?));
        }
        let wname = format!("{key}.weight");
        let info = store
            .info(&wname)
            .ok_or_else(|| anyhow!("missing linear tensor {key}.trellis / {wname}"))?;
        if info.shape.len() != 2 {
            bail!("{wname}: expected a 2-D dense weight, got shape {:?}", info.shape);
        }
        let (n, k) = (info.shape[0], info.shape[1]);
        let w = DenseWeight::from_store(store, &wname)
            .with_context(|| format!("loading dense linear {key}"))?;
        let want = n
            .checked_mul(k)
            .ok_or_else(|| anyhow!("{wname}: dense shape {n}x{k} overflows"))?;
        if w.len() != want {
            bail!("{wname}: {} values for shape {:?}", w.len(), info.shape);
        }
        Ok(LinearW::Dense { key: key.to_string(), k, n, w })
    }

    fn dims(&self) -> (usize, usize) {
        match self {
            LinearW::Exl3(l) => (l.k, l.n),
            LinearW::Dense { k, n, .. } => (*k, *n),
        }
    }

    fn forward(&self, backend: &dyn Exl3Backend, x: &[f32], m: usize) -> Result<Vec<f32>> {
        match self {
            LinearW::Exl3(l) => backend.forward(l, None, 0, x, m),
            LinearW::Dense { key, k, n, w } => {
                anyhow::ensure!(
                    x.len() == m * k,
                    "dense linear {key}: x has {} values, expected {m}x{k}",
                    x.len()
                );
                backend.forward_dense(key, *k, *n, w, x, m)
            }
        }
    }

    /// Host bytes of a dense weight (`0` for EXL3 trellis modules).
    fn dense_bytes(&self) -> usize {
        match self {
            LinearW::Exl3(_) => 0,
            LinearW::Dense { w, .. } => w.bytes(),
        }
    }

    /// Keep this module resident on the device backend. Returns `true` when pinned or already pinned, `false`
    /// when the device cache refuses admission (EXL3 modules only; dense pins are best-effort and report `true`).
    /// No-op on CPU (always `true`).
    fn pin(&self, backend: &dyn Exl3Backend) -> Result<bool> {
        match self {
            LinearW::Exl3(l) => backend
                .pin_linear(l)
                .with_context(|| format!("pinning EXL3 module {}", l.key)),
            LinearW::Dense { key, k, n, w } => {
                backend
                    .pin_dense(key, *k, *n, w)
                    .with_context(|| format!("pinning dense module {key}"))?;
                Ok(true)
            }
        }
    }

    /// Best-effort hint that this module will be used soon. EXL3 modules ask the backend to prefetch them; dense
    /// weights are not prefetched. Errors are returned for the caller to log and must not fail a token.
    fn prefetch(&self, backend: &dyn Exl3Backend) -> Result<()> {
        match self {
            LinearW::Exl3(l) => backend
                .prefetch_linear(l)
                .with_context(|| format!("prefetching EXL3 module {}", l.key)),
            LinearW::Dense { .. } => Ok(()),
        }
    }
}

fn load_dense_f32(store: &TensorStore, name: &str) -> Result<Vec<f32>> {
    let info = store.info(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    match info.dtype {
        crate::exl3::safetensors::Dtype::F16
        | crate::exl3::safetensors::Dtype::BF16
        | crate::exl3::safetensors::Dtype::F32
        | crate::exl3::safetensors::Dtype::F64 => {}
        ref other => bail!("{name}: expected F16/BF16/F32, got {other:?}"),
    }
    store.read_f32(name).with_context(|| format!("reading {name}"))
}

// ---------------------------------------------------------------------------
// GatedResidual (hyper-connection site / final mixer)
// ---------------------------------------------------------------------------

pub struct GatedResidual {
    pub h: usize,
    pub d: usize,
    pub eps: f32,
    /// Raw `hc_norm.weight` (length H*D); applied as `1 + w`.
    pub norm: Vec<f32>,
    pub down: LinearW,
    pub up: LinearW,
    pub inject: Option<LinearW>,
}

impl GatedResidual {
    fn load(
        store: &Arc<TensorStore>,
        prefix: &str,
        h: usize,
        d: usize,
        eps: f32,
        use_combine: bool,
    ) -> Result<Self> {
        let norm = load_dense_f32(store, &format!("{prefix}.hc_norm.weight"))?;
        anyhow::ensure!(norm.len() == h * d, "{prefix}.hc_norm.weight has {} values, expected {h}*{d}", norm.len());
        let down = LinearW::load(store, &format!("{prefix}.input_mix_weight_down"))?;
        let up = LinearW::load(store, &format!("{prefix}.input_mix_weight_up"))?;
        let inject = if use_combine {
            Some(LinearW::load(store, &format!("{prefix}.block_inject_weight"))?)
        } else {
            None
        };
        Ok(Self { h, d, eps, norm, down, up, inject })
    }

    /// Mix one token's stream stack `[H, D]` (fp32). Returns `(post[H] or empty, mixed[D])`.
    pub fn mix(&self, backend: &dyn Exl3Backend, streams: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let (h, d) = (self.h, self.d);
        anyhow::ensure!(streams.len() == h * d, "GatedResidual: streams has {} values, expected {h}*{d}", streams.len());
        let mut normed = vec![0f32; h * d];
        for s in 0..h {
            rms_norm_row(
                &streams[s * d..(s + 1) * d],
                &self.norm[s * d..(s + 1) * d],
                true,
                self.eps,
                &mut normed[s * d..(s + 1) * d],
            );
        }
        let down = self.down.forward(backend, &normed, 1)?;
        let inv_h = 1.0 / h as f32;
        let t: Vec<f32> = down.iter().map(|&v| silu(v * inv_h)).collect();
        let up = self.up.forward(backend, &t, 1)?;
        anyhow::ensure!(up.len() == h * d, "GatedResidual up output {} != {h}*{d}", up.len());
        let mut mixed = vec![0f32; d];
        for s in 0..h {
            for j in 0..d {
                let w = sigmoid(up[s * d + j]);
                mixed[j] += w * normed[s * d + j];
            }
        }
        for v in mixed.iter_mut() {
            *v *= inv_h;
        }
        let post = match &self.inject {
            Some(inj) => {
                let p = inj.forward(backend, &normed, 1)?;
                anyhow::ensure!(p.len() == h, "GatedResidual inject output {} != {h}", p.len());
                p.iter().map(|&v| 2.0 * sigmoid(v * inv_h)).collect()
            }
            None => Vec::new(),
        };
        Ok((post, mixed))
    }

    /// `x[h] += post[h] * y` over a single token's stream stack.
    pub fn apply(&self, streams: &mut [f32], post: &[f32], y: &[f32]) {
        let d = self.d;
        for s in 0..self.h {
            let p = post[s];
            for j in 0..d {
                streams[s * d + j] += p * y[j];
            }
        }
    }

    fn dense_bytes(&self) -> usize {
        self.down.dense_bytes()
            + self.up.dense_bytes()
            + self.inject.as_ref().map_or(0, |w| w.dense_bytes())
    }

    fn pin_hot(&self, backend: &dyn Exl3Backend) -> Result<()> {
        self.down.pin(backend)?;
        self.up.pin(backend)?;
        if let Some(inject) = &self.inject {
            inject.pin(backend)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// PLE (n-gram injection layer)
// ---------------------------------------------------------------------------

pub struct PleLayer {
    pub h: usize,
    pub d: usize,
    pub eps: f32,
    pub eos_token_id: i64,
    pub ngram_size: usize,
    pub conv_k: usize,
    pub dilation: usize,
    pub win: usize,
    pub key_proj: LinearW,
    pub value_proj: LinearW,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[H*D, conv_k]` channel-major taps.
    pub conv_w: Vec<f32>,
    /// `[H*D, win]` channel-major trailing normalized gated values.
    pub conv_state: Vec<f32>,
    pub id_hist: Vec<i64>,
    pub table: NgramEmbeddingTable,
    pub store: Arc<TensorStore>,
}

impl PleLayer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        store: &Arc<TensorStore>,
        prefix: &str,
        h: usize,
        d: usize,
        cfg: &Qwen4Config,
        table: NgramEmbeddingTable,
    ) -> Result<Self> {
        let key_proj = LinearW::load(store, &format!("{prefix}.key_proj"))?;
        let value_proj = LinearW::load(store, &format!("{prefix}.value_proj"))?;
        let norm_key = load_dense_f32(store, &format!("{prefix}.norm_key.weight"))?;
        let norm_query = load_dense_f32(store, &format!("{prefix}.norm_query.weight"))?;
        let norm_conv = load_dense_f32(store, &format!("{prefix}.norm_conv.weight"))?;
        for (name, v) in [("norm_key", &norm_key), ("norm_query", &norm_query), ("norm_conv", &norm_conv)] {
            anyhow::ensure!(v.len() == h * d, "{prefix}.{name}.weight has {} values, expected {h}*{d}", v.len());
        }
        let conv_w = load_dense_f32(store, &format!("{prefix}.conv1d.weight"))?;
        let conv_k = cfg.ple_conv_kernel_size;
        anyhow::ensure!(conv_w.len() == h * d * conv_k, "{prefix}.conv1d.weight has {} values, expected {h}*{d}*{conv_k}", conv_w.len());
        let dilation = cfg.ngram_size;
        let win = conv_k.saturating_sub(1) * dilation;
        let ctx = table.context_len();
        anyhow::ensure!(ctx == cfg.ngram_size - 1, "PLE ngram table context_len {ctx} != ngram_size-1 {}", cfg.ngram_size - 1);
        Ok(Self {
            h,
            d,
            eps: cfg.rms_norm_eps,
            eos_token_id: cfg.eos_token_id as i64,
            ngram_size: cfg.ngram_size,
            conv_k,
            dilation,
            win,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_w,
            conv_state: vec![0f32; h * d * win],
            id_hist: vec![cfg.eos_token_id as i64; ctx],
            table,
            store: store.clone(),
        })
    }

    fn reset(&mut self) {
        self.conv_state.fill(0.0);
        let ctx = self.ngram_size - 1;
        self.id_hist.clear();
        self.id_hist.resize(ctx, self.eos_token_id);
    }

    fn step(&mut self, backend: &dyn Exl3Backend, streams: &mut [f32], token: u32) -> Result<()> {
        let (h, d) = (self.h, self.d);
        let mut hist = self.id_hist.clone();
        hist.push(token as i64);
        let emb = self.table.lookup(&self.store, &hist, 1, self.eos_token_id, true)?;
        let ctx = self.ngram_size - 1;
        if ctx > 0 {
            self.id_hist.remove(0);
            self.id_hist.push(token as i64);
        }
        let key = self.key_proj.forward(backend, &emb, 1)?;
        let value = self.value_proj.forward(backend, &emb, 1)?;
        anyhow::ensure!(key.len() == h * d, "PLE key_proj output {} != {h}*{d}", key.len());
        anyhow::ensure!(value.len() == d, "PLE value_proj output {} != {d}", value.len());

        let mut key_n = vec![0f32; h * d];
        for s in 0..h {
            rms_norm_row(
                &key[s * d..(s + 1) * d],
                &self.norm_key[s * d..(s + 1) * d],
                true,
                self.eps,
                &mut key_n[s * d..(s + 1) * d],
            );
        }
        let mut gated = vec![0f32; h * d];
        let gate_scale = 1.0 / (d as f32).sqrt();
        for s in 0..h {
            let mut query = vec![0f32; d];
            rms_norm_row(
                &streams[s * d..(s + 1) * d],
                &self.norm_query[s * d..(s + 1) * d],
                true,
                self.eps,
                &mut query,
            );
            let mut dot = 0f32;
            for j in 0..d {
                dot += query[j] * key_n[s * d + j];
            }
            let g = dot * gate_scale;
            let ss = g.signum() * g.abs().max(1e-6).sqrt();
            let gate = sigmoid(ss);
            for j in 0..d {
                gated[s * d + j] = gate * value[j];
            }
        }
        let mut normed = vec![0f32; h * d];
        for s in 0..h {
            rms_norm_row(
                &gated[s * d..(s + 1) * d],
                &self.norm_conv[s * d..(s + 1) * d],
                true,
                self.eps,
                &mut normed[s * d..(s + 1) * d],
            );
        }
        let ch = h * d;
        let win = self.win;
        for c in 0..ch {
            let cur = normed[c];
            let mut y = self.conv_w[c * self.conv_k + self.conv_k - 1] * cur;
            for j in 0..self.conv_k - 1 {
                let idx = c * win + j * self.dilation;
                y += self.conv_w[c * self.conv_k + j] * self.conv_state[idx];
            }
            if win > 0 {
                let base = c * win;
                for j in 0..win - 1 {
                    self.conv_state[base + j] = self.conv_state[base + j + 1];
                }
                self.conv_state[base + win - 1] = cur;
            }
            streams[c] += gated[c] + silu(y);
        }
        Ok(())
    }

    fn dense_bytes(&self) -> usize {
        self.key_proj.dense_bytes() + self.value_proj.dense_bytes()
    }

    fn pin_hot(&self, backend: &dyn Exl3Backend) -> Result<()> {
        self.key_proj.pin(backend)?;
        self.value_proj.pin(backend)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GatedDeltaNet
// ---------------------------------------------------------------------------

pub struct GdnLayer {
    pub hidden: usize,
    pub nk: usize,
    pub nv: usize,
    pub kd: usize,
    pub vd: usize,
    pub conv_k: usize,
    pub eps: f32,
    pub qkv: LinearW,
    pub z: LinearW,
    pub a: LinearW,
    pub b: LinearW,
    pub out: LinearW,
    /// `[fdim, conv_k]` channel-major taps.
    pub conv_w: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// GatedRMSNorm raw weight (length vd).
    pub norm_w: Vec<f32>,
    /// `[fdim, conv_k-1]` channel-major previous inputs.
    pub conv_state: Vec<f32>,
    /// Per V head `[kd, vd]` fp32 state, `[nv, kd, vd]`.
    pub state: Vec<f32>,
}

impl GdnLayer {
    fn load(store: &Arc<TensorStore>, prefix: &str, cfg: &Qwen4Config) -> Result<Self> {
        let (nk, nv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
        let (kd, vd) = (cfg.linear_key_head_dim, cfg.linear_value_head_dim);
        let conv_k = cfg.linear_conv_kernel_dim;
        let kdim = nk * kd;
        let vdim = nv * vd;
        let fdim = 2 * kdim + vdim;
        let qkv = LinearW::load(store, &format!("{prefix}.in_proj_qkv"))?;
        let z = LinearW::load(store, &format!("{prefix}.in_proj_z"))?;
        let a = LinearW::load(store, &format!("{prefix}.in_proj_a"))?;
        let b = LinearW::load(store, &format!("{prefix}.in_proj_b"))?;
        let out = LinearW::load(store, &format!("{prefix}.out_proj"))?;
        anyhow::ensure!(qkv.dims() == (cfg.hidden_size, fdim), "{prefix}.in_proj_qkv dims {:?} != ({}, {fdim})", qkv.dims(), cfg.hidden_size);
        anyhow::ensure!(z.dims() == (cfg.hidden_size, vdim), "{prefix}.in_proj_z dims {:?} != ({}, {vdim})", z.dims(), cfg.hidden_size);
        anyhow::ensure!(a.dims() == (cfg.hidden_size, nv), "{prefix}.in_proj_a dims {:?} != ({}, {nv})", a.dims(), cfg.hidden_size);
        anyhow::ensure!(b.dims() == (cfg.hidden_size, nv), "{prefix}.in_proj_b dims {:?} != ({}, {nv})", b.dims(), cfg.hidden_size);
        anyhow::ensure!(out.dims() == (vdim, cfg.hidden_size), "{prefix}.out_proj dims {:?} != ({vdim}, {})", out.dims(), cfg.hidden_size);
        let conv_w = load_dense_f32(store, &format!("{prefix}.conv1d.weight"))?;
        anyhow::ensure!(conv_w.len() == fdim * conv_k, "{prefix}.conv1d.weight has {} values, expected {fdim}*{conv_k}", conv_w.len());
        let a_log = load_dense_f32(store, &format!("{prefix}.A_log"))?;
        let dt_bias = load_dense_f32(store, &format!("{prefix}.dt_bias"))?;
        anyhow::ensure!(a_log.len() == nv, "{prefix}.A_log has {} values, expected {nv}", a_log.len());
        anyhow::ensure!(dt_bias.len() == nv, "{prefix}.dt_bias has {} values, expected {nv}", dt_bias.len());
        let norm_w = load_dense_f32(store, &format!("{prefix}.norm.weight"))?;
        anyhow::ensure!(norm_w.len() == vd, "{prefix}.norm.weight has {} values, expected {vd}", norm_w.len());
        Ok(Self {
            hidden: cfg.hidden_size,
            nk,
            nv,
            kd,
            vd,
            conv_k,
            eps: cfg.rms_norm_eps,
            qkv,
            z,
            a,
            b,
            out,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_state: vec![0f32; fdim * conv_k.saturating_sub(1)],
            state: vec![0f32; nv * kd * vd],
        })
    }

    fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.state.fill(0.0);
    }

    fn step(&mut self, backend: &dyn Exl3Backend, x: &[f32]) -> Result<Vec<f32>> {
        let (nk, nv, kd, vd) = (self.nk, self.nv, self.kd, self.vd);
        let kdim = nk * kd;
        let vdim = nv * vd;
        let fdim = 2 * kdim + vdim;
        let qkv = self.qkv.forward(backend, x, 1)?;
        anyhow::ensure!(qkv.len() == fdim, "GDN in_proj_qkv output {} != {fdim}", qkv.len());
        let ck = self.conv_k;
        let mut conv_out = vec![0f32; fdim];
        for c in 0..fdim {
            let cur = qkv[c];
            let mut y = self.conv_w[c * ck + ck - 1] * cur;
            if ck > 1 {
                let base = c * (ck - 1);
                for j in 0..ck - 1 {
                    y += self.conv_w[c * ck + j] * self.conv_state[base + j];
                }
                for j in 0..ck - 2 {
                    self.conv_state[base + j] = self.conv_state[base + j + 1];
                }
                self.conv_state[base + ck - 2] = cur;
            }
            conv_out[c] = silu(y);
        }
        let z = self.z.forward(backend, x, 1)?;
        let a = self.a.forward(backend, x, 1)?;
        let b = self.b.forward(backend, x, 1)?;
        anyhow::ensure!(z.len() == vdim, "GDN in_proj_z output {} != {vdim}", z.len());
        anyhow::ensure!(a.len() == nv && b.len() == nv, "GDN a/b outputs {} / {} != {nv}", a.len(), b.len());

        let q = &conv_out[..kdim];
        let k = &conv_out[kdim..2 * kdim];
        let v = &conv_out[2 * kdim..];

        let l2norm_heads = |src: &[f32], heads: usize, dim: usize| -> Vec<f32> {
            let mut out = vec![0f32; heads * dim];
            for h in 0..heads {
                let s = &src[h * dim..(h + 1) * dim];
                let ss = s.iter().map(|x| x * x).sum::<f32>();
                let inv = 1.0 / (ss + 1e-6).sqrt();
                for i in 0..dim {
                    out[h * dim + i] = s[i] * inv;
                }
            }
            out
        };
        let qn = l2norm_heads(q, nk, kd);
        let kn = l2norm_heads(k, nk, kd);
        let group = nv / nk;
        let scale = 1.0 / (kd as f32).sqrt();
        let mut out = vec![0f32; vdim];
        for vh in 0..nv {
            let kh = vh / group;
            let g_log = -softplus(a[vh] + self.dt_bias[vh]) * self.a_log[vh].exp();
            let decay = g_log.exp();
            let beta = sigmoid(b[vh]);
            let k_h = &kn[kh * kd..(kh + 1) * kd];
            let q_h = &qn[kh * kd..(kh + 1) * kd];
            let v_h = &v[vh * vd..(vh + 1) * vd];
            let s = &mut self.state[vh * kd * vd..(vh + 1) * kd * vd];
            let mut kv_mem = vec![0f32; vd];
            for i in 0..kd {
                let ki = k_h[i];
                let row = &s[i * vd..(i + 1) * vd];
                for j in 0..vd {
                    kv_mem[j] += row[j] * ki;
                }
            }
            let mut v_t = vec![0f32; vd];
            for j in 0..vd {
                v_t[j] = v_h[j] - kv_mem[j] * decay;
            }
            for i in 0..kd {
                let ki = k_h[i];
                let row = &mut s[i * vd..(i + 1) * vd];
                for j in 0..vd {
                    row[j] = row[j] * decay + beta * ki * v_t[j];
                }
            }
            let o = &mut out[vh * vd..(vh + 1) * vd];
            for i in 0..kd {
                let qi = q_h[i] * scale;
                let row = &s[i * vd..(i + 1) * vd];
                for j in 0..vd {
                    o[j] += row[j] * qi;
                }
            }
        }
        // GatedRMSNorm: fp32 norm, raw weight, sigmoid gate.
        let mut normed = vec![0f32; vdim];
        for vh in 0..nv {
            let x = &out[vh * vd..(vh + 1) * vd];
            let ms = x.iter().map(|v| v * v).sum::<f32>() / vd as f32;
            let inv = 1.0 / (ms + self.eps).sqrt();
            for j in 0..vd {
                let zj = z[vh * vd + j];
                let gate = if self.output_gate_is_sigmoid() { sigmoid(zj) } else { silu(zj) };
                normed[vh * vd + j] = x[j] * inv * self.norm_w[j] * gate;
            }
        }
        let _ = self.hidden;
        self.out.forward(backend, &normed, 1)
    }

    fn output_gate_is_sigmoid(&self) -> bool {
        // Qwen4 sets output_gate_type="sigmoid"; the runtime only implements sigmoid for this checkpoint family.
        true
    }

    fn dense_bytes(&self) -> usize {
        self.qkv.dense_bytes()
            + self.z.dense_bytes()
            + self.a.dense_bytes()
            + self.b.dense_bytes()
            + self.out.dense_bytes()
    }

    fn pin_hot(&self, backend: &dyn Exl3Backend) -> Result<()> {
        self.qkv.pin(backend)?;
        self.z.pin(backend)?;
        self.a.pin(backend)?;
        self.b.pin(backend)?;
        self.out.pin(backend)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// QSA full attention with KVarN-backed KV cache
// ---------------------------------------------------------------------------

pub struct FullAttnLayer {
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_idx_heads: usize,
    pub idx_head_dim: usize,
    pub cr: usize,
    pub block_topk: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub max_ctx: usize,
    pub q_proj: LinearW,
    pub k_proj: LinearW,
    pub v_proj: LinearW,
    pub o_proj: LinearW,
    pub idx_qk_proj: LinearW,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub idx_q_norm: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
    pub pool: TilePool,
    pub spec: KvarnSpec,
    pub handle: Option<PrefixHandle>,
    pub sealed_groups: usize,
    /// Token-major K/V for the current incomplete group: `[tokens, n_kv*head_dim]`.
    pub stage_k: Vec<f32>,
    pub stage_v: Vec<f32>,
    /// Indexer raw keys `[tokens, idx_head_dim]`.
    pub raw_k: Vec<f32>,
    /// Pooled complete-block indexer keys `[blocks, idx_head_dim]`.
    pub pooled: Vec<f32>,
}

impl FullAttnLayer {
    fn load(
        store: &Arc<TensorStore>,
        prefix: &str,
        cfg: &Qwen4Config,
        max_tiles: usize,
        spec: KvarnSpec,
    ) -> Result<Self> {
        let (n_heads, n_kv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let q_proj = LinearW::load(store, &format!("{prefix}.q_proj"))?;
        let k_proj = LinearW::load(store, &format!("{prefix}.k_proj"))?;
        let v_proj = LinearW::load(store, &format!("{prefix}.v_proj"))?;
        let o_proj = LinearW::load(store, &format!("{prefix}.o_proj"))?;
        let idx_qk_proj = LinearW::load(store, &format!("{prefix}.indexer.index_qk_proj"))?;
        let qn = n_heads * 2 * hd;
        let kvn = n_kv * hd;
        anyhow::ensure!(q_proj.dims() == (cfg.hidden_size, qn), "{prefix}.q_proj dims {:?} != ({}, {qn})", q_proj.dims(), cfg.hidden_size);
        anyhow::ensure!(k_proj.dims() == (cfg.hidden_size, kvn), "{prefix}.k_proj dims {:?} != ({}, {kvn})", k_proj.dims(), cfg.hidden_size);
        anyhow::ensure!(v_proj.dims() == (cfg.hidden_size, kvn), "{prefix}.v_proj dims {:?} != ({}, {kvn})", v_proj.dims(), cfg.hidden_size);
        anyhow::ensure!(o_proj.dims() == (n_heads * hd, cfg.hidden_size), "{prefix}.o_proj dims {:?} != ({}, {})", o_proj.dims(), n_heads * hd, cfg.hidden_size);
        let idx_n = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        anyhow::ensure!(idx_qk_proj.dims() == (cfg.hidden_size, idx_n), "{prefix}.indexer.index_qk_proj dims {:?} != ({}, {idx_n})", idx_qk_proj.dims(), cfg.hidden_size);
        let q_norm = load_dense_f32(store, &format!("{prefix}.q_norm.weight"))?;
        let k_norm = load_dense_f32(store, &format!("{prefix}.k_norm.weight"))?;
        anyhow::ensure!(q_norm.len() == hd, "{prefix}.q_norm.weight has {} values, expected {hd}", q_norm.len());
        anyhow::ensure!(k_norm.len() == hd, "{prefix}.k_norm.weight has {} values, expected {hd}", k_norm.len());
        let idx_q_norm = load_dense_f32(store, &format!("{prefix}.indexer.q_layernorm.weight"))?;
        let idx_k_norm = load_dense_f32(store, &format!("{prefix}.indexer.k_layernorm.weight"))?;
        anyhow::ensure!(idx_q_norm.len() == cfg.indexer_head_dim, "{prefix}.indexer.q_layernorm.weight has {} values, expected {}", idx_q_norm.len(), cfg.indexer_head_dim);
        anyhow::ensure!(idx_k_norm.len() == cfg.indexer_head_dim, "{prefix}.indexer.k_layernorm.weight has {} values, expected {}", idx_k_norm.len(), cfg.indexer_head_dim);
        let kv_dim = n_kv * hd;
        let mut pool = TilePool::new(spec, kv_dim, max_tiles)
            .with_context(|| format!("{prefix}: KVarN pool head_dim {kv_dim} spec {}", spec.name))?;
        pool.set_rotate(false);
        let rope_dim = ((hd as f32) * cfg.partial_rotary_factor) as usize;
        let block_topk = cfg.indexer_budget / cfg.indexer_compress_ratio;
        Ok(Self {
            hidden: cfg.hidden_size,
            n_heads,
            n_kv,
            head_dim: hd,
            n_idx_heads: cfg.indexer_n_heads,
            idx_head_dim: cfg.indexer_head_dim,
            cr: cfg.indexer_compress_ratio,
            block_topk,
            eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_dim,
            max_ctx: cfg.max_position_embeddings,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            idx_qk_proj,
            q_norm,
            k_norm,
            idx_q_norm,
            idx_k_norm,
            pool,
            spec,
            handle: None,
            sealed_groups: 0,
            stage_k: Vec::new(),
            stage_v: Vec::new(),
            raw_k: Vec::new(),
            pooled: Vec::new(),
        })
    }

    fn reset(&mut self) {
        if let Some(h) = self.handle.take() {
            self.pool.abort_release(h);
        }
        self.sealed_groups = 0;
        self.stage_k.clear();
        self.stage_v.clear();
        self.raw_k.clear();
        self.pooled.clear();
    }

    fn kv_stride(&self) -> usize {
        self.n_kv * self.head_dim
    }

    fn dequant_tile(&self, tile_idx: usize, group: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let tile_id = *self
            .handle
            .as_ref()
            .and_then(|h| h.tiles().get(tile_idx))
            .ok_or_else(|| anyhow!("full attention: sealed tile {tile_idx} has no pool handle"))?;
        let k_flat = self.pool.dequant_side(tile_id, false)?;
        let v_flat = self.pool.dequant_side(tile_id, true)?;
        let kv_dim = self.kv_stride();
        let (rd, slices) = self
            .spec
            .geometry_for(kv_dim)
            .ok_or_else(|| anyhow!("unsupported KVarN head_dim {kv_dim}"))?;
        let slices_per_head = self.head_dim / rd;
        let mut k_tok = vec![0f32; group * kv_dim];
        let mut v_tok = vec![0f32; group * kv_dim];
        for s in 0..slices {
            let kvh = s / slices_per_head;
            let seg = s % slices_per_head;
            let base = s * rd * group;
            for f in 0..rd {
                let dim = kvh * self.head_dim + seg * rd + f;
                for t in 0..group {
                    k_tok[t * kv_dim + dim] = k_flat[base + f * group + t];
                    v_tok[t * kv_dim + dim] = v_flat[base + t * rd + f];
                }
            }
        }
        Ok((k_tok, v_tok))
    }

    fn step(
        &mut self,
        backend: &dyn Exl3Backend,
        x: &[f32],
        pos: usize,
        tokens: &[u32],
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>> {
        if cancel.cancelled() {
            return Err(crate::serve::cancelled(cancel, Boundary::Token));
        }
        let (nh, nkv, hd) = (self.n_heads, self.n_kv, self.head_dim);
        let kv_dim = self.kv_stride();
        let q_out = self.q_proj.forward(backend, x, 1)?;
        let k_out = self.k_proj.forward(backend, x, 1)?;
        let v_out = self.v_proj.forward(backend, x, 1)?;
        let idx_qk = self.idx_qk_proj.forward(backend, x, 1)?;

        // ---- indexer ----
        let idim = self.idx_head_dim;
        let iq_len = self.n_idx_heads * idim;
        anyhow::ensure!(idx_qk.len() == iq_len + idim, "indexer index_qk_proj output {} != {}", idx_qk.len(), iq_len + idim);
        let mut iq = vec![0f32; iq_len];
        for h in 0..self.n_idx_heads {
            rms_norm_row(
                &idx_qk[h * idim..(h + 1) * idim],
                &self.idx_q_norm,
                true,
                self.eps,
                &mut iq[h * idim..(h + 1) * idim],
            );
            apply_rope(&mut iq[h * idim..(h + 1) * idim], pos, self.rope_dim.min(idim), self.rope_theta);
        }
        let raw_k = &idx_qk[iq_len..iq_len + idim];
        self.raw_k.extend_from_slice(raw_k);
        if self.raw_k.len() % idim != 0 {
            bail!("indexer raw_k history not a whole number of tokens");
        }
        let total_tokens = self.raw_k.len() / idim;
        if total_tokens % self.cr == 0 {
            let start = (total_tokens - self.cr) * idim;
            let mut pooled = vec![0f32; idim];
            for t in 0..self.cr {
                let r = &self.raw_k[start + t * idim..start + (t + 1) * idim];
                for j in 0..idim {
                    pooled[j] += r[j];
                }
            }
            for v in pooled.iter_mut() {
                *v = round_f16(*v / self.cr as f32);
            }
            // rope position is block start = block_idx * cr = (total_tokens - cr)
            let block_start = total_tokens - self.cr;
            let mut normed = vec![0f32; idim];
            rms_norm_row(&pooled, &self.idx_k_norm, true, self.eps, &mut normed);
            apply_rope(&mut normed, block_start, self.rope_dim.min(idim), self.rope_theta);
            self.pooled.extend_from_slice(&normed);
        }
        let n_blocks = self.pooled.len() / idim;
        let visible_blocks = (pos + 1) / self.cr;
        anyhow::ensure!(n_blocks == visible_blocks, "indexer pooled blocks {n_blocks} != visible {visible_blocks}");

        // ---- QSA block selection ----
        let selected_pos = select_qsa_positions(
            &iq,
            &self.pooled,
            self.n_idx_heads,
            idim,
            self.block_topk,
            self.cr,
            pos,
            total_tokens,
        );

        // ---- main attention projections ----
        anyhow::ensure!(q_out.len() == nh * 2 * hd, "q_proj output {} != {}", q_out.len(), nh * 2 * hd);
        anyhow::ensure!(k_out.len() == kv_dim && v_out.len() == kv_dim, "k/v proj outputs {} / {} != {kv_dim}", k_out.len(), v_out.len());
        let mut q_heads = vec![0f32; nh * hd];
        let mut gates = vec![0f32; nh * hd];
        for h in 0..nh {
            let base = h * 2 * hd;
            rms_norm_row(&q_out[base..base + hd], &self.q_norm, true, self.eps, &mut q_heads[h * hd..(h + 1) * hd]);
            apply_rope(&mut q_heads[h * hd..(h + 1) * hd], pos, self.rope_dim, self.rope_theta);
            for j in 0..hd {
                gates[h * hd + j] = sigmoid(q_out[base + hd + j]);
            }
        }
        let mut k_heads = vec![0f32; kv_dim];
        for h in 0..nkv {
            rms_norm_row(&k_out[h * hd..(h + 1) * hd], &self.k_norm, true, self.eps, &mut k_heads[h * hd..(h + 1) * hd]);
            apply_rope(&mut k_heads[h * hd..(h + 1) * hd], pos, self.rope_dim, self.rope_theta);
        }
        self.stage_k.extend_from_slice(&k_heads);
        self.stage_v.extend_from_slice(&v_out);

        // ---- gather KV for selected positions ----
        let group = self.spec.group;
        let sealed_tokens = self.sealed_groups * group;
        let stage_tokens = self.stage_k.len() / kv_dim;
        anyhow::ensure!(stage_tokens == pos + 1 - sealed_tokens, "KV stage has {stage_tokens} tokens, expected {}", pos + 1 - sealed_tokens);
        let mut needed_tiles: Vec<usize> = Vec::new();
        for &p in &selected_pos {
            if p < sealed_tokens {
                let ti = p / group;
                if !needed_tiles.contains(&ti) {
                    needed_tiles.push(ti);
                }
            }
        }
        let mut tile_cache: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(needed_tiles.len());
        for ti in needed_tiles {
            let (k, v) = self.dequant_tile(ti, group)?;
            tile_cache.push((ti, k, v));
        }
        // ---- attention ----
        let scale = 1.0 / (hd as f32).sqrt();
        let group_q = nh / nkv;
        let mut attn_out = vec![0f32; nh * hd];
        let mut scores = vec![0f32; selected_pos.len()];
        for h in 0..nh {
            let kvh = h / group_q;
            let qh = &q_heads[h * hd..(h + 1) * hd];
            for (i, &p) in selected_pos.iter().enumerate() {
                let (k_tok, _) = kv_at(p, sealed_tokens, group, kv_dim, &tile_cache, &self.stage_k, &self.stage_v)?;
                let kh = &k_tok[kvh * hd..(kvh + 1) * hd];
                let mut s = 0f32;
                for j in 0..hd {
                    s += qh[j] * kh[j];
                }
                scores[i] = s * scale;
            }
            softmax_in_place(&mut scores);
            let o = &mut attn_out[h * hd..(h + 1) * hd];
            for (i, &p) in selected_pos.iter().enumerate() {
                let (_, v_tok) = kv_at(p, sealed_tokens, group, kv_dim, &tile_cache, &self.stage_k, &self.stage_v)?;
                let vh = &v_tok[kvh * hd..(kvh + 1) * hd];
                let w = scores[i];
                for j in 0..hd {
                    o[j] += w * vh[j];
                }
            }
            for j in 0..hd {
                o[j] *= gates[h * hd + j];
            }
        }
        let y = self.o_proj.forward(backend, &attn_out, 1)?;

        // ---- seal a completed group into KVarN ----
        if (pos + 1) % group == 0 {
            let old = self.handle.take();
            let acquired = self.pool.acquire_cancellable(tokens, cancel);
            let new = match acquired {
                Ok(Some(h)) => h,
                Ok(None) => {
                    if let Some(old) = old {
                        self.pool.abort_release(old);
                    }
                    return Err(crate::serve::cancelled(cancel, Boundary::Token));
                }
                Err(e) => {
                    if let Some(old) = old {
                        self.pool.abort_release(old);
                    }
                    return Err(e);
                }
            };
            let new_tiles: Vec<u32> = new.tiles()[self.sealed_groups..].to_vec();
            if new_tiles.len() != 1 {
                if let Some(old) = old {
                    self.pool.abort_release(old);
                }
                self.pool.abort_release(new);
                bail!("KVarN: expected 1 new tile for group {}, got {}", self.sealed_groups, new_tiles.len());
            }
            let tile = new_tiles[0];
            let (rd, slices) = self
                .spec
                .geometry_for(kv_dim)
                .ok_or_else(|| anyhow!("unsupported KVarN head_dim {kv_dim}"))?;
            let slices_per_head = self.head_dim / rd;
            let mut k_tile = vec![0f32; slices * rd * group];
            let mut v_tile = vec![0f32; slices * rd * group];
            anyhow::ensure!(self.stage_k.len() == group * kv_dim, "KV stage size {} != group {group}*{kv_dim}", self.stage_k.len());
            for s in 0..slices {
                let kvh = s / slices_per_head;
                let seg = s % slices_per_head;
                let base = s * rd * group;
                for f in 0..rd {
                    let dim = kvh * hd + seg * rd + f;
                    for t in 0..group {
                        k_tile[base + f * group + t] = self.stage_k[t * kv_dim + dim];
                        v_tile[base + t * rd + f] = self.stage_v[t * kv_dim + dim];
                    }
                }
            }
            let sealed = self.pool.seal(tile, &k_tile, &v_tile);
            if let Err(e) = sealed {
                if let Some(old) = old {
                    self.pool.abort_release(old);
                }
                self.pool.abort_release(new);
                return Err(e);
            }
            if let Some(old) = old {
                self.pool.finish(old, cancel);
            }
            self.handle = Some(new);
            self.sealed_groups += 1;
            self.stage_k.clear();
            self.stage_v.clear();
        }
        Ok(y)
    }

    fn dense_bytes(&self) -> usize {
        self.q_proj.dense_bytes()
            + self.k_proj.dense_bytes()
            + self.v_proj.dense_bytes()
            + self.o_proj.dense_bytes()
            + self.idx_qk_proj.dense_bytes()
    }

    fn pin_hot(&self, backend: &dyn Exl3Backend) -> Result<()> {
        self.q_proj.pin(backend)?;
        self.k_proj.pin(backend)?;
        self.v_proj.pin(backend)?;
        self.o_proj.pin(backend)?;
        self.idx_qk_proj.pin(backend)?;
        Ok(())
    }
}

fn kv_at<'a>(
    p: usize,
    sealed_tokens: usize,
    group: usize,
    kv_dim: usize,
    cache: &'a [(usize, Vec<f32>, Vec<f32>)],
    stage_k: &'a [f32],
    stage_v: &'a [f32],
) -> Result<(&'a [f32], &'a [f32])> {
    if p < sealed_tokens {
        let ti = p / group;
        let t = p % group;
        let c = cache
            .iter()
            .find(|(i, _, _)| *i == ti)
            .ok_or_else(|| anyhow!("KV tile {ti} was not loaded"))?;
        Ok((&c.1[t * kv_dim..(t + 1) * kv_dim], &c.2[t * kv_dim..(t + 1) * kv_dim]))
    } else {
        let t = p - sealed_tokens;
        Ok((&stage_k[t * kv_dim..(t + 1) * kv_dim], &stage_v[t * kv_dim..(t + 1) * kv_dim]))
    }
}

/// QSA token selection: complete visible blocks scored by `sum_heads relu(q·k) / sqrt(head_dim)`, top
/// `block_topk` (all when fewer are visible), plus the incomplete tail block; positions ascending.
pub fn select_qsa_positions(
    iq: &[f32],
    pooled: &[f32],
    n_heads: usize,
    head_dim: usize,
    block_topk: usize,
    cr: usize,
    pos: usize,
    total_tokens: usize,
) -> Vec<usize> {
    let n_blocks = pooled.len() / head_dim;
    let visible = ((pos + 1) / cr).min(n_blocks);
    let mut order: Vec<usize> = (0..visible).collect();
    if visible > block_topk && block_topk > 0 {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut scores = vec![0f32; visible];
        for b in 0..visible {
            let kb = &pooled[b * head_dim..(b + 1) * head_dim];
            let mut s = 0f32;
            for h in 0..n_heads {
                let qh = &iq[h * head_dim..(h + 1) * head_dim];
                let mut dot = 0f32;
                for j in 0..head_dim {
                    dot += qh[j] * kb[j];
                }
                s += dot.max(0.0);
            }
            scores[b] = s * scale;
        }
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        order.truncate(block_topk);
        order.sort_unstable();
    }
    let mut out = Vec::with_capacity(order.len() * cr + cr);
    for b in order {
        for t in 0..cr {
            out.push(b * cr + t);
        }
    }
    let tail_start = visible * cr;
    for p in tail_start..=pos.min(total_tokens.saturating_sub(1)) {
        out.push(p);
    }
    out
}

// ---------------------------------------------------------------------------
// MoE block
// ---------------------------------------------------------------------------

pub struct Expert {
    pub gate: LinearW,
    pub up: LinearW,
    pub down: LinearW,
}

impl Expert {
    fn dense_bytes(&self) -> usize {
        self.gate.dense_bytes() + self.up.dense_bytes() + self.down.dense_bytes()
    }

    fn pin_hot(&self, backend: &dyn Exl3Backend) -> Result<()> {
        self.gate.pin(backend)?;
        self.up.pin(backend)?;
        self.down.pin(backend)?;
        Ok(())
    }

    /// Pin a routed expert's gate/up/down, attempting all three even after a refusal; `true` only when every
    /// module was admitted (or already pinned).
    fn pin_routed(&self, backend: &dyn Exl3Backend) -> Result<bool> {
        let gate = self.gate.pin(backend)?;
        let up = self.up.pin(backend)?;
        let down = self.down.pin(backend)?;
        Ok(gate && up && down)
    }

    /// Prefetch gate/up/down, attempting all three even when one fails; the first error is returned for the
    /// caller to log (prefetching is best-effort and must not fail a token).
    fn prefetch(&self, backend: &dyn Exl3Backend) -> Result<()> {
        let mut failed = None;
        for linear in [&self.gate, &self.up, &self.down] {
            if let Err(e) = linear.prefetch(backend) {
                failed.get_or_insert(e);
            }
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// MoE SwiGLU forward (`down(silu(gate(x)) * up(x))`). All-EXL3 experts take the backend's fused path;
/// dense/synthetic/mixed experts run the three linears and apply the activation in f32.
fn swiglu_forward(
    backend: &dyn Exl3Backend,
    gate: &LinearW,
    up: &LinearW,
    down: &LinearW,
    x: &[f32],
) -> Result<Vec<f32>> {
    if let (LinearW::Exl3(g), LinearW::Exl3(u), LinearW::Exl3(d)) = (gate, up, down) {
        anyhow::ensure!(
            g.k == x.len() && u.k == x.len(),
            "MoE expert gate/up inputs {} / {} != x {}",
            g.k, u.k, x.len()
        );
        anyhow::ensure!(g.n == u.n, "MoE expert gate/up outputs {} / {} differ", g.n, u.n);
        anyhow::ensure!(
            d.k == g.n,
            "MoE expert down input {} != gate/up output {}",
            d.k, g.n
        );
        return backend.forward_swiglu(g, u, d, x);
    }
    let g = gate.forward(backend, x, 1)?;
    let u = up.forward(backend, x, 1)?;
    anyhow::ensure!(g.len() == u.len(), "MoE expert gate/up outputs {} / {} differ", g.len(), u.len());
    let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
    down.forward(backend, &act, 1)
}

pub struct MoeLayer {
    pub hidden: usize,
    pub inter: usize,
    pub n_experts: usize,
    pub topk: usize,
    pub routed_scaling: f32,
    pub norm_topk: bool,
    pub gate: LinearW,
    pub shared_gate: LinearW,
    pub experts: Vec<Expert>,
    pub shared: Expert,
    /// Cumulative routed-expert selections observed across every forward (prefill and decode). Sequence resets
    /// (`Exl3Qwen4::reset`) intentionally keep this history so persistent placement can use it; only routed
    /// experts are counted, never the shared expert.
    pub routed_counts: Vec<u64>,
    /// Routed-expert indices selected by the most recent forward, in top-k order. Used to prefetch the next
    /// token's likely experts at the start of each layer; a failed forward leaves the last completed routing.
    pub last_routed: Vec<usize>,
}

impl MoeLayer {
    fn load(store: &Arc<TensorStore>, prefix: &str, cfg: &Qwen4Config) -> Result<Self> {
        let gate = LinearW::load(store, &format!("{prefix}.gate"))?;
        let shared_gate = LinearW::load(store, &format!("{prefix}.shared_expert_gate"))?;
        anyhow::ensure!(gate.dims() == (cfg.hidden_size, cfg.num_experts), "{prefix}.gate dims {:?} != ({}, {})", gate.dims(), cfg.hidden_size, cfg.num_experts);
        anyhow::ensure!(shared_gate.dims() == (cfg.hidden_size, 1), "{prefix}.shared_expert_gate dims {:?} != ({}, 1)", shared_gate.dims(), cfg.hidden_size);
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            let ep = format!("{prefix}.experts.{e}");
            experts.push(Expert {
                gate: LinearW::load(store, &format!("{ep}.gate_proj"))?,
                up: LinearW::load(store, &format!("{ep}.up_proj"))?,
                down: LinearW::load(store, &format!("{ep}.down_proj"))?,
            });
        }
        let sp = format!("{prefix}.shared_expert");
        let shared = Expert {
            gate: LinearW::load(store, &format!("{sp}.gate_proj"))?,
            up: LinearW::load(store, &format!("{sp}.up_proj"))?,
            down: LinearW::load(store, &format!("{sp}.down_proj"))?,
        };
        Ok(Self {
            hidden: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            n_experts: cfg.num_experts,
            topk: cfg.num_experts_per_tok,
            routed_scaling: cfg.routed_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
            gate,
            shared_gate,
            experts,
            shared,
            routed_counts: vec![0; cfg.num_experts],
            last_routed: Vec::new(),
        })
    }

    fn swiglu(&self, backend: &dyn Exl3Backend, ex: &Expert, x: &[f32]) -> Result<Vec<f32>> {
        swiglu_forward(backend, &ex.gate, &ex.up, &ex.down, x)
    }

    fn forward(&mut self, backend: &dyn Exl3Backend, x: &[f32]) -> Result<Vec<f32>> {
        let logits = self.gate.forward(backend, x, 1)?;
        anyhow::ensure!(logits.len() == self.n_experts, "MoE router output {} != {}", logits.len(), self.n_experts);
        let (idx, weights) = route_topk(&logits, self.topk, self.norm_topk, self.routed_scaling);
        self.last_routed = idx.clone();
        for &e in &idx {
            self.routed_counts[e] = self.routed_counts[e].saturating_add(1);
        }
        let mut y = vec![0f32; self.hidden];
        for (e, w) in idx.iter().zip(weights.iter()) {
            let d = self.swiglu(backend, &self.experts[*e], x)?;
            anyhow::ensure!(d.len() == self.hidden, "MoE expert down output {} != {}", d.len(), self.hidden);
            for j in 0..self.hidden {
                y[j] += w * d[j];
            }
        }
        let sg = self.shared_gate.forward(backend, x, 1)?;
        anyhow::ensure!(!sg.is_empty(), "shared_expert_gate returned no values");
        let s = sigmoid(sg[0]);
        let d = self.swiglu(backend, &self.shared, x)?;
        anyhow::ensure!(d.len() == self.hidden, "shared expert down output {} != {}", d.len(), self.hidden);
        for j in 0..self.hidden {
            y[j] += s * d[j];
        }
        Ok(y)
    }

    /// Routed expert indices ordered by observed routing count (descending), ties broken by lower expert index;
    /// experts with zero observed selections are omitted. Deterministic for a given count vector.
    pub fn ranked_experts(&self) -> Vec<usize> {
        let mut ranked: Vec<usize> = (0..self.routed_counts.len())
            .filter(|&e| self.routed_counts[e] > 0)
            .collect();
        ranked.sort_by(|&a, &b| self.routed_counts[b].cmp(&self.routed_counts[a]).then(a.cmp(&b)));
        ranked
    }

    fn dense_bytes(&self) -> usize {
        self.gate.dense_bytes()
            + self.shared_gate.dense_bytes()
            + self.shared.dense_bytes()
            + self.experts.iter().map(Expert::dense_bytes).sum::<usize>()
    }

    /// Pin the router, shared-expert gate and shared expert. Routed experts stay on the device LRU.
    fn pin_hot(&self, backend: &dyn Exl3Backend) -> Result<()> {
        self.gate.pin(backend)?;
        self.shared_gate.pin(backend)?;
        self.shared.pin_hot(backend)?;
        Ok(())
    }

    /// Prefetch the routed experts of the previous token (in `last_routed` order), attempting every expert and
    /// returning the first error for the caller to log.
    fn prefetch(&self, backend: &dyn Exl3Backend) -> Result<()> {
        let mut failed = None;
        for &e in &self.last_routed {
            let Some(expert) = self.experts.get(e) else { continue };
            if let Err(err) = expert.prefetch(backend) {
                failed.get_or_insert(err);
            }
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Router: fp32 softmax over all experts, top-k, renormalize selected logits (when configured), scale.
pub fn route_topk(logits: &[f32], topk: usize, norm_topk: bool, routed_scaling: f32) -> (Vec<usize>, Vec<f32>) {
    let mut probs = logits.to_vec();
    softmax_in_place(&mut probs);
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(topk.min(idx.len()));
    let mut w: Vec<f32> = idx.iter().map(|&i| probs[i]).collect();
    if norm_topk {
        let s: f32 = w.iter().sum();
        for v in w.iter_mut() {
            *v /= s + 1e-20;
        }
    }
    for v in w.iter_mut() {
        *v *= routed_scaling;
    }
    (idx, w)
}

/// Order routed-expert placement candidates `(count, layer_idx, expert_idx)` by observed count descending, then
/// layer and expert index ascending so ties are deterministic.
fn placement_order(mut items: Vec<(u64, usize, usize)>) -> Vec<(u64, usize, usize)> {
    items.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    items
}

// ---------------------------------------------------------------------------
// Token embedding
// ---------------------------------------------------------------------------

enum TokenEmbed {
    Ring { model: Exl3Model, meta: TokenEmbedding },
    Dense { vocab: usize, hidden: usize, w: Vec<f32> },
}

impl TokenEmbed {
    fn lookup(&self, id: u32) -> Result<Vec<f32>> {
        match self {
            TokenEmbed::Ring { model, meta } => {
                let id = id as usize;
                if id >= meta.vocab_size {
                    bail!("token id {id} out of range [0, {})", meta.vocab_size);
                }
                model.token_embedding_lookup(&[id])
            }
            TokenEmbed::Dense { vocab, hidden, w } => {
                let id = id as usize;
                if id >= *vocab {
                    bail!("token id {id} out of range [0, {vocab})");
                }
                Ok(w[id * hidden..(id + 1) * hidden].to_vec())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Model + session state
// ---------------------------------------------------------------------------

pub enum Block {
    Linear { attn_hc: GatedResidual, mlp_hc: GatedResidual, gdn: GdnLayer, moe: MoeLayer },
    Full { attn_hc: GatedResidual, mlp_hc: GatedResidual, attn: FullAttnLayer, moe: MoeLayer },
}

impl Block {
    /// Prefetch this block's routed MoE experts (the only per-token cold EXL3 modules); attention/GDN are hot.
    fn prefetch(&self, backend: &dyn Exl3Backend) -> Result<()> {
        match self {
            Block::Linear { moe, .. } | Block::Full { moe, .. } => moe.prefetch(backend),
        }
    }
}

pub struct Exl3Qwen4 {
    pub cfg: Qwen4Config,
    pub root: PathBuf,
    pub store: Arc<TensorStore>,
    backend: Box<dyn Exl3Backend>,
    pub backend_name: String,
    embed: TokenEmbed,
    ple: Vec<Option<PleLayer>>,
    layers: Vec<Block>,
    final_mixer: GatedResidual,
    lm_head: LinearW,
    tokens: Vec<u32>,
}

fn open_model_wrapper(root: &Path, store: &Arc<TensorStore>) -> Result<Exl3Model> {
    let manifest = Exl3Manifest::open(root).unwrap_or_else(|_| {
        Exl3Manifest::from_value(serde_json::json!({"quant_method": "exl3"}), None)
            .expect("minimal EXL3 manifest is valid")
    });
    let mut token_embedding: Option<TokenEmbedding> = None;
    for name in store.names() {
        if store.is_ngram_tensor(name) {
            continue;
        }
        if let Some(key) = name.strip_suffix(".trellis") {
            if store.info(name).is_some_and(|i| i.shape.len() == 2) {
                token_embedding = Some(inspect_token_embedding(store, key)?);
            }
        }
    }
    Ok(Exl3Model {
        root: root.to_path_buf(),
        manifest,
        store: store.clone(),
        linear_keys: Vec::new(),
        codebooks_used: HashSet::new(),
        token_embedding,
    })
}

fn make_backend(
    kind: Exl3BackendKind,
    gpu: Option<Arc<crate::cuda::Gpu>>,
) -> Result<Box<dyn Exl3Backend + 'static>> {
    match kind {
        Exl3BackendKind::Cpu => Ok(Box::new(CpuExl3Backend)),
        Exl3BackendKind::Cuda => {
            let gpu = gpu.ok_or_else(|| anyhow!("CUDA backend requested for EXL3 but no GPU handle was provided"))?;
            let b = crate::cuda::Exl3CudaBackend::new_owned(gpu)
                .map_err(|e| anyhow!("CUDA EXL3 backend unavailable: {e:#}"))?;
            Ok(Box::new(b))
        }
        Exl3BackendKind::Auto => match gpu {
            Some(gpu) => match crate::cuda::Exl3CudaBackend::new_owned(gpu) {
                Ok(b) => Ok(Box::new(b)),
                Err(e) => {
                    crate::detail!("EXL3 CUDA unavailable, falling back to CPU: {e:#}");
                    Ok(Box::new(CpuExl3Backend))
                }
            },
            None => Ok(Box::new(CpuExl3Backend)),
        },
    }
}

fn default_kvarn_spec() -> KvarnSpec {
    let name = std::env::var("STRATA_EXL3_KVARN").unwrap_or_else(|_| "kvarn4v2".to_string());
    spec::parse(&name).unwrap_or_else(|| spec::parse("kvarn4v2").expect("kvarn4v2 preset"))
}

impl Exl3Qwen4 {
    /// Open the text-only Qwen4 runtime from an EXL3 checkpoint directory.
    pub fn open(
        root: impl AsRef<Path>,
        kind: Exl3BackendKind,
        gpu: Option<Arc<crate::cuda::Gpu>>,
    ) -> Result<Self> {
        let root = root.as_ref();
        let cfg = probe(root)?;
        let store = Arc::new(
            TensorStore::open(root).with_context(|| format!("opening EXL3 shards in {}", root.display()))?,
        );
        let model = open_model_wrapper(root, &store)?;
        let backend = make_backend(kind, gpu)?;
        let backend_name = backend.name().to_string();

        let ngram = if cfg.ple_layer_ids.is_empty() {
            None
        } else {
            let t = model
                .ngram_table()?
                .ok_or_else(|| anyhow!("Qwen4 checkpoint has ple_layer_ids but no ngram_embedding sidecar"))?;
            Some(t)
        };

        // token embedding: ring-codec table or dense `.weight` fallback
        let embed_key = "model.language_model.embed_tokens";
        let embed = if store.contains(&format!("{embed_key}.trellis")) {
            let meta = model
                .token_embedding
                .clone()
                .ok_or_else(|| anyhow!("checkpoint has {embed_key}.trellis but no token embedding metadata"))?;
            TokenEmbed::Ring { model, meta }
        } else {
            let w = load_dense_f32(&store, &format!("{embed_key}.weight"))?;
            anyhow::ensure!(w.len() == cfg.vocab_size * cfg.hidden_size, "{embed_key}.weight has {} values, expected {}*{}", w.len(), cfg.vocab_size, cfg.hidden_size);
            TokenEmbed::Dense { vocab: cfg.vocab_size, hidden: cfg.hidden_size, w }
        };

        let kv_spec = default_kvarn_spec();
        let group = kv_spec.group.max(1);
        let max_ctx = cfg.max_position_embeddings.min(1 << 20);
        let max_tiles = (max_ctx + group - 1) / group + 4;

        let mut ple: Vec<Option<PleLayer>> = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layers: Vec<Block> = Vec::with_capacity(cfg.num_hidden_layers);
        let h = cfg.hc_count;
        let d = cfg.hidden_size;
        let base = "model.language_model.layers";
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("{base}.{i}");
            if cfg.ple_layer_ids.contains(&(i + 1)) {
                let table = ngram
                    .clone()
                    .ok_or_else(|| anyhow!("missing ngram table for PLE layer {i}"))?;
                ple.push(Some(PleLayer::load(&store, &format!("{lp}.ple"), h, d, &cfg, table)?));
            } else {
                ple.push(None);
            }
            let attn_hc = GatedResidual::load(&store, &format!("{lp}.attn_hyper_connection"), h, d, cfg.rms_norm_eps, true)?;
            let mlp_hc = GatedResidual::load(&store, &format!("{lp}.mlp_hyper_connection"), h, d, cfg.rms_norm_eps, true)?;
            let moe = MoeLayer::load(&store, &format!("{lp}.mlp"), &cfg)?;
            match cfg.layer_types[i].as_str() {
                "linear_attention" => {
                    let gdn = GdnLayer::load(&store, &format!("{lp}.linear_attn"), &cfg)?;
                    layers.push(Block::Linear { attn_hc, mlp_hc, gdn, moe });
                }
                "full_attention" => {
                    let attn = FullAttnLayer::load(&store, &format!("{lp}.self_attn"), &cfg, max_tiles, kv_spec)?;
                    layers.push(Block::Full { attn_hc, mlp_hc, attn, moe });
                }
                other => bail!("layer {i}: unsupported layer type {other:?}"),
            }
        }
        let final_mixer = GatedResidual::load(
            &store,
            "model.language_model.hyper_connection_mixer",
            h,
            d,
            cfg.rms_norm_eps,
            false,
        )?;
        let lm_head = LinearW::load(&store, "lm_head")?;
        anyhow::ensure!(lm_head.dims() == (cfg.hidden_size, cfg.vocab_size), "lm_head dims {:?} != ({}, {})", lm_head.dims(), cfg.hidden_size, cfg.vocab_size);
        let model = Self {
            cfg,
            root: root.to_path_buf(),
            store,
            backend,
            backend_name,
            embed,
            ple,
            layers,
            final_mixer,
            lm_head,
            tokens: Vec::new(),
        };
        model
            .pin_hot()
            .with_context(|| "pinning Qwen4 hot modules on EXL3 backend")?;
        let host_dense = model.host_dense_bytes();
        let mib = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);
        match model.backend_stats() {
            Some(s) => crate::detail!(
                "EXL3 Qwen4: backend={} device budget {:.1} MiB, resident {:.1} MiB, pinned {:.1} MiB, cached {} modules / {} dense, host dense {:.1} MiB; hot=non-expert modules pinned, cold=routed experts LRU",
                model.backend_name,
                mib(s.budget_bytes),
                mib(s.resident_bytes),
                mib(s.pinned_bytes),
                s.cached_modules,
                s.cached_dense,
                mib(host_dense)
            ),
            None => crate::detail!(
                "EXL3 Qwen4: backend={} no device weight cache; host dense {:.1} MiB; hot=non-expert modules pinned (CPU no-op), cold=routed experts LRU",
                model.backend_name,
                mib(host_dense)
            ),
        }
        Ok(model)
    }

    /// Device weight-cache statistics from the active backend (`None` on the CPU reference backend).
    pub fn backend_stats(&self) -> Option<BackendStats> {
        self.backend.stats()
    }

    /// Host bytes of all dense (non-EXL3) linear weights, kept in checkpoint precision.
    pub fn host_dense_bytes(&self) -> usize {
        let mut bytes = self.final_mixer.dense_bytes() + self.lm_head.dense_bytes();
        for p in self.ple.iter().flatten() {
            bytes += p.dense_bytes();
        }
        for block in &self.layers {
            bytes += match block {
                Block::Linear { attn_hc, mlp_hc, gdn, moe } => {
                    attn_hc.dense_bytes() + mlp_hc.dense_bytes() + gdn.dense_bytes() + moe.dense_bytes()
                }
                Block::Full { attn_hc, mlp_hc, attn, moe } => {
                    attn_hc.dense_bytes() + mlp_hc.dense_bytes() + attn.dense_bytes() + moe.dense_bytes()
                }
            };
        }
        bytes
    }

    /// Pin every per-token hot module on the backend. Routed experts stay on the device LRU.
    fn pin_hot(&self) -> Result<()> {
        let backend = &*self.backend;
        for p in self.ple.iter().flatten() {
            p.pin_hot(backend)?;
        }
        for block in &self.layers {
            match block {
                Block::Linear { attn_hc, mlp_hc, gdn, moe } => {
                    attn_hc.pin_hot(backend)?;
                    mlp_hc.pin_hot(backend)?;
                    gdn.pin_hot(backend)?;
                    moe.pin_hot(backend)?;
                }
                Block::Full { attn_hc, mlp_hc, attn, moe } => {
                    attn_hc.pin_hot(backend)?;
                    mlp_hc.pin_hot(backend)?;
                    attn.pin_hot(backend)?;
                    moe.pin_hot(backend)?;
                }
            }
        }
        self.final_mixer.pin_hot(backend)?;
        self.lm_head.pin(backend)?;
        Ok(())
    }

    /// Persistent placement of the most-used routed experts: rank all routed `(layer, expert)` pairs by observed
    /// routing count (descending, then layer and expert index ascending) and pin each expert's gate/up/down in
    /// order. Stops at the first refused pin (pinned budget exhausted). No-op without a device weight cache (CPU);
    /// already-pinned modules are cheap re-pins. Best-effort: callers log errors and never fail a request for it.
    pub fn place_hot_experts(&self) -> Result<()> {
        if self.backend.stats().is_none() {
            return Ok(());
        }
        let mut ranked = Vec::new();
        for (li, block) in self.layers.iter().enumerate() {
            let moe = match block {
                Block::Linear { moe, .. } | Block::Full { moe, .. } => moe,
            };
            for expert in moe.ranked_experts() {
                ranked.push((moe.routed_counts[expert], li, expert));
            }
        }
        for (_count, li, expert) in placement_order(ranked) {
            let moe = match &self.layers[li] {
                Block::Linear { moe, .. } | Block::Full { moe, .. } => moe,
            };
            if !moe.experts[expert].pin_routed(&*self.backend)? {
                break;
            }
        }
        Ok(())
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Forget the sequence: clear recurrent/PLE/KV state and token history. MoE routing counts are deliberately
    /// kept (see `MoeLayer::routed_counts`) so persistent placement history survives sequence resets.
    pub fn reset(&mut self) {
        self.tokens.clear();
        for p in self.ple.iter_mut().flatten() {
            p.reset();
        }
        for l in self.layers.iter_mut() {
            match l {
                Block::Linear { gdn, .. } => gdn.reset(),
                Block::Full { attn, .. } => attn.reset(),
            }
        }
    }

    fn forward_token(&mut self, token: u32, cancel: &CancellationToken) -> Result<Vec<f32>> {
        if cancel.cancelled() {
            return Err(crate::serve::cancelled(cancel, Boundary::Token));
        }
        let pos = self.tokens.len();
        if pos >= self.cfg.max_position_embeddings {
            bail!("context length {} reached", self.cfg.max_position_embeddings);
        }
        self.tokens.push(token);
        let d = self.cfg.hidden_size;
        let h = self.cfg.hc_count;
        let emb = self.embed.lookup(token)?;
        anyhow::ensure!(emb.len() == d, "token embedding row has {} values, expected {d}", emb.len());
        let mut streams = vec![0f32; h * d];
        for s in 0..h {
            streams[s * d..(s + 1) * d].copy_from_slice(&emb);
        }
        let backend = &*self.backend;
        let tokens = &self.tokens;
        let ple = &mut self.ple;
        let layers = &mut self.layers;
        for i in 0..layers.len() {
            // Start the next token's routed-expert upload before this layer's PLE/attention/GDN compute so the
            // DMA overlaps with it. Best-effort: a prefetch failure is logged and never fails the token.
            if let Err(e) = layers[i].prefetch(backend) {
                crate::detail!("EXL3 Qwen4 layer {i}: routed-expert prefetch failed: {e:#}");
            }
            if let Some(p) = ple[i].as_mut() {
                p.step(backend, &mut streams, token)?;
            }
            match &mut layers[i] {
                Block::Linear { attn_hc, mlp_hc, gdn, moe } => {
                    let (post, mixed) = attn_hc.mix(backend, &streams)?;
                    let y = gdn.step(backend, &mixed)?;
                    attn_hc.apply(&mut streams, &post, &y);
                    let (post, mixed) = mlp_hc.mix(backend, &streams)?;
                    let y = moe.forward(backend, &mixed)?;
                    mlp_hc.apply(&mut streams, &post, &y);
                }
                Block::Full { attn_hc, mlp_hc, attn, moe } => {
                    let (post, mixed) = attn_hc.mix(backend, &streams)?;
                    let y = attn.step(backend, &mixed, pos, tokens, cancel)?;
                    attn_hc.apply(&mut streams, &post, &y);
                    let (post, mixed) = mlp_hc.mix(backend, &streams)?;
                    let y = moe.forward(backend, &mixed)?;
                    mlp_hc.apply(&mut streams, &post, &y);
                }
            }
            if cancel.cancelled() {
                return Err(crate::serve::cancelled(cancel, Boundary::Token));
            }
        }
        let (_, collapsed) = self.final_mixer.mix(backend, &streams)?;
        let x: Vec<f32> = collapsed.iter().map(|&v| round_f16(v)).collect();
        let logits = self.lm_head.forward(backend, &x, 1)?;
        Ok(logits)
    }

    /// Run `ids` after the current sequence state, returning the last token's logits. On cancellation or error
    /// the session is reset so unshared KVarN tiles are freed immediately.
    pub fn prefill_cancel(&mut self, ids: &[u32], cancel: &CancellationToken) -> Result<Vec<f32>> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let mut logits = Vec::new();
        for &t in ids {
            match self.forward_token(t, cancel) {
                Ok(l) => logits = l,
                Err(e) => {
                    self.reset();
                    return Err(e);
                }
            }
        }
        // Best-effort persistent placement of the hottest routed experts; failures must never fail the request.
        if let Err(e) = self.place_hot_experts() {
            crate::detail!("EXL3 Qwen4: placing hot routed experts failed: {e:#}");
        }
        Ok(logits)
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let cancel = CancellationToken::new();
        self.prefill_cancel(ids, &cancel)
    }

    /// Feed one generated token and return its logits.
    pub fn step(&mut self, token: u32, cancel: &CancellationToken) -> Result<Vec<f32>> {
        match self.forward_token(token, cancel) {
            Ok(l) => Ok(l),
            Err(e) => {
                self.reset();
                Err(e)
            }
        }
    }

    /// Convenience single-token step without cancellation.
    pub fn step_plain(&mut self, token: u32) -> Result<Vec<f32>> {
        let cancel = CancellationToken::new();
        self.step(token, &cancel)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::format::RaggedExperts;
    use crate::exl3::safetensors::Dtype;
    use std::collections::VecDeque;
    use std::io::Write;
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("strata-exl3-qwen4-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dtype_s = match dtype {
                Dtype::F32 => "F32",
                Dtype::F16 => "F16",
                Dtype::BF16 => "BF16",
                Dtype::I16 => "I16",
                Dtype::U16 => "U16",
                _ => "F32",
            };
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype_s, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(&data).unwrap();
    }

    fn f32_tensor(name: &str, shape: Vec<usize>, vals: &[f32]) -> (String, Dtype, Vec<usize>, Vec<u8>) {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        (name.to_string(), Dtype::F32, shape, b)
    }

    fn dense_linear(key: &str, k: usize, n: usize, vals: Vec<f32>) -> LinearW {
        LinearW::Dense { key: key.to_string(), k, n, w: DenseWeight::F32(vals) }
    }

    fn fake_exl3(key: &str, k: usize, n: usize) -> Exl3Linear {
        Exl3Linear {
            key: key.to_string(),
            k,
            n,
            cb: crate::exl3::codebook::Codebook::Inst3,
            rate: crate::exl3::format::KRate::new(4, false).unwrap(),
            trellis_shape: [0, 0, 0],
            trellis: Vec::<i16>::new().into(),
            suh: vec![1.0; k],
            svh: vec![1.0; n],
            bias: None,
            mcg_marker: false,
            mul1_marker: false,
        }
    }

    fn tiny_config() -> Value {
        serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "full_attention_interval": 4,
                "layer_types": ["full_attention"],
                "hc_count": 2,
                "hc_lowrank": 8,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 1,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 2,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "rms_norm_eps": 1e-6,
                "ple_layer_ids": [],
                "ple_embed_dim": 128,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "indexer_n_heads": 1,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 64,
                "indexer_budget": 8,
                "indexer_compress_ratio": 2,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "output_gate_type": "sigmoid",
                "vocab_size": 16,
                "eos_token_id": 0,
                "max_position_embeddings": 256,
                "routed_scaling_factor": 1.0,
                "norm_topk_prob": true,
                "model_type": "qwen4_moe_text"
            }
        })
    }

    fn tiny_config_with_moe_inter(inter: usize) -> Value {
        let mut cfg = tiny_config();
        cfg["text_config"]["moe_intermediate_size"] = serde_json::json!(inter);
        cfg["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(inter);
        cfg
    }

    fn build_tiny_model(spec: KvarnSpec) -> PathBuf {
        build_tiny_model_with(spec, 64, false)
    }

    /// Tiny one-layer Qwen4 fixture. With `exl3_experts`, routed expert gate/up/down are 128x128 EXL3 modules so
    /// placement can pin them via `pin_linear`; every other module stays dense.
    fn build_tiny_model_with(spec: KvarnSpec, inter: usize, exl3_experts: bool) -> PathBuf {
        let dir = temp_dir("tiny");
        std::fs::write(dir.join("config.json"), tiny_config_with_moe_inter(inter).to_string()).unwrap();
        let h = 2usize;
        let d = 128usize;
        let hd = 64usize;
        let rank = 8usize;
        let vocab = 16usize;
        let mut ts: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        if exl3_experts {
            // 128x128 routed experts at 4-bit: 8x8 tiles of 64 u16 ring words each, unit suh/svh.
            let mp = "model.language_model.layers.0.mlp";
            for e in 0..2 {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    let name = format!("{mp}.experts.{e}.{proj}");
                    ts.push((format!("{name}.trellis"), Dtype::I16, vec![8, 8, 64], vec![0u8; 8 * 8 * 64 * 2]));
                    ts.push(f32_tensor(&format!("{name}.suh"), vec![128], &vec![1.0; 128]));
                    ts.push(f32_tensor(&format!("{name}.svh"), vec![128], &vec![1.0; 128]));
                }
            }
        }
        let mut push = |name: &str, shape: Vec<usize>, vals: Vec<f32>| {
            ts.push(f32_tensor(name, shape, &vals));
        };
        let zero = |n: usize| vec![0f32; n];
        let ones = |n: usize| vec![1f32; n];
        let small = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.05).collect()
        };
        // embedding: row i = one-hot-ish
        let mut emb = zero(vocab * d);
        for v in 0..vocab {
            emb[v * d + (v * 7) % d] = 1.0;
        }
        push("model.language_model.embed_tokens.weight", vec![vocab, d], emb);
        for (name, rank_dim) in [("attn_hyper_connection", rank), ("mlp_hyper_connection", rank)] {
            let p = format!("model.language_model.layers.0.{name}");
            push(&format!("{p}.hc_norm.weight"), vec![h * d], zero(h * d));
            push(&format!("{p}.input_mix_weight_down.weight"), vec![rank_dim, h * d], small(rank_dim * h * d, 0.1));
            push(&format!("{p}.input_mix_weight_up.weight"), vec![h * d, rank_dim], small(h * d * rank_dim, 0.2));
            push(&format!("{p}.block_inject_weight.weight"), vec![h, h * d], small(h * h * d, 0.3));
        }
        let sp = "model.language_model.layers.0.self_attn";
        push(&format!("{sp}.q_proj.weight"), vec![2 * hd, d], small(2 * hd * d, 0.4));
        push(&format!("{sp}.k_proj.weight"), vec![hd, d], small(hd * d, 0.5));
        push(&format!("{sp}.v_proj.weight"), vec![hd, d], small(hd * d, 0.6));
        push(&format!("{sp}.o_proj.weight"), vec![d, hd], small(d * hd, 0.7));
        push(&format!("{sp}.q_norm.weight"), vec![hd], ones(hd));
        push(&format!("{sp}.k_norm.weight"), vec![hd], ones(hd));
        push(&format!("{sp}.indexer.index_qk_proj.weight"), vec![2 * hd, d], small(2 * hd * d, 0.8));
        push(&format!("{sp}.indexer.q_layernorm.weight"), vec![hd], ones(hd));
        push(&format!("{sp}.indexer.k_layernorm.weight"), vec![hd], ones(hd));
        let mp = "model.language_model.layers.0.mlp";
        push(&format!("{mp}.gate.weight"), vec![2, d], small(2 * d, 0.9));
        push(&format!("{mp}.shared_expert_gate.weight"), vec![1, d], small(d, 1.0));
        for e in 0..2 {
            let ep = format!("{mp}.experts.{e}");
            if !exl3_experts {
                push(&format!("{ep}.gate_proj.weight"), vec![inter, d], small(inter * d, 1.1 + e as f32));
                push(&format!("{ep}.up_proj.weight"), vec![inter, d], small(inter * d, 1.2 + e as f32));
                push(&format!("{ep}.down_proj.weight"), vec![d, inter], small(d * inter, 1.3 + e as f32));
            }
        }
        push(&format!("{mp}.shared_expert.gate_proj.weight"), vec![inter, d], small(inter * d, 1.4));
        push(&format!("{mp}.shared_expert.up_proj.weight"), vec![inter, d], small(inter * d, 1.5));
        push(&format!("{mp}.shared_expert.down_proj.weight"), vec![d, inter], small(d * inter, 1.6));
        let fp = "model.language_model.hyper_connection_mixer";
        push(&format!("{fp}.hc_norm.weight"), vec![h * d], zero(h * d));
        push(&format!("{fp}.input_mix_weight_down.weight"), vec![rank, h * d], small(rank * h * d, 1.7));
        push(&format!("{fp}.input_mix_weight_up.weight"), vec![h * d, rank], small(h * d * rank, 1.8));
        push("lm_head.weight", vec![vocab, d], small(vocab * d, 1.9));
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = ts
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &refs);
        let _ = spec;
        dir
    }

    #[test]
    fn probe_reads_text_config_and_rejects_other_families() {
        let dir = temp_dir("probe");
        std::fs::write(dir.join("config.json"), tiny_config().to_string()).unwrap();
        let c = probe(&dir).unwrap();
        assert_eq!(c.hidden_size, 128);
        assert_eq!(c.num_hidden_layers, 1);
        assert_eq!(c.layer_types, vec!["full_attention".to_string()]);
        assert_eq!(c.eos_token_id, 0);
        let bad = temp_dir("probe-bad");
        std::fs::write(bad.join("config.json"), r#"{"model_type":"llama","hidden_size":1}"#).unwrap();
        assert!(probe(&bad).is_err());
    }

    #[test]
    fn gated_residual_mix_and_apply_match_reference() {
        let h = 2usize;
        let d = 2usize;
        let rank = 2usize;
        let hd = h * d;
        let w = |key: &str, k: usize, n: usize, vals: &[f32]| LinearW::Dense {
            key: key.to_string(),
            k,
            n,
            w: DenseWeight::F32(vals.to_vec()),
        };
        let gr = GatedResidual {
            h,
            d,
            eps: 1e-6,
            norm: vec![0.0; hd],
            down: w("down", hd, rank, &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
            up: w("up", rank, hd, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            inject: Some(w("inject", hd, h, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])),
        };
        let streams = vec![1.0f32, 2.0, 3.0, 4.0];
        let (post, mixed) = gr.mix(&CpuExl3Backend, &streams).unwrap();
        // Reference: normed = x (unit-ish RMS), t = silu(down/H), w = sigmoid(up(t)), mean over streams.
        let x = &streams;
        let mut normed = vec![0f32; 4];
        for s in 0..2 {
            let seg = &x[s * 2..(s + 1) * 2];
            let ms = (seg[0] * seg[0] + seg[1] * seg[1]) / 2.0;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            normed[s * 2] = seg[0] * inv;
            normed[s * 2 + 1] = seg[1] * inv;
        }
        let down = vec![normed[0] + normed[2], normed[1] + normed[3]];
        let t: Vec<f32> = down.iter().map(|v| silu(v / 2.0)).collect();
        let up = vec![t[0], t[1], t[0] + t[1], t[0] + t[1]];
        let mut exp = vec![0f32; 2];
        for s in 0..2 {
            for j in 0..2 {
                exp[j] += sigmoid(up[s * 2 + j]) * normed[s * 2 + j];
            }
        }
        exp[0] /= 2.0;
        exp[1] /= 2.0;
        for j in 0..2 {
            assert!((mixed[j] - exp[j]).abs() < 1e-5, "mixed {j}: {} vs {}", mixed[j], exp[j]);
        }
        for s in 0..2 {
            let p = 2.0 * sigmoid((normed[0] + normed[1] + normed[2] + normed[3]) / 2.0);
            assert!((post[s] - p).abs() < 1e-5);
        }
        let mut out = streams.clone();
        gr.apply(&mut out, &post, &[10.0, 20.0]);
        for s in 0..2 {
            assert!((out[s * 2] - (streams[s * 2] + post[s] * 10.0)).abs() < 1e-5);
            assert!((out[s * 2 + 1] - (streams[s * 2 + 1] + post[s] * 20.0)).abs() < 1e-5);
        }
    }

    #[test]
    fn gdn_step_matches_reference_delta_rule() {
        let nk = 1usize;
        let nv = 2usize;
        let kd = 2usize;
        let vd = 2usize;
        let hidden = 2usize;
        let conv_k = 2usize;
        let kdim = nk * kd;
        let vdim = nv * vd;
        let fdim = 2 * kdim + vdim;
        let dense = |key: &str, k: usize, n: usize, w: Vec<f32>| LinearW::Dense {
            key: key.to_string(),
            k,
            n,
            w: DenseWeight::F32(w),
        };
        // qkv identity-ish: hidden -> [q(2), k(2), v(4)] by copying x[0] to all q/k and x[1] to all v
        let mut qkv_w = vec![0f32; fdim * hidden];
        for j in 0..2 * kdim {
            qkv_w[j * hidden] = 1.0;
        }
        for j in 2 * kdim..fdim {
            qkv_w[j * hidden + 1] = 1.0;
        }
        let mut z_w = vec![0f32; vdim * hidden];
        for j in 0..vdim {
            z_w[j * hidden] = 0.0;
        }
        let a_w = vec![0f32; nv * hidden];
        let b_w = vec![0f32; nv * hidden];
        let mut out_w = vec![0f32; hidden * vdim];
        for j in 0..vdim {
            out_w[(j % hidden) * vdim + j] = 1.0;
        }
        let mut conv_w = vec![0f32; fdim * conv_k];
        for c in 0..fdim {
            conv_w[c * conv_k + conv_k - 1] = 1.0;
        }
        let mut gdn = GdnLayer {
            hidden,
            nk,
            nv,
            kd,
            vd,
            conv_k,
            eps: 1e-6,
            qkv: dense("in_proj_qkv", hidden, fdim, qkv_w),
            z: dense("in_proj_z", hidden, vdim, z_w),
            a: dense("in_proj_a", hidden, nv, a_w),
            b: dense("in_proj_b", hidden, nv, b_w),
            out: dense("out_proj", vdim, hidden, out_w),
            conv_w,
            a_log: vec![0.0; nv],
            dt_bias: vec![0.0; nv],
            norm_w: vec![1.0; vd],
            conv_state: vec![0.0; fdim * (conv_k - 1)],
            state: vec![0.0; nv * kd * vd],
        };
        // Reference for token x = [0.5, 1.0]
        let x = [0.5f32, 1.0];
        let y = gdn.step(&CpuExl3Backend, &x).unwrap();
        assert_eq!(y.len(), hidden);
        assert!(y.iter().all(|v| v.is_finite()));
        // Hand reference: q=k=[0.5,0.5] l2norm -> [1/sqrt2,1/sqrt2]; v=[1,1] for each v head.
        // g=-softplus(0)=-ln2, decay=0.5, beta=0.5. S starts 0 -> kv_mem=0, v_t=v.
        let inv = 1.0 / (0.5f32 + 1e-6).sqrt();
        let q0 = 0.5 * inv;
        let k0 = q0;
        let decay = 0.5f32;
        let beta = 0.5f32;
        let mut s = [0f32; 4];
        for i in 0..2 {
            for j in 0..2 {
                s[i * 2 + j] = decay * 0.0 + beta * k0 * 1.0;
            }
        }
        let scale = 1.0 / (kd as f32).sqrt();
        let mut o = [0f32; 2];
        for i in 0..2 {
            for j in 0..2 {
                o[j] += s[i * 2 + j] * q0 * scale;
            }
        }
        // sigmoid gate z=0 -> 0.5; gated rmsnorm raw weight 1
        let ms = (o[0] * o[0] + o[1] * o[1]) / 2.0;
        let invn = 1.0 / (ms + 1e-6).sqrt();
        let normed = [o[0] * invn * 0.5, o[1] * invn * 0.5];
        // out_proj maps vdim (4) -> hidden (2) taking entries 0,2 (and 1,3) summed: out_w sets rows: (j%2)
        // each v head has same value; y[0] = normed[0] + normed[2], y[1] = normed[1] + normed[3]
        let exp0 = normed[0] + normed[0];
        let exp1 = normed[1] + normed[1];
        assert!((y[0] - exp0).abs() < 1e-4, "y0 {} vs {exp0}", y[0]);
        assert!((y[1] - exp1).abs() < 1e-4, "y1 {} vs {exp1}", y[1]);
    }

    #[test]
    fn qsa_selection_is_dense_until_budget_then_topk_plus_tail() {
        let head_dim = 2usize;
        let cr = 2usize;
        let block_topk = 2usize;
        // 4 visible blocks, query matches block 2 best, then 0, then 1/3.
        let pooled = vec![
            1.0, 0.0, // block 0
            0.0, 1.0, // block 1
            10.0, 0.0, // block 2
            0.0, 2.0, // block 3
        ];
        let iq = vec![1.0, 0.0];
        // dense: pos = 5 -> 3 visible blocks (<= topk 2? no, 3 > 2) -> top 2 + tail
        // pos=5: visible=(5+1)/2=3, blocks 0,1,2; scores 1,0,10 -> top2 {2,0}; tail tokens 6..=5 none
        let sel = select_qsa_positions(&iq, &pooled, 1, head_dim, block_topk, cr, 5, 6);
        assert_eq!(sel, vec![0, 1, 4, 5]);
        // pos=3: visible=2 <= topk -> all tokens 0..=3
        let sel = select_qsa_positions(&iq, &pooled, 1, head_dim, block_topk, cr, 3, 4);
        assert_eq!(sel, vec![0, 1, 2, 3]);
        // pos=6: visible=3 blocks, tail token 6
        let sel = select_qsa_positions(&iq, &pooled, 1, head_dim, block_topk, cr, 6, 7);
        assert_eq!(sel, vec![0, 1, 4, 5, 6]);
    }

    #[test]
    fn route_topk_softmax_renormalizes_and_scales() {
        let logits = [0.0f32, 2.0, 1.0];
        let (idx, w) = route_topk(&logits, 2, true, 2.0);
        assert_eq!(idx, vec![1, 2]);
        // probs ratio exp(2):exp(1) -> renormalized 1/(1+e^-1), e^-1/(1+e^-1), then *2
        let r = (-1.0f32).exp();
        assert!((w[0] - 2.0 / (1.0 + r)).abs() < 1e-5);
        assert!((w[1] - 2.0 * r / (1.0 + r)).abs() < 1e-5);
        let (_, w2) = route_topk(&logits, 2, false, 1.0);
        let denom = logits.iter().map(|x| x.exp()).sum::<f32>();
        assert!((w2[0] - 2.0f32.exp() / denom).abs() < 1e-5);
    }

    #[test]
    fn dense_linear_load_keeps_f16_and_forward_matches_dot_product() {
        let dir = temp_dir("dense-f16");
        let (k, n) = (2usize, 2usize);
        // Row-major [n, k] = [[1, 2], [3, 4]], all exactly representable in F16.
        let vals = [1.0f32, 2.0, 3.0, 4.0];
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[("layer.dense.weight", Dtype::F16, vec![n, k], bytes)],
        );
        let store = Arc::new(TensorStore::open(&dir).unwrap());
        // Direct store load keeps the checkpoint dtype; bytes are 2 per element, not 4.
        let direct = DenseWeight::from_store(&store, "layer.dense.weight").unwrap();
        assert!(matches!(direct, DenseWeight::F16(_)), "{direct:?}");
        assert_eq!(direct.bytes(), direct.len() * 2);

        let lw = LinearW::load(&store, "layer.dense").unwrap();
        let weight = match &lw {
            LinearW::Dense { key, k, n, w } => {
                assert_eq!(key, "layer.dense");
                assert_eq!((*k, *n), (2, 2));
                assert!(matches!(w, DenseWeight::F16(_)), "{w:?}");
                assert_eq!(w.dtype_code(), 1);
                assert_eq!(w.len(), 4);
                assert_eq!(w.bytes(), w.len() * 2);
                w
            }
            LinearW::Exl3(_) => panic!("expected a dense linear"),
        };
        assert_eq!(lw.dense_bytes(), 8);

        let backend = CpuExl3Backend;
        let x = [1.0f32, 1.0, 2.0, -1.0];
        let got = lw.forward(&backend, &x, 2).unwrap();
        // Rows [1, 1] -> [3, 7]; rows [2, -1] -> [0, 2].
        assert_eq!(got, vec![3.0, 7.0, 0.0, 2.0]);
        assert_eq!(got, backend.forward_dense("layer.dense", k, n, weight, &x, 2).unwrap());

        // Shape errors stay keyed and explicit.
        let err = lw.forward(&backend, &[1.0], 1).unwrap_err().to_string();
        assert!(err.contains("layer.dense") && err.contains("expected 1x2"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn moe_swiglu_matches_sequential_for_dense_experts() {
        let (d, inter) = (4usize, 3usize);
        let ex = Expert {
            gate: dense_linear(
                "moe.gate_proj",
                d,
                inter,
                (0..d * inter).map(|i| (i as f32 * 0.31).sin()).collect(),
            ),
            up: dense_linear(
                "moe.up_proj",
                d,
                inter,
                (0..d * inter).map(|i| (i as f32 * 0.17 + 0.5).cos()).collect(),
            ),
            down: dense_linear(
                "moe.down_proj",
                inter,
                d,
                (0..inter * d).map(|i| (i as f32 * 0.23 + 1.0).sin()).collect(),
            ),
        };
        let x: Vec<f32> = (0..d).map(|i| i as f32 * 0.5 - 0.25).collect();
        let backend = CpuExl3Backend;
        let got = swiglu_forward(&backend, &ex.gate, &ex.up, &ex.down, &x).unwrap();
        let g = ex.gate.forward(&backend, &x, 1).unwrap();
        let u = ex.up.forward(&backend, &x, 1).unwrap();
        let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
        let want = ex.down.forward(&backend, &act, 1).unwrap();
        assert_eq!(got.len(), d);
        assert!(got.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{got:?} vs {want:?}");

        // Gate/up width mismatch is still reported instead of truncating the activation.
        let wide = dense_linear("moe.wide_up", d, inter + 1, vec![0.0; d * (inter + 1)]);
        let err = swiglu_forward(&backend, &ex.gate, &wide, &ex.down, &x).unwrap_err().to_string();
        assert!(err.contains("gate/up outputs"), "{err}");
    }

    #[test]
    fn moe_forward_routes_dense_experts_through_swiglu() {
        let (d, inter, n_experts) = (4usize, 3usize, 2usize);
        let expert = |prefix: &str, seed: f32| Expert {
            gate: dense_linear(
                &format!("{prefix}.gate_proj"),
                d,
                inter,
                (0..d * inter).map(|i| (i as f32 * 0.31 + seed).sin()).collect(),
            ),
            up: dense_linear(
                &format!("{prefix}.up_proj"),
                d,
                inter,
                (0..d * inter).map(|i| (i as f32 * 0.17 + seed).cos()).collect(),
            ),
            down: dense_linear(
                &format!("{prefix}.down_proj"),
                inter,
                d,
                (0..inter * d).map(|i| (i as f32 * 0.23 + seed).sin()).collect(),
            ),
        };
        let mut moe = MoeLayer {
            hidden: d,
            inter,
            n_experts,
            topk: 1,
            routed_scaling: 1.0,
            norm_topk: true,
            gate: dense_linear(
                "moe.gate",
                d,
                n_experts,
                (0..d * n_experts).map(|i| (i as f32 * 0.7).sin()).collect(),
            ),
            shared_gate: dense_linear(
                "moe.shared_expert_gate",
                d,
                1,
                (0..d).map(|i| (i as f32 * 0.9).cos()).collect(),
            ),
            experts: (0..n_experts)
                .map(|e| expert(&format!("moe.experts.{e}"), e as f32))
                .collect(),
            shared: expert("moe.shared_expert", 0.4),
            routed_counts: vec![0; n_experts],
            last_routed: Vec::new(),
        };
        let x: Vec<f32> = (0..d).map(|i| i as f32 * 0.5 - 0.25).collect();
        let backend = CpuExl3Backend;
        let got = moe.forward(&backend, &x).unwrap();

        // Reference: same routing, then routed/shared experts through the SwiGLU helper.
        let logits = moe.gate.forward(&backend, &x, 1).unwrap();
        let (idx, weights) = route_topk(&logits, moe.topk, moe.norm_topk, moe.routed_scaling);
        let mut want = vec![0f32; d];
        for (e, w) in idx.iter().zip(weights.iter()) {
            let ex = &moe.experts[*e];
            let y = swiglu_forward(&backend, &ex.gate, &ex.up, &ex.down, &x).unwrap();
            for j in 0..d {
                want[j] += w * y[j];
            }
        }
        let sg = moe.shared_gate.forward(&backend, &x, 1).unwrap();
        let s = sigmoid(sg[0]);
        let shared_y = swiglu_forward(&backend, &moe.shared.gate, &moe.shared.up, &moe.shared.down, &x).unwrap();
        for j in 0..d {
            want[j] += s * shared_y[j];
        }
        assert_eq!(got.len(), d);
        assert!(got.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{got:?} vs {want:?}");
        assert_eq!(moe.routed_counts.iter().sum::<u64>(), moe.topk as u64);
        assert_eq!(moe.routed_counts.len(), n_experts, "only routed experts are counted");
    }

    fn routing_moe(gate_w: Vec<f32>, d: usize, n_experts: usize, topk: usize) -> MoeLayer {
        let expert = |prefix: &str| Expert {
            gate: dense_linear(&format!("{prefix}.gate_proj"), d, 1, vec![0.0; d]),
            up: dense_linear(&format!("{prefix}.up_proj"), d, 1, vec![0.0; d]),
            down: dense_linear(&format!("{prefix}.down_proj"), 1, d, vec![0.0; d]),
        };
        MoeLayer {
            hidden: d,
            inter: 1,
            n_experts,
            topk,
            routed_scaling: 1.0,
            norm_topk: true,
            gate: dense_linear("routing.gate", d, n_experts, gate_w),
            shared_gate: dense_linear("routing.shared_expert_gate", d, 1, vec![0.0; d]),
            experts: (0..n_experts).map(|e| expert(&format!("routing.experts.{e}"))).collect(),
            shared: expert("routing.shared_expert"),
            routed_counts: vec![0; n_experts],
            last_routed: Vec::new(),
        }
    }

    #[test]
    fn moe_routing_counts_rank_experts_by_count_then_index() {
        let d = 4usize;
        let one_hot = |j: usize| {
            let mut x = vec![0.0f32; d];
            x[j] = 1.0;
            x
        };
        let gate = vec![
            4.0, 0.0, 0.0, 0.0, // expert 0
            0.0, 4.0, 0.0, 0.0, // expert 1
            0.0, 0.0, 4.0, 0.0, // expert 2
            0.0, 0.0, 0.0, 4.0, // expert 3
        ];
        let mut moe = routing_moe(gate, d, 4, 1);
        let backend = CpuExl3Backend;
        moe.forward(&backend, &one_hot(0)).unwrap();
        moe.forward(&backend, &one_hot(1)).unwrap();
        moe.forward(&backend, &one_hot(1)).unwrap();
        moe.forward(&backend, &one_hot(3)).unwrap();
        assert_eq!(moe.routed_counts, vec![1, 2, 0, 1]);
        assert_eq!(moe.last_routed, vec![3], "last_routed holds the selected expert of the last forward");
        // Count desc; the count-1 tie goes to the lower expert index; zero-count experts are omitted and the
        // shared expert is never counted.
        assert_eq!(moe.ranked_experts(), vec![1, 0, 3]);

        // topk=2 increments every selected routed expert for a single token.
        let gate2 = vec![
            4.0, 0.0, 0.0, 0.0,
            3.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut moe2 = routing_moe(gate2, d, 4, 2);
        moe2.forward(&backend, &one_hot(0)).unwrap();
        assert_eq!(moe2.routed_counts, vec![1, 1, 0, 0]);
        assert_eq!(moe2.ranked_experts(), vec![0, 1]);
        assert_eq!(moe2.last_routed, vec![0, 1], "last_routed keeps the top-k order and length");
        assert_eq!(moe2.last_routed.len(), moe2.topk);
        // Re-routing replaces the selection rather than accumulating it.
        moe2.forward(&backend, &one_hot(3)).unwrap();
        assert_eq!(moe2.last_routed, vec![3, 0]);
    }

    #[test]
    fn swiglu_helper_uses_backend_fusion_only_for_all_exl3() {
        use crate::exl3::format::RaggedExperts;
        use std::cell::Cell;

        #[derive(Default)]
        struct CountingBackend {
            sequential: Cell<usize>,
            fused: Cell<usize>,
        }
        impl Exl3Backend for CountingBackend {
            fn name(&self) -> &'static str {
                "counting"
            }
            fn forward(
                &self,
                linear: &Exl3Linear,
                _ragged: Option<&RaggedExperts>,
                _expert_idx: usize,
                _x: &[f32],
                _m: usize,
            ) -> Result<Vec<f32>> {
                self.sequential.set(self.sequential.get() + 1);
                Ok(vec![1.0; linear.n])
            }
            fn forward_swiglu(
                &self,
                gate: &Exl3Linear,
                up: &Exl3Linear,
                down: &Exl3Linear,
                _x: &[f32],
            ) -> Result<Vec<f32>> {
                assert_eq!(gate.n, up.n);
                assert_eq!(down.k, gate.n);
                self.fused.set(self.fused.get() + 1);
                Ok(vec![0.25; down.n])
            }
        }

        let backend = CountingBackend::default();
        let x = vec![0.5f32; 4];
        let got = swiglu_forward(
            &backend,
            &LinearW::Exl3(fake_exl3("gate", 4, 3)),
            &LinearW::Exl3(fake_exl3("up", 4, 3)),
            &LinearW::Exl3(fake_exl3("down", 3, 2)),
            &x,
        )
        .unwrap();
        assert_eq!(got, vec![0.25; 2]);
        assert_eq!((backend.fused.get(), backend.sequential.get()), (1, 0));

        // Mixing one dense linear falls back to the three sequential forwards.
        let mixed = swiglu_forward(
            &backend,
            &LinearW::Exl3(fake_exl3("gate", 4, 3)),
            &dense_linear("dense_up", 4, 3, vec![0.5; 12]),
            &dense_linear("dense_down", 3, 2, vec![0.5; 6]),
            &x,
        )
        .unwrap();
        assert_eq!(mixed.len(), 2);
        assert_eq!((backend.fused.get(), backend.sequential.get()), (1, 1));
    }

    #[test]
    fn moe_pin_hot_pins_router_and_shared_but_not_routed_experts() {
        use crate::exl3::format::RaggedExperts;
        use std::cell::RefCell;

        #[derive(Default)]
        struct PinRecorder {
            pinned: RefCell<Vec<String>>,
        }
        impl Exl3Backend for PinRecorder {
            fn name(&self) -> &'static str {
                "pin-recorder"
            }
            fn forward(
                &self,
                _linear: &Exl3Linear,
                _ragged: Option<&RaggedExperts>,
                _expert_idx: usize,
                _x: &[f32],
                _m: usize,
            ) -> Result<Vec<f32>> {
                unreachable!("pin test does not run forward")
            }
            fn pin_linear(&self, linear: &Exl3Linear) -> Result<bool> {
                self.pinned.borrow_mut().push(linear.key.clone());
                Ok(true)
            }
            fn pin_dense(&self, key: &str, _k: usize, _n: usize, _w: &DenseWeight) -> Result<()> {
                self.pinned.borrow_mut().push(key.to_string());
                Ok(())
            }
        }

        let dense = |key: &str| dense_linear(key, 2, 1, vec![1.0, 0.0]);
        let moe = MoeLayer {
            hidden: 2,
            inter: 1,
            n_experts: 2,
            topk: 1,
            routed_scaling: 1.0,
            norm_topk: true,
            gate: dense("moe.gate"),
            shared_gate: dense("moe.shared_expert_gate"),
            experts: (0..2)
                .map(|e| Expert {
                    gate: dense(&format!("moe.experts.{e}.gate_proj")),
                    up: dense(&format!("moe.experts.{e}.up_proj")),
                    down: dense(&format!("moe.experts.{e}.down_proj")),
                })
                .collect(),
            shared: Expert {
                gate: LinearW::Exl3(fake_exl3("moe.shared_expert.gate_proj", 2, 2)),
                up: dense("moe.shared_expert.up_proj"),
                down: dense("moe.shared_expert.down_proj"),
            },
            routed_counts: vec![0; 2],
            last_routed: Vec::new(),
        };
        let recorder = PinRecorder::default();
        moe.pin_hot(&recorder).unwrap();
        let pinned = recorder.pinned.borrow();
        assert_eq!(
            pinned.iter().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "moe.gate",
                "moe.shared_expert_gate",
                "moe.shared_expert.gate_proj",
                "moe.shared_expert.up_proj",
                "moe.shared_expert.down_proj",
            ]
        );
        assert!(pinned.iter().all(|k| !k.contains(".experts.")), "{pinned:?}");
        // Routed experts still count toward host dense bytes even though they stay on the device LRU.
        assert_eq!(moe.dense_bytes(), 10 * 8);
    }

    #[test]
    fn tiny_model_prefill_step_reset_and_prefix_reuse() {
        // group 64 reference spec exercises KVarN tile sealing after 64 tokens.
        let spec = KvarnSpec { id: 0, name: "kvarn_ref", k_bits: 0, v_bits: 0, group: 64 };
        let dir = build_tiny_model(spec);
        let mut m = Exl3Qwen4::open(&dir, Exl3BackendKind::Cpu, None).unwrap();
        assert!(m.backend_stats().is_none(), "CPU backend has no device weight cache");
        assert!(m.host_dense_bytes() > 0, "synthetic all-dense fixture reports host dense bytes");
        let logits = m.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(logits.len(), 16);
        assert!(logits.iter().all(|v| v.is_finite()));
        let step = m.step_plain(4).unwrap();
        assert_eq!(step.len(), 16);
        assert!(step.iter().all(|v| v.is_finite()));
        // Reset makes the same prompt produce the same logits.
        m.reset();
        let again = m.prefill(&[1, 2, 3]).unwrap();
        for (a, b) in logits.iter().zip(again.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        // Prefix reuse: prefill continues from existing tokens.
        let next = m.prefill(&[1, 2, 3, 5]).unwrap();
        assert_eq!(next.len(), 16);
        // Long enough to seal KVarN tiles (64 tokens) and then attend across the sealed boundary.
        m.reset();
        let ids: Vec<u32> = (0..70).map(|i| (i % 16) as u32).collect();
        let logits = m.prefill(&ids).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        let next = m.step_plain(1).unwrap();
        assert!(next.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancellation_resets_session_and_frees_kv() {
        let spec = KvarnSpec { id: 0, name: "kvarn_ref", k_bits: 0, v_bits: 0, group: 64 };
        let dir = build_tiny_model(spec);
        let mut m = Exl3Qwen4::open(&dir, Exl3BackendKind::Cpu, None).unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel("signal");
        let err = m.prefill_cancel(&[1, 2, 3], &cancel).unwrap_err();
        assert!(crate::serve::is_cancelled(&err).is_some());
        assert!(m.tokens().is_empty());
        // Session is usable again after reset.
        let logits = m.prefill(&[1, 2]).unwrap();
        assert_eq!(logits.len(), 16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Default)]
    struct FakePlacementState {
        /// Router logits handed back on each dense `...mlp.gate` call; exhausted falls back to CPU dense math.
        gate_logits: Mutex<VecDeque<Vec<f32>>>,
        calls: Mutex<Vec<String>>,
        pinned: Mutex<HashSet<String>>,
        refuse_after: Option<usize>,
        device_cache: bool,
    }

    #[derive(Clone)]
    struct FakePlacementBackend {
        state: Arc<FakePlacementState>,
    }

    impl FakePlacementBackend {
        fn new(device_cache: bool, gate_logits: Vec<Vec<f32>>, refuse_after: Option<usize>) -> Self {
            Self {
                state: Arc::new(FakePlacementState {
                    gate_logits: Mutex::new(gate_logits.into()),
                    calls: Mutex::new(Vec::new()),
                    pinned: Mutex::new(HashSet::new()),
                    refuse_after,
                    device_cache,
                }),
            }
        }

        fn calls(&self) -> Vec<String> {
            self.state.calls.lock().unwrap().clone()
        }

        fn pinned_count(&self) -> usize {
            self.state.pinned.lock().unwrap().len()
        }
    }

    impl Exl3Backend for FakePlacementBackend {
        fn name(&self) -> &'static str {
            "fake-placement"
        }

        fn forward(
            &self,
            linear: &Exl3Linear,
            _ragged: Option<&RaggedExperts>,
            _expert_idx: usize,
            _x: &[f32],
            m: usize,
        ) -> Result<Vec<f32>> {
            Ok(vec![0.0; m * linear.n])
        }

        fn forward_dense(
            &self,
            key: &str,
            k: usize,
            n: usize,
            w: &DenseWeight,
            x: &[f32],
            m: usize,
        ) -> Result<Vec<f32>> {
            if key.ends_with(".mlp.gate") {
                if let Some(logits) = self.state.gate_logits.lock().unwrap().pop_front() {
                    anyhow::ensure!(logits.len() == n, "fake router logits {} != {n} experts", logits.len());
                    return Ok(logits);
                }
            }
            w.forward_cpu(key, k, n, x, m)
        }

        fn forward_swiglu(
            &self,
            gate: &Exl3Linear,
            up: &Exl3Linear,
            down: &Exl3Linear,
            _x: &[f32],
        ) -> Result<Vec<f32>> {
            anyhow::ensure!(up.n == gate.n && down.k == gate.n, "fake SwiGLU shape mismatch");
            Ok(vec![0.0; down.n])
        }

        fn pin_linear(&self, linear: &Exl3Linear) -> Result<bool> {
            self.state.calls.lock().unwrap().push(linear.key.clone());
            let mut pinned = self.state.pinned.lock().unwrap();
            if pinned.contains(&linear.key) {
                return Ok(true);
            }
            if self.state.refuse_after.is_some_and(|max| pinned.len() >= max) {
                return Ok(false);
            }
            pinned.insert(linear.key.clone());
            Ok(true)
        }

        fn stats(&self) -> Option<BackendStats> {
            self.state.device_cache.then(BackendStats::default)
        }
    }

    fn layer0_expert_keys(expert: usize) -> Vec<String> {
        ["gate_proj", "up_proj", "down_proj"]
            .iter()
            .map(|proj| format!("model.language_model.layers.0.mlp.experts.{expert}.{proj}"))
            .collect()
    }

    fn layer0_routed_counts(m: &Exl3Qwen4) -> Vec<u64> {
        match &m.layers[0] {
            Block::Linear { moe, .. } | Block::Full { moe, .. } => moe.routed_counts.clone(),
        }
    }

    fn open_exl3_expert_model_with(fake: &FakePlacementBackend) -> (Exl3Qwen4, PathBuf) {
        open_exl3_expert_model_with_backend(Box::new(fake.clone()))
    }

    fn open_exl3_expert_model_with_backend(backend: Box<dyn Exl3Backend>) -> (Exl3Qwen4, PathBuf) {
        let spec = KvarnSpec { id: 0, name: "kvarn_ref", k_bits: 0, v_bits: 0, group: 64 };
        let dir = build_tiny_model_with(spec, 128, true);
        let mut m = Exl3Qwen4::open(&dir, Exl3BackendKind::Cpu, None).unwrap();
        m.backend = backend;
        (m, dir)
    }

    #[derive(Default)]
    struct FakePrefetchState {
        gate_logits: Mutex<VecDeque<Vec<f32>>>,
        prefetched: Mutex<Vec<String>>,
        events: Mutex<Vec<String>>,
        fail_prefetch: bool,
    }

    #[derive(Clone)]
    struct FakePrefetchBackend {
        state: Arc<FakePrefetchState>,
    }

    impl FakePrefetchBackend {
        fn new(gate_logits: Vec<Vec<f32>>, fail_prefetch: bool) -> Self {
            Self {
                state: Arc::new(FakePrefetchState {
                    gate_logits: Mutex::new(gate_logits.into()),
                    prefetched: Mutex::new(Vec::new()),
                    events: Mutex::new(Vec::new()),
                    fail_prefetch,
                }),
            }
        }

        fn prefetch_calls(&self) -> Vec<String> {
            self.state.prefetched.lock().unwrap().clone()
        }

        fn events(&self) -> Vec<String> {
            self.state.events.lock().unwrap().clone()
        }
    }

    impl Exl3Backend for FakePrefetchBackend {
        fn name(&self) -> &'static str {
            "fake-prefetch"
        }

        fn forward(
            &self,
            linear: &Exl3Linear,
            _ragged: Option<&RaggedExperts>,
            _expert_idx: usize,
            _x: &[f32],
            m: usize,
        ) -> Result<Vec<f32>> {
            self.state.events.lock().unwrap().push(format!("forward:{}", linear.key));
            Ok(vec![0.0; m * linear.n])
        }

        fn forward_dense(
            &self,
            key: &str,
            k: usize,
            n: usize,
            w: &DenseWeight,
            x: &[f32],
            m: usize,
        ) -> Result<Vec<f32>> {
            self.state.events.lock().unwrap().push(format!("dense:{key}"));
            if key.ends_with(".mlp.gate") {
                if let Some(logits) = self.state.gate_logits.lock().unwrap().pop_front() {
                    anyhow::ensure!(logits.len() == n, "fake router logits {} != {n} experts", logits.len());
                    return Ok(logits);
                }
            }
            w.forward_cpu(key, k, n, x, m)
        }

        fn forward_swiglu(
            &self,
            gate: &Exl3Linear,
            up: &Exl3Linear,
            down: &Exl3Linear,
            _x: &[f32],
        ) -> Result<Vec<f32>> {
            anyhow::ensure!(up.n == gate.n && down.k == gate.n, "fake SwiGLU shape mismatch");
            self.state.events.lock().unwrap().push(format!("swiglu:{}", gate.key));
            Ok(vec![0.0; down.n])
        }

        fn prefetch_linear(&self, linear: &Exl3Linear) -> Result<()> {
            self.state.prefetched.lock().unwrap().push(linear.key.clone());
            self.state.events.lock().unwrap().push(format!("prefetch:{}", linear.key));
            if self.state.fail_prefetch {
                anyhow::bail!("fake prefetch failure for {}", linear.key);
            }
            Ok(())
        }

        fn stats(&self) -> Option<BackendStats> {
            Some(BackendStats::default())
        }
    }

    fn layer0_last_routed(m: &Exl3Qwen4) -> Vec<usize> {
        match &m.layers[0] {
            Block::Linear { moe, .. } | Block::Full { moe, .. } => moe.last_routed.clone(),
        }
    }

    #[test]
    fn prefetch_uses_previous_token_routing_before_the_layer_compute() {
        // Token 1 routes to expert 1, token 2 to expert 0, token 3 to expert 1.
        let logits = vec![vec![0.0, 10.0], vec![10.0, 0.0], vec![0.0, 10.0]];
        let fake = FakePrefetchBackend::new(logits, false);
        let (mut m, dir) = open_exl3_expert_model_with_backend(Box::new(fake.clone()));

        m.step_plain(1).unwrap();
        assert_eq!(layer0_last_routed(&m), vec![1], "routing is recorded in top-k order");
        assert!(fake.prefetch_calls().is_empty(), "the first token has no previous routing to prefetch");
        assert!(!fake.events().iter().any(|e| e.starts_with("prefetch:")), "{:?}", fake.events());

        let before = fake.events().len();
        m.step_plain(2).unwrap();
        let first_routed = layer0_expert_keys(1);
        assert_eq!(layer0_last_routed(&m), vec![0], "the second token's routing replaces the previous one");
        assert_eq!(fake.prefetch_calls(), first_routed, "token 2 prefetches token 1's routed expert gate/up/down");
        let events = fake.events();
        let step2 = &events[before..];
        let want_prefix: Vec<String> = first_routed.iter().map(|k| format!("prefetch:{k}")).collect();
        assert_eq!(
            &step2[..want_prefix.len()],
            &want_prefix[..],
            "prefetch runs at the start of the layer, before its forwards: {step2:?}"
        );
        assert!(
            step2.iter().any(|e| e == &format!("swiglu:{}", layer0_expert_keys(0)[0])),
            "token 2 computes the expert it routes to: {step2:?}"
        );

        // The third token prefetches token 2's expert 0, proving `last_routed` keeps updating.
        m.step_plain(3).unwrap();
        let mut want_all = first_routed.clone();
        want_all.extend(layer0_expert_keys(0));
        assert_eq!(fake.prefetch_calls(), want_all);
        assert_eq!(layer0_last_routed(&m), vec![1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefetch_failure_does_not_fail_the_token_step() {
        let logits = vec![vec![0.0, 10.0], vec![10.0, 0.0]];
        let fake = FakePrefetchBackend::new(logits, true);
        let (mut m, dir) = open_exl3_expert_model_with_backend(Box::new(fake.clone()));

        let first = m.step_plain(1).unwrap();
        assert_eq!(first.len(), 16);
        // Token 2 triggers the failing prefetch of token 1's routed expert; the token must still complete.
        let second = m.step_plain(2).unwrap();
        assert_eq!(second.len(), 16);
        assert!(second.iter().all(|v| v.is_finite()));
        assert_eq!(layer0_last_routed(&m), vec![0]);
        assert_eq!(fake.prefetch_calls(), layer0_expert_keys(1), "the prefetch was attempted");
        assert_eq!(m.tokens(), [1, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn placement_order_ranks_count_then_layer_then_expert() {
        let items = vec![
            (2u64, 1usize, 0usize),
            (2, 0, 1),
            (2, 0, 0),
            (5, 1, 1),
            (1, 0, 0),
        ];
        assert_eq!(
            placement_order(items),
            vec![(5, 1, 1), (2, 0, 0), (2, 0, 1), (2, 1, 0), (1, 0, 0)]
        );
    }

    #[test]
    fn prefill_pins_the_most_used_routed_expert_first() {
        // 3 tokens route to experts 1, 1, 0: counts [1, 2] -> expert 1 ranked before expert 0.
        let logits = vec![vec![0.0, 10.0], vec![0.0, 10.0], vec![10.0, 0.0]];
        let fake = FakePlacementBackend::new(true, logits, None);
        let (mut m, dir) = open_exl3_expert_model_with(&fake);
        let out = m.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(out.len(), 16);
        assert_eq!(layer0_routed_counts(&m), vec![1, 2]);
        let mut want = layer0_expert_keys(1);
        want.extend(layer0_expert_keys(0));
        assert_eq!(fake.calls(), want);
        assert_eq!(fake.pinned_count(), 6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn placement_stops_when_admission_is_refused_mid_expert() {
        // Only two pins are admitted: expert 1's gate/up succeed, its down is refused; all three are attempted
        // and the loop stops before touching expert 0.
        let logits = vec![vec![0.0, 10.0], vec![0.0, 10.0], vec![10.0, 0.0]];
        let fake = FakePlacementBackend::new(true, logits, Some(2));
        let (mut m, dir) = open_exl3_expert_model_with(&fake);
        m.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(fake.calls(), layer0_expert_keys(1));
        assert_eq!(fake.pinned_count(), 2);
        assert!(!fake.calls().iter().any(|k| k.contains(".experts.0.")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn routing_counts_accumulate_across_prefills_with_deterministic_ties() {
        // Prefill 1 selects expert 0 once; prefill 2 selects expert 1 once without reset.
        let logits = vec![vec![10.0, 0.0], vec![0.0, 10.0]];
        let fake = FakePlacementBackend::new(true, logits, None);
        let (mut m, dir) = open_exl3_expert_model_with(&fake);
        m.prefill(&[1]).unwrap();
        let first = fake.calls();
        assert_eq!(first, layer0_expert_keys(0));
        assert_eq!(layer0_routed_counts(&m), vec![1, 0]);
        // Accumulated counts are [1, 1]: the tie breaks to expert 0 (lower index) first, then expert 1. Expert 0
        // is already pinned, so it is a cheap re-pin; only counts surviving the first prefill produce this order.
        m.prefill(&[2]).unwrap();
        assert_eq!(layer0_routed_counts(&m), vec![1, 1]);
        let all = fake.calls();
        assert_eq!(&all[..first.len()], &first[..]);
        let mut want_second = layer0_expert_keys(0);
        want_second.extend(layer0_expert_keys(1));
        assert_eq!(&all[first.len()..], &want_second[..]);
        assert_eq!(fake.pinned_count(), 6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn placement_is_skipped_without_a_device_weight_cache() {
        let logits = vec![vec![0.0, 10.0]];
        let fake = FakePlacementBackend::new(false, logits, None);
        let (mut m, dir) = open_exl3_expert_model_with(&fake);
        m.prefill(&[1]).unwrap();
        assert_eq!(layer0_routed_counts(&m), vec![0, 1], "counts are still recorded on the host");
        assert!(fake.calls().is_empty(), "no routed pins without a device cache");
        m.place_hot_experts().unwrap();
        assert!(fake.calls().is_empty(), "direct placement is also a no-op without a device cache");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
