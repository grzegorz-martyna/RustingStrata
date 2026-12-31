//! `rustingstrata generate` and `rustingstrata chat` for EXL3 Qwen4 checkpoint directories.
//!
//! The model is text-only and uses the EXL3 Qwen4 runtime directly (CPU or CUDA trellis backend), matching the
//! backend selection of `serve_exl3_model`. Generation checks the shared shutdown token at every token boundary and
//! resets the model on abort so unshared KVarN tiles are freed.

use super::qwen4::{probe, Exl3Qwen4};
use super::Exl3BackendKind;
use crate::cancel::{Boundary, CancellationToken};
use crate::chat::{Msg, Template};
use crate::ops::Sampler;
use crate::tokenizer::Tokenizer;
use anyhow::Context;
use std::collections::VecDeque;
use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Qwen4's think tags, assembled from escapes so the source stays free of template markup.
#[cfg(test)]
const THINK_OPEN: &str = "\u{3c}think\u{3e}";
const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

/// Result of one decoded turn (or the tokens produced before an abort).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    /// Generated token ids, not including the EOS token that ended the turn.
    pub tokens: Vec<u32>,
    /// The model emitted an EOS token.
    pub stopped: bool,
    /// Set when the shared shutdown token fired; the string is the disclosure line to print.
    pub cancelled: Option<String>,
}

/// Reject multimodal flags on an EXL3 Qwen4 checkpoint (its runtime is text-only).
pub fn ensure_text_only(image: &[String], video: Option<&Path>) -> anyhow::Result<()> {
    anyhow::ensure!(image.is_empty(), "--image is not supported for EXL3 Qwen4 checkpoints (text only)");
    anyhow::ensure!(video.is_none(), "--video is not supported for EXL3 Qwen4 checkpoints (text only)");
    Ok(())
}

/// Open an EXL3 Qwen4 checkpoint with the same backend choice as `serve_exl3_model`: CUDA on the first `--device`
/// with `--gpu`, else the CPU reference backend.
fn open(root: &Path, gpu: bool, device: usize) -> anyhow::Result<Exl3Qwen4> {
    let (kind, handle) = if gpu {
        let g = crate::cuda::Gpu::new(device)?;
        (Exl3BackendKind::Cuda, Some(Arc::new(g)))
    } else {
        (Exl3BackendKind::Cpu, None)
    };
    Exl3Qwen4::open(root, kind, handle)
        .with_context(|| format!("opening EXL3 Qwen4 checkpoint {}", root.display()))
}

/// Prompt plus reply limit for an EXL3 checkpoint (`--ctx` when given, else the model's trained context).
fn ctx_limit(cfg: &super::qwen4::Qwen4Config) -> usize {
    crate::ctx_limit(cfg.max_position_embeddings).min(cfg.max_position_embeddings)
}

/// Thinking-phase state used by `chat` (phase temperatures and `--thinking-budget`); `generate` keeps raw sampling.
struct ThinkControl {
    in_think: bool,
    saw_close: bool,
    budget: usize,
    base_temp: f32,
    tail: String,
}

impl ThinkControl {
    fn new(think: bool, budget: usize, base_temp: f32) -> Self {
        Self { in_think: think, saw_close: !think, budget, base_temp, tail: String::new() }
    }

    /// Note the text just emitted; detects the closing think tag even when it spans tokens.
    fn observe(&mut self, s: &str) {
        self.tail.push_str(s);
        while self.tail.len() > 64 {
            let n = self.tail.char_indices().nth(1).map_or(self.tail.len(), |(i, _)| i);
            self.tail.drain(..n);
        }
        if self.in_think && self.tail.contains(THINK_CLOSE) {
            self.in_think = false;
            self.saw_close = true;
        }
    }
}

/// Decode up to `limit` tokens after `logits`, streaming complete text into `out`. `think` is `Some` for `chat`
/// (Qwen4 template phase temperatures and the optional thinking budget) and `None` for raw `generate`.
fn decode_turn(
    m: &mut Exl3Qwen4,
    tok: &Tokenizer,
    mut logits: Vec<f32>,
    limit: usize,
    smp: &mut Sampler,
    cancel: &CancellationToken,
    out: &mut dyn Write,
    mut think: Option<ThinkControl>,
) -> anyhow::Result<Generation> {
    let eos = tok.eos_ids();
    let (mut tokens, mut start, mut stopped) = (Vec::new(), 0usize, false);
    let mut forced: VecDeque<u32> = VecDeque::new();
    while tokens.len() < limit {
        if let Err(e) = cancel.check(Boundary::Token) {
            m.reset();
            let msg = crate::serve::is_cancelled(&e).map_or_else(|| format!("{e:#}"), |c| c.disclosure.clone());
            return Ok(Generation { tokens, stopped, cancelled: Some(msg) });
        }
        if let Some(c) = think.as_mut() {
            smp.temp = smp.phase_temp(c.in_think, c.base_temp);
        }
        let (next, is_forced) = if let Some(t) = forced.pop_front() {
            (t, true)
        } else {
            match smp.pick(&logits) {
                Ok(i) => (i as u32, false),
                Err(e) => {
                    m.reset();
                    return Err(e);
                }
            }
        };
        if !is_forced && eos.contains(&next) {
            stopped = true;
            break;
        }
        tokens.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&tokens[start..]).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && !s.is_empty() {
            start = tokens.len();
            out.write_all(s.as_bytes())?;
            out.flush()?;
            if let Some(c) = think.as_mut() {
                c.observe(&s);
            }
        }
        if tokens.len() < limit {
            logits = match m.step(next, cancel) {
                Ok(l) => l,
                Err(e) => {
                    m.reset();
                    if let Some(c) = crate::serve::is_cancelled(&e) {
                        return Ok(Generation { tokens, stopped, cancelled: Some(c.disclosure.clone()) });
                    }
                    return Err(e);
                }
            };
        }
        // Once the budget inside the think block is spent, force the template's bare closing tag and keep going.
        if let Some(c) = think.as_mut()
            && c.budget > 0
            && c.in_think
            && !c.saw_close
            && tokens.len() >= c.budget
            && tokens.len() < limit
            && forced.is_empty()
        {
            let mut close = tok.encode(THINK_CLOSE)?;
            close.truncate(limit - tokens.len());
            if !close.is_empty() {
                forced.extend(close);
                c.in_think = false;
                c.saw_close = true;
            }
        }
    }
    Ok(Generation { tokens, stopped, cancelled: None })
}

/// Render the Qwen4 chat prompt and its effective thinking switch.
fn chat_prompt(msgs: &[Msg], think_default: bool, preserve: bool, effort: Option<&str>) -> (String, bool) {
    let (tpl, think) = Template::Qwen4 { effort: None }.with_effort(effort, Some(think_default));
    let think = think.unwrap_or(think_default);
    (tpl.render(msgs, &[], think, preserve, true), think)
}

fn read_prompt(prompt: &str) -> anyhow::Result<String> {
    if prompt != "-" {
        return Ok(prompt.to_string());
    }
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s)?;
    Ok(s)
}

/// `rustingstrata generate` for an EXL3 Qwen4 checkpoint: raw prompt (no chat template), sampled with the engine's
/// sampling flags, streaming decoded text to stdout, then a short prefill/decode timing line.
pub fn generate(
    root: &Path,
    prompt: &str,
    n: usize,
    gpu: bool,
    device: usize,
    sampler: Sampler,
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    let prompt = read_prompt(prompt)?;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    generate_to(root, &prompt, n, gpu, device, sampler, cancel, &mut out).map(|_| ())
}

fn generate_to(
    root: &Path,
    prompt: &str,
    n: usize,
    gpu: bool,
    device: usize,
    mut sampler: Sampler,
    cancel: &CancellationToken,
    out: &mut dyn Write,
) -> anyhow::Result<Generation> {
    let cfg = probe(root)?;
    let tok = Tokenizer::from_hf_dir(root)?;
    let mut m = open(root, gpu, device)?;
    let max_ctx = ctx_limit(&cfg);
    let ids = tok.encode(prompt).context("cannot encode prompt")?;
    anyhow::ensure!(!ids.is_empty(), "empty prompt");
    anyhow::ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    let prefill_t = Instant::now();
    let logits = match m.prefill_cancel(&ids, cancel) {
        Ok(l) => l,
        Err(e) => {
            if let Some(c) = crate::serve::is_cancelled(&e) {
                m.reset();
                crate::say!("{}", c.disclosure);
                return Ok(Generation { tokens: Vec::new(), stopped: false, cancelled: Some(c.disclosure.clone()) });
            }
            return Err(e);
        }
    };
    let prefill_s = prefill_t.elapsed().as_secs_f64();
    let limit = n.min(max_ctx - ids.len());
    let decode_t = Instant::now();
    let mut outcome = decode_turn(&mut m, &tok, logits, limit, &mut sampler, cancel, out, None)?;
    let decode_s = decode_t.elapsed().as_secs_f64();
    writeln!(out)?;
    out.flush()?;
    if let Some(msg) = &outcome.cancelled {
        m.reset();
        crate::say!("{msg}");
        return Ok(outcome);
    }
    if outcome.tokens.len() == limit && limit < n {
        eprintln!("(stopped: the context is full at {} tokens; raise --ctx)", max_ctx);
    }
    let prefill_tps = ids.len() as f64 / prefill_s.max(1e-9);
    // The last token of a `limit`-long reply is never fed back, so it has no decode step to time; an EOS stop
    // did run a step for every emitted token.
    let steps = if outcome.stopped { outcome.tokens.len() } else { outcome.tokens.len().saturating_sub(1) };
    let decode_tps = if steps == 0 { 0.0 } else { steps as f64 / decode_s.max(1e-9) };
    crate::say!("prompt {} tok {:.2} tok/s | gen {} tok {:.2} tok/s", ids.len(), prefill_tps, outcome.tokens.len(), decode_tps);
    outcome.cancelled = None;
    Ok(outcome)
}

/// Interactive `rustingstrata chat` for an EXL3 Qwen4 checkpoint, using the Qwen4 chat template with an optional
/// system prompt. The earlier reply is kept in the history and its token prefix is reused when it matches.
pub fn chat(
    root: &Path,
    system: Option<&str>,
    n: usize,
    gpu: bool,
    device: usize,
    sampler: Sampler,
    think_default: bool,
    preserve: bool,
    thinking_budget: usize,
    effort: Option<&str>,
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut input = stdin.lock();
    let mut out = stdout.lock();
    chat_with_io(
        root, system, n, gpu, device, sampler, think_default, preserve, thinking_budget, effort, cancel,
        &mut input, &mut out,
    )
}

#[allow(clippy::too_many_arguments)]
fn chat_with_io(
    root: &Path,
    system: Option<&str>,
    n: usize,
    gpu: bool,
    device: usize,
    sampler: Sampler,
    think_default: bool,
    preserve: bool,
    thinking_budget: usize,
    effort: Option<&str>,
    cancel: &CancellationToken,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
) -> anyhow::Result<()> {
    let cfg = probe(root)?;
    let tok = Tokenizer::from_hf_dir(root)?;
    let mut m = open(root, gpu, device)?;
    let max_ctx = ctx_limit(&cfg);
    let mut msgs: Vec<Msg> = system.into_iter().map(|s| Msg::new("system", s)).collect();
    let base_temp = sampler.temp;
    let mut smp = sampler;
    loop {
        if cancel.cancelled() {
            m.reset();
            crate::say!("{}", crate::cancel::disclosure(Boundary::Token, cancel));
            return Ok(());
        }
        write!(out, "{}", crate::term::prompt())?;
        out.flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        if cancel.cancelled() {
            m.reset();
            crate::say!("{}", crate::cancel::disclosure(Boundary::Token, cancel));
            return Ok(());
        }
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        msgs.push(Msg::new("user", line));
        let (prompt, think) = chat_prompt(&msgs, think_default, preserve, effort);
        let ids = tok.encode(&prompt).context("cannot encode prompt")?;
        anyhow::ensure!(!ids.is_empty(), "cannot encode prompt");
        if ids.len() >= max_ctx {
            eprintln!("(the prompt is {} tokens, more than --ctx {}; the message was not sent)", ids.len(), max_ctx);
            msgs.pop();
            continue;
        }
        let keep = if m.tokens().len() < ids.len() && ids.starts_with(m.tokens()) {
            m.tokens().len()
        } else {
            m.reset();
            0
        };
        crate::term::reused(keep);
        let logits = match m.prefill_cancel(&ids[keep..], cancel) {
            Ok(l) => l,
            Err(e) => {
                if let Some(c) = crate::serve::is_cancelled(&e) {
                    m.reset();
                    crate::say!("{}", c.disclosure);
                    return Ok(());
                }
                return Err(e);
            }
        };
        let limit = n.min(max_ctx - ids.len());
        smp.hist.clear(); // penalties count this reply only, not earlier turns
        smp.temp = base_temp;
        let ctl = ThinkControl::new(think, thinking_budget, smp.temp);
        let reply = decode_turn(&mut m, &tok, logits, limit, &mut smp, cancel, out, Some(ctl))?;
        writeln!(out)?;
        out.flush()?;
        if let Some(msg) = &reply.cancelled {
            m.reset();
            crate::say!("{msg}");
            return Ok(());
        }
        if reply.tokens.len() == limit && limit < n {
            eprintln!("(stopped: the context is full at {} tokens; raise --ctx)", max_ctx);
        }
        let text = tok.decode(&reply.tokens).unwrap_or_default();
        msgs.push(Msg::new("assistant", &text));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::qwen4::probe;
    use crate::exl3::safetensors::Dtype;
    use std::io::Cursor;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let p = std::env::temp_dir().join(format!("strata-exl3-cli-{tag}-{}-{nanos}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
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
            header.insert(name.to_string(), serde_json::json!({"dtype": dtype_s, "shape": shape, "data_offsets": [start, end]}));
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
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

    /// Byte -> the Unicode character GPT-2's byte-level BPE uses for it.
    fn gpt2_char(b: u8) -> char {
        let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if printable(b as u32) {
            return char::from(b);
        }
        let mut n = 0u32;
        for x in 0..=255u32 {
            if !printable(x) {
                if x == b as u32 {
                    return char::from_u32(256 + n).unwrap();
                }
                n += 1;
            }
        }
        unreachable!()
    }

    /// A tiny Qwen4 EXL3 checkpoint with a real HuggingFace tokenizer (260-token byte-level BPE: 256 bytes plus
    /// the Qwen4 special tokens). Its `lm_head` only rewards ASCII `a` and `b`, so greedy decoding streams text.
    fn tiny_checkpoint() -> (TempDir, PathBuf) {
        let tmp = TempDir::new("fixture");
        let dir = tmp.0.clone();
        let vocab = 260usize;
        let config = serde_json::json!({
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
                "vocab_size": vocab,
                "eos_token_id": 257,
                "max_position_embeddings": 256,
                "routed_scaling_factor": 1.0,
                "norm_topk_prob": true,
                "model_type": "qwen4_moe_text"
            }
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

        let add = |id: u32, content: &str, special: bool| serde_json::json!({
            "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": special
        });
        let mut vocab_map = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab_map.insert(gpt2_char(b).to_string(), serde_json::json!(b as u32));
        }
        let specials = [("<|im_start|>", 256u32), ("<|im_end|>", 257), (THINK_OPEN, 258), (THINK_CLOSE, 259)];
        let tok_json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": specials.iter().map(|(s, id)| add(*id, s, true)).collect::<Vec<_>>(),
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab_map, "merges": []
            }
        });
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        std::fs::write(dir.join("generation_config.json"), serde_json::json!({"eos_token_id": 257}).to_string()).unwrap();

        let h = 2usize;
        let d = 128usize;
        let hd = 64usize;
        let inter = 64usize;
        let rank = 8usize;
        let mut ts: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, vals: Vec<f32>| ts.push(f32_tensor(name, shape, &vals));
        let zero = |n: usize| vec![0f32; n];
        let ones = |n: usize| vec![1f32; n];
        let small = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.05).collect()
        };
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
            push(&format!("{ep}.gate_proj.weight"), vec![inter, d], small(inter * d, 1.1 + e as f32));
            push(&format!("{ep}.up_proj.weight"), vec![inter, d], small(inter * d, 1.2 + e as f32));
            push(&format!("{ep}.down_proj.weight"), vec![d, inter], small(d * inter, 1.3 + e as f32));
        }
        push(&format!("{mp}.shared_expert.gate_proj.weight"), vec![inter, d], small(inter * d, 1.4));
        push(&format!("{mp}.shared_expert.up_proj.weight"), vec![inter, d], small(inter * d, 1.5));
        push(&format!("{mp}.shared_expert.down_proj.weight"), vec![d, inter], small(d * inter, 1.6));
        let fp = "model.language_model.hyper_connection_mixer";
        push(&format!("{fp}.hc_norm.weight"), vec![h * d], zero(h * d));
        push(&format!("{fp}.input_mix_weight_down.weight"), vec![rank, h * d], small(rank * h * d, 1.7));
        push(&format!("{fp}.input_mix_weight_up.weight"), vec![h * d, rank], small(h * d * rank, 1.8));
        // lm_head: only ASCII 'a' (97) and 'b' (98) get non-zero rows with opposite signs; one of them is always the
        // maximum, so the tiny model streams readable bytes instead of EOS or random binary.
        let mut lm = zero(vocab * d);
        for j in 0..d {
            lm[97 * d + j] = 100.0;
            lm[98 * d + j] = -100.0;
        }
        push("lm_head.weight", vec![vocab, d], lm);
        let refs: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> =
            ts.iter().map(|(n, d, s, b)| (n.as_str(), d.clone(), s.clone(), b.clone())).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs);
        (tmp, dir)
    }

    fn greedy() -> Sampler {
        Sampler::greedy()
    }

    #[test]
    fn exl3_generate_streams_text_and_reports_tokens() {
        let (_tmp, dir) = tiny_checkpoint();
        assert!(crate::serve::is_exl3_dir(&dir));
        let tok = Tokenizer::from_hf_dir(&dir).unwrap();
        let mut out = Vec::new();
        let cancel = CancellationToken::new();
        let outcome = generate_to(&dir, "hello", 4, false, 0, greedy(), &cancel, &mut out).unwrap();
        assert!(outcome.cancelled.is_none());
        assert_eq!(outcome.tokens.len(), 4);
        assert!(!outcome.stopped, "the tiny model never emits EOS");
        assert!(outcome.tokens.iter().all(|&t| t == 97 || t == 98), "{:?}", outcome.tokens);
        let text = String::from_utf8(out).unwrap();
        let text = text.trim_end_matches('\n');
        assert!(!text.is_empty());
        assert!(text.chars().all(|c| c == 'a' || c == 'b'), "{text:?}");
        assert_eq!(text, tok.decode(&outcome.tokens).unwrap());
    }

    #[test]
    fn exl3_generate_aborts_cleanly_on_cancellation() {
        let (_tmp, dir) = tiny_checkpoint();
        let mut out = Vec::new();
        let cancel = CancellationToken::new();
        cancel.cancel("signal");
        let outcome = generate_to(&dir, "hello", 8, false, 0, greedy(), &cancel, &mut out).unwrap();
        let msg = outcome.cancelled.expect("a cancelled run reports its disclosure");
        assert!(msg.contains("token boundary"), "{msg}");
        assert_eq!(outcome.tokens.len(), 0);
        assert!(out.is_empty(), "no partial text before the prefill token: {out:?}");
    }

    #[test]
    fn exl3_chat_runs_qwen4_template_and_streams_reply() {
        let (_tmp, dir) = tiny_checkpoint();
        let mut input = Cursor::new(b"hello\n".to_vec());
        let mut out = Vec::new();
        let cancel = CancellationToken::new();
        chat_with_io(
            &dir, Some("Be brief."), 2, false, 0, greedy(), true, false, 0, None, &cancel,
            &mut input, &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        let text = text.strip_suffix("> ").unwrap_or(&text);
        assert!(text.starts_with("> "), "{text:?}");
        let reply = text["> ".len()..].trim_end_matches('\n');
        assert_eq!(reply.len(), 2, "{text:?}");
        assert!(reply.chars().all(|c| c == 'a' || c == 'b'), "{text:?}");
    }

    #[test]
    fn exl3_chat_prompt_uses_qwen4_template_and_system() {
        let msgs = [Msg::new("system", "Be brief."), Msg::new("user", "Hi")];
        let (p, think) = chat_prompt(&msgs, true, false, None);
        assert!(think);
        assert!(p.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"), "{p}");
        assert!(p.contains("<|im_start|>system\nBe brief.<|im_end|>\n"), "{p}");
        assert!(p.ends_with(&format!("<|im_start|>assistant\n{THINK_OPEN}")), "{p}");
        let (p, think) = chat_prompt(&msgs, true, false, Some("off"));
        assert!(!think);
        assert!(p.contains("Reasoning effort is set to off."), "{p}");
        assert!(p.ends_with(&format!("<|im_start|>assistant\n{THINK_OPEN}{THINK_CLOSE}")), "{p}");
    }

    #[test]
    fn exl3_rejects_media_flags_clearly() {
        assert!(ensure_text_only(&[], None).is_ok());
        let e = ensure_text_only(&["cat.png".into()], None).unwrap_err();
        assert!(format!("{e:#}").contains("--image is not supported"), "{e:#}");
        let e = ensure_text_only(&[], Some(Path::new("clip.mp4"))).unwrap_err();
        assert!(format!("{e:#}").contains("--video is not supported"), "{e:#}");
    }

    #[test]
    fn tiny_checkpoint_probe_matches_tokenizer() {
        let (_tmp, dir) = tiny_checkpoint();
        let cfg = probe(&dir).unwrap();
        let tok = Tokenizer::from_hf_dir(&dir).unwrap();
        assert_eq!(cfg.vocab_size, tok.vocab_size());
        assert_eq!(tok.encode("hello").unwrap().len(), 5);
        assert_eq!(tok.decode(&[97, 98]).unwrap(), "ab");
    }
}
