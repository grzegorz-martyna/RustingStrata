//! EXL3 Qwen4 evaluation path used by `rustingstrata bench`, `perplexity` and `kl`.
//!
//! The reusable pieces live here: opening the checkpoint on CPU/CUDA, validating bench/context/KV flags, timed
//! greedy bench passes, the chunk scoring walk shared with the GGUF perplexity path, the STRKREF header targets
//! and the per-position KL accumulator. `src/main.rs` keeps the CLI options, printing and file glue.

use super::qwen4::Exl3Qwen4;
use super::Exl3BackendKind;
use crate::cancel::{Boundary, CancellationToken};
use crate::klref::{self, KlSummary, RefHeader};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Open an EXL3 Qwen4 checkpoint for evaluation: CUDA on `device` with `--gpu`, else the CPU reference backend.
/// A CUDA init failure names `--gpu` and the CPU alternative instead of only the driver error.
pub fn open(root: &Path, gpu: bool, device: usize) -> Result<Exl3Qwen4> {
    let (kind, handle) = if gpu {
        let g = crate::cuda::Gpu::new(device)
            .with_context(|| format!("--gpu: cannot open CUDA device {device} for EXL3 evaluation (run without --gpu for the CPU backend)"))?;
        (Exl3BackendKind::Cuda, Some(Arc::new(g)))
    } else {
        (Exl3BackendKind::Cpu, None)
    };
    Exl3Qwen4::open(root, kind, handle).with_context(|| format!("opening EXL3 Qwen4 checkpoint {}", root.display()))
}

/// Validate `bench` prompt lengths and decode length before the weights are loaded: the prefill of `max(pp)`
/// tokens and `tg` decoded tokens need `max(pp) + tg <= max_position_embeddings` in the EXL3 runtime.
pub fn check_bench_shape(pp: &[usize], tg: usize, max_pos: usize) -> Result<()> {
    let Some(&max_pp) = pp.iter().max() else { bail!("bench needs at least one --pp length") };
    let needed = max_pp.checked_add(tg).context("benchmark context overflow")?;
    ensure!(
        needed <= max_pos,
        "--pp {max_pp} + --tg {tg} = {needed} tokens exceeds the model context {max_pos}; lower --pp or --tg"
    );
    Ok(())
}

/// Ensure a chunk/reference context length fits the model's trained maximum (the EXL3 runtime cannot run past it).
pub fn check_context(n_ctx: usize, max_pos: usize, what: &str) -> Result<()> {
    ensure!(n_ctx <= max_pos, "{what} {n_ctx} exceeds the model context {max_pos}");
    Ok(())
}

/// Reject non-default `--kv`/`--k`/`--v` on an EXL3 checkpoint: its KVarN KV cache spec comes from
/// `STRATA_EXL3_KVARN` (default `kvarn4v2`), not the GGUF flags.
pub fn check_kv_flags(kv: &str, k: Option<&str>, v: Option<&str>) -> Result<()> {
    if kv != "f16" || k.is_some() || v.is_some() {
        bail!("--kv/--k/--v do not apply to EXL3 Qwen4 checkpoints: select the KVarN KV cache spec with STRATA_EXL3_KVARN (default kvarn4v2)");
    }
    Ok(())
}

/// The KVarN spec name `Exl3Qwen4::open` selects: `STRATA_EXL3_KVARN` (default `kvarn4v2`), an invalid name
/// falling back to the default the same way.
fn kvarn_spec_name_from(name: Option<&str>) -> String {
    let name = name.unwrap_or("kvarn4v2");
    crate::kvarn::spec::parse(name).map_or_else(|| "kvarn4v2".to_string(), |s| s.name.to_string())
}

/// The active KVarN spec name for the `bench` record.
pub fn kvarn_spec_name() -> String {
    kvarn_spec_name_from(std::env::var("STRATA_EXL3_KVARN").ok().as_deref())
}

/// Tokens per second for `tokens` steps over `secs`, guarding a zero-clamped clock.
pub fn rate(tokens: usize, secs: f64) -> f64 {
    tokens as f64 / secs.max(1e-9)
}

/// One timed greedy bench pass, mirroring the GGUF `bench_runner_once`: prefill `ids`, then pick up to `tg`
/// greedy tokens (`ops::argmax`), stopping before an EOS token and timing prefill and decode separately.
/// Returns `(prefill tok/s, decode tok/s)`; decode counts the tokens generated (an EOS token is not counted).
pub fn bench_pass(
    m: &mut Exl3Qwen4,
    ids: &[u32],
    tg: usize,
    eos: &[u32],
    cancel: &CancellationToken,
) -> Result<(f64, f64)> {
    m.reset();
    let t = Instant::now();
    let mut logits = m.prefill_cancel(ids, cancel)?;
    let prefill_rate = rate(ids.len(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let mut generated = 0usize;
    for i in 0..tg {
        if let Err(e) = cancel.check(Boundary::Token) {
            m.reset();
            return Err(e);
        }
        let next = crate::ops::argmax(&logits) as u32;
        if eos.contains(&next) {
            break;
        }
        generated += 1;
        if i + 1 < tg {
            logits = m.step(next, cancel)?;
        }
    }
    Ok((prefill_rate, rate(generated, t.elapsed().as_secs_f64())))
}

/// Walk one chunk exactly like the GGUF `perplexity`/`kl` loops: reset, prefill `chunk[..=n/2]`, then step
/// positions `n/2..n-1`, yielding `(i, chunk[i + 1], logits)` for each scored position. Resets the model and
/// returns the error on cancellation or a callback failure.
pub fn score_chunk(
    m: &mut Exl3Qwen4,
    chunk: &[u32],
    cancel: &CancellationToken,
    mut on_position: impl FnMut(usize, u32, &[f32]) -> Result<()>,
) -> Result<()> {
    let n = chunk.len();
    ensure!(n >= 4, "chunk of {n} tokens: need at least 4");
    let first = n / 2;
    m.reset();
    let r = (|| -> Result<()> {
        let mut logits = m.prefill_cancel(&chunk[..=first], cancel)?;
        for i in first..n - 1 {
            if i > first {
                logits = m.step(chunk[i], cancel)?;
            }
            cancel.check(Boundary::Token)?;
            on_position(i, chunk[i + 1], &logits)?;
        }
        Ok(())
    })();
    if r.is_err() {
        m.reset();
    }
    r
}

/// Build the STRKREF header for `perplexity`: the first `n_chunk * n` prompt tokens, with the target at each
/// scored position `i` in `n/2..n-1` being the next prompt token `chunk[i + 1]` (the same `chunk[first+1..n]`
/// targets the GGUF path stores).
pub fn ref_header(n_vocab: usize, prompt_ids: &[u32], n: usize, n_chunk: usize) -> Result<RefHeader> {
    ensure!(n >= 4, "chunk length {n}: need at least 4 tokens");
    ensure!(n_chunk > 0, "n_chunks must be greater than 0");
    let len = n.checked_mul(n_chunk).context("prompt token count overflow")?;
    ensure!(prompt_ids.len() >= len, "{} prompt tokens, need {n_chunk} chunks of {n} = {len}", prompt_ids.len());
    let first = n / 2;
    let chunk_ids = &prompt_ids[..len];
    let targets: Vec<u32> = chunk_ids
        .chunks_exact(n)
        .take(n_chunk)
        .flat_map(|c| c[first + 1..n].iter().copied())
        .collect();
    RefHeader::new(n_vocab, n, n_chunk, chunk_ids.to_vec(), targets)
}

/// Per-position KL accumulation against a saved reference, in the same shape as the GGUF `kl` loop: forward
/// `D_KL(P || Q)`, both target NLLs and top-1 agreement from [`klref::compare_logits`].
#[derive(Debug, Default)]
pub struct KlAcc {
    kls: Vec<f64>,
    nll_ref: f64,
    nll_candidate: f64,
    top1_matches: usize,
}

impl KlAcc {
    pub fn with_capacity(positions: usize) -> Self {
        Self { kls: Vec::with_capacity(positions), ..Self::default() }
    }

    /// Compare the candidate logits row with the reference row and score it against `target`.
    pub fn compare_row(&mut self, ref_row: &[f32], candidate_row: &[f32], target: u32) -> Result<()> {
        let m = klref::compare_logits(ref_row, candidate_row, target)?;
        self.kls.push(m.kl);
        self.nll_ref += m.nll_ref;
        self.nll_candidate += m.nll_candidate;
        self.top1_matches += usize::from(m.top1_match);
        Ok(())
    }

    /// Mean KL so far (0 with no positions), for the per-chunk progress line.
    pub fn mean(&self) -> f64 {
        self.kls.iter().sum::<f64>() / self.kls.len().max(1) as f64
    }

    /// Final report, matching the GGUF `kl` summary.
    pub fn summary(&self, vocab: usize, chunks: usize) -> Result<KlSummary> {
        KlSummary::new(&self.kls, self.nll_ref, self.nll_candidate, self.top1_matches, vocab, chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::CancellationToken;
    use crate::exl3::qwen4::probe;
    use crate::exl3::safetensors::Dtype;
    use crate::klref::{RefReader, RefWriter};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Qwen4's think tags, assembled from escapes so the source stays free of template markup.
    const THINK_OPEN: &str = "\u{3c}think\u{3e}";
    const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let p = std::env::temp_dir().join(format!("strata-exl3-eval-{tag}-{}-{nanos}", std::process::id()));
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
    /// the Qwen4 special tokens). Its `lm_head` rewards ASCII `a`/`b`, so greedy decoding picks token 97 or 98.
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

    #[test]
    fn bench_shape_rejects_plans_past_the_model_context() {
        assert!(check_bench_shape(&[2], 1, 4).is_ok());
        assert!(check_bench_shape(&[512, 4096], 128, 4224).is_ok());
        let e = check_bench_shape(&[512, 4096], 128, 4096).unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains("exceeds the model context 4096"), "{msg}");
        assert!(msg.contains("4224"), "{msg}");
        let e = check_bench_shape(&[], 1, 16).unwrap_err();
        assert!(format!("{e:#}").contains("--pp"), "{e:#}");
        assert!(check_bench_shape(&[usize::MAX], 1, usize::MAX).is_err(), "overflow must be reported");
    }

    #[test]
    fn context_check_names_what_and_the_model_limit() {
        assert!(check_context(4, 4, "--ctx-len").is_ok());
        let e = check_context(5, 4, "reference ctx").unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains("reference ctx 5"), "{msg}");
        assert!(msg.contains("model context 4"), "{msg}");
    }

    #[test]
    fn bench_rate_handles_zero_elapsed_and_zero_tokens() {
        assert_eq!(rate(10, 2.0), 5.0);
        assert_eq!(rate(0, 0.0), 0.0);
        assert!(rate(4, 0.0).is_finite() && rate(4, 0.0) > 0.0);
    }

    #[test]
    fn check_kv_flags_rejects_legacy_kv_only_when_given() {
        assert!(check_kv_flags("f16", None, None).is_ok());
        for (kv, k, v) in [("q8", None, None), ("f16", Some("q8"), None), ("f16", None, Some("q4"))] {
            let e = check_kv_flags(kv, k, v).unwrap_err();
            assert!(format!("{e:#}").contains("STRATA_EXL3_KVARN"), "{e:#}");
        }
    }

    #[test]
    fn kvarn_spec_name_matches_the_runtime_default_and_fallbacks() {
        assert_eq!(kvarn_spec_name_from(None), "kvarn4v2");
        assert_eq!(kvarn_spec_name_from(Some("kvarn4v2")), "kvarn4v2");
        assert_eq!(kvarn_spec_name_from(Some("kvarn5v4")), "kvarn5v4");
        assert_eq!(kvarn_spec_name_from(Some("f16")), "kvarn_ref");
        assert_eq!(kvarn_spec_name_from(Some("not-a-spec")), "kvarn4v2");
    }

    #[test]
    fn score_chunk_scores_the_next_token_after_the_prefill_half() {
        let (_tmp, dir) = tiny_checkpoint();
        let cfg = probe(&dir).unwrap();
        let mut m = open(&dir, false, 0).unwrap();
        let cancel = CancellationToken::new();
        let chunk = [0u32, 1, 2, 3];
        // ctx_len 4: first = n / 2 = 2; prefill c[..=2], score at i = 2 predicting c[3].
        let want = {
            m.reset();
            m.prefill(&chunk[..=2]).unwrap()
        };
        let mut seen = Vec::new();
        score_chunk(&mut m, &chunk, &cancel, |i, target, logits| {
            seen.push((i, target, logits.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen.len(), 1, "ctx_len 4 scores exactly one position");
        let (i, target, logits) = &seen[0];
        assert_eq!((*i, *target), (2, 3), "position 2 predicts the next token, id 3");
        assert_eq!(logits.len(), cfg.vocab_size);
        assert_eq!(logits, &want, "position 2 reuses the prefill logits without stepping");
        assert_eq!(m.tokens(), &chunk[..=2], "the scored token is never fed");
    }

    #[test]
    fn score_chunk_resets_between_chunks_and_keeps_target_math() {
        let (_tmp, dir) = tiny_checkpoint();
        let mut m = open(&dir, false, 0).unwrap();
        let cancel = CancellationToken::new();
        let chunks = [[0u32, 1, 2, 3], [4, 5, 6, 7]];
        let mut seen = Vec::new();
        for chunk in chunks {
            score_chunk(&mut m, &chunk, &cancel, |i, target, _logits| {
                seen.push((chunk[0] / 4, i, target));
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(seen, vec![(0, 2, 3), (1, 2, 7)]);
        assert_eq!(m.tokens(), &[4, 5, 6], "the second chunk started from a reset model");
    }

    #[test]
    fn score_chunk_reports_cancellation_and_resets_the_model() {
        let (_tmp, dir) = tiny_checkpoint();
        let mut m = open(&dir, false, 0).unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel("signal");
        let err = score_chunk(&mut m, &[0, 1, 2, 3], &cancel, |_, _, _| Ok(())).unwrap_err();
        assert!(crate::serve::is_cancelled(&err).is_some(), "not a cancel error: {err:#}");
        assert!(m.tokens().is_empty(), "cancellation must reset the model");
    }

    #[test]
    fn ref_header_uses_gguf_perplexity_targets() {
        let ids: Vec<u32> = (0..16).collect();
        // ctx_len 8: first = 4, scored positions 4..6 predict prompt tokens 5, 6, 7 of each chunk.
        let h = ref_header(16, &ids, 8, 2).unwrap();
        assert_eq!((h.n_vocab(), h.ctx_len(), h.n_chunks()), (16, 8, 2));
        assert_eq!(h.prompt_ids(), &ids);
        assert_eq!(h.positions_per_chunk(), 3);
        assert_eq!(h.target_ids(), &[5, 6, 7, 13, 14, 15]);
        assert_eq!(h.chunk_targets(1).unwrap(), &[13, 14, 15]);
        let h = ref_header(5, &[0, 1, 2, 3], 4, 1).unwrap();
        assert_eq!(h.target_ids(), &[3]);
        assert_eq!(h.positions(), 1);
        assert!(ref_header(5, &[0, 1, 2], 4, 1).is_err(), "not enough prompt tokens");
        assert!(ref_header(5, &[0, 1, 2], 3, 1).is_err(), "ctx_len below 4 is rejected");
    }

    #[test]
    fn kl_self_reference_is_zero_and_summarizes() {
        let (_tmp, dir) = tiny_checkpoint();
        let cfg = probe(&dir).unwrap();
        let mut m = open(&dir, false, 0).unwrap();
        let cancel = CancellationToken::new();
        let chunk = [0u32, 1, 2, 3];
        let mut row = Vec::new();
        score_chunk(&mut m, &chunk, &cancel, |_i, _target, logits| {
            row = logits.to_vec();
            Ok(())
        })
        .unwrap();
        let header = ref_header(cfg.vocab_size, &chunk, 4, 1).unwrap();
        let tmp = TempDir::new("kl");
        let path = tmp.0.join("ref.kref");
        {
            let mut w = RefWriter::create(&path, header.clone()).unwrap();
            w.write_logits(&row).unwrap();
            w.finish().unwrap();
        }
        let mut reader = RefReader::open(&path).unwrap();
        assert_eq!(reader.header(), &header);
        let target = header.target_ids()[0];
        let mut acc = KlAcc::with_capacity(header.positions());
        let mut ref_row = Vec::new();
        while reader.read_logits(&mut ref_row).unwrap() {
            acc.compare_row(&ref_row, &row, target).unwrap();
        }
        assert_eq!(reader.rows_read(), 1);
        assert!(acc.mean().abs() < 1e-12, "self-reference mean KL {}", acc.mean());
        let s = acc.summary(cfg.vocab_size, 1).unwrap();
        assert_eq!(s.positions, 1);
        assert_eq!(s.top1_matches, 1);
        assert_eq!(s.top1_agreement, 1.0);
        assert!(s.kl_median.abs() < 1e-12, "self-reference KL {}", s.kl_median);
        assert!((s.ppl_ref - s.ppl_candidate).abs() < 1e-9, "ppl {} vs {}", s.ppl_ref, s.ppl_candidate);
        // A different distribution raises the KL and is still summarized: uniform except for the reference argmax,
        // so top-1 still agrees while the probabilities differ.
        let argmax = crate::ops::argmax(&row);
        let mut other = vec![0f32; row.len()];
        other[argmax] = 1.0;
        let mut acc = KlAcc::with_capacity(1);
        acc.compare_row(&row, &other, target).unwrap();
        let s = acc.summary(cfg.vocab_size, 1).unwrap();
        assert!(s.kl_median > 0.0, "different distribution KL {}", s.kl_median);
        assert_eq!(s.top1_matches, 1);
    }

    #[test]
    fn bench_pass_times_greedy_prefill_and_decode() {
        let (_tmp, dir) = tiny_checkpoint();
        let mut m = open(&dir, false, 0).unwrap();
        let cancel = CancellationToken::new();
        let ids = [0u32, 1];
        let (pp, tg) = bench_pass(&mut m, &ids, 2, &[], &cancel).unwrap();
        assert!(pp.is_finite() && pp > 0.0, "prefill {pp}");
        assert!(tg.is_finite() && tg > 0.0, "decode {tg}");
        // The first greedy token (97 or 98 on the tiny model) listed as EOS ends decode with zero tokens.
        let first = {
            m.reset();
            crate::ops::argmax(&m.prefill(&ids).unwrap()) as u32
        };
        let (_, tg_eos) = bench_pass(&mut m, &ids, 2, &[first], &cancel).unwrap();
        assert_eq!(tg_eos, 0.0, "an immediate EOS token is not counted as generated");
        cancel.cancel("signal");
        let err = bench_pass(&mut m, &ids, 2, &[], &cancel).unwrap_err();
        assert!(crate::serve::is_cancelled(&err).is_some(), "not a cancel error: {err:#}");
        assert!(m.tokens().is_empty(), "cancellation must reset the model");
    }

}
