# EXL3 Qwen4 runtime implementation notes

Authoritative references: ExLlamaV3 `architecture/qwen4_exp.py` + `modules/{hyperconnections,ple,qsa_indexer,gated_delta_net,gated_delta_net_fn/gated_delta_rule,attn,block_sparse_mlp}.py`; local checkpoint `/home/grzes/lama/models/Qwen4-35B-A3B-exl3-3.17bpw`.

## CLI

`rustingstrata serve`, `generate` and `chat` accept an EXL3 Qwen4 checkpoint directory as `--model`. The CLI
generate/chat path opens the checkpoint with the same backend choice as `serve_exl3_model`: `--gpu` creates a CUDA
handle on the first `--device` (`Exl3BackendKind::Cuda`), otherwise the CPU reference backend runs.

- `generate --model DIR --prompt TEXT -n N [--gpu] [sampling flags]`: raw prompt (no chat template; `--prompt -`
  reads stdin), streams decoded text, samples with the engine flags and prints prefill/decode tok/s.
- `chat --model DIR [--system TEXT] [--gpu] [template/thinking/sampling flags]`: interactive Qwen4 chat template
  (`Template::Qwen4`), keeps history, reuses the matching token prefix, streams replies.
- Both check the shared `cancel::install_signals()` shutdown token (`CancellationToken::shutdown()`) at every token;
  an abort resets the model, prints the disclosure line and exits with status 0. `--image` and `--video` are rejected
  because the Qwen4 EXL3 runtime is text-only.
- The synthetic CPU checkpoint tests in `src/exl3/generate.rs` exercise the dispatch helpers, tokenizer, streaming,
  cancellation and a chat turn without a GPU or real checkpoint.

## Dense weights, fused SwiGLU and device placement

- Dense HF weights (`LinearW::Dense`) stay in checkpoint precision: `DenseWeight::{F16,BF16,F32}` (raw little-endian
  words; `F64 -> F32`). `DenseWeight::from_store` avoids materializing f32 copies at load; `LinearW::forward` calls
  `Exl3Backend::forward_dense(key, k, n, w, x, m)`.
- CUDA dense kernels `exl3_dense_gemv` / `exl3_dense_gemm` take a dtype code (`0=F32, 1=F16, 2=BF16`) and cached
  device copies live in the same byte-budgeted LRU as EXL3 modules (`DeviceDense`).
- All-EXL3 MoE experts (routed and shared) use `Exl3Backend::forward_swiglu`: CUDA uploads `x` once, runs
  gate/up (one rotation scratch, `H_128` input + output), `exl3_swiglu`, then down, and downloads once. The CPU
  reference and dense/mixed experts keep the three sequential forwards + `silu(g)*u`.
- `Exl3Qwen4::pin_hot` runs at open: all non-expert EXL3 modules and all dense linears are pinned (HC/GDN/full-attn
  projections, PLE key/value, MoE router + shared gate + shared expert, `lm_head`). Routed experts are not pinned
  at open.
- Persistent routed-expert placement: every `MoeLayer` counts routed selections per expert across all forwards
  (not cleared on sequence reset). After each successful `prefill_cancel`, `Exl3Qwen4::place_hot_experts` ranks
  all routed `(layer, expert)` pairs by observed count (ties: layer, then expert index) and pins gate/up/down in
  that order until the device cache refuses a pin. It runs only when the backend reports a device weight cache
  (`stats().is_some()`), is best-effort (errors are logged, never fail the request), and decode-only sessions
  place on their next prefill.
- Opt-in async routed-expert prefetch (`STRATA_EXL3_PREFETCH`, default off): each `MoeLayer` remembers the last
  token's routed experts (`last_routed`, top-k order). At the start of every layer's compute `forward_token`
  calls the backend's `prefetch_linear` for those experts' gate/up/down, so on CUDA the uploads are queued on a
  dedicated prefetch stream while the layer's attention/GDN work runs. A prefetched cache entry carries a
  pending event; the main stream waits on it before the first kernel use, and eviction/drop synchronizes it
  before the device buffers are freed. Prefetch is best-effort (errors are logged), never evicts pinned entries,
  and skips modules larger than the whole cache budget. CPU/fake backends treat it as a no-op.
- Pinned entries are never evicted. Pinning is admitted only while `pinned + incoming + headroom <= budget`,
  where `headroom = min(budget/8, 64 MiB)` is reserved for unpinned expert uploads; a refused absent module is not
  uploaded. Modules beyond the cap stay in the evictable LRU, so a small GPU degrades to LRU behaviour instead of
  overcommitting the budget. Default device budget = free VRAM minus `min(512 MiB, free/4)`; override with
  `STRATA_EXL3_GPU_CACHE_MB`, change the reserve with `STRATA_EXL3_GPU_RESERVE_MB`. `BackendStats` reports
  resident/pinned/budget bytes, cached modules/dense entries, hits, misses, upload bytes and evictions; with
  `STRATA_VERBOSE=1` open logs one summary line with the device budget, resident/pinned MiB, cached counts and host
  dense MiB (the budget itself is also logged when the CUDA backend is created).
- Local `3.17bpw` checkpoint sizes: text non-expert EXL3 ~1.50 GB, dense 2D linears ~0.78 GB F16 (~1.55 GB if
  expanded to f32), routed experts ~12.70 GB. On a 6 GB card the pinned hot set (~2.3 GB) leaves the rest of the
  auto budget for routed experts (placed hot experts pinned, the rest LRU) instead of the old 1 GiB fixed cache.
- `src/cuda/exl3_kernels.cu` compiles under NVRTC for `sm_75` and `sm_80` (checked by `cargo test --lib cuda::exl3`
  when libnvrtc is present).

## Evaluation CLI

`bench`, `perplexity` and `kl` accept an EXL3 Qwen4 checkpoint directory like a GGUF model (CPU by default, CUDA
with `--gpu`, first `--device` only):

- `bench`: greedy prefill/decode with `--pp`, `--tg`, `--reps`, `--warmup`, `--prompt-file`, `--json`, `--json-out`;
  same `strata.bench.v1` record and Markdown table as GGUF. `ctx` is the checkpoint's max context, `chunk` is the
  engine chunk (informational; the EXL3 runtime is not chunked), `kv` is the active KVarN spec name
  (`STRATA_EXL3_KVARN`, default `kvarn4v2`), `mtp` is 0, and there are no drafts/expert/VRAM fields.
- `perplexity`: same chunk walk as GGUF (prefill the first half, score the second; `first = n/2`), same
  `--ref-out` STRKREF v1 reference (`targets = chunk[first+1..n]`) and legacy `--kld-base` file.
- `kl`: reads a STRKREF reference, requires matching vocabulary and context, resets and re-runs each chunk, and
  prints the same JSON (`strata.kl.v1`) or Markdown table.
- Validation: `max(pp) + tg`, `--ctx-len` and the reference context must not exceed the checkpoint's
  `max_position_embeddings`; non-default `--kv`/`--k`/`--v` are rejected with a pointer to `STRATA_EXL3_KVARN`.
  Cancellation uses the shared shutdown token, checks each prefill/scored token, and resets the model.

## Current limits

- Attention, GDN, PLE, norms, MoE routing math, KVarN tile quantize/dequantize/attention and ring-codec
  token-embedding/ngram decode still run on CPU.
- Each linear call still copies activations host<->device; only the expert SwiGLU triple is fused on the device.
- Routed experts are placed into the pinned set from observed routing counts after prefill; unpinned experts
  follow the LRU. `STRATA_EXL3_PREFETCH=1` adds async prefetch of the previous token's routed experts for CUDA
  (implemented, not yet speed-measured on hardware).
- CUDA/CPU numeric parity has not been run in this environment (no NVIDIA driver); `src/exl3/parity.rs` carries
  the EXL3/dense/SwiGLU parity tests and skips cleanly without a device. Tests here cover CPU math, cache/policy
  logic, synthetic Qwen4/generate/eval fixtures and NVRTC compilation.
- `--kv`/`--k`/`--v` do not select the EXL3 KV cache spec (`STRATA_EXL3_KVARN` does); KVarN in the GGUF `--kv`
  path remains roadmap task 2.

## Checkpoint layout (text-only)
- Filter keys to `model.language_model.*` + `lm_head.*`; ignore `mtp.*` and `model.visual.*`.
- `model.language_model.embed_tokens.{trellis,signs}` ring-codec table (`Exl3Model::token_embedding_lookup`).
- `model.language_model.layers.{i}.{attn,mlp}_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}.weight` (dense F16).
- Global `model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight` (no inject).
- GDN layer: `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` EXL3; `{in_proj_a,in_proj_b}.weight`, `conv1d.weight`, `A_log`, `dt_bias`, `norm.weight` dense F16/BF16.
- Full-attn layer: `self_attn.{q_proj,k_proj,v_proj,o_proj}` EXL3; `{q_norm,k_norm}.weight` dense; `self_attn.indexer.{index_qk_proj}` EXL3 + `{q_layernorm,k_layernorm}.weight`.
- MoE: `mlp.gate.weight` [256,2048], `mlp.shared_expert_gate.weight` [1,2048], `mlp.experts.{e}.{gate,up,down}_proj` EXL3 (separate tensors, uniform locally), `mlp.shared_expert.{gate,up,down}_proj` EXL3.
- PLE layer at 0-based index `i` where `i+1 in ple_layer_ids`: `layers.{i}.ple.{key_proj,value_proj,conv1d}.weight`, `{norm_key,norm_query,norm_conv}.weight` (grouped RMS, `1+w`), ngram sidecar `ngram_embedding.safetensors`.
- `lm_head` EXL3.

## Norm/rope conventions
- RMSNorm with `constant_bias=1.0`: multiply by `(weight + 1)`. Applies to: HC/PLE grouped norms, attention `q_norm`/`k_norm`, indexer `q_layernorm`/`k_layernorm`. GDN `linear_attn.norm.weight` is GatedRMSNorm `constant_bias=0` (raw weight, sigmoid gate).
- Partial NeoX RoPE: `rope_dim = int(head_dim * partial_rotary_factor)`, pairs `(i, i+rope_dim/2)` with `inv_freq[i] = theta^(-2i/rope_dim)`.

## Math
- GatedResidual: `normed = x * rsqrt(mean(x^2,D)+eps) * (1+norm_w)`; `t = silu(down(normed)/H)`; `w = sigmoid(up(t))`; `mixed = mean_h(w[h]*normed[h])`; site `post = 2*sigmoid(inject(normed)/H)`; `x[h] += post[h]*y`. Final mixer returns `mixed` only (cast f16 before `lm_head`).
- GDN: conv depthwise kernel 4 causal + SiLU; `q,k` L2 norm eps 1e-6; grouped pairing `kh = vh / (nv/nk)`; `g = -softplus(a+dt_bias,20)*exp(A_log)`; `beta=sigmoid(b)`; per v-head fp32 state `S[kd,vd]`: `kv_mem = S^T k`, `v_t = v - kv_mem*exp(g)`, `S = S*exp(g) + beta*k⊗v_t`, `out = S^T q / sqrt(kd)`; GatedRMSNorm fp32 sigmoid gate; `out_proj`.
- QSA: indexer q normed+roped at pos; raw_k cached unnormed; pooled block = mean cr raw keys (f32->f16), k-norm, rope at block start; score = `sum_heads relu(q·k)/sqrt(idx_head_dim)`; top `block_topk=budget/cr` blocks by (score desc, idx asc), plus incomplete tail block; dense when visible blocks <= block_topk.
- Attention: q_proj per head interleaved `[q head_dim | gate head_dim]`; q/k norms `1+w`; partial rope; GQA scale `head_dim^-0.5`; gate `sigmoid` applied per head before `o_proj`.
- PLE: ngram lookup from eos-padded history (len ngram_size-1) + token; key/value projections; `key` grouped norm, `query` grouped norm on streams; `gate=dot(q_h,k_h)/sqrt(D)`; `ss=sign(g)*sqrt(max(|g|,1e-6))`; `gated=sigmoid(ss)*value`; norm_conv grouped norm; dilated causal conv (kernel ple_conv_kernel_size, dilation ngram_size, state `(kernel-1)*dilation`) + SiLU; `streams += gated + conv`.
- MoE: fp32 router softmax over all experts, top-k, renormalize selected (`+1e-20`), `*routed_scaling_factor`; expert SwiGLU; shared expert `sigmoid(shared_gate·x)`.

## KVarN
- One `TilePool` per full-attn layer, `head_dim = n_kv * head_dim`, `set_rotate(false)`; default spec `kvarn4v2` g128 (`STRATA_EXL3_KVARN` override).
- `acquire_cancellable(full_tokens)` on each completed group; seal only newly created tile(s) with slice-major K `[s][f][t]` and V `[s][t][f]`; release old handle with `finish(old, cancel)`; reset/abort uses `abort_release`.
- Dequant tile to token-major `[t][kv*head_dim]` via `dequant_side(false/true)`: slice s -> `kv = s/slices_per_head`, `seg = s%slices_per_head`, dim `kv*head_dim+seg*record_dim+f`.
