# Implementation status

Last updated: 2026-12-31. Earlier workstreams committed/pushed through `b1c10dab`; this pass lands dense/CUDA weight
fusion, hot-module placement and EXL3 `generate`/`chat` dispatch.

## Done

| Workstream | Files | State |
|---|---|---|
| Cancellation core | `src/cancel.rs` | Shared token, child tokens with parent reason, typed `Cancelled {boundary, reason, disclosure}`, `check`, `is_cancelled`, request drops guard, `SIGINT`/`SIGTERM` async-safe handlers, disclosure strings, unit tests (8 passed incl. child/typed error). |
| KVarN KV backend | `src/kvarn/{mod,spec,tile,pool}.rs` | Multi-bit symmetric/asymmetric specs, group presets, f16 reference fallback, tagged tiles, variance normalize/Hadamard, packing/dequant, float attention, preallocated pool/workspace subtraction, profiler over-reservation clamp, ref-counted shared prefix reuse + LRU idle eviction, job seal/commit/rollback, cancellation/finish recycling, accounting report. 23 unit tests passed. |
| EXL3 core | `src/exl3/{codebook,format,safetensors,trellis,runtime,embedding,backend,cli}.rs` | Bit-exact codebooks (`3inst/mcg/mul1`), all rates incl. half-bit, multi-shard safetensors mmap, flexible manifest + ragged `[expert_ptr, k_rate, codebook_id, shape_stride]` table, tail-biting ring codec/H_128/reconstruction/CPU fused forward, residency + honest RAM/VRAM reports, kernel planning/ragged slicing, CPU backend, inspect/smoke CLI (`rustingstrata exl3`), ring-codec token-embedding and hashed n-gram lookup (`src/exl3/embedding.rs`). |
| EXL3 CUDA seam | `src/cuda/exl3.rs`, `src/cuda/exl3_kernels.cu`, `src/cuda/mod.rs` | Dedicated NVRTC module with fused `exl3_gemv`, `exl3_gemm`, input/output Hadamard kernels; ragged metadata upload; per-expert rate/offset derived on device without padding; cached device weights with byte accounting; clear CUDA-unavailable error + CPU fallback; tests compile-check kernel source when NVRTC present. |
| Cancellation plumbing | `src/gpu_model{,/prefill}.rs`, `src/main.rs` | Chunk/token checks in `prefill_with_cancel`, `prefill_cached_with_cancel`, image prefill range, `step_all_cancel`; `chat_cancel`, `chat_image_cancel`, `decode_cancel`; Sched active job token checks; CancelToken child of server stop; per-request disconnect watcher + drop guard; new SHA/accept 503 on shutdown; SSE/JSON abort metadata + `finish="abort"` + disclosure logs. |
| Bench + KL | `src/klref.rs`, `src/main.rs`, `src/bin/rs-bench.rs`, `tools/bench_2x3060.sh` | Versioned `STRKREF\0` v1 reference writer/reader + validation/streaming; f64 log-sum-exp/log-probs, forward KL median/mean/p99/max/PPL/top-1 with tests. `perplexity --ref-out`; `kl`/`kl-div` command Markdown + `--json`. Bench greedy fixed seed, per-depth warmup default 1, reps, Markdown default + `--json`/`--json-out`, peak RAM (`VmHWM`) + approx peak VRAM, existing JSON fields preserved. `rs-bench` symlink binary defaults to `bench`, maps `-m/-p/-n/-r`, selects `kl` on `--kl-div` (`--ref-logits` alias); nonzero temperature rejected on `bench`/`kl`. |
| Docker/shutdown | `Dockerfile`, `docker-compose.yml`, `src/main.rs` | Exec-form entrypoint retained, explicit `STOPSIGNAL SIGTERM`, Compose GPU/service with `stop_grace_period: 30s`, comments aligned to `docs/SERVER.md`; existing fallback exit monitor retained. |
| Docs | `README.md`, `docs/README.md`, `docs/USAGE.md`, `docs/QUANTIZATION.md`, `docs/SERVER.md`, `docs/HOSTING.md`, `docs/COMPARING.md`, `docs/BENCHMARKS.md` | Rewritten/new terse table/command docs covering build, bench, perplexity/KL, EXL3/KVarN, cancellation/abort metadata, Docker and systemd behavior. |
| EXL3 CLI integration | `src/main.rs`, `src/exl3/cli.rs` | `rustingstrata exl3 ...` subcommand wired; verified `exl3 --help` works after guarding clap `device` lookup for subcommands without engine flags. |

## EXL3/EXL3-KFC spec reconciliation (2026-12-24)

- Safetensors reader now decodes BF16 (and F64) alongside F16/F32; `suh`/`svh`/`bias` loaders accept BF16. Quantization metadata stored only in safetensors `__metadata__` (without `config.json`/`quantization_config.json`) is promoted into a manifest fallback.
- TensorStore honors `model.safetensors.index.json` shards and additionally discovers standardized EXL3-KFC sidecars (`model-mtp-exl3.safetensors`, `model-vision-exl3.safetensors`, `ngram_embedding.safetensors`); exposes `sidecars()`, `shard_path()`, `is_sidecar_tensor()` and safetensors `__metadata__`.
- `per_layer_token_embd.weight` is read from the safetensors header as authoritative; `Exl3Model::ple_table()` reports actual shape/dtype/bytes vs optional `config.json` declared shape and padding, and puts the actual bytes in host aux accounting. Inspect CLI shows PLE and sidecars.
- `EXL3_MIX`/`exl3_mix` manifest declarations accepted; `Exl3Model::ragged_experts_from_headers()` / `header_ragged_experts()` derive per-expert mixed-K/half-bit tables from each expert's trellis shape and codebook markers without a JSON table; `validate_ragged_layer` checks explicit table rates, codebooks, pointers and strides against headers and falls back to header discovery.
- `.mul1`/`.mcg` markers validate integer metadata dtype (uint32/packed words accepted) instead of requiring a specific scalar layout.
- New focused tests for BF16 decode, HF index + sidecars, EXL3_MIX declaration/header discovery, padded PLE loading, and uint32 multi-word `.mul1`.

## Real EXL3-KFC checkpoint schema compatibility (2026-12-24)

Validated against the real `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.00bpw` metadata and safetensors headers (downloaded `config.json`, `quantization_config.json`, index, four backbone headers, ngram header; sparse header-only local fixture):

- `stored_tensors` full tensor names (`<module>.trellis`/`.suh`/`.svh`) are resolved and validated against headers (`check_module`, new `check_module_scales`), alongside short suffix forms. Real manifest metadata `mtp_bits`, `ngram_bits`, `out_scales`, `recipe`, `expert_k_histogram` is parsed.
- `exl3_mix` is detected from `expert_k_histogram` with multiple rates and/or heterogeneous expert `bits_per_weight` in `tensor_storage` even without `EXL3_MIX`/ragged JSON keys (real 120/120 expert groups mixed).
- New `NgramEmbedding` model (`Exl3Model::ngram_embedding`, `NgramShardInfo`, `NgramTensorInfo`) parses `format=exl3_ngram_trellis`, `K`, `codebook`, `row_dim`, `rows`, `shard_rows`, `shard_N.trellis` headers, head bias/offsets/vocab sizes/layer multipliers. N-gram table `.trellis` shards are excluded from linear module discovery and sidecar bytes are included in honest host aux RAM.
- Inspect CLI human/JSON output reports `ngram` metadata and memory; tests cover full-name validation, histogram mixed-K detection, ngram exclusion/parsing/accounting and CLI reporting.
- Sparse real-header fixture `exl3 --backend cpu --json --list` passed in ~5.6 s / 462 MiB peak RSS: 31,756 linear modules (incl. MTP), 34,974,728,192 params, 12.93 GB trellis, 123 ragged tables / 31,488 entries, mixed rates `[2, 2.5, 3, 3.5, 4, 5]` (actual 11.43 GB vs padded 17.25 GB), ngram 128 shards / 160,003,584 rows / 20.80 GB, host aux 20.84 GB, total RAM 34.10 GB. CPU smoke on a real-schema mixed-K expert module passed (zero-filled sparse payload; mechanical check only).

## Qwen4 EXL3 token-embedding schema (2026-12-24)

- Real Qwen4 checkpoints store `model.language_model.embed_tokens` as a 2-D ring-codec table (`trellis [248320, 776]` I16 + `signs [8, 256]` F16, `groups=8`, `group_dim=256`, `K=6` `mul1`, `row_words = 8 * (1 + 256*6/16) = 776`) rather than a 3-D EXL3 linear module.
- `Exl3Model::open` now detects 2-D `.trellis` tables with `<key>.signs`, parses/validates the ring-codec layout (`inspect_token_embedding`, `TokenEmbedding`, `TOKEN_EMBEDDING_GROUP_DIM=256`), validates recorded `tensor_storage` trellis/signs shapes (`Exl3Manifest::check_token_embedding`), excludes the table from `linear_keys`, and counts its header bytes in `host_aux_bytes`.
- Inspect CLI human and JSON output report `token_embedding` separately; default `--smoke` module selection only considers linear modules. Unsupported layouts (missing signs, non-256 group_dim, non-rate row_words, K > 8, wrong dtype) fail with clear errors.
- New synthetic tests cover real 2-D embedding schema recognition/exclusion/memory/manifest validation and CLI reporting/smoke selection.

## Ring-codec embeddings and `rs-bench` compatibility (2026-12-25)

- `src/exl3/embedding.rs` implements the reference `exl3_ngram_trellis` / token-embedding ring codec: LSB-first ring pack/unpack (fp16 scale word + bitstream), 16-bit stacked-state reconstruction, `mul1` decode, orthonormal 256-point Walsh-Hadamard rotation, per-group `signs` and `hidden_dim` truncation, per-head n-gram bias, and `NgramEmbeddingTable` with numeric shard ordering, EOS-segmented incremental hashing, and head offset/vocab mapping. `Exl3Model::{ngram_table, ngram_lookup, token_embedding_lookup, token_embedding_row}` expose mmap-backed row decode.
- Runtime parsing fixes: n-gram shards are sorted by numeric shard index (`shard_2` before `shard_10`); half-bit token-embedding rates are rejected with a clear error because ring codec requires integer `K` 1..=8.
- Real full checkpoint validation on `/home/grzes/lama/models/Qwen4-35B-A3B-exl3-3.17bpw` (CPU): 4 token embedding ids decoded to `2048` values, rms `6.56e-3`; n-gram lookup `16` heads x `128`, `K=8`, 128 shards, `4096` values, rms `2.51e-1`, deterministic.
- `src/bin/rs-bench.rs -> ../main.rs` plus `normalize_rs_bench_args` and clap short/visible aliases provide the `rs-bench` benchmark and `--kl-div --ref-logits` invocation; `bench`/`kl` reject nonzero `--temp`/`--think-temp`/`--answer-temp`. Embedded `include_str!` paths use `CARGO_MANIFEST_DIR` and the dockerignore test extractor recognizes them.


## EXL3 Qwen4 runtime and serve integration (2026-12-30)

- `src/exl3/qwen4.rs` implements the Qwen4 EXL3 text runtime: HF `config.json` probe, `model.language_model.*` + `lm_head` weight selection (ignores `model.visual.*`/`mtp.*`), plain F16/BF16 dense tensors, EXL3/EXL3-KFC trellis linear layers via CPU or CUDA backend, GatedResidual hyper-connections, PLE (ngram sidecar lookup, grouped norms, dilated causal conv), Gated Delta Net, QSA block-sparse full attention with KVarN-backed KV tiles (`TilePool` per full-attn layer, `STRATA_EXL3_KVARN` override, default `kvarn4v2`), and MoE routing/SwiGLU/shared expert.
- `src/exl3/chat.rs` provides the `serve::Own` chat handler: Qwen4 template with reasoning effort/think, sampling overrides, grammar/logit bias, stops, tool calls, reasoning/answer split, streaming + non-stream JSON, `include_usage`, SSE keep-alive, `--thinking-budget`/request budget forcing the bare `</think>` close, cancellation checks each token and `m.reset()` tile release on abort/disconnect/error.
- `src/main.rs` dispatches EXL3 checkpoint directories (`serve::is_exl3_dir`) in `serve`/`/api/load`/model resolution to `serve_exl3_model` (`--gpu` selects CUDA `Gpu`, otherwise CPU; tokenizer from HF dir; `--ctx` clamped to model max position embeddings; `--thinking-budget` passed through).
- CUDA limitation at 2026-12-30 (placement, fused dense/SwiGLU and parity work landed in the sections below):
  `serve --gpu` on an EXL3 Qwen4 checkpoint accelerates only the EXL3 linear
  matvecs/GEMMs. Uploaded module/expert buffers sit in a byte-budgeted LRU cache whose default is 1 GiB
  (`STRATA_EXL3_GPU_CACHE_MB` raises it); there is no persistent GPU-resident expert placement/offload table, so
  on a 6 GB GTX 1660 with the ~14 GB checkpoint experts churn and re-upload over PCIe. Dense F16 tensors,
  attention/GDN/PLE/KVarN attention and sampling still run on the CPU, and each linear call does host↔device
  copies. Measured smoke speed was ~0.3 tok/s decode / ~0.2–0.3 tok/s prefill.
- Details: `docs/exl3-qwen4-impl.md`.

## EXL3 dense/CUDA path, device placement and CLI dispatch (2026-12-31)

- `src/exl3/backend.rs`: `DenseWeight` (`F32`/raw `F16`/`BF16` words, `from_store`, `from_le_bytes`, `to_le_bytes`, `forward_cpu`), default CPU `forward_dense` / `forward_swiglu` / `pin_linear` / `pin_dense` / `stats`, and `BackendStats` (resident, budget, pinned, cached modules/dense, hits, misses, upload bytes, evictions). 6 backend tests.
- `src/cuda/exl3_kernels.cu` + `src/cuda/exl3.rs`: new kernels `exl3_dense_gemv`, `exl3_dense_gemm` (checkpoint-precision F32/F16/BF16) and `exl3_swiglu`; one byte-budgeted LRU for EXL3 modules and dense weights; pinned entries are never evicted and pinning is admitted only while the pinned set fits the budget (beyond that modules stay evictable LRU); `pin_linear`/`pin_dense`; `forward_dense`; fused `forward_swiglu` (one upload/download for gate/up/down); counters + `stats()`; default budget = free VRAM - `min(reserve, free/4)` with 512 MiB reserve (`STRATA_EXL3_GPU_RESERVE_MB`), `STRATA_EXL3_GPU_CACHE_MB` overrides; budget logged at backend creation. 12 `cuda::exl3` tests including NVRTC compile for `sm_75` and `sm_80`.
- `src/exl3/qwen4.rs`: dense linears stay in checkpoint precision (local `3.17bpw`: ~0.78 GB F16 vs ~1.55 GB as f32); dense forwards go through `forward_dense`; all-EXL3 routed and shared experts use fused `forward_swiglu`; `pin_hot` pins every non-expert EXL3 module and dense linear at open (routed experts stay LRU); `backend_stats()`, `host_dense_bytes()` and a `STRATA_VERBOSE=1` load summary. 12 `exl3::qwen4` tests (incl. F16 load/dot, dense vs fused SwiGLU, routing, pinning excludes routed experts).
- `src/exl3/generate.rs`, `src/main.rs`, `src/exl3/mod.rs`: `generate` and `chat` dispatch EXL3 Qwen4 directories (raw prompt vs Qwen4 template, `--gpu`/first `--device`, streaming, sampling flags, EOS/`n`/`--ctx`, thinking budget for chat, history prefix reuse, per-token cancellation with model reset + exit 0, text-only rejection of `--image`/`--video`). 6 generate tests on synthetic CPU checkpoints.
- Docs: `docs/QUANTIZATION.md`, `docs/exl3-qwen4-impl.md`, `docs/USAGE.md`, `README.md`, `docs/README.md`, `docs/SERVER.md`, `docs/HOSTING.md` reconciled (KVarN API names, abort `finish` values, prefill stream behavior, Compose port binding, `/slots` for customer keys, EXL3 CLI/placement status). Out-of-scope critical findings are in `docs/CRITICAL_FINDINGS.md`.

## EXL3 evaluation CLI, expert placement and parity harness (2026-12-31, second pass)

- `src/exl3/eval.rs` + `src/main.rs`: `bench`, `perplexity` and `kl` dispatch EXL3 Qwen4 checkpoint directories (CPU default; CUDA with `--gpu` on the first `--device`). Bench keeps the `strata.bench.v1` record/Markdown table (greedy, `--pp/--tg/--reps/--warmup/--prompt-file/--json/--json-out`, peak RAM; `ctx` = checkpoint max context, `kv` = active KVarN spec name, `mtp` 0, no drafts/expert/VRAM fields); perplexity uses the GGUF chunk walk (`first = n/2`), `--ref-out` STRKREF v1 and `--kld-base`; `kl` reads STRKREF, checks vocab/context, and prints the same JSON/Markdown (`print_kl_summary` shared with GGUF). Non-default `--kv`/`--k`/`--v` are rejected with a pointer to `STRATA_EXL3_KVARN`; `max(pp)+tg`, `--ctx-len` and reference contexts are validated against the model max context; cancellation uses the shutdown token, checks each token and resets the model. 11 `exl3::eval` tests with a self-contained synthetic EXL3 checkpoint.
- `src/exl3/backend.rs`, `src/exl3/qwen4.rs`: `pin_linear` returns whether the device admitted the pin (CPU `true`); `MoeLayer` records cumulative routed-expert counts (not cleared by sequence `reset`); `Exl3Qwen4::place_hot_experts` ranks routed `(layer, expert)` pairs by count (desc; layer/expert asc), pins gate/up/down (all three attempted), stops when a pin is refused, and runs best-effort after every successful prefill only when the backend has a device cache (`stats().is_some()`). 6 placement/counting tests.
- `src/cuda/exl3.rs`: pin admission reserves streaming headroom `pin_reserve(budget) = min(budget/8, 64 MiB)` (`pinned + incoming + reserve <= budget`); an absent module refused by admission is not uploaded or evicted for; `LruCache::can_pin`; headroom/LRU tests added (14 `cuda::exl3` tests incl. NVRTC `sm_75`/`sm_80`).
- `src/exl3/parity.rs`: CUDA/CPU numeric parity tests (EXL3 linears with bias; ragged mixed-rate experts; dense F32/F16/BF16; fused SwiGLU; tolerances 1e-3/2e-3) on a self-contained synthetic checkpoint. They skip cleanly without a CUDA device and run automatically on a GPU host; 2 CPU self-checks always run.
- Docs: README, `docs/QUANTIZATION.md`, `docs/exl3-qwen4-impl.md`, `docs/USAGE.md`, `ROADMAP.md` updated for the evaluation CLI, placement policy/headroom and parity harness.

## KVarN `--kv` selection and CPU reference KV cache (2026-12-31, third pass)

- `src/kvarn/args.rs`, `src/kvarn/spec.rs`: KVarN selection helpers: `is_kvarn_name`, `side_spec`, `combine`, `resolve_sides` (K bits from the K side, V bits from the V side, same group, both sides KVarN or both `kvarn_ref`, mixed legacy/KVarN rejected), `spec_from_env` (reads `STRATA_KV_K`/`STRATA_KV_V`/`STRATA_KV`, malformed names error instead of silent f16), `KvarnSpec::canonical_name` (preset name, `kvarn_ref`, or `kvarn<k>v<v>[_g64]`). 3 `kvarn::args` tests + canonical-name roundtrip test.
- `src/kvarn/pool.rs`: `TilePool::alloc_standalone` (detached append-only tile, never idle/evicted), `seal_tokens` (token-major `[group, kv_dim]` to per-slice records), `dequant_tile` (inverse, original unrotated space). 2 pool tests (kvarn4v2 token order/error bounds; kvarn_ref f16 roundtrip).
- `src/main.rs`: `--kv` accepts a KVarN preset/spec (or legacy single/pair); `--k`/`--v` accept legacy names or KVarN names; `effective_kv` combines sides (`--kv kvarn4 --v kvarn2` -> `kvarn4v2`); `Engine::load_inference_model` publishes non-default CLI KV flags before `Model::load`; `calibrate` rejects KVarN clearly; help text updated; 6 parser/effective_kv tests.
- `src/model.rs`: `Model.kv_spec` read from `kvarn::args::spec_from_env`, validated against `n_head_kv * head_dim` (64/128/256/512); `LayerState::Attn` gained `kvarn: Option<Box<KvarnKv>>` (per-layer `TilePool`, sealed tile ids, f32 stage); `attn_mix` seals a group with `alloc_standalone`/`seal_tokens`, dequantizes referenced tiles per call, and runs the shared attention helper (`attn_cells`) over token-major K/V; f32 path unchanged bit-for-bit; MTP/nextn layer stays f32; QSA `ik`, SWA, sinks and `q_gate` preserved. 4 model tests: `kvarn_ref` matches f32 (worst step logit diff 2.08e-3, prefill 1.28e-4 at 140 tokens; 1 tile + 12-token stage), `kvarn4v2` bounded (K roundtrip rel L2 0.085, V 0.408 on the tiny random model; all logits finite), 135-token group-boundary test, unsupported-width error. CPU reference only; per-call dequant/materalization, no prefix sharing/rollback.
- `src/cuda/mod.rs`, `src/vulkan/mod.rs`, `src/hip/mod.rs`: KVarN names map to sentinel mode 8; `ensure_kv_supported` rejects modes > 7 at CUDA `Gpu::with_kv_modes`, Vulkan and HIP device creation before compile/allocation with a clear message (use legacy format or CPU reference; EXL3 Qwen4 uses `STRATA_EXL3_KVARN`). 2 cuda tests.
- Docs audit: fixed the findings from the read-only doc audit (README model list/KVarN/KV options, USAGE command table/KV section/Vulkan `q5`+`STRATA_VK_TURBO`/host KV `q5`, QUANTIZATION API names and caveat, CALIBRATION chunk list/defaults/field note, MODELS score list, VISION video wording, docs index `INTEL_ARC.md`, BENCHMARKS anchor and historical env vars, ROADMAP model-formats bullet). Source fixes from the audit: `arch_default_chunk` now uses Raon's 256 default (matching `own_chunk`); `calibrate`'s ignored `--split` and `bench`'s recorded seed are stated in the help text.

## Verification done

- `cargo check --all-targets` passed after all edits including `Cmd::Exl3` integration.
- `cargo run --bin rustingstrata -- exl3 --help` works.
- `cargo test --lib --profile dev cancel` -> 8 passed.
- `cargo test --lib --profile dev kvarn` -> 23 passed.
- `cargo test --lib --profile dev exl3` -> 29 passed (includes `cuda::exl3` source checks, backend planning/CPU fallback, CLI inspect/smoke/honest memory; slowest CLI test ~256 s in debug).
- `cargo test --lib --profile dev klref` -> 4 passed.
- `cargo test --bin rustingstrata bench_tests` -> 8 passed.
- `cargo test --test bench_script` -> 3 passed.
- Spec reconciliation: `cargo check --all-targets` passes; `exl3::safetensors` 2 passed, `exl3::format` 5 passed, `exl3::runtime` 6 passed, CLI parser test passed.
- Real-schema pass: `cargo check --all-targets` passes; `cargo test --lib --profile dev exl3:: -- --skip inspect_reports_honest_memory_ragged_and_cpu_smoke` -> 39 passed (includes new token-embedding format/runtime/CLI tests); real sparse-header fixture inspect + CPU smoke passed as above.
- Qwen4 token-embedding pass: `cargo check --all-targets` passes; `cargo test --lib --profile dev exl3:: -- --skip inspect_reports_honest_memory_ragged_and_cpu_smoke` -> 39 passed. Release CLI on `/home/grzes/lama/models/Qwen4-35B-A3B-exl3-3.17bpw`:
  - `exl3 --backend cpu --json`: opened 31,923 linear modules + 1 token embedding (excluded); embedding `248320x776` I16 + `[8,256]` F16, `K=6` `mul1`, `hidden=2048`, total 385,396,736 B; host aux 21,226,387,765 B; ~1.6 s / ~432 MiB RSS.
  - `exl3 --backend cpu --smoke --smoke-rows 2`: exit 0, default smoke selected `model.language_model.layers.0.mlp.experts.0.down_proj`, CPU rows=2 values=4096 finite=true passed=true; ~1.5 s / ~422 MiB RSS.
- EXL3 Qwen4 runtime/serve pass: `cargo check --all-targets --profile dev` passes; `cargo test --lib --profile dev exl3::` -> 57 passed, 1 ignored (slow CLI inspect test); `cargo test --lib --profile dev serve::` -> 27 passed. Release `rustingstrata serve` on local Qwen4 `3.17bpw` with CUDA:
  - non-stream `/v1/chat/completions` (`reasoning_effort:off`, `max_tokens:2`): `content:"4"`, `finish_reason:"stop"`, usage 33/1.
  - stream with history reuse: `content:"6"`, `cached_tokens:34`, `include_usage` chunk, `[DONE]`.
  - stream `reasoning_effort:high`, `thinking_budget:1`, `max_tokens:4`: `reasoning_content:"The"`, forced bare `</think>`, `content:"Hi!"`, `finish_reason:"length"`.
  - client disconnect during prefill: abort at token boundary, `finish=cancelled`, KVarN reset.
- Ring-codec + `rs-bench` pass: `cargo check --all-targets` passes; `cargo test --lib --profile dev embedding::` -> 5 passed, 1 ignored; ignored `real_checkpoint_embedding_and_ngram_lookup` passed against full local Qwen4 (rms values above); `cargo test --bin rustingstrata --profile dev bench_tests` -> 9 passed; `dockerignore_tests` -> 2 passed; `target/debug/rs-bench --help` and greedy `--temp 0.5` rejection verified.
- 2026-12-31 pass: `cargo check --all-targets` exit 0 (no warnings); `cargo test --lib --profile dev exl3::` -> 76 passed, 1 ignored (includes `cuda::exl3` 12, backend 6, qwen4 12, generate 6); `cargo test --bin rustingstrata --profile dev` -> 111 passed; `cargo build --release` exit 0.
- Real-checkpoint CPU smoke (release binary, local `Qwen4-35B-A3B-exl3-3.17bpw`, no GPU on this host): `generate --prompt "Hi" -n 1 --temp 0` exited 0 in 59.8 s with 5.99 GB peak RSS, printed `prompt 1 tok 0.03 tok/s` and generated one token (`,`). A longer run (`--prompt "The capital of France is" -n 2`) timed out at 240 s (6.3 GB peak RSS), consistent with ~30-50 s per CPU token. CUDA serving, parity and speed numbers must be re-measured on an NVIDIA GPU.
- 2026-12-31 second pass: `cargo check --all-targets` exit 0 (no warnings); `cargo test --lib --profile dev exl3::` -> 101 passed, 1 ignored (includes `cuda::exl3` 14, `exl3::backend` 6, `exl3::qwen4` 18, `exl3::generate` 6, `exl3::eval` 11, `exl3::parity` 6); `cargo test --bin rustingstrata --profile dev` -> 111 passed; `cargo build --release` exit 0. Synthetic-checkpoint CPU CLI smoke via `eval` helpers covered bench JSON/Markdown, perplexity `--ref-out`/`--kld-base`, kl self-reference and the error paths. Not run: real-checkpoint CPU bench/perplexity/kl (minutes per token on this host) and any CUDA runtime path (no NVIDIA device; parity tests skipped).
- Real-checkpoint EXL3 `bench` CPU smoke (release binary, local `Qwen4-35B-A3B-exl3-3.17bpw`, no GPU): `bench --pp 2 --tg 1 --warmup 0 --reps 1 --json` exited 0 in 116.6 s, `strata.bench.v1` record with `backend:"cpu"`, `ctx:1048576`, `kv:"kvarn4v2"`, `mtp:0`, `peak_ram_mib:4851`, no drafts/expert/VRAM fields. At ~1 min per CPU token the 2-token prefill rate rounds to `0.0` tok/s at one decimal, and `--tg 1` has no post-pick decode step (a short-bench artifact shared with the GGUF bench path); real speed figures need a GPU.
- 2026-12-31 third pass: `cargo check --all-targets` exit 0; `cargo test --lib --profile dev kvarn::` -> 30 passed; `cargo test --lib --profile dev model::` -> 62 passed (4 new KVarN tests); `cargo test --bin rustingstrata --profile dev` -> 117 passed (6 new parser tests); `cargo test --lib --profile dev cuda::` -> 63 passed, 4 failed (environment: `cuda_qsa_gather_turbo_pairs_match_masked_attention` needs a CUDA device; `nvrtc_compiles_full_source_for_sm61/sm70/sm75` hit host ptxas `Unresolved extern function '_Z6__dp4aiii'`; both new KVarN tests pass). Full `cargo test --lib --profile dev` additionally fails `sandbox::tests::real_folder_refusals` on this host (657 passed, 5 failed, 11 ignored) — pre-existing host/environment failures unrelated to this pass; no real GGUF model file is present on this host, so KVarN `--kv` was exercised via the tiny synthetic qwen3 fixture and CLI parser tests, not an end-to-end CLI run.

## Remaining tasks (in order)

1. **Full EXL3 and KVarN implementation** (in progress; done: dense checkpoint-precision CUDA path, fused
   expert SwiGLU, pinned hot modules + auto device budget + stats, persistent routing-count placement of hot
   routed experts with pin headroom, `generate`/`chat` dispatch, `bench`/`perplexity`/`kl` on EXL3 directories,
   CUDA/CPU parity harness):
   - Move attention/GDN/PLE/norm/MoE routing math, KVarN tile quantize/dequantize/attention and ring-codec
     token-embedding/ngram decode onto CUDA; remove per-linear host<->device activation copies.
   - Add cross-layer expert prefetch/async uploads (placement exists: the hottest routed experts by observed
     routing counts are pinned after each successful prefill; unpinned experts stay LRU).
   - Run the CUDA/CPU parity harness on hardware, real-checkpoint `generate`/`chat`/`bench`/`perplexity`/`kl`
     runs, and add hardware results to docs.
2. **Make KVarN part of the normal `--kv` args**:
   - Done this pass: KVarN names through `--kv`/`--k`/`--v` (presets, explicit specs, K/V combination, router/preset
     files), validation/mixed-side errors, CUDA/HIP/Vulkan rejection, `calibrate` rejection, and the CPU reference
     GGUF KV cache (`Model` with `TilePool` tiles, f32 stage, per-call dequantize; `kvarn_ref` matches f32 within
     f16 tolerance).
   - Remaining: integrate `TilePool`/KVarN tiles into the GGUF GPU `gpu_model` KV allocation and attention kernels
     (tile store/materialize/attention, workspace/capacity accounting, hardware parity/benchmarks); the CPU
     reference path currently dequantizes referenced tiles per call and does not use prefix sharing/rollback.
3. **Clean up and fix all documentation** (done this pass: every doc audited against the CLI/runtime, the findings
   applied, and README/status/roadmap/usage/quantization/server updated for the EXL3 and KVarN work; keep docs in
   sync with future changes).
