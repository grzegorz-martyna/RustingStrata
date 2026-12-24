# Implementation status

Last updated: 2026-12-24. Working tree changes are uncommitted.

## Done

| Workstream | Files | State |
|---|---|---|
| Cancellation core | `src/cancel.rs` | Shared token, child tokens with parent reason, typed `Cancelled {boundary, reason, disclosure}`, `check`, `is_cancelled`, request drops guard, `SIGINT`/`SIGTERM` async-safe handlers, disclosure strings, unit tests (8 passed incl. child/typed error). |
| KVarN KV backend | `src/kvarn/{mod,spec,tile,pool}.rs` | Multi-bit symmetric/asymmetric specs, group presets, f16 reference fallback, tagged tiles, variance normalize/Hadamard, packing/dequant, float attention, preallocated pool/workspace subtraction, profiler over-reservation clamp, ref-counted shared prefix reuse + LRU idle eviction, job seal/commit/rollback, cancellation/finish recycling, accounting report. 23 unit tests passed. |
| EXL3 core | `src/exl3/{codebook,format,safetensors,trellis,runtime,backend,cli}.rs` | Bit-exact codebooks (`3inst/mcg/mul1`), all rates incl. half-bit, multi-shard safetensors mmap, flexible manifest + ragged `[expert_ptr, k_rate, codebook_id, shape_stride]` table, tail-biting ring codec/H_128/reconstruction/CPU fused forward, residency + honest RAM/VRAM reports, kernel planning/ragged slicing, CPU backend, inspect/smoke CLI (`rustingstrata exl3`). |
| EXL3 CUDA seam | `src/cuda/exl3.rs`, `src/cuda/exl3_kernels.cu`, `src/cuda/mod.rs` | Dedicated NVRTC module with fused `exl3_gemv`, `exl3_gemm`, input/output Hadamard kernels; ragged metadata upload; per-expert rate/offset derived on device without padding; cached device weights with byte accounting; clear CUDA-unavailable error + CPU fallback; tests compile-check kernel source when NVRTC present. |
| Cancellation plumbing | `src/gpu_model{,/prefill}.rs`, `src/main.rs` | Chunk/token checks in `prefill_with_cancel`, `prefill_cached_with_cancel`, image prefill range, `step_all_cancel`; `chat_cancel`, `chat_image_cancel`, `decode_cancel`; Sched active job token checks; CancelToken child of server stop; per-request disconnect watcher + drop guard; new SHA/accept 503 on shutdown; SSE/JSON abort metadata + `finish="abort"` + disclosure logs. |
| Bench + KL | `src/klref.rs`, `src/main.rs`, `tools/bench_2x3060.sh` | Versioned `STRKREF\0` v1 reference writer/reader + validation/streaming; f64 log-sum-exp/log-probs, forward KL median/mean/p99/max/PPL/top-1 with tests. `perplexity --ref-out`; `kl`/`kl-div` command Markdown + `--json`. Bench greedy fixed seed, per-depth warmup default 1, reps, Markdown default + `--json`/`--json-out`, peak RAM (`VmHWM`) + approx peak VRAM, existing JSON fields preserved. |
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

## Remaining tasks / validation

1. Run the full unfiltered test suites if desired (`cargo test --lib --profile dev`, full `cargo test`): targeted suites above pass; `exl3::cli::tests::inspect_reports_honest_memory_ragged_and_cpu_smoke` is slow (~4 min in debug, investigate why if CI time matters).
2. Remaining EXL3 spec edge: the exact real EXL3-KFC config schema for `EXL3_MIX` beyond marker/table forms and bundled sidecar quantization details remains unverified without a sample checkpoint.
2. Real hardware/checkpoint validation (blocked here: no CUDA runtime/GPU and no EXL3-KFC sample checkpoint):
   - Compile/execute `exl3_kernels.cu` via NVRTC and run `rustingstrata exl3 --smoke` CUDA vs CPU parity on a real checkpoint.
   - Validate manifest parser against the exact `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.00bpw` schema and a mixed-K/half-bit layer.
   - Run `rs-bench`/`bench` and `kl --ref` against real models; update numbers/docs if needed.
3. Engine integration follow-ups (not wired into live inference yet):
   - Live GGUF-only loader/engine still uses existing KV cache and GGUF weights; KVarN `TilePool` and EXL3 `Exl3Linear`/`Exl3Backend` are library/CLI seams. Wiring KVarN into `gpu_model` KV allocation/attention and EXL3 into model weight loading remains a larger follow-up.
   - Expose `rs-bench` as a separate Cargo binary if tooling requires that exact name (currently `rustingstrata bench`; AGENTS examples mention `rs-bench`/`--kl-div`, actual CLI uses `rustingstrata bench` and `rustingstrata kl`/`kl-div`).
4. Docs check for any stale references (`docs/HOSTING.md` updated; old benchmark docs keep historical commands).
5. Commit changes in focused conventional commits when requested; no commits made yet.
