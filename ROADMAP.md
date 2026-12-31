# Roadmap — RustingStrata fork (KVarN KV, EXL3 weights, verifiable serving)

This repository is the `kvarn-exl3-overhaul` fork of RustingStrata 1.8.8 (`main` at `e59dbd14`). The fork's commits
(`876b1e37` onward) implement the design in `DESIGNDOC.md`: a multi-bit KVarN KV cache, EXL3/EXL3-KFC weight
loading and runtime, bounded cancellation/shutdown, the llama.cpp-style bench/KL suite, and terse docs kept in sync
with the CLI. Work not listed under "Fork work" is inherited from the base project and is not this fork's active
roadmap.

Every change keeps single-user greedy output unchanged by default and is verified against the CPU reference
(`cargo check --all-targets` plus the relevant `cargo test`). GPU code is only "done" after the parity checks in
[Verification on a CUDA host](#verification-on-a-cuda-host) pass; this checkout was developed on a host without an
NVIDIA device, so CUDA runtime paths below are implemented but not yet hardware-validated.

## Fork status

| Workstream | State | Where |
|---|---|---|
| Cancellation & shutdown | Done: shared token, per-request disconnect, chunk/token boundaries, abort metadata, Docker/SIGTERM, fallback monitor bounded | `src/cancel.rs`, `src/main.rs`, `src/serve.rs`, `docs/SERVER.md` |
| KVarN library | Done: specs/presets, variance-normalized tiles, reference fallback, tagged tiles, `TilePool` prefixes/rollback/LRU, standalone token tiles, workspace/capacity accounting | `src/kvarn/`, 30 tests |
| KVarN through `--kv` (GGUF CPU reference) | Done: KVarN names in `--kv`/`--k`/`--v`, K/V combination, `TilePool`-backed `Model` KV cache, load-time validation, clear GPU/`calibrate` errors | `src/kvarn/{args,spec,pool}.rs`, `src/model.rs`, `src/main.rs`, `src/cuda/mod.rs` |
| KVarN through `--kv` (GGUF CUDA KV) | Done (mode 8): records `[head][slice][tile]` + staging ring in VRAM, host seal with the reference quantizer, `attn_kvarn`/`attn_prefill_kvarn` kernels, growth/snapshot paths, and load gates naming every unsupported feature (SWA, sinks, QSA, speculation, `--parallel`, `STRATA_KV_HOST`, `--llama-numerics`, odd head_dim). HIP/Vulkan still reject with the CUDA-only message. | `src/gpu_model.rs`, `src/gpu_model/prefill.rs`, `src/cuda/{mod.rs,kernels.cu}` |
| EXL3 loader & inspect CLI | Done: manifest/schema reconciliation, ragged mixed-K/half-bit MoE tables, ring-codec embedding/n-gram tables, honest RAM/VRAM reports, `rustingstrata exl3` | `src/exl3/{format,safetensors,runtime,embedding,cli}.rs` |
| EXL3 Qwen4 runtime (CPU) | Done: HC/GDN/PLE/QSA full attention with KVarN KV, MoE routing/SwiGLU, prefill/step/reset/cancellation, dense weights kept in checkpoint precision | `src/exl3/qwen4.rs` |
| EXL3 Qwen4 CUDA weights & cache | Done: fused trellis GEMV/GEMM, dense GEMV/GEMM, fused expert SwiGLU, byte-budgeted LRU with pinned hot modules, routing-count placement of hot routed experts (pin headroom), opt-in async expert prefetch, auto VRAM budget, `BackendStats` | `src/cuda/exl3*.rs/.cu`, `src/exl3/{backend,qwen4}.rs` |
| EXL3 Qwen4 device-resident math | Remaining: attention, GDN, PLE, norms, MoE routing and ring-codec decode still run on the host and each linear copies activations host↔device | `src/exl3/qwen4.rs` |
| EXL3 evaluation CLI | Done: `serve`, `generate`, `chat`, `bench`, `perplexity`, `kl` on Qwen4 EXL3 directories (CPU default, CUDA with `--gpu`); CUDA/CPU parity harness skips without a device | `src/exl3/{generate,eval,chat,parity}.rs`, `src/main.rs` |
| Bench + KL + `rs-bench` | Done: greedy fixed-seed bench, per-depth warmup, Markdown/JSON, peak RAM/VRAM, STRKREF v1 reference writer/reader, forward-KL summary | `src/klref.rs`, `src/main.rs`, `src/bin/rs-bench.rs` |
| Docs | Done: full doc audit against CLI/runtime; README/status/roadmap/usage/server/quantization aligned; critical findings recorded | `docs/` |
| Critical findings | Findings 1 (`serve::gone` socket race) and 2 (safetensors `weight_map` traversal) fixed; finding 3 (pre-auth buffering/thread DoS) open | `docs/CRITICAL_FINDINGS.md` |

The KVarN CPU reference cache is correctness-first: completed groups are sealed into `TilePool` records, the
incomplete group is f32, attention dequantizes referenced tiles per call, and MTP/nextn layers stay f32. The
CUDA mode-8 path stores the same record format in VRAM with a host-driven seal; its speed against the legacy
formats is not measured yet (no usable device here). HIP and Vulkan reject `kvarn*` with the CUDA-only message.

## Remaining fork work (in order)

1. **EXL3 Qwen4 fully device-resident runtime (CUDA).** Requires an NVIDIA GPU to validate.
   - Move the per-layer math onto CUDA: gated residual/HC mix+apply, RMS/grouped norms, RoPE, GDN delta-rule
     recurrence + conv, PLE ngram/conv/gated norms, QSA block selection, MoE routing/weighted combination, KVarN
     tile quantize/dequantize/attention, and ring-codec token-embedding/n-gram decode.
   - Keep activations on the device across a layer/token forward: remove the per-linear upload/download (only the
     expert SwiGLU triple is fused today) and reuse the existing CUDA kernels/methods on `Gpu` where possible.
   - Wire `--gpu` execution so the host only handles sampling, tokenization, scheduling and cursors.
   - Verify with `exl3::parity`, CPU-vs-CUDA logits on a tiny synthetic Qwen4 checkpoint, and real-checkpoint
     `serve`/`generate`/`chat`; record speed/memory numbers in `docs/exl3-qwen4-impl.md` and
     `IMPLEMENTATION_STATUS.md`.
2. **KVarN in the GGUF GPU KV path — remaining variants.** CUDA mode 8 covers dense full/GQA attention; the
   variants it rejects at load (SWA layers, attention sinks, QSA indexers, speculation, `--parallel` slots,
   host-RAM KV) either get their own mode-8 kernels or keep the clear load error. HIP and Vulkan follow or keep
   rejecting clearly. Measure decode/prefill against the legacy formats on hardware.
3. **Critical findings.** All three fixed (`serve::gone` socket race; safetensors shard confinement; pre-auth
   body buffering — see `docs/CRITICAL_FINDINGS.md`). Remaining: the safetensors TOCTOU residual note.

## Verification on a CUDA host

This host's GTX 1660 is present but its `/dev/nvidia*` character nodes are missing (`nvidia-modprobe` is not
installed and the sandbox cannot `mknod`), so CUDA cannot initialize here; libnvrtc works for compile checks.
Outside the sandbox, create the nodes once (`sudo apt-get install -y nvidia-modprobe`, or
`sudo nvidia-modprobe -c=0 -u`) and these checks unblock:

```bash
# Kernel/backend compile + numerical parity (tests skip cleanly without a device):
cargo test --lib --profile dev cuda::exl3
cargo test --lib --profile dev exl3::parity -- --nocapture
cargo test --lib --profile dev cuda::tests::cuda_kvarn_attention_matches_host_reference -- --nocapture
cargo test --lib --profile dev cuda::tests::nvrtc_compiles_kvarn_source_for_sm75 -- --nocapture
# Known host-only failures on a non-GPU machine (not regressions): cuda_qsa_gather_turbo_pairs_match_masked_attention
# (CUDA_ERROR_NO_DEVICE), nvrtc_compiles_full_source_for_sm61/sm70/sm75 (host ptxas: unresolved __dp4a), and
# sandbox::tests::real_folder_refusals (filesystem permissions of the test sandbox).

# Real EXL3 Qwen4 checkpoint:
M=/models/Qwen4-EXL3
STRATA_VERBOSE=1 rustingstrata exl3 --model "$M" --backend cuda --smoke --smoke-rows 2
STRATA_VERBOSE=1 rustingstrata generate --model "$M" --prompt "Hi" -n 4 --gpu --temp 0
rustingstrata serve --model "$M" --gpu --ctx 8192
STRATA_EXL3_PREFETCH=1 STRATA_VERBOSE=1 rustingstrata generate --model "$M" --prompt "Hi" -n 4 --gpu --temp 0
rustingstrata bench --model "$M" --pp 64,256 --tg 32 --reps 2 --gpu --json
rustingstrata perplexity --model "$M" --file corpus.txt --ctx-len 128 --chunks 4 --ref-out ref.kref --gpu
rustingstrata kl --model "$M" --ref ref.kref --gpu

# Real GGUF model, mode-8 CUDA KVarN KV (dense attention, no SWA/sinks/QSA/speculation/--parallel):
G=/models/model.gguf
STRATA_VERBOSE=1 rustingstrata generate --model "$G" --gpu --kv kvarn4v2 --prompt "Hi" -n 8 --temp 0
rustingstrata generate --model "$G" --gpu --kv kvarn_ref --prompt "Hi" -n 8 --temp 0
rustingstrata bench --model "$G" --gpu --kv kvarn4v2 --pp 128 --tg 32 --reps 2
rustingstrata bench --model "$G" --gpu --kv f16 --pp 128 --tg 32 --reps 2
```

Without the device nodes the current verification is: `cargo check --all-targets`; `cargo test --lib --profile
dev kvarn::` (30), `model::` (63), `serve::` (37), `exl3::` (117, 1 ignored; includes `cuda::exl3` 16); `cargo
test --bin rustingstrata --profile dev` (123); `cargo build --release`. See `IMPLEMENTATION_STATUS.md` for the
full pass log.

## Inherited upstream roadmap (not fork priorities)

These items come from the base project and stay upstream unless the fork needs them for EXL3/KVarN:

- **Serving:** continuous batching for MoE on RAM-rich/low-VRAM machines, automatic shared prefix caching,
  tensor parallelism, multi-node serving.
- **Performance:** faster prefill on small cards with experts in RAM, Inkling 2 speed/VRAM, Vulkan parity with
  CUDA, faster cold start when the model exceeds VRAM+RAM.
- **Backends:** Apple Silicon/Metal.
- **Features:** better MCP support, embedding/rerank endpoints, more modalities.
- **Model formats:** load other Hugging Face Safetensors checkpoints directly (EXL3 Qwen4/EXL3-KFC already loads
  from safetensors in this fork; the main GGUF engine still loads only GGUF), and common quantized formats
  (FP8, AWQ, GPTQ, EXL2).
