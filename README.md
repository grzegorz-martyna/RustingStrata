# RustingStrata

Pure-Rust inference engine for GGUF and EXL3 checkpoints with CUDA, Vulkan and HIP backends. Built for MoE models that do not fit in VRAM: resident experts and KV stay on the GPU while cold experts/tables run from host RAM/CPU. No C++ build step, no ggml; includes an OpenAI/Anthropic-compatible server, chat page, deterministic benchmark and saved-logits KL checker.

Supported GGUF models: Qwen3, Qwen3-Next, Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B, MiniCPM5, SenseNova-Loop, Recursive Flint, Gemma 4, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-flash, Inkling 2 Mini, Kolibri 1.1, GigaChat 4, Raon-1 mini, Muse Glimmer 1.5, NemoChonk Nano, Kaze-T1 and Ternary Bonsai 2. See [docs/MODELS.md](docs/MODELS.md).

Version 1.8.8.

## Build

| Target | Command |
|---|---|
| Release binary | `cargo build --release` (`target/release/rustingstrata`) |
| Check all targets | `cargo check --all-targets` |
| Unit tests | `cargo test` (GPU tests read `STRATA_MODEL=path/to/model.gguf`) |
| Linux install | `curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh \| sh` |
| Windows install | `irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 \| iex` |
| Arch Linux | `yay -S rustingstrata-bin` |
| Update | `rustingstrata update` (`--check` only checks) |

Requirements: Rust 2024 edition (rustc 1.95+). CUDA needs an NVIDIA driver with NVRTC (Pascal sm_61+, Volta/Turing/Ampere+; CUDA 13 drops sm_61/70). Vulkan needs 1.3 with int8/16/64. HIP is experimental. Details: [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md), [docs/HIP.md](docs/HIP.md).

## Quick start

```bash
M=path/to/model.gguf

rustingstrata                                    # server + chat page on http://127.0.0.1:8080
rustingstrata serve --model "$M" --gpu --ctx 32768 --kv q8
rustingstrata generate --model "$M" --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata chat --model "$M" --gpu --think false --temp 0.7
rustingstrata calibrate --model "$M" --gpu    # once per model/machine; stores fastest flags
```

Without `--gpu`, runs the CPU reference (slow; for checking). Use `--fast-cpu` on machines without a usable GPU. `rustingstrata interface` prompts for model/mode/settings and runs the printed command.

## Benchmarks

Deterministic greedy inputs, fixed seed, one discarded warmup per depth, `--reps` timed runs, Markdown table by default (or `--json`), peak RAM/VRAM reported.

```bash
rustingstrata bench --model "$M" --gpu --pp 512,4096 --tg 128 --reps 5 --seed 42
rustingstrata bench --model "$M" --gpu --pp 512,8192 --tg 128 --reps 3 --warmup 1 --json
```

Reference machine: RTX 3060 12 GB, Ryzen 5 7600X, 32 GB RAM, Qwen3.6-35B-A3B (does not fit in VRAM).

| File | Metric | RustingStrata | llama.cpp |
|---|---|---:|---:|
| UD-Q5_K_M (25.2 GiB) | decode after 4K | 80.5 tok/s | 64.4 |
| UD-Q5_K_M | prefill 4K | 1530 tok/s | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB) | decode after 4K | 113.4 tok/s | 66.5 |
| UD-Q2_K_XL | prefill 4K | 2216 tok/s | ~2236 |

Method and more models: [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/COMPARING.md](docs/COMPARING.md).

### KL against a saved reference

```bash
# Save raw logits + prompt/target token IDs in versioned STRKREF v1 format while scoring perplexity.
rustingstrata perplexity --model "$M" --file corpus.txt --ctx-len 512 --chunks 36 --gpu --ref-out ref.kref

# Re-run the saved prompts and report forward D_KL(P || Q) median/mean/p99/max, PPL and top-1 agreement.
rustingstrata kl --model "$M" --ref ref.kref --gpu
rustingstrata kl --model "$M" --ref ref.kref --gpu --json
```

Legacy llama-perplexity `--kld-base` and `tools/kld_compare.py` remain supported.

## Quantization and KV

| Area | Support | Entry point |
|---|---|---|
| KVarN KV | variance-normalized block-aligned tiles; symmetric/asymmetric K/V bitwidths, group presets, reference f16 fallback, tagged tiles, fixed decode workspace subtracted before capacity, ref-counted shared prefixes, rollback/commit, cancellation cleanup | `src/kvarn/`, library API + tests; used for EXL3 Qwen4 full-attention KV (`STRATA_EXL3_KVARN`, default `kvarn4v2`), the GGUF CPU reference KV cache and the GGUF CUDA KV cache (records + staging ring; unsupported model features rejected at load), all selected with `--kv`/`--k`/`--v`; HIP and Vulkan use the legacy `--kv` formats and reject KVarN for now |
| EXL3 weights | all declared rates (`1-8` bits and half-bit `1.5/2.5/3.5`), procedural codebooks (`3inst`, `mcg`, `mul1`), tail-biting trellis + `H_128`, per-expert mixed-K/half-bit ragged table without padding, safetensors multi-shard loader (shard paths confined to the checkpoint), host/device residency accounting, CPU reference + CUDA fused trellis GEMV/GEMM, CUDA dense GEMV/GEMM, fused expert SwiGLU, pinned hot modules + routing-count placement of hot routed experts + opt-in async prefetch + auto-sized device budget | `src/exl3/`, `src/cuda/exl3*.rs/.cu`, `rustingstrata exl3`, `serve`/`generate`/`chat`/`bench`/`perplexity`/`kl` for Qwen4 EXL3 directories |

```bash
# Inspect an EXL3 checkpoint: rates/codebooks, ragged mixed-K savings, honest RAM/VRAM, optional smoke forward.
rustingstrata exl3 --model /path/to/checkpoint --vram-mb 8192 --host-workspace-mb 256
rustingstrata exl3 --model /path/to/checkpoint --backend auto --smoke --smoke-rows 1
rustingstrata exl3 --model /path/to/checkpoint --json --list

# Serve/generate/chat a Qwen4 EXL3 checkpoint directory (text only; --gpu selects CUDA).
rustingstrata serve --model /path/to/Qwen4-EXL3 --gpu
rustingstrata generate --model /path/to/Qwen4-EXL3 --prompt "The capital of France is" -n 32 --gpu

# Evaluate it with the same bench/perplexity/kl commands (CPU default, CUDA with --gpu).
rustingstrata bench --model /path/to/Qwen4-EXL3 --pp 64,256 --tg 32 --reps 2
rustingstrata perplexity --model /path/to/Qwen4-EXL3 --file corpus.txt --ctx-len 128 --chunks 4 --ref-out ref.kref
rustingstrata kl --model /path/to/Qwen4-EXL3 --ref ref.kref
```

Live engine KV options: `--kv f16|q8|q5|q4|q2|turbo4|turbo4-3|turbo4-2|turbo3|turbo2|turbo3-2`, plus `--k`/`--v` on CUDA, HIP and Vulkan. CUDA GGUF runs and the CPU reference also take KVarN specs (`kvarn_ref`, `kvarn2`..`kvarn8`, `kvarn4v2`, `kvarn5v4`, `kvarn6v4`, `kvarn8v4`, or `kvarn<k>v<v>[_g64|_g128]`); HIP and Vulkan reject KVarN for now. Details: [docs/QUANTIZATION.md](docs/QUANTIZATION.md), [docs/USAGE.md](docs/USAGE.md#kv-cache).

## Server, Docker, cancellation

| Signal/event | Behaviour |
|---|---|
| `SIGINT` / `SIGTERM` | Shared cancellation token: new requests get `503`; active prefills stop at the next chunk boundary and decode stops at the next token boundary; shared KV prefixes stay, unshared tiles are recycled |
| Client closes HTTP/SSE connection | Per-request cancellation token cancels that request at the next chunk/token boundary |
| Abort disclosure | Log line `abort: stopped at a chunk|token boundary (reason)`; stream error event/JSON carries `"abort": {"boundary", "reason", "message"}`; usage `finish` is `"abort"` for the main GGUF engine and `"cancelled"` for `Own` handlers (e.g. EXL3 Qwen4) |
| Docker | Exec-form `ENTRYPOINT ["rustingstrata"]`, `STOPSIGNAL SIGTERM`; Compose sets `stop_grace_period: 30s` |

```bash
docker build -t rustingstrata .
docker compose up -d
docker compose stop
```

See [docs/SERVER.md](docs/SERVER.md), [docs/HOSTING.md](docs/HOSTING.md) for keys, TLS, limits and reverse proxy.

## Docs

| Doc | Contents |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | Every command, flag, server API, chat page, prompt cache, KV options |
| [docs/QUANTIZATION.md](docs/QUANTIZATION.md) | KVarN KV presets/layout and EXL3 manifest/ragged MoE/CUDA seam |
| [docs/SERVER.md](docs/SERVER.md) | Cancellation boundaries, abort metadata, Docker/Compose shutdown |
| [docs/HOSTING.md](docs/HOSTING.md) | Keys, limits, parallel requests, TLS, systemd, Docker |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Measure/compare method and history |
| [docs/COMPARING.md](docs/COMPARING.md) | Bench and KL workflow against llama.cpp/reference files |
| [docs/CRITICAL_FINDINGS.md](docs/CRITICAL_FINDINGS.md) | Out-of-scope critical bugs/vulnerabilities found during the EXL3 pass |
| [docs/MODELS.md](docs/MODELS.md) | Supported architectures/GGUF types |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | `rustingstrata calibrate` |
| [docs/RPC.md](docs/RPC.md), [docs/VISION.md](docs/VISION.md), [docs/LORA.md](docs/LORA.md) | RPC, image input, LoRA |
| [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md), [docs/AMD.md](docs/AMD.md), [docs/HIP.md](docs/HIP.md) | GPU support |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | Completed workstreams and remaining tasks/validation |

## Development

```bash
cargo check --all-targets
cargo test
python -I tools/parity.py "$M" --extra=--gpu --tag gpu   # llama.cpp agreement, needs llama-server once
```

CLI in `src/main.rs`; HTTP server `src/serve.rs`; CPU reference forward `src/model.rs`; GPU forward `src/gpu_model.rs`; backends `src/cuda/`, `src/vulkan/`, `src/hip/`; KVarN `src/kvarn/`; EXL3 `src/exl3/` + `src/cuda/exl3*`; cancellation `src/cancel.rs`; reference/KL `src/klref.rs`.

## License

[RustingStrata License 1.0](LICENSE.md): use, modify and distribute including commercial services, keeping the license and credit to Vasyl Trefilov. May not sell RustingStrata itself.
