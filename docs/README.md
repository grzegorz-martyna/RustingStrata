# Docs

Install/quick start/headline numbers: [README](../README.md). Implementation status: [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md).

## Reference

| Doc | Contents |
|---|---|
| [USAGE.md](USAGE.md) | Commands, flags, server API, chat page, prompt cache, several GPUs |
| [QUANTIZATION.md](QUANTIZATION.md) | KVarN KV presets/tags/pool and EXL3 loader/mixed-K MoE/CUDA seam |
| [exl3-qwen4-impl.md](exl3-qwen4-impl.md) | EXL3 Qwen4 runtime layout/math, KVarN mapping, evaluation CLI and device placement |
| [CRITICAL_FINDINGS.md](CRITICAL_FINDINGS.md) | Out-of-scope critical bugs/vulnerabilities found during the EXL3 pass |
| [SERVER.md](SERVER.md) | Cancellation boundaries, abort metadata, Docker/Compose/systemd shutdown |
| [HOSTING.md](HOSTING.md) | Keys, limits, parallel requests, TLS, systemd, Docker |
| [CALIBRATION.md](CALIBRATION.md) | `rustingstrata calibrate` and its file |
| [MODELS.md](MODELS.md) | Supported models/GGUF types and per-model notes |
| [COMPARING.md](COMPARING.md) | Bench and saved-reference KL workflow |
| [BENCHMARKS.md](BENCHMARKS.md) | Benchmark method and results |
| [VISION.md](VISION.md) | Image input |
| [LORA.md](LORA.md) | LoRA and abliteration adapters |
| [RPC.md](RPC.md) | Layer RPC worker |

## Hardware and history

| Doc | Contents |
|---|---|
| [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md) | Every GPU tried |
| [AMD.md](AMD.md) | AMD issues and report checklist |
| [INTEL_ARC.md](INTEL_ARC.md) | Intel Arc (Vulkan) notes |
| [HIP.md](HIP.md) | HIP/ROCm backend |
| [DEEPSEEK_L40S.md](DEEPSEEK_L40S.md) | DeepSeek-V4.1 settings on 2x L40S |
| [baseline.md](baseline.md) | llama.cpp baseline and `--n-cpu-moe` sweep on RTX 3060 |
| [m2-results.md](m2-results.md), [m4-results.md](m4-results.md), [m6-results.md](m6-results.md) | Early parity/forward/prefill/chunked runs |
| [V100-results.md](V100-results.md), [datacenter-nvidia-results.md](datacenter-nvidia-results.md) | V100 and datacenter GPU runs |
| [qwen4-long-context-results.md](qwen4-long-context-results.md) | Community Qwen4 64K-512K run |
