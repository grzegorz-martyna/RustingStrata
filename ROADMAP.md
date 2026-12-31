# Roadmap

Everything here is planned. New architectures and new models come first: when a new model comes out, it is supported
before work returns to this list.

Ideas from users are welcome. Open an issue, or comment on one, to suggest an item or to move one up.

Every change keeps single-user greedy output unchanged by default. It must match llama.cpp in `tools/parity.py`
before it ships.

## Serving

- Serving many users with MoE models on a machine with a lot of RAM and little VRAM. Continuous batching reads the
  experts of a step once for all requests. Single-request speed must not drop.
- Automatic shared prefix caching. Requests that start with the same tokens (a system prompt, a tool list, a long
  document) reuse one KV prefix.
- Tensor parallelism: split one model across GPUs by tensor, not only by layer.
- Multi-node serving: run one model across more than one machine.

## Performance

- Faster prefill on a small card with the experts in RAM. Prefill is the slowest part on low-end hardware.
- Inkling 2: faster prefill and decode, and less VRAM.
- Vulkan as fast as CUDA on the same card, for every supported model. Today Vulkan is clearly slower.
- Faster cold start from disk when a model is larger than both VRAM and RAM.

## Backends

- Apple Silicon: a Metal backend for M-series Macs with unified memory.

## Features

- Better MCP support in the chat page and the server.
- Embedding and rerank pipelines with OpenAI-compatible endpoints.
- More modalities beyond the current image input.

## Model formats

- Load other Hugging Face Safetensors checkpoints directly. EXL3 Qwen4/EXL3-KFC directories already load from
  safetensors; the main GGUF engine still loads only GGUF.
- Load the common quantized formats: FP8, AWQ, GPTQ and EXL2.

## EXL3 and KVarN (next tasks, in order)

1. **Full EXL3 + KVarN implementation.** Finish the EXL3 Qwen4 runtime as a production path: GPU-resident
   expert placement/cache with CPU offload (like the GGUF engine), CUDA attention/KVarN tiles, CUDA ring-codec
   decode for token embeddings and n-grams, no per-call host round-trips, plus parity checks and benchmarks.
   Done: dense weights in checkpoint precision on CUDA, fused expert SwiGLU, pinned hot non-expert modules/dense
   weights with an auto free-VRAM budget and `BackendStats`, persistent placement of hot routed experts from
   observed routing counts (leaving pin-budget headroom for streaming), `generate`/`chat` dispatch, and `bench`/
   `perplexity`/`kl` on EXL3 directories. Still CPU: attention, GDN, PLE, norms, MoE routing, KVarN
   tiles/attention, ring-codec decode, and per-linear activation copies; routed-expert prefetch/async upload is
   not implemented and unpinned experts remain LRU. CUDA serving remains correctness/smoke level (~0.3 tok/s on
   a 6 GB GTX 1660 before this pass) until attention/KVarN move to the device and parity is run on hardware; a
   CUDA/CPU parity harness (`src/exl3/parity.rs`) now exists and skips without a GPU.
2. **Make KVarN part of the normal `--kv` args.** Wire `TilePool`/multi-bit KVarN specs into the GGUF `gpu_model`
   KV allocation and attention path, expose the specs through `--kv` (including `--k`/`--v`, presets and router
   files), with validation and clear fallback/errors. Partial: KVarN names parse and validate through
   `--kv`/`--k`/`--v` (presets, explicit `kvarn<k>v<v>[_g64|_g128]`, K/V combination, router/preset files pass
   through) and run on the CPU reference GGUF KV path (`Model`: `TilePool` tiles, f32 stage, per-call dequantize);
   CUDA/HIP/Vulkan reject KVarN clearly. Remaining: tile store/materialize/attention kernels in `gpu_model` with
   KV allocation, workspace/capacity accounting and hardware parity/benchmarks.
3. **Clean up and fix all documentation.** Done: every doc audited against the implemented CLI/flags/runtime;
   stale or contradictory claims removed and README/status/roadmap/usage/server/quantization docs aligned.
