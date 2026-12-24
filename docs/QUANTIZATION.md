# Quantization and KV cache

Two subsystems are implemented as library modules with tests and explicit seams:

| Subsystem | Source | Status |
|---|---|---|
| KVarN multi-bit KV tiles/pool | `src/kvarn/` | Library backend API + tests. The live `serve` cache still selects legacy cache formats with `--kv`/`--k`/`--v`. |
| EXL3 weights + mixed-K/half-bit MoE | `src/exl3/`, `src/cuda/exl3.rs`, `src/cuda/exl3_kernels.cu` | Standalone loader, CPU reference, CUDA fused trellis backend, `rustingstrata exl3` CLI. Header/schema validation covers the real `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.00bpw` and local Qwen4 `3.17bpw` layouts. The live GGUF engine loader remains GGUF-only. |

## KVarN

Tags travel with every tile: `KvarnSpec` (K bits, V bits, group size, scale layout, symmetric/asymmetric) and `spec_id`.

| API | Purpose |
|---|---|
| `KvarnSpec::preset` / `from_str` | Common symmetric low/mid-bit, asymmetric K/V splits, and f16 reference fallback |
| `KvarnSpec::geometry`, `record_bytes` | Block-aligned tile geometry/byte accounting |
| `TilePool::new` / `with_budget` | Pre-allocated pool; fixed decode workspace subtracted before max KV capacity |
| `acquire_cancellable`, `seal_job`, `prepare_seal`, `commit`, `finish` | Job lifecycle, cancellation, immediate recycle of unshared tiles |
| `rollback` | Generation-guarded MTP rollback; shared prefix tiles remain readable |
| `tiles_meta`, `tile_meta`, `accounting_report` | Tag/refcount inspection and honest capacity accounting |

- Variance normalize + block rotation/Hadamard, quantize/dequantize, float attention accumulation, f16 reference fallback exact records.
- Ref-counted prefix reuse and LRU eviction only of idle unshared tiles; `finish`/aborted acquire recycles unshared tiles.
- CUDA profiler over-reservation clamp lives in the pool capacity path (`kv_tile_capacity_with_overhead`): workspace/overhead is subtracted before capacity.
- Legacy live server cache options: see [USAGE.md#kv-cache](USAGE.md#kv-cache).

## EXL3

```bash
rustingstrata exl3 --help
rustingstrata exl3 --model /path/checkpoint --vram-mb 8192 --fixed-device-mb 512 --host-workspace-mb 256
rustingstrata exl3 --model /path/checkpoint --backend auto --smoke --smoke-rows 1
rustingstrata exl3 --model /path/checkpoint --backend cpu --module layer.mlp.experts --smoke --smoke-rows 4
rustingstrata exl3 --model /path/checkpoint --json --list
```

| Feature | Details |
|---|---|
| Container | HF sharded directory: `config.json` (`quantization_config`), `model.safetensors.index.json` (`weight_map`), `model-0000X-of-0000N.safetensors`; `quantization_config.json` and safetensors `__metadata__` fallback also accepted |
| KFC manifest | Real `quantization_config.json` `tensor_storage` entries are keyed by full module name and `stored_tensors` by full tensor name (`<module>.trellis`/`.suh`/`.svh`); both full and short suffix forms are validated against headers (`bits_per_weight`, marker multipliers, trellis/suh/svh shapes). Metadata `mtp_bits`, `ngram_bits`, `out_scales`, `recipe` and `expert_k_histogram` are parsed |
| Aux dtypes | `suh`/`svh`/`bias` accept F16, BF16 and F32; marker tensors (`.mul1`/`.mcg`) accept integer metadata including uint32/packed words |
| Sidecars | Standardized EXL3-KFC files discovered beside shards even when omitted from the index: `model-mtp-exl3.safetensors` (MTP), `model-vision-exl3.safetensors` (vision), `ngram_embedding.safetensors` (n-gram/PLE); exposed via `TensorStore::sidecars()` / `Exl3Model::sidecars()` and inspect output |
| N-gram sidecar | `format=exl3_ngram_trellis` files (`K`, `codebook`, `row_dim`, `rows`, `shard_rows`, `shard_N.trellis`, `head_bias`, `head_offsets`, `head_vocab_sizes`, `layer_multipliers`) are parsed by `Exl3Model::ngram_embedding()`; table shards are excluded from linear-module discovery and their actual header/byte totals are reported in inspect output and counted as host aux RAM |
| Token embeddings | 2-D `<key>.trellis` + `<key>.signs` ring-codec tables (`mul1` only, `GROUP_DIM=256`, `row_words = groups * (1 + 256*K/16)`, K derived as integer/half-bit 1..8) are validated against `tensor_storage`, excluded from linear module discovery, reported separately by `Exl3Model::token_embedding()` / inspect (`token_embedding`), and counted in host aux RAM |
| Padded PLE | `per_layer_token_embd.weight` shape is always read from the safetensors header, never allocated from `config.json`; `Exl3Model::ple_table()` reports actual vs declared shape and padding |
| Rates | All `K = 1..8` bits; half-bit `K + 0.5` (`1.5/2.5/3.5`) via `k_rate = 2*K` in ragged tables or JSON objects |
| Codebooks | `3inst`, `mcg`, `mul1`, bit-exact procedural decode/LUT; half-bit requires `mul1` |
| Trellis | Tail-biting ring codec, all rates, tensor-core permutation, `H_128`, reconstruction, fused CPU forward |
| EXL3_MIX MoE | `EXL3_MIX`/`exl3_mix`/`exl3_kfc` declarations accepted; mixed-K is also detected from `expert_k_histogram` or heterogeneous per-expert `bits_per_weight` in `tensor_storage`. Explicit `[expert_ptr, k_rate, codebook_id, shape_stride]` tables are validated against headers, and mixed-K/half-bit tables are derived directly from each expert's own trellis shape/markers when no JSON table exists (`header_ragged_experts`); payload offsets use each expert's own `words_per_tile`; never padded to max width |
| Residency | Host RAM vs device VRAM accounting; fixed device workspace/graph reserve subtracted before resident placement; cold modules reported as host offload |
| CUDA seam | Dedicated NVRTC module `exl3_kernels.cu` (does not alter core kernel list): `exl3_gemv`, `exl3_gemm`, input/output Hadamard; uploads ragged metadata; CPU fallback with clear `CUDA unavailable` error |
| CPU fallback | Bit-exact reference implementation; used for parity smoke tests |

Honest memory report: `Exl3Model::plan_residency` and `rustingstrata exl3` print weights, codebook LUTs, aux tables, host workspace, device weights, device workspace, device overhead, total RAM and total/budget VRAM. Mixed-K reporting compares actual ragged bytes against max-width padded bytes.

Caveat: CUDA kernel execution and real-weight numeric parity are not verified here (no GPU/CUDA runtime). CPU reference paths, schema/header handling, inspect/smoke mechanics and unit tests are verified against the local Qwen4 `3.17bpw` headers and CLI smoke path. Token-embedding (and n-gram) ring-codec tables are parsed/validated/reported only: lookup/dequant forward is not implemented or wired into the engine.
