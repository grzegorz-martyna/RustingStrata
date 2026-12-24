# Quantization and KV cache

Two subsystems are implemented as library modules with tests and explicit seams:

| Subsystem | Source | Status |
|---|---|---|
| KVarN multi-bit KV tiles/pool | `src/kvarn/` | Library backend API + tests. The live `serve` cache still selects legacy cache formats with `--kv`/`--k`/`--v`. |
| EXL3 weights + mixed-K/half-bit MoE | `src/exl3/`, `src/cuda/exl3.rs`, `src/cuda/exl3_kernels.cu` | Standalone loader, CPU reference, CUDA fused trellis backend, `rustingstrata exl3` CLI. The live GGUF engine loader remains GGUF-only; no EXL3-KFC checkpoint was available for end-to-end validation. |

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
| Manifest | Standardized EXL3 JSON manifest + safetensors shards (multi-shard mmap reader) |
| Rates | All `K = 1..8` bits; half-bit `K + 0.5` (`1.5/2.5/3.5`) via `k_rate = 2*K` in ragged tables or JSON objects |
| Codebooks | `3inst`, `mcg`, `mul1`, bit-exact procedural decode/LUT; half-bit requires `mul1` |
| Trellis | Tail-biting ring codec, all rates, tensor-core permutation, `H_128`, reconstruction, fused CPU forward |
| Ragged MoE | `[expert_ptr, k_rate, codebook_id, shape_stride]` per expert; payload offsets use each expert's own `words_per_tile`; never padded to max width |
| Residency | Host RAM vs device VRAM accounting; fixed device workspace/graph reserve subtracted before resident placement; cold modules reported as host offload |
| CUDA seam | Dedicated NVRTC module `exl3_kernels.cu` (does not alter core kernel list): `exl3_gemv`, `exl3_gemm`, input/output Hadamard; uploads ragged metadata; CPU fallback with clear `CUDA unavailable` error |
| CPU fallback | Bit-exact reference implementation; used for parity smoke tests |

Honest memory report: `Exl3Model::plan_residency` and `rustingstrata exl3` print weights, codebook LUTs, aux tables, host workspace, device weights, device workspace, device overhead, total RAM and total/budget VRAM. Mixed-K reporting compares actual ragged bytes against max-width padded bytes.

Caveat: CUDA kernel compilation/execution and real EXL3-KFC checkpoint parsing have not been exercised in this environment (no CUDA runtime/sample checkpoint); CPU paths and module tests are verified.
