# Quantization and KV cache

Two subsystems are implemented as library modules with tests and explicit seams:

| Subsystem | Source | Status |
|---|---|---|
| KVarN multi-bit KV tiles/pool | `src/kvarn/` | Library backend API + tests. Used for full-attention KV in the EXL3 Qwen4 runtime (`STRATA_EXL3_KVARN`, default `kvarn4v2`), the GGUF CPU reference KV cache (`--kv`/`--k`/`--v` with KVarN names, no `--gpu`) and the GGUF CUDA KV path (`--gpu`: mode-8 records + staging ring, `src/cuda/kernels.cu` `attn_kvarn`/`attn_prefill_kvarn`, unsupported model features rejected at load). HIP and Vulkan still select legacy formats and reject KVarN with a clear error. |
| EXL3 weights + mixed-K/half-bit MoE | `src/exl3/`, `src/cuda/exl3.rs`, `src/cuda/exl3_kernels.cu` | Standalone loader, CPU reference, CUDA fused trellis + dense backend, `rustingstrata exl3` CLI, and Qwen4 EXL3 runtime + `serve`/`generate`/`chat`/`bench`/`perplexity`/`kl` (`src/exl3/{qwen4,chat,generate,eval}.rs`). Header/schema validation covers the real `spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.00bpw` and local Qwen4 `3.17bpw` layouts. The GGUF engine loader remains GGUF-only; EXL3 checkpoint directories dispatch to the Qwen4 runtime. CUDA/CPU parity tests live in `src/exl3/parity.rs` and skip without a device. |

## KVarN

Tags travel with every tile: `KvarnSpec` (K bits, V bits, group size, scale layout, symmetric/asymmetric) and `spec_id`.

| API | Purpose |
|---|---|
| `kvarn::spec::parse` / `names` (`PRESETS`), `KvarnSpec::canonical_name` | Presets (symmetric/asymmetric splits, f16 reference fallback) and explicit `kvarn<k>v<v>[_g64\|_g128]` specs |
| `kvarn::args::resolve_sides` / `side_spec` / `spec_from_env` | Combine `--kv`/`--k`/`--v` K vs V KVarN names (same group, both KVarN) and read the selected spec from `STRATA_KV_K`/`STRATA_KV_V`/`STRATA_KV` |
| `KvarnSpec::geometry`, `record_bytes` | Block-aligned tile geometry/byte accounting |
| `TilePool::new` | Pre-allocated pool; fixed decode workspace subtracted before max KV capacity |
| `alloc_standalone`, `seal_tokens`, `dequant_tile` | Append-only single-sequence tiles for the CPU reference cache; token-major `[group, head_dim]` seal/dequantize |
| `cuda::kvarn_kv_words`, `cuda::kvarn_store_splits`, `cuda::kvarn_sealed_tokens` | Mode-8 GPU cache sizing (records `[head][slice][tile]` + staging ring), group-aligned `kv_store` sub-batches and the sealed-token count the kernels derive from the position |
| `acquire_cancellable`, `seal_job`, `prepare_seal`, `commit`, `finish` | Job lifecycle, cancellation, immediate recycle of unshared tiles |
| `rollback` | Generation-guarded MTP rollback; shared prefix tiles remain readable |
| `tiles_meta`, `tile_meta`, `accounting_report`, `kv_tile_capacity`, `kv_tile_capacity_with_overhead` | Tag/refcount inspection and honest capacity accounting (workspace/overhead subtracted before capacity) |

- Variance normalize + block rotation/Hadamard, quantize/dequantize, float attention accumulation, f16 reference fallback exact records.
- Ref-counted prefix reuse and LRU eviction only of idle unshared tiles; `finish`/aborted acquire recycles unshared tiles.
- CUDA profiler over-reservation clamp lives in the pool capacity path (`kv_tile_capacity_with_overhead`): workspace/overhead is subtracted before capacity.
- Live cache options (legacy GPU formats and KVarN `--kv` on the CUDA and CPU reference paths): see [USAGE.md#kv-cache](USAGE.md#kv-cache).

GGUF `--kv` KVarN, CPU reference path: `--kv kvarn4v2` (or `--k`/`--v` KVarN names) stores attention-layer K/V
in `TilePool` tiles of `spec.group` tokens; completed groups are quantized with `seal_tokens` and the incomplete
group stays f32, while attention dequantizes referenced tiles per call (no dequant cache) and keeps QSA indexer
keys f32. `n_head_kv * head_dim` must be 64/128/256/512; MTP/nextn draft layers stay f32. `kvarn_ref` stores f16
records; quantized specs round K/V.

GGUF `--kv` KVarN, CUDA path (mode 8, both sides KVarN): the cache holds the byte-exact record format of
`src/kvarn/tile.rs` in VRAM — records laid out `[head][slice][tile]`, then a staging ring of `spec.group` raw f16
rows per head. `kv_store` writes rows into ring slots; the host seal quantizes each completed group with the
reference `store_tile` (unrotated, 16 Sinkhorn iterations, rayon across records) and uploads it, between the
group-aligned `kv_store` sub-batches of a prefill chunk and after each decode step. The attention kernels
(`attn_kvarn` decode, `attn_prefill_kvarn` masked prefill) dequantize records inline (LSB-first bits, f16
scale/zp/other) and read the unsealed tail from the ring; the sealed count is derived from the position at
attention time, so no state is baked into CUDA graphs. `head_dim` must be 64/128/256/512; sliding windows,
attention sinks, QSA indexers, speculative decoding, `--parallel > 1`, `STRATA_KV_HOST` and `--llama-numerics`
are rejected at load with the feature named, and a speculative batch crossing a record-group boundary is
rejected at verify. `calibrate` still rejects KVarN; HIP and Vulkan still reject it (CUDA-only message).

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
| N-gram sidecar | `format=exl3_ngram_trellis` files (`K`, `codebook`, `row_dim`, `rows`, `shard_rows`, `shard_N.trellis`, `head_bias`, `head_offsets`, `head_vocab_sizes`, `layer_multipliers`) are parsed by `Exl3Model::ngram_embedding()`; table shards are excluded from linear-module discovery and their actual header/byte totals are reported in inspect output and counted as host aux RAM. `NgramEmbeddingTable` (`src/exl3/embedding.rs`) sorts shards numerically, hashes EOS-segmented n-grams per head offset/vocab, and decodes rows on demand from the mmap (`Exl3Model::ngram_lookup`) |
| Token embeddings | 2-D `<key>.trellis` + `<key>.signs` ring-codec tables (`mul1` only, integer `K` 1..=8, `GROUP_DIM=256`, `row_words = groups * (1 + 256*K/16)`) are validated against `tensor_storage`, excluded from linear module discovery, reported separately by `Exl3Model::token_embedding()` / inspect (`token_embedding`), and counted in host aux RAM. `Exl3Model::token_embedding_lookup` / `token_embedding_row` unpack each ring, decode `mul1`, apply the 256-point Hadamard rotation and `signs`, and truncate to `hidden_dim` |
| Ring codec primitives | `src/exl3/embedding.rs` implements LSB-first ring pack/unpack (`u16` scale + bitstream), `decode_ring_row`, orthonormal Walsh-Hadamard rotation, `decode_ngram_row` with head bias, and `decode_token_embedding_row`; synthetic roundtrip/hash/EOS tests plus opt-in real-checkpoint tests are included |
| Padded PLE | `per_layer_token_embd.weight` shape is always read from the safetensors header, never allocated from `config.json`; `Exl3Model::ple_table()` reports actual vs declared shape and padding |
| Rates | All `K = 1..8` bits; half-bit `K + 0.5` (`1.5/2.5/3.5`) via `k_rate = 2*K` in ragged tables or JSON objects |
| Codebooks | `3inst`, `mcg`, `mul1`, bit-exact procedural decode/LUT; half-bit requires `mul1` |
| Trellis | Tail-biting ring codec, all rates, tensor-core permutation, `H_128`, reconstruction, fused CPU forward |
| EXL3_MIX MoE | `EXL3_MIX`/`exl3_mix`/`exl3_kfc` declarations accepted; mixed-K is also detected from `expert_k_histogram` or heterogeneous per-expert `bits_per_weight` in `tensor_storage`. Explicit `[expert_ptr, k_rate, codebook_id, shape_stride]` tables are validated against headers, and mixed-K/half-bit tables are derived directly from each expert's own trellis shape/markers when no JSON table exists (`header_ragged_experts`); payload offsets use each expert's own `words_per_tile`; never padded to max width |
| Residency | Host RAM vs device VRAM accounting; fixed device workspace/graph reserve subtracted before resident placement; cold modules reported as host offload |
| CUDA seam | Dedicated NVRTC module `exl3_kernels.cu` (does not alter core kernel list): `exl3_gemv`, `exl3_gemm`, input/output Hadamard, `exl3_swiglu`, dense `exl3_dense_gemv`/`exl3_dense_gemm` (F32/F16/BF16 checkpoint precision); uploads ragged metadata; CPU fallback with clear `CUDA unavailable` error. One byte-budgeted LRU holds EXL3 modules and dense weights: hot non-expert modules and dense weights are pinned at open; hot routed experts are placed into the pinned set from observed routing counts after prefill (`pin_linear` admission); pinned admission reserves `min(budget/8, 64 MiB)` headroom for unpinned expert uploads, and modules beyond the cap stay LRU-cached. Default budget = free device memory minus `min(reserve, free/4)` (reserve 512 MiB, `STRATA_EXL3_GPU_RESERVE_MB`), overridden by `STRATA_EXL3_GPU_CACHE_MB`; `BackendStats` reports resident/pinned/budget/hits/misses/evictions |
| CPU fallback | Bit-exact reference implementation; used for parity smoke tests |

Honest memory report: `Exl3Model::plan_residency` and `rustingstrata exl3` print weights, codebook LUTs, aux tables, host workspace, device weights, device workspace, device overhead, total RAM and total/budget VRAM. Mixed-K reporting compares actual ragged bytes against max-width padded bytes.

Caveat: CUDA/CPU numeric parity of the EXL3 and dense kernels is not run on this host (no NVIDIA device; NVRTC compile checks cover sm_75/sm_80). A parity test harness (`src/exl3/parity.rs`: EXL3 linears with bias, ragged mixed-rate experts, dense F32/F16/BF16, fused SwiGLU) runs automatically on a CUDA host and skips cleanly without one, and ring-codec decode/lookup still has no CUDA kernel (CPU mmap decode). Qwen4 EXL3 `serve` was smoke-tested end-to-end on the local `3.17bpw` checkpoint with CUDA (non-stream, stream + prefix cache reuse, thinking budget, client-disconnect cancellation); token-embedding and n-gram ring-codec lookup were validated numerically against the same checkpoint (4 token-embedding rows rms `6.56e-3`; n-gram lookup 16 heads x 128 with K=8 over 128 shards, 4096 values rms `2.51e-1`). `generate`/`chat`/`bench`/`perplexity`/`kl` CLI dispatch for EXL3 directories is wired (`src/exl3/{generate,eval}.rs`); synthetic-fixture CPU tests ran for all of them, plus one real-checkpoint CPU `generate -n 1` run and a real-checkpoint `exl3 --json` inspection (recorded in IMPLEMENTATION_STATUS.md). Dense linears stay in checkpoint precision (F16/BF16/F32) and use CUDA dense kernels; dense weights and non-expert EXL3 modules are pinned on the device while they fit the pinned budget; after prefill the hottest routed experts by observed routing counts are pinned until the budget cap, with unpinned experts following LRU and optional async prefetch (`STRATA_EXL3_PREFETCH=1`, previous token's routed experts, CUDA only). Still CPU-only: attention/GDN/PLE/norm/MoE routing math, KVarN tile quantize/dequantize/attention, ring-codec decode, and per-linear activation upload/download (only the three expert SwiGLUs are fused on device). `--kv` KVarN works on the CPU reference GGUF path (TilePool tiles, per-call dequantize); GPU KV paths still select legacy formats and reject KVarN. Hardware parity, real-checkpoint `generate`/`chat` runs and hardware benchmarks remain open; see [ROADMAP.md](../ROADMAP.md). Runtime details: [exl3-qwen4-impl.md](exl3-qwen4-impl.md).
