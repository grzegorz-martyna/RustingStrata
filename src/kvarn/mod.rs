//! KVarN multi-bit KV backend: tagged quantization specs, variance-normalized tiles, and a reference-counted
//! tile pool.
//!
//! Format follows `Kvarn_cache_docs/KVARN_FORMAT.md` and `KVARN_ALGORITHM.md`: records are opaque bytes
//! (packed codes + FP16 scale/zero-point/balance metadata), groups hold 128 tokens (reference) or 64 (extended),
//! group 0 of a non-SWA stream stays exact in the stage as the attention sink, and attention accumulation
//! stays in floating-point working precision after tile unpacking.
//!
//! - [`spec`]: spec tags, presets and explicit overrides (`kvarn4`, `kvarn4v2`, `kvarn_k4v2_g128`, `kvarn_ref`).
//! - [`tile`]: record layout, bit packing, Sinkhorn variance normalization, quantize/dequantize, fp32 attention.
//! - [`pool`]: ref-counted tiles, radix prefix routing, idle-cache LRU, MTP rollback, workspace accounting.

pub mod args;
pub mod pool;
pub mod spec;
pub mod tile;

pub use pool::{DecodeWorkspace, TilePool, kv_tile_capacity};
pub use spec::KvarnSpec;
