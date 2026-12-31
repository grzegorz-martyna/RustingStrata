//! EXL3 trellis weight support: standardized manifest + safetensors ingestion, all declared bitwidths and
//! procedural codebooks (`3inst`, `mcg`, `mul1`), tail-biting ring unpacking, `H_128` reconstruction, mixed-K /
//! half-bit ragged MoE descriptors, CPU reference math and host/device residency accounting.
//!
//! Format reference: `exl3_quant_docs/EXL3_CODEBOOK_AND_FORMAT.md`, `EXL3_DEQUANT_AND_KERNELS.md`, and the
//! standard EXL3 vs EXL3-KFC file-format specification (HF safetensors index/shards, optional bundled sidecars,
//! `EXL3_MIX` per-expert mixed-K/half-bit MoE with `.mul1` metadata, and header-authoritative padded PLE tables).

pub mod backend;
pub mod chat;
pub mod cli;
pub mod codebook;
pub mod embedding;
pub mod eval;
pub mod format;
pub mod generate;
pub mod qwen4;
pub mod runtime;
pub mod safetensors;
pub mod trellis;

#[cfg(test)]
mod parity;

pub use backend::{
    CpuExl3Backend, Exl3Backend, Exl3BackendKind, KernelPlan, expert_trellis, plan_kernel,
    resolve_backend,
};
pub use codebook::{Codebook, decode, lut};
pub use embedding::{
    NGRAM_ROW_DIM, NgramEmbeddingTable, decode_ngram_row, decode_ring_row, decode_token_embedding_row,
    hadamard_rotate, pack_ring_row, ring_dim, unpack_ring_row, words_for_ring,
};
pub use format::{
    ExpertEntry, Exl3Manifest, KRate, ManifestError, RAGGED_MANIFEST_KEYS, RaggedExperts, TensorDescriptor,
};
pub use runtime::{
    Exl3Linear, Exl3Model, MemoryReport, NgramEmbedding, NgramShardInfo, NgramTensorInfo, PLE_TENSOR,
    Placement, PleTable, ResidencyManager, TOKEN_EMBEDDING_GROUP_DIM, TokenEmbedding,
    inspect_token_embedding,
};
pub use safetensors::{
    Dtype, SIDECAR_MTP, SIDECAR_NGRAM, SIDECAR_VISION, SafeTensors, Sidecars, TensorInfo, TensorStore,
};
pub use trellis::{
    TrellisView, forward_cpu, hadamard_128, pack_windows_u16, reconstruct_exl3, tensor_core_perm,
    tensor_core_perm_inverse, tile_bits, unpack_windows_u16,
};
