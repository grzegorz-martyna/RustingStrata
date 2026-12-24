//! EXL3 trellis weight support: standardized manifest + safetensors ingestion, all declared bitwidths and
//! procedural codebooks (`3inst`, `mcg`, `mul1`), tail-biting ring unpacking, `H_128` reconstruction, mixed-K /
//! half-bit ragged MoE descriptors, CPU reference math and host/device residency accounting.
//!
//! Format reference: `exl3_quant_docs/EXL3_CODEBOOK_AND_FORMAT.md` and `EXL3_DEQUANT_AND_KERNELS.md`.

pub mod backend;
pub mod cli;
pub mod codebook;
pub mod format;
pub mod runtime;
pub mod safetensors;
pub mod trellis;

pub use backend::{
    CpuExl3Backend, Exl3Backend, Exl3BackendKind, KernelPlan, expert_trellis, plan_kernel,
    resolve_backend,
};
pub use codebook::{Codebook, decode, lut};
pub use format::{ExpertEntry, Exl3Manifest, KRate, ManifestError, RaggedExperts, TensorDescriptor};
pub use runtime::{Exl3Linear, Exl3Model, MemoryReport, Placement, ResidencyManager};
pub use safetensors::{Dtype, SafeTensors, TensorInfo, TensorStore};
pub use trellis::{
    TrellisView, forward_cpu, hadamard_128, pack_windows_u16, reconstruct_exl3, tensor_core_perm,
    tensor_core_perm_inverse, tile_bits, unpack_windows_u16,
};
