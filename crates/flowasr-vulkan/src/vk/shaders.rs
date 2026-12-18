//! Precompiled Vulkan 1.3 SPIR-V compute shaders embedded via `include_bytes!`.

pub const EMBED_Q6K_SPV: &[u8] = include_bytes!("../../shaders/spv/embed_q6k.spv");
pub const EMBED_Q4K_SPV: &[u8] = include_bytes!("../../shaders/spv/embed_q4k.spv");
pub const EMBED_F32_SPV: &[u8] = include_bytes!("../../shaders/spv/embed_f32.spv");
pub const RMS_NORM_SPV: &[u8] = include_bytes!("../../shaders/spv/rms_norm.spv");
pub const ROPE_NEOX_SPV: &[u8] = include_bytes!("../../shaders/spv/rope_neox.spv");
pub const KV_STORE_SPV: &[u8] = include_bytes!("../../shaders/spv/kv_store.spv");
pub const GQA_ATTN_SPV: &[u8] = include_bytes!("../../shaders/spv/gqa_attn.spv");
pub const MATVEC_Q4K_SPV: &[u8] = include_bytes!("../../shaders/spv/matvec_q4k.spv");
pub const MATVEC_Q6K_SPV: &[u8] = include_bytes!("../../shaders/spv/matvec_q6k.spv");
pub const MATVEC_F32_SPV: &[u8] = include_bytes!("../../shaders/spv/matvec_f32.spv");
pub const SILU_MUL_SPV: &[u8] = include_bytes!("../../shaders/spv/silu_mul.spv");
pub const RESIDUAL_ADD_SPV: &[u8] = include_bytes!("../../shaders/spv/residual_add.spv");
pub const ARGMAX_SPV: &[u8] = include_bytes!("../../shaders/spv/argmax.spv");

// Ticket #9: RDNA 3 VK_KHR_cooperative_matrix (Wave32 16x16x16 FP16->FP32) + fast Wave32 decode kernels
pub const WMMA_Q4K_SPV: &[u8] = include_bytes!("../../shaders/spv/wmma_q4k.spv");
pub const WMMA_Q6K_SPV: &[u8] = include_bytes!("../../shaders/spv/wmma_q6k.spv");
pub const WMMA_F32_SPV: &[u8] = include_bytes!("../../shaders/spv/wmma_f32.spv");
pub const WMMA_MATVEC_Q4K_SPV: &[u8] = include_bytes!("../../shaders/spv/wmma_matvec_q4k.spv");
pub const WMMA_MATVEC_Q6K_SPV: &[u8] = include_bytes!("../../shaders/spv/wmma_matvec_q6k.spv");
pub const WMMA_ARGMAX_BATCH_SPV: &[u8] = include_bytes!("../../shaders/spv/wmma_argmax_batch.spv");

/// Converts a little-endian SPIR-V byte slice into aligned `u32` words for `vkCreateShaderModule`.
pub fn spirv_bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    assert!(
        bytes.len().is_multiple_of(4) && !bytes.is_empty(),
        "invalid SPIR-V byte length: {}",
        bytes.len()
    );
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
