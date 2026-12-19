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

// Ticket #10: Qwen3-ASR-0.6B Audio Encoder + Wave32 WMMA GEMM + Fast Decode Matvec shaders
pub const AUDIO_IM2COL_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_im2col.spv");
pub const AUDIO_CONV_TO_TOKENS_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_conv_to_tokens.spv");
pub const AUDIO_ADD_POS_PACK_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_add_pos_pack.spv");
pub const AUDIO_LAYERNORM_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_layernorm.spv");
pub const AUDIO_BIDIR_ATTN_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_bidir_attn.spv");
pub const AUDIO_GEMM_F16_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_gemm_f16.spv");
pub const AUDIO_GEMM_Q8_0_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_gemm_q8_0.spv");
pub const AUDIO_GEMM_Q4K_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_gemm_q4k.spv");
pub const AUDIO_GEMM_Q6K_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_gemm_q6k.spv");
pub const AUDIO_MATVEC_Q4K_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_matvec_q4k.spv");
pub const AUDIO_MATVEC_Q4K_SWIGLU_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_matvec_q4k_swiglu.spv");
pub const AUDIO_MATVEC_Q6K_SPV: &[u8] = include_bytes!("../../shaders/spv/audio_matvec_q6k.spv");
pub const AUDIO_LM_HEAD_Q4K_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_lm_head_q4k.spv");
pub const AUDIO_ARGMAX_REDUCE_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_argmax_reduce.spv");
pub const AUDIO_RES_RMS_NORM_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_res_rms_norm.spv");
pub const AUDIO_QK_NORM_ROPE_KV_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_qk_norm_rope_kv.spv");
pub const AUDIO_GQA_ATTN_DECODE_SPV: &[u8] =
    include_bytes!("../../shaders/spv/audio_gqa_attn_decode.spv");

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
