use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ash::vk;

use crate::audio_mel::{
    build_sinusoidal_pos_emb, feat_extract_output_lengths, load_wav_pcm_16k, MelExtractor,
    MelSpectrogram, QWEN3_ASR_CHUNK_FRAMES, QWEN3_ASR_CHUNK_OUTPUT_FRAMES,
};
use crate::gguf::{GgmlType, GgufFile, Qwen3AsrHyperParams};
use crate::gpu_common::{
    as_bytes, decode_tok_per_sec, upload_f32_vector, upload_matrix, WeightMatrix,
};
use crate::kv_cache::KvCache;
use crate::speculative::{run_speculative_greedy, SpeculativeConfig, SpeculativeTarget};
use crate::tokenizer::{PersonalVocabulary, Qwen3Tokenizer};
use crate::vk::memory::MemoryUsage;
use crate::vk::shaders;
use crate::vk::{ComputePipeline, GpuBuffer, GpuDeviceInfo, VulkanContext};
use crate::{Result, VulkanEngineError};

const MAX_AUDIO_CHUNKS: usize = 32; // up to 32 seconds per Segment
const MAX_AUDIO_TOKENS: usize = MAX_AUDIO_CHUNKS * QWEN3_ASR_CHUNK_OUTPUT_FRAMES; // 416
const CONV_CHUNK_BATCH: usize = 2; // bounds im2col scratch to ~27.6 MiB
const MAX_PREFILL_CHUNK: usize = 512;
const MAX_SPEC_VERIFY_BATCH: usize = 16; // 1 pending token + up to 15 speculative tokens
const AUDIO_LAYERNORM_EPS: f32 = 1e-5;

const GEMM_FLAG_BIAS: u32 = 1;
const GEMM_FLAG_GELU: u32 = 2;

#[inline]
fn div_ceil(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

/// Configuration for loading and running `Qwen3AsrEngine` on the Radeon 780M Vulkan 1.3 GPU.
#[derive(Debug, Clone)]
pub struct AsrConfig {
    /// Maximum context length allocated for the `Qwen3-0.6B` decoder KV cache (default: 1024).
    pub max_seq_len: usize,
    /// Maximum number of generated transcript tokens per Segment (default: 256).
    pub max_new_tokens: usize,
    /// Optional forced language name (e.g. `Some("Chinese".into())` or `None` for auto-detect).
    pub force_language: Option<String>,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 1024,
            max_new_tokens: 256,
            force_language: None,
        }
    }
}

/// Detailed per-stage latency and token metrics for one `Qwen3-ASR-0.6B` Segment transcription.
#[derive(Debug, Clone)]
pub struct AsrTimings {
    pub mel_ms: f64,
    pub audio_encoder_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub mel_frames: usize,
    pub audio_frames: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_tok_per_sec: f64,
}

/// Configuration for native `Qwen3-ASR-0.6B` chunk-based streaming with prefix rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen3ChunkStreamConfig {
    /// Initial chunks decoded without prefix locking (official Qwen3-ASR default: `2`).
    pub unfixed_chunk_num: usize,
    /// Trailing tokens rolled back on subsequent chunks for boundary self-correction (default: `5`).
    pub unfixed_token_num: usize,
}

impl Default for Qwen3ChunkStreamConfig {
    fn default() -> Self {
        Self {
            unfixed_chunk_num: 2,
            unfixed_token_num: 5,
        }
    }
}

/// Per-Segment state for official `Qwen3-ASR` chunk-based streaming with prefix rollback.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen3ChunkStreamState {
    pub chunk_id: usize,
    pub language: String,
    pub text_tokens: Vec<u32>,
    pub text: String,
}

impl Qwen3ChunkStreamState {
    pub fn reset(&mut self) {
        self.chunk_id = 0;
        self.language.clear();
        self.text_tokens.clear();
        self.text.clear();
    }
}

/// Computes the `(forced_language, locked_prefix_tokens, rolled_back_tail_tokens)` for the next
/// `Qwen3-ASR` chunk-streaming decode pass:
/// - For `state.chunk_id < cfg.unfixed_chunk_num`, decodes cold-start with no locked prefix.
/// - Once `state.chunk_id >= cfg.unfixed_chunk_num` and a language is known, drops the last
///   `cfg.unfixed_token_num` text tokens so the decoder can smoothly revise trailing words while
///   prefilling the locked prefix in a single GPU batch.
pub fn compute_rollback_prefix<'a>(
    state: &'a Qwen3ChunkStreamState,
    cfg: Qwen3ChunkStreamConfig,
    forced_language: Option<&'a str>,
) -> (Option<&'a str>, &'a [u32], &'a [u32]) {
    let explicit_lang = forced_language.map(str::trim).filter(|s| !s.is_empty());
    if state.chunk_id < cfg.unfixed_chunk_num {
        return (explicit_lang, &[], &[]);
    }

    let effective_lang = explicit_lang.or_else(|| {
        let trimmed = state.language.trim();
        (!trimmed.is_empty()).then_some(trimmed)
    });
    let Some(lang) = effective_lang else {
        return (None, &[], &[]);
    };

    let keep_len = state
        .text_tokens
        .len()
        .saturating_sub(cfg.unfixed_token_num);
    let prefix = &state.text_tokens[..keep_len];
    let tail = &state.text_tokens[keep_len..];
    (Some(lang), prefix, tail)
}

/// Output of a single `Qwen3-ASR-0.6B` second-pass Segment recognition.
#[derive(Debug, Clone)]
pub struct AsrTranscription {
    /// Cleaned transcript text (stripped of `language X<asr_text>` prefix).
    pub text: String,
    /// Raw decoded decoder text before stripping language/tag metadata.
    pub raw_text: String,
    /// Detected (or forced) language name (e.g. `"Chinese"`, `"English"`, or `""` for silence).
    pub language: String,
    /// Raw generated token IDs (excluding terminating stop token).
    pub token_ids: Vec<u32>,
    /// Detailed CPU + GPU timing breakdown.
    pub timings: AsrTimings,
}

/// Special token IDs used to assemble the Qwen3-ASR ChatML prompt and splice `<|audio_pad|>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsrSpecialTokenIds {
    pub im_start: u32,
    pub im_end: u32,
    pub audio_start: u32,
    pub audio_end: u32,
    pub audio_pad: u32,
    pub asr_text: Option<u32>,
}

impl AsrSpecialTokenIds {
    pub fn from_model(hp: &Qwen3AsrHyperParams, tok: &Qwen3Tokenizer) -> Self {
        Self {
            im_start: tok.token_id("<|im_start|>").unwrap_or(151_644),
            im_end: tok.token_id("<|im_end|>").unwrap_or(hp.eos_token_id),
            audio_start: hp.audio_start_token_id,
            audio_end: hp.audio_end_token_id,
            audio_pad: hp.audio_pad_token_id,
            asr_text: tok.token_id("<asr_text>"),
        }
    }
}

/// Describes the chunked 3× stride-2 Conv2D geometry for a given mel spectrogram length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvChunkPlan {
    pub num_chunks: usize,
    pub t_chunk_in: usize,
    pub t_after_conv1: usize,
    pub t_after_conv2: usize,
    pub t_chunk_out: usize,
    pub total_audio_tokens: usize,
}

/// Computes the exact chunking dimensions matching `Qwen3ASRAudioEncoder.forward`.
pub fn compute_conv_chunk_plan(n_mel_frames: usize) -> ConvChunkPlan {
    if n_mel_frames == 0 {
        return ConvChunkPlan {
            num_chunks: 0,
            t_chunk_in: 0,
            t_after_conv1: 0,
            t_after_conv2: 0,
            t_chunk_out: 0,
            total_audio_tokens: 0,
        };
    }
    let num_chunks = n_mel_frames.div_ceil(QWEN3_ASR_CHUNK_FRAMES);
    let t_chunk_in = n_mel_frames.min(QWEN3_ASR_CHUNK_FRAMES);
    let t1 = (t_chunk_in - 1) / 2 + 1;
    let t2 = (t1 - 1) / 2 + 1;
    let t3 = (t2 - 1) / 2 + 1;
    let total_audio_tokens = feat_extract_output_lengths(n_mel_frames);
    ConvChunkPlan {
        num_chunks,
        t_chunk_in,
        t_after_conv1: t1,
        t_after_conv2: t2,
        t_chunk_out: t3,
        total_audio_tokens,
    }
}

/// Formats Personal Vocabulary terms into the Qwen3-ASR system-turn context string
/// that biases recognition toward domain terms.
pub fn build_asr_context(vocab: &PersonalVocabulary) -> String {
    if vocab.is_empty() {
        String::new()
    } else {
        vocab.as_prompt_list()
    }
}

/// Builds exact ChatML prompt token IDs for `Qwen3-ASR-0.6B` and returns `(token_ids, audio_pad_start)`.
///
/// The slice `token_ids[audio_pad_start..audio_pad_start + n_audio_frames]` contains
/// `n_audio_frames` copies of `special.audio_pad`, which will be replaced on GPU with the
/// projected audio encoder embeddings before running the `Qwen3-0.6B` decoder.
pub fn build_asr_prompt_tokens(
    tokenizer: &Qwen3Tokenizer,
    n_audio_frames: usize,
    vocab: &PersonalVocabulary,
    force_language: Option<&str>,
    special: AsrSpecialTokenIds,
) -> Result<(Vec<u32>, usize)> {
    build_asr_prompt_tokens_with_prefix(
        tokenizer,
        n_audio_frames,
        vocab,
        force_language,
        &[],
        special,
    )
}

/// Builds ChatML prompt token IDs with an optional locked `language <lang><asr_text>` + token-ID
/// prefix for official `Qwen3-ASR` chunk-based streaming with prefix rollback.
pub fn build_asr_prompt_tokens_with_prefix(
    tokenizer: &Qwen3Tokenizer,
    n_audio_frames: usize,
    vocab: &PersonalVocabulary,
    force_language: Option<&str>,
    forced_prefix_tokens: &[u32],
    special: AsrSpecialTokenIds,
) -> Result<(Vec<u32>, usize)> {
    let context = build_asr_context(vocab);

    let mut ids = Vec::with_capacity(n_audio_frames + forced_prefix_tokens.len() + 64);
    ids.push(special.im_start);
    ids.extend(tokenizer.encode("system\n", false)?);
    if !context.is_empty() {
        ids.extend(tokenizer.encode(&context, false)?);
    }
    ids.push(special.im_end);
    ids.extend(tokenizer.encode("\n", false)?);

    ids.push(special.im_start);
    ids.extend(tokenizer.encode("user\n", false)?);
    ids.push(special.audio_start);
    let audio_pad_start = ids.len();
    ids.resize(audio_pad_start + n_audio_frames, special.audio_pad);
    ids.push(special.audio_end);
    ids.push(special.im_end);
    ids.extend(tokenizer.encode("\n", false)?);

    ids.push(special.im_start);
    ids.extend(tokenizer.encode("assistant\n", false)?);

    if let Some(lang) = force_language.map(str::trim).filter(|s| !s.is_empty()) {
        ids.extend(tokenizer.encode(&format!("language {lang}"), false)?);
        if let Some(asr_tag_id) = special.asr_text {
            ids.push(asr_tag_id);
        } else {
            ids.extend(tokenizer.encode("<asr_text>", true)?);
        }
        ids.extend_from_slice(forced_prefix_tokens);
    }

    Ok((ids, audio_pad_start))
}

/// Parses raw `Qwen3-ASR` output (e.g. `"language Chinese<asr_text>..."`) into `(language, text)`.
pub fn parse_asr_output(raw: &str, forced_language: Option<&str>) -> (String, String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (
            forced_language.map(str::to_string).unwrap_or_default(),
            String::new(),
        );
    }

    if let Some(lang) = forced_language.map(str::trim).filter(|s| !s.is_empty()) {
        let cleaned = trimmed
            .split_once("<asr_text>")
            .map_or(trimmed, |(_, rhs)| rhs)
            .trim()
            .to_string();
        return (lang.to_string(), cleaned);
    }

    if let Some((meta, text)) = trimmed.split_once("<asr_text>") {
        let mut lang = String::new();
        for line in meta.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("language ") {
                let candidate = rest.trim();
                if candidate.eq_ignore_ascii_case("none") {
                    return (String::new(), String::new());
                }
                lang = candidate.to_string();
                break;
            }
        }
        return (lang, text.trim().to_string());
    }

    (String::new(), trimmed.to_string())
}

// ============================================================================
// GPU Push Constant Structs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct Im2ColPush {
    b_offset: u32,
    b_count: u32,
    h_in: u32,
    w_in: u32,
    c_in: u32,
    h_out: u32,
    w_out: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvToTokensPush {
    b_count: u32,
    f_dim: u32,
    t_dim: u32,
    c_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddPosPackPush {
    total_tokens: u32,
    t_chunk_out: u32,
    d_model: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormPush {
    dim: u32,
    n_rows: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BidirAttnPush {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    window_size: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmF16Push {
    m: u32,
    n: u32,
    k: u32,
    y_row_offset: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmQ8Push {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmQuantPush {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastMatvecPush {
    k: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedPush {
    n_embd: u32,
    n_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormPush {
    dim: u32,
    n_rows: u32,
    src_row_offset: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkNormRopeKvPush {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    n_tokens: u32,
    eps: f32,
    freq_base: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaAttnPush {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    n_tokens: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaAttnDecodePush {
    n_heads: u32,
    n_kv_heads: u32,
    seq_len: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CountPush {
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxBatchPush {
    vocab_size: u32,
    n_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WmmaQuantPush {
    k: u32,
    n: u32,
    m: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgmaxMode {
    None,
    LastOnly,
    AllRows,
}

#[derive(Clone, Copy)]
struct AudioSpliceSpan {
    dst_token_offset: usize,
    src_frame_offset: usize,
    count: usize,
}

// ============================================================================
// GPU Weight & Pipeline Containers
// ============================================================================

struct AudioEncoderLayerWeights {
    attn_norm_w: GpuBuffer,
    attn_norm_b: GpuBuffer,
    attn_q_w: WeightMatrix,
    attn_q_b: GpuBuffer,
    attn_k_w: WeightMatrix,
    attn_k_b: GpuBuffer,
    attn_v_w: WeightMatrix,
    attn_v_b: GpuBuffer,
    attn_out_w: WeightMatrix,
    attn_out_b: GpuBuffer,
    ffn_norm_w: GpuBuffer,
    ffn_norm_b: GpuBuffer,
    ffn_up_w: WeightMatrix,
    ffn_up_b: GpuBuffer,
    ffn_down_w: WeightMatrix,
    ffn_down_b: GpuBuffer,
}

struct AudioTowerWeights {
    conv1_w: WeightMatrix,
    conv1_b: GpuBuffer,
    conv2_w: WeightMatrix,
    conv2_b: GpuBuffer,
    conv3_w: WeightMatrix,
    conv3_b: GpuBuffer,
    conv_out_w: WeightMatrix,
    conv_out_b: Option<GpuBuffer>,
    pos_emb: GpuBuffer,
    layers: Vec<AudioEncoderLayerWeights>,
    ln_post_w: GpuBuffer,
    ln_post_b: GpuBuffer,
    proj1_w: WeightMatrix,
    proj1_b: GpuBuffer,
    proj2_w: WeightMatrix,
    proj2_b: GpuBuffer,
    dummy_bias: GpuBuffer,
}

struct LlmLayerWeights {
    attn_norm: GpuBuffer,
    attn_q: WeightMatrix,
    attn_k: WeightMatrix,
    attn_v: WeightMatrix,
    attn_q_norm: GpuBuffer,
    attn_k_norm: GpuBuffer,
    attn_output: WeightMatrix,
    ffn_norm: GpuBuffer,
    ffn_gate: WeightMatrix,
    ffn_up: WeightMatrix,
    ffn_down: WeightMatrix,
}

struct AsrPipelines {
    im2col: ComputePipeline,
    conv_to_tokens: ComputePipeline,
    add_pos_pack: ComputePipeline,
    layernorm: ComputePipeline,
    bidir_attn: ComputePipeline,
    gemm_f16: ComputePipeline,
    gemm_q8_0: ComputePipeline,
    gemm_q4k: ComputePipeline,
    gemm_q6k: ComputePipeline,
    wmma_q4k: ComputePipeline,
    wmma_q6k: ComputePipeline,
    matvec_q4k: ComputePipeline,
    matvec_q4k_swiglu: ComputePipeline,
    matvec_q6k: ComputePipeline,
    lm_head_q4k: ComputePipeline,
    argmax_reduce: ComputePipeline,
    res_rms_norm: ComputePipeline,
    qk_norm_rope_kv: ComputePipeline,
    gqa_attn_decode: ComputePipeline,
    embed_q4k: ComputePipeline,
    embed_q6k: ComputePipeline,
    embed_f32: ComputePipeline,
    rms_norm: ComputePipeline,
    gqa_attn: ComputePipeline,
    silu_mul: ComputePipeline,
    residual_add: ComputePipeline,
    argmax: ComputePipeline,
    argmax_batch: ComputePipeline,
}

struct AsrScratchBuffers {
    // Host-visible staging for mel input, token IDs, and argmax readback (Heap 1)
    mel_host: GpuBuffer,
    token_ids_host: GpuBuffer,
    argmax_host: GpuBuffer,

    // Device-local Conv2D + Audio Encoder scratch (reused across stages to stay lean in Heap 0)
    mel_dev: GpuBuffer,
    conv_im2col: GpuBuffer, // Also reused as conv_tokens [MAX_AUDIO_TOKENS, 7680]
    conv_a: GpuBuffer,      // Conv1 out (2 chunks); also reused as enc_ffn & dec_gate
    conv_b: GpuBuffer,      // Conv2 out (2 chunks)
    conv3_all: GpuBuffer,   // Conv3 out (all chunks); also reused as dec_up
    enc_x: GpuBuffer,       // [MAX_AUDIO_TOKENS, 896]
    enc_norm: GpuBuffer,    // [MAX_AUDIO_TOKENS, 896]
    enc_q: GpuBuffer,       // [MAX_AUDIO_TOKENS, 896]
    enc_k: GpuBuffer,       // [MAX_AUDIO_TOKENS, 896]
    enc_v: GpuBuffer,       // [MAX_AUDIO_TOKENS, 896]
    enc_attn: GpuBuffer,    // [MAX_AUDIO_TOKENS, 896]
    enc_proj: GpuBuffer,    // [MAX_AUDIO_TOKENS, 896]
    audio_embeds: GpuBuffer, // [MAX_AUDIO_TOKENS, 1024]

    // Device-local Qwen3-0.6B Decoder scratch
    dec_x: GpuBuffer,
    dec_norm: GpuBuffer,
    dec_q: GpuBuffer,
    dec_k: GpuBuffer,
    dec_v: GpuBuffer,
    dec_attn: GpuBuffer,
    dec_proj: GpuBuffer,
    dec_ffn_act: GpuBuffer,
    dec_logits: GpuBuffer,
    argmax_part_vals: GpuBuffer,
    argmax_part_idxs: GpuBuffer,
    token_ids_dev: GpuBuffer,
    argmax_dev: GpuBuffer,
}

struct Qwen3AsrGpuModel {
    ctx: Arc<VulkanContext>,
    hp: Qwen3AsrHyperParams,
    pipelines: AsrPipelines,
    audio: AudioTowerWeights,
    token_embd: WeightMatrix,
    output_norm: GpuBuffer,
    output_weight: Option<WeightMatrix>,
    llm_layers: Vec<LlmLayerWeights>,
    kv_cache: KvCache,
    scratch: AsrScratchBuffers,
    owned_vram_bytes: u64,
}

impl Qwen3AsrGpuModel {
    fn load(ctx: Arc<VulkanContext>, gguf: &GgufFile, max_seq_len: usize) -> Result<Self> {
        if !ctx.device_info.cooperative_matrix_wmma {
            return Err(VulkanEngineError::Vulkan(
                "Qwen3-ASR GPU engine requires VK_KHR_cooperative_matrix + Wave32 subgroup control"
                    .into(),
            ));
        }

        let hp = gguf.qwen3_asr_hyperparams()?;
        if hp.audio_head_dim > 64 {
            return Err(VulkanEngineError::Model(format!(
                "unsupported audio_head_dim={} (must be <= 64)",
                hp.audio_head_dim
            )));
        }
        if hp.llm.head_dim > 128 || !hp.llm.head_dim.is_multiple_of(2) {
            return Err(VulkanEngineError::Model(format!(
                "unsupported llm head_dim={} (must be even and <= 128)",
                hp.llm.head_dim
            )));
        }

        let vram_before = ctx.allocated_device_local_bytes();

        let pipelines = AsrPipelines {
            im2col: ctx.create_compute_pipeline(
                shaders::AUDIO_IM2COL_SPV,
                2,
                std::mem::size_of::<Im2ColPush>() as u32,
            )?,
            conv_to_tokens: ctx.create_compute_pipeline(
                shaders::AUDIO_CONV_TO_TOKENS_SPV,
                2,
                std::mem::size_of::<ConvToTokensPush>() as u32,
            )?,
            add_pos_pack: ctx.create_compute_pipeline(
                shaders::AUDIO_ADD_POS_PACK_SPV,
                3,
                std::mem::size_of::<AddPosPackPush>() as u32,
            )?,
            layernorm: ctx.create_compute_pipeline(
                shaders::AUDIO_LAYERNORM_SPV,
                4,
                std::mem::size_of::<LayerNormPush>() as u32,
            )?,
            bidir_attn: ctx.create_compute_pipeline(
                shaders::AUDIO_BIDIR_ATTN_SPV,
                4,
                std::mem::size_of::<BidirAttnPush>() as u32,
            )?,
            gemm_f16: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_GEMM_F16_SPV,
                4,
                std::mem::size_of::<GemmF16Push>() as u32,
            )?,
            gemm_q8_0: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_GEMM_Q8_0_SPV,
                4,
                std::mem::size_of::<GemmQ8Push>() as u32,
            )?,
            gemm_q4k: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_GEMM_Q4K_SPV,
                3,
                std::mem::size_of::<GemmQuantPush>() as u32,
            )?,
            gemm_q6k: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_GEMM_Q6K_SPV,
                3,
                std::mem::size_of::<GemmQuantPush>() as u32,
            )?,
            wmma_q4k: ctx.create_compute_pipeline_wave32(
                shaders::WMMA_Q4K_SPV,
                3,
                std::mem::size_of::<WmmaQuantPush>() as u32,
            )?,
            wmma_q6k: ctx.create_compute_pipeline_wave32(
                shaders::WMMA_Q6K_SPV,
                3,
                std::mem::size_of::<WmmaQuantPush>() as u32,
            )?,
            matvec_q4k: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_MATVEC_Q4K_SPV,
                3,
                std::mem::size_of::<FastMatvecPush>() as u32,
            )?,
            matvec_q4k_swiglu: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_MATVEC_Q4K_SWIGLU_SPV,
                4,
                std::mem::size_of::<FastMatvecPush>() as u32,
            )?,
            matvec_q6k: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_MATVEC_Q6K_SPV,
                3,
                std::mem::size_of::<FastMatvecPush>() as u32,
            )?,
            lm_head_q4k: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_LM_HEAD_Q4K_SPV,
                4,
                std::mem::size_of::<FastMatvecPush>() as u32,
            )?,
            argmax_reduce: ctx.create_compute_pipeline(
                shaders::AUDIO_ARGMAX_REDUCE_SPV,
                3,
                std::mem::size_of::<CountPush>() as u32,
            )?,
            res_rms_norm: ctx.create_compute_pipeline(
                shaders::AUDIO_RES_RMS_NORM_SPV,
                4,
                std::mem::size_of::<RmsNormPush>() as u32,
            )?,
            qk_norm_rope_kv: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_QK_NORM_ROPE_KV_SPV,
                7,
                std::mem::size_of::<QkNormRopeKvPush>() as u32,
            )?,
            gqa_attn_decode: ctx.create_compute_pipeline_wave32(
                shaders::AUDIO_GQA_ATTN_DECODE_SPV,
                4,
                std::mem::size_of::<GqaAttnDecodePush>() as u32,
            )?,
            embed_q4k: ctx.create_compute_pipeline(
                shaders::EMBED_Q4K_SPV,
                3,
                std::mem::size_of::<EmbedPush>() as u32,
            )?,
            embed_q6k: ctx.create_compute_pipeline(
                shaders::EMBED_Q6K_SPV,
                3,
                std::mem::size_of::<EmbedPush>() as u32,
            )?,
            embed_f32: ctx.create_compute_pipeline(
                shaders::EMBED_F32_SPV,
                3,
                std::mem::size_of::<EmbedPush>() as u32,
            )?,
            rms_norm: ctx.create_compute_pipeline(
                shaders::RMS_NORM_SPV,
                3,
                std::mem::size_of::<RmsNormPush>() as u32,
            )?,
            gqa_attn: ctx.create_compute_pipeline(
                shaders::GQA_ATTN_SPV,
                4,
                std::mem::size_of::<GqaAttnPush>() as u32,
            )?,
            silu_mul: ctx.create_compute_pipeline(
                shaders::SILU_MUL_SPV,
                3,
                std::mem::size_of::<CountPush>() as u32,
            )?,
            residual_add: ctx.create_compute_pipeline(
                shaders::RESIDUAL_ADD_SPV,
                2,
                std::mem::size_of::<CountPush>() as u32,
            )?,
            argmax: ctx.create_compute_pipeline(
                shaders::ARGMAX_SPV,
                2,
                std::mem::size_of::<CountPush>() as u32,
            )?,
            argmax_batch: ctx.create_compute_pipeline(
                shaders::WMMA_ARGMAX_BATCH_SPV,
                2,
                std::mem::size_of::<ArgmaxBatchPush>() as u32,
            )?,
        };

        let mut staging = ctx.create_staging_upload_buffer()?;

        // --- Upload Audio Tower Weights ---
        let conv1_w = upload_conv2d_matrix(&ctx, gguf, "audio.conv.1.weight", &mut staging)?;
        let conv1_b = upload_f32_vector(&ctx, gguf, "audio.conv.1.bias", &mut staging)?;
        let conv2_w = upload_conv2d_matrix(&ctx, gguf, "audio.conv.2.weight", &mut staging)?;
        let conv2_b = upload_f32_vector(&ctx, gguf, "audio.conv.2.bias", &mut staging)?;
        let conv3_w = upload_conv2d_matrix(&ctx, gguf, "audio.conv.3.weight", &mut staging)?;
        let conv3_b = upload_f32_vector(&ctx, gguf, "audio.conv.3.bias", &mut staging)?;
        let conv_out_w = upload_matrix(&ctx, gguf, "audio.conv_out.weight", &mut staging)?;
        let conv_out_b = if gguf.tensor_info("audio.conv_out.bias").is_some() {
            Some(upload_f32_vector(
                &ctx,
                gguf,
                "audio.conv_out.bias",
                &mut staging,
            )?)
        } else {
            None
        };

        let pos_emb_host = build_sinusoidal_pos_emb(hp.audio_max_source_pos, hp.audio_d_model);
        let pos_emb_bytes: Vec<u8> = pos_emb_host
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let pos_emb = ctx.upload_bytes_to_device_local(&pos_emb_bytes, &mut staging)?;

        let mut audio_layers = Vec::with_capacity(hp.audio_layers);
        for idx in 0..hp.audio_layers {
            let p = |s: &str| format!("audio.blk.{idx}.{s}");
            audio_layers.push(AudioEncoderLayerWeights {
                attn_norm_w: upload_f32_vector(&ctx, gguf, &p("attn_norm.weight"), &mut staging)?,
                attn_norm_b: upload_f32_vector(&ctx, gguf, &p("attn_norm.bias"), &mut staging)?,
                attn_q_w: upload_matrix(&ctx, gguf, &p("attn_q.weight"), &mut staging)?,
                attn_q_b: upload_f32_vector(&ctx, gguf, &p("attn_q.bias"), &mut staging)?,
                attn_k_w: upload_matrix(&ctx, gguf, &p("attn_k.weight"), &mut staging)?,
                attn_k_b: upload_f32_vector(&ctx, gguf, &p("attn_k.bias"), &mut staging)?,
                attn_v_w: upload_matrix(&ctx, gguf, &p("attn_v.weight"), &mut staging)?,
                attn_v_b: upload_f32_vector(&ctx, gguf, &p("attn_v.bias"), &mut staging)?,
                attn_out_w: upload_matrix(&ctx, gguf, &p("attn_out.weight"), &mut staging)?,
                attn_out_b: upload_f32_vector(&ctx, gguf, &p("attn_out.bias"), &mut staging)?,
                ffn_norm_w: upload_f32_vector(&ctx, gguf, &p("ffn_norm.weight"), &mut staging)?,
                ffn_norm_b: upload_f32_vector(&ctx, gguf, &p("ffn_norm.bias"), &mut staging)?,
                ffn_up_w: upload_matrix(&ctx, gguf, &p("ffn_up.weight"), &mut staging)?,
                ffn_up_b: upload_f32_vector(&ctx, gguf, &p("ffn_up.bias"), &mut staging)?,
                ffn_down_w: upload_matrix(&ctx, gguf, &p("ffn_down.weight"), &mut staging)?,
                ffn_down_b: upload_f32_vector(&ctx, gguf, &p("ffn_down.bias"), &mut staging)?,
            });
        }

        let ln_post_w = upload_f32_vector(&ctx, gguf, "audio.ln_post.weight", &mut staging)?;
        let ln_post_b = upload_f32_vector(&ctx, gguf, "audio.ln_post.bias", &mut staging)?;
        let proj1_w = upload_matrix(&ctx, gguf, "audio.proj1.weight", &mut staging)?;
        let proj1_b = upload_f32_vector(&ctx, gguf, "audio.proj1.bias", &mut staging)?;
        let proj2_w = upload_matrix(&ctx, gguf, "audio.proj2.weight", &mut staging)?;
        let proj2_b = upload_f32_vector(&ctx, gguf, "audio.proj2.bias", &mut staging)?;
        let dummy_bias = ctx.allocate_buffer(16, MemoryUsage::DeviceLocal)?;

        let audio = AudioTowerWeights {
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv_out_w,
            conv_out_b,
            pos_emb,
            layers: audio_layers,
            ln_post_w,
            ln_post_b,
            proj1_w,
            proj1_b,
            proj2_w,
            proj2_b,
            dummy_bias,
        };

        // --- Upload Shared Qwen3-0.6B Decoder Weights ---
        let token_embd = upload_matrix(&ctx, gguf, "token_embd.weight", &mut staging)?;
        let output_norm = upload_f32_vector(&ctx, gguf, "output_norm.weight", &mut staging)?;
        // Deduplicate tied output.weight == token_embd.weight to save ~87.5 MiB VRAM!
        let output_weight = if gguf.tensor_info("output.weight").is_some()
            && !tensors_are_identical(gguf, "token_embd.weight", "output.weight")?
        {
            Some(upload_matrix(&ctx, gguf, "output.weight", &mut staging)?)
        } else {
            None
        };

        let mut llm_layers = Vec::with_capacity(hp.llm.block_count);
        for idx in 0..hp.llm.block_count {
            let p = |s: &str| format!("blk.{idx}.{s}");
            llm_layers.push(LlmLayerWeights {
                attn_norm: upload_f32_vector(&ctx, gguf, &p("attn_norm.weight"), &mut staging)?,
                attn_q: upload_matrix(&ctx, gguf, &p("attn_q.weight"), &mut staging)?,
                attn_k: upload_matrix(&ctx, gguf, &p("attn_k.weight"), &mut staging)?,
                attn_v: upload_matrix(&ctx, gguf, &p("attn_v.weight"), &mut staging)?,
                attn_q_norm: upload_f32_vector(&ctx, gguf, &p("attn_q_norm.weight"), &mut staging)?,
                attn_k_norm: upload_f32_vector(&ctx, gguf, &p("attn_k_norm.weight"), &mut staging)?,
                attn_output: upload_matrix(&ctx, gguf, &p("attn_output.weight"), &mut staging)?,
                ffn_norm: upload_f32_vector(&ctx, gguf, &p("ffn_norm.weight"), &mut staging)?,
                ffn_gate: upload_matrix(&ctx, gguf, &p("ffn_gate.weight"), &mut staging)?,
                ffn_up: upload_matrix(&ctx, gguf, &p("ffn_up.weight"), &mut staging)?,
                ffn_down: upload_matrix(&ctx, gguf, &p("ffn_down.weight"), &mut staging)?,
            });
        }

        drop(staging);

        let effective_ctx = max_seq_len.min(hp.llm.context_length);
        let kv_cache = KvCache::new(&ctx, hp.llm.block_count, hp.llm.kv_dim(), effective_ctx)?;

        // --- Allocate Reusable Scratch Buffers ---
        let conv_ch = hp.audio_conv_channels;
        let mel_max_bytes = (MAX_AUDIO_CHUNKS * hp.n_mels * QWEN3_ASR_CHUNK_FRAMES * 4) as u64;
        // Max im2col is Conv2: CONV_CHUNK_BATCH * 32 * 25 * (conv_ch * 9) * 4
        let im2col_bytes = (CONV_CHUNK_BATCH * 32 * 25 * conv_ch * 9 * 4)
            .max(MAX_AUDIO_TOKENS * conv_ch * 16 * 4) as u64;
        let conv1_out_bytes = (CONV_CHUNK_BATCH * 64 * 50 * conv_ch * 4)
            .max(MAX_AUDIO_TOKENS * hp.audio_ff_dim * 4)
            .max(MAX_PREFILL_CHUNK * hp.llm.feed_forward_length * 4) as u64;
        let conv2_out_bytes = (CONV_CHUNK_BATCH * 32 * 25 * conv_ch * 4) as u64;
        let conv3_all_bytes = (MAX_AUDIO_CHUNKS * 16 * QWEN3_ASR_CHUNK_OUTPUT_FRAMES * conv_ch * 4)
            .max(MAX_PREFILL_CHUNK * hp.llm.feed_forward_length * 4) as u64;
        let enc_tok_bytes = (MAX_AUDIO_TOKENS * hp.audio_d_model * 4) as u64;
        let audio_embeds_bytes = (MAX_AUDIO_TOKENS * hp.audio_proj_dim * 4) as u64;

        let dec_embd_bytes = (MAX_PREFILL_CHUNK * hp.llm.embedding_length * 4) as u64;
        let dec_q_bytes = (MAX_PREFILL_CHUNK * hp.llm.q_dim() * 4) as u64;
        let dec_kv_bytes = (MAX_PREFILL_CHUNK * hp.llm.kv_dim() * 4) as u64;
        let dec_ffn_bytes = (MAX_PREFILL_CHUNK * hp.llm.feed_forward_length * 4) as u64;

        let scratch = AsrScratchBuffers {
            mel_host: ctx.allocate_buffer(mel_max_bytes, MemoryUsage::HostUpload)?,
            token_ids_host: ctx.allocate_buffer(
                (MAX_PREFILL_CHUNK * 4) as u64,
                MemoryUsage::HostUpload,
            )?,
            argmax_host: ctx.allocate_buffer(
                (MAX_SPEC_VERIFY_BATCH * 4) as u64,
                MemoryUsage::HostReadback,
            )?,

            mel_dev: ctx.allocate_buffer(mel_max_bytes, MemoryUsage::DeviceLocal)?,
            conv_im2col: ctx.allocate_buffer(im2col_bytes, MemoryUsage::DeviceLocal)?,
            conv_a: ctx.allocate_buffer(conv1_out_bytes, MemoryUsage::DeviceLocal)?,
            conv_b: ctx.allocate_buffer(conv2_out_bytes, MemoryUsage::DeviceLocal)?,
            conv3_all: ctx.allocate_buffer(conv3_all_bytes, MemoryUsage::DeviceLocal)?,
            enc_x: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            enc_norm: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            enc_q: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            enc_k: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            enc_v: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            enc_attn: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            enc_proj: ctx.allocate_buffer(enc_tok_bytes, MemoryUsage::DeviceLocal)?,
            audio_embeds: ctx.allocate_buffer(audio_embeds_bytes, MemoryUsage::DeviceLocal)?,

            dec_x: ctx.allocate_buffer(dec_embd_bytes, MemoryUsage::DeviceLocal)?,
            dec_norm: ctx.allocate_buffer(dec_embd_bytes, MemoryUsage::DeviceLocal)?,
            dec_q: ctx.allocate_buffer(dec_q_bytes, MemoryUsage::DeviceLocal)?,
            dec_k: ctx.allocate_buffer(dec_kv_bytes, MemoryUsage::DeviceLocal)?,
            dec_v: ctx.allocate_buffer(dec_kv_bytes, MemoryUsage::DeviceLocal)?,
            dec_attn: ctx.allocate_buffer(dec_q_bytes, MemoryUsage::DeviceLocal)?,
            dec_proj: ctx.allocate_buffer(dec_embd_bytes, MemoryUsage::DeviceLocal)?,
            dec_ffn_act: ctx.allocate_buffer(dec_ffn_bytes, MemoryUsage::DeviceLocal)?,
            dec_logits: ctx.allocate_buffer(
                (MAX_SPEC_VERIFY_BATCH * hp.llm.vocab_size * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            argmax_part_vals: ctx.allocate_buffer(
                (div_ceil(hp.llm.vocab_size as u32, 64) * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            argmax_part_idxs: ctx.allocate_buffer(
                (div_ceil(hp.llm.vocab_size as u32, 64) * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            token_ids_dev: ctx.allocate_buffer(
                (MAX_PREFILL_CHUNK * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            argmax_dev: ctx.allocate_buffer(
                (MAX_SPEC_VERIFY_BATCH * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
        };

        let owned_vram_bytes = ctx
            .allocated_device_local_bytes()
            .saturating_sub(vram_before);

        Ok(Self {
            ctx,
            hp,
            pipelines,
            audio,
            token_embd,
            output_norm,
            output_weight,
            llm_layers,
            kv_cache,
            scratch,
            owned_vram_bytes,
        })
    }

    /// Runs the complete GPU Audio Encoder (3x Conv2D + conv_out + Sinusoidal PosEmb +
    /// 18-layer Audio Transformer + ln_post + proj1 + proj2) in a single Vulkan command buffer,
    /// leaving `[total_audio_tokens, 1024]` embeddings resident in `self.scratch.audio_embeds`.
    fn run_audio_encoder(&mut self, mel: &MelSpectrogram) -> Result<usize> {
        let plan = compute_conv_chunk_plan(mel.n_frames);
        if plan.num_chunks == 0 || plan.total_audio_tokens == 0 {
            return Err(VulkanEngineError::Model(
                "mel spectrogram produced zero audio frames".into(),
            ));
        }
        if plan.num_chunks > MAX_AUDIO_CHUNKS {
            return Err(VulkanEngineError::Model(format!(
                "audio segment too long: {} chunks exceeds max {}",
                plan.num_chunks, MAX_AUDIO_CHUNKS
            )));
        }

        // Pack mel [n_mels, n_frames] into chunked BHWC [num_chunks, F=128, T=t_chunk_in, C=1]
        // zero-padding the tail chunk to t_chunk_in (matching Qwen3ASRAudioEncoder.forward).
        let chunk_elems = mel.n_mels * plan.t_chunk_in;
        let total_elems = plan.num_chunks * chunk_elems;
        let mut mel_bytes = vec![0u8; total_elems * 4];
        for c in 0..plan.num_chunks {
            let t_start = c * QWEN3_ASR_CHUNK_FRAMES;
            let t_valid = (mel.n_frames - t_start).min(plan.t_chunk_in);
            for f in 0..mel.n_mels {
                let dst_row = (c * mel.n_mels + f) * plan.t_chunk_in;
                let src_row = f * mel.n_frames + t_start;
                for t in 0..t_valid {
                    let b = mel.data[src_row + t].to_le_bytes();
                    let off = (dst_row + t) * 4;
                    mel_bytes[off..off + 4].copy_from_slice(&b);
                }
            }
        }
        self.scratch.mel_host.write_bytes(0, &mel_bytes)?;

        let cmd = self.ctx.begin_commands()?;

        // 1. Copy chunked mel into DEVICE_LOCAL VRAM
        let copy_mel = [vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: mel_bytes.len() as u64,
        }];
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                cmd,
                self.scratch.mel_host.buffer,
                self.scratch.mel_dev.buffer,
                &copy_mel,
            );
        }
        self.ctx.cmd_transfer_to_compute_barrier(cmd);

        // 2. Chunked 3x Conv2D subsampler (stride=2, kernel=3x3, pad=1, GELU)
        let h0 = mel.n_mels as u32; // 128
        let w0 = plan.t_chunk_in as u32;
        let h1 = 64u32;
        let w1 = plan.t_after_conv1 as u32;
        let h2 = 32u32;
        let w2 = plan.t_after_conv2 as u32;
        let h3 = 16u32;
        let w3 = plan.t_chunk_out as u32;
        let conv_ch = self.hp.audio_conv_channels as u32;

        let mut b_off = 0usize;
        while b_off < plan.num_chunks {
            let b_cnt = (plan.num_chunks - b_off).min(CONV_CHUNK_BATCH) as u32;

            // Conv1: [b_cnt, 128, w0, 1] -> [b_cnt, 64, w1, 480] + GELU
            let m1 = b_cnt * h1 * w1;
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.im2col,
                &[&self.scratch.mel_dev, &self.scratch.conv_im2col],
                as_bytes(&Im2ColPush {
                    b_offset: b_off as u32,
                    b_count: b_cnt,
                    h_in: h0,
                    w_in: w0,
                    c_in: 1,
                    h_out: h1,
                    w_out: w1,
                }),
                (div_ceil(m1 * 9, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);
            self.cmd_gemm_f16(
                cmd,
                &self.scratch.conv_im2col,
                &self.audio.conv1_w,
                Some(&self.audio.conv1_b),
                &self.scratch.conv_a,
                m1,
                0,
                GEMM_FLAG_BIAS | GEMM_FLAG_GELU,
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Conv2: [b_cnt, 64, w1, 480] -> [b_cnt, 32, w2, 480] + GELU
            let m2 = b_cnt * h2 * w2;
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.im2col,
                &[&self.scratch.conv_a, &self.scratch.conv_im2col],
                as_bytes(&Im2ColPush {
                    b_offset: 0,
                    b_count: b_cnt,
                    h_in: h1,
                    w_in: w1,
                    c_in: conv_ch,
                    h_out: h2,
                    w_out: w2,
                }),
                (div_ceil(m2 * conv_ch * 9, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);
            self.cmd_gemm_f16(
                cmd,
                &self.scratch.conv_im2col,
                &self.audio.conv2_w,
                Some(&self.audio.conv2_b),
                &self.scratch.conv_b,
                m2,
                0,
                GEMM_FLAG_BIAS | GEMM_FLAG_GELU,
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Conv3: [b_cnt, 32, w2, 480] -> [b_cnt, 16, w3, 480] + GELU into conv3_all[b_off..]
            let m3 = b_cnt * h3 * w3;
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.im2col,
                &[&self.scratch.conv_b, &self.scratch.conv_im2col],
                as_bytes(&Im2ColPush {
                    b_offset: 0,
                    b_count: b_cnt,
                    h_in: h2,
                    w_in: w2,
                    c_in: conv_ch,
                    h_out: h3,
                    w_out: w3,
                }),
                (div_ceil(m3 * conv_ch * 9, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);
            self.cmd_gemm_f16(
                cmd,
                &self.scratch.conv_im2col,
                &self.audio.conv3_w,
                Some(&self.audio.conv3_b),
                &self.scratch.conv3_all,
                m3,
                (b_off as u32) * h3 * w3,
                GEMM_FLAG_BIAS | GEMM_FLAG_GELU,
            );
            self.ctx.cmd_compute_barrier(cmd);

            b_off += CONV_CHUNK_BATCH;
        }

        // 3. Permute Conv3 [B, 16, w3, 480] -> [B * w3, 7680] (reuse conv_im2col!)
        let b_total = plan.num_chunks as u32;
        let total_padded_tokens = b_total * w3;
        self.ctx.cmd_dispatch(
            cmd,
            &self.pipelines.conv_to_tokens,
            &[&self.scratch.conv3_all, &self.scratch.conv_im2col],
            as_bytes(&ConvToTokensPush {
                b_count: b_total,
                f_dim: h3,
                t_dim: w3,
                c_dim: conv_ch,
            }),
            (div_ceil(total_padded_tokens * conv_ch * h3, 256), 1, 1),
        );
        self.ctx.cmd_compute_barrier(cmd);

        // 4. conv_out linear projection [B * w3, 7680] -> [B * w3, 896] into enc_proj
        let conv_out_flags = if self.audio.conv_out_b.is_some() {
            GEMM_FLAG_BIAS
        } else {
            0
        };
        self.cmd_gemm_f16(
            cmd,
            &self.scratch.conv_im2col,
            &self.audio.conv_out_w,
            self.audio.conv_out_b.as_ref(),
            &self.scratch.enc_proj,
            total_padded_tokens,
            0,
            conv_out_flags,
        );
        self.ctx.cmd_compute_barrier(cmd);

        // 5. Add per-chunk SinusoidsPositionEmbedding & pack valid frames -> enc_x [T, 896]
        let t_total = plan.total_audio_tokens as u32;
        let d_audio = self.hp.audio_d_model as u32;
        self.ctx.cmd_dispatch(
            cmd,
            &self.pipelines.add_pos_pack,
            &[
                &self.scratch.enc_proj,
                &self.audio.pos_emb,
                &self.scratch.enc_x,
            ],
            as_bytes(&AddPosPackPush {
                total_tokens: t_total,
                t_chunk_out: w3,
                d_model: d_audio,
            }),
            (div_ceil(t_total * d_audio, 256), 1, 1),
        );
        self.ctx.cmd_compute_barrier(cmd);

        // 6. 18-Layer Bidirectional / Windowed Audio Transformer Encoder
        let audio_heads = self.hp.audio_heads as u32;
        let audio_head_dim = self.hp.audio_head_dim as u32;
        let audio_scale = 1.0f32 / (audio_head_dim as f32).sqrt();
        // Windowed attention block size matching Qwen3ASRAudioEncoder (`n_window_infer = 800` -> 104 frames)
        let window_chunks = (self.hp.n_window_infer / (self.hp.n_window * 2)).max(1) as u32;
        let window_size = w3 * window_chunks;
        let enc_elem_count = t_total * d_audio;

        for layer_idx in 0..self.audio.layers.len() {
            let layer = &self.audio.layers[layer_idx];

            // Pre-attention LayerNorm
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.layernorm,
                &[
                    &self.scratch.enc_x,
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    &self.scratch.enc_norm,
                ],
                as_bytes(&LayerNormPush {
                    dim: d_audio,
                    n_rows: t_total,
                    eps: AUDIO_LAYERNORM_EPS,
                }),
                (t_total, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Q, K, V projections (independent, share enc_norm)
            self.cmd_audio_linear(
                cmd,
                &self.scratch.enc_norm,
                &layer.attn_q_w,
                &layer.attn_q_b,
                &self.scratch.enc_q,
                t_total,
                GEMM_FLAG_BIAS,
            )?;
            self.cmd_audio_linear(
                cmd,
                &self.scratch.enc_norm,
                &layer.attn_k_w,
                &layer.attn_k_b,
                &self.scratch.enc_k,
                t_total,
                GEMM_FLAG_BIAS,
            )?;
            self.cmd_audio_linear(
                cmd,
                &self.scratch.enc_norm,
                &layer.attn_v_w,
                &layer.attn_v_b,
                &self.scratch.enc_v,
                t_total,
                GEMM_FLAG_BIAS,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Bidirectional / block-diagonal windowed multi-head attention
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.bidir_attn,
                &[
                    &self.scratch.enc_q,
                    &self.scratch.enc_k,
                    &self.scratch.enc_v,
                    &self.scratch.enc_attn,
                ],
                as_bytes(&BidirAttnPush {
                    seq_len: t_total,
                    n_heads: audio_heads,
                    head_dim: audio_head_dim,
                    window_size,
                    scale: audio_scale,
                }),
                (audio_heads, t_total, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Attention output projection
            self.cmd_audio_linear(
                cmd,
                &self.scratch.enc_attn,
                &layer.attn_out_w,
                &layer.attn_out_b,
                &self.scratch.enc_proj,
                t_total,
                GEMM_FLAG_BIAS,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Residual add: enc_x += enc_proj
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.residual_add,
                &[&self.scratch.enc_x, &self.scratch.enc_proj],
                as_bytes(&CountPush {
                    count: enc_elem_count,
                }),
                (div_ceil(enc_elem_count, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Pre-FFN LayerNorm
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.layernorm,
                &[
                    &self.scratch.enc_x,
                    &layer.ffn_norm_w,
                    &layer.ffn_norm_b,
                    &self.scratch.enc_norm,
                ],
                as_bytes(&LayerNormPush {
                    dim: d_audio,
                    n_rows: t_total,
                    eps: AUDIO_LAYERNORM_EPS,
                }),
                (t_total, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // FC1 (896 -> 3584) + bias + fused exact GELU (reuse conv_a!)
            self.cmd_audio_linear(
                cmd,
                &self.scratch.enc_norm,
                &layer.ffn_up_w,
                &layer.ffn_up_b,
                &self.scratch.conv_a,
                t_total,
                GEMM_FLAG_BIAS | GEMM_FLAG_GELU,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // FC2 (3584 -> 896) + bias
            self.cmd_audio_linear(
                cmd,
                &self.scratch.conv_a,
                &layer.ffn_down_w,
                &layer.ffn_down_b,
                &self.scratch.enc_proj,
                t_total,
                GEMM_FLAG_BIAS,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Residual add: enc_x += enc_proj
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.residual_add,
                &[&self.scratch.enc_x, &self.scratch.enc_proj],
                as_bytes(&CountPush {
                    count: enc_elem_count,
                }),
                (div_ceil(enc_elem_count, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);
        }

        // 7. ln_post -> proj1 (896 -> 896 + GELU) -> proj2 (896 -> 1024)
        self.ctx.cmd_dispatch(
            cmd,
            &self.pipelines.layernorm,
            &[
                &self.scratch.enc_x,
                &self.audio.ln_post_w,
                &self.audio.ln_post_b,
                &self.scratch.enc_norm,
            ],
            as_bytes(&LayerNormPush {
                dim: d_audio,
                n_rows: t_total,
                eps: AUDIO_LAYERNORM_EPS,
            }),
            (t_total, 1, 1),
        );
        self.ctx.cmd_compute_barrier(cmd);

        self.cmd_audio_linear(
            cmd,
            &self.scratch.enc_norm,
            &self.audio.proj1_w,
            &self.audio.proj1_b,
            &self.scratch.enc_proj,
            t_total,
            GEMM_FLAG_BIAS | GEMM_FLAG_GELU,
        )?;
        self.ctx.cmd_compute_barrier(cmd);

        self.cmd_audio_linear(
            cmd,
            &self.scratch.enc_proj,
            &self.audio.proj2_w,
            &self.audio.proj2_b,
            &self.scratch.audio_embeds,
            t_total,
            GEMM_FLAG_BIAS,
        )?;

        self.ctx.submit_and_wait(cmd)?;
        Ok(plan.total_audio_tokens)
    }

    /// Runs multimodal prompt prefill (splicing GPU-resident `audio_embeds` at
    /// `[audio_pad_start .. audio_pad_start + n_audio_frames]` directly on GPU) followed by
    /// greedy decoding on the shared `Qwen3-0.6B` decoder. When `draft_source_tokens` is
    /// provided (from Stage-1 Live Stream), runs batched WMMA speculative draft verification
    /// for bit-identical greedy output at higher throughput.
    fn decode_with_spliced_audio(
        &mut self,
        prompt_tokens: &[u32],
        audio_pad_start: usize,
        n_audio_frames: usize,
        max_new_tokens: usize,
        draft_source_tokens: Option<&[u32]>,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<(Vec<u32>, f64, f64)> {
        if prompt_tokens.len() + max_new_tokens > self.kv_cache.max_seq_len() {
            return Err(VulkanEngineError::Model(format!(
                "prompt ({}) + max_new_tokens ({}) exceeds KV cache capacity ({})",
                prompt_tokens.len(),
                max_new_tokens,
                self.kv_cache.max_seq_len()
            )));
        }

        self.kv_cache.clear();

        // Prefill in chunks up to MAX_PREFILL_CHUNK (512 -> single GPU submission for typical clips!)
        let prefill_start = Instant::now();
        let mut next_token = 0u32;
        let total_prompt = prompt_tokens.len();
        let mut offset = 0usize;
        while offset < total_prompt {
            let chunk_end = (offset + MAX_PREFILL_CHUNK).min(total_prompt);
            let is_last = chunk_end == total_prompt;
            let chunk = &prompt_tokens[offset..chunk_end];

            // Compute overlap of this chunk with [audio_pad_start, audio_pad_start + n_audio_frames)
            let audio_end = audio_pad_start + n_audio_frames;
            let ov_start = offset.max(audio_pad_start);
            let ov_end = chunk_end.min(audio_end);
            let splice = (ov_start < ov_end).then_some(AudioSpliceSpan {
                dst_token_offset: ov_start - offset,
                src_frame_offset: ov_start - audio_pad_start,
                count: ov_end - ov_start,
            });

            let mode = if is_last {
                ArgmaxMode::LastOnly
            } else {
                ArgmaxMode::None
            };
            let toks = self.forward_llm_batch(chunk, splice, mode)?;
            if let Some(&tok) = toks.first() {
                next_token = tok;
            }
            offset = chunk_end;
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let decode_start = Instant::now();
        let generated = if let Some(source_tokens) = draft_source_tokens.filter(|s| s.len() >= 2) {
            let (gen_ids, _stats) = run_speculative_greedy(
                self,
                source_tokens,
                next_token,
                max_new_tokens,
                SpeculativeConfig {
                    max_draft_tokens: MAX_SPEC_VERIFY_BATCH - 1,
                    max_ngram: 4,
                    min_ngram: 1,
                },
                is_stop,
            )?;
            gen_ids
        } else {
            // Autoregressive greedy decode loop (Wave32 uvec4 + FlashDecoding!)
            let mut gen_ids = Vec::with_capacity(max_new_tokens);
            if max_new_tokens > 0 && !is_stop(next_token) {
                gen_ids.push(next_token);
                while gen_ids.len() < max_new_tokens {
                    let toks = self.forward_llm_batch(&[next_token], None, ArgmaxMode::LastOnly)?;
                    next_token = toks[0];
                    if is_stop(next_token) {
                        break;
                    }
                    gen_ids.push(next_token);
                }
            }
            gen_ids
        };
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        Ok((generated, prefill_ms, decode_ms))
    }

    fn forward_llm_batch(
        &mut self,
        tokens: &[u32],
        audio_splice: Option<AudioSpliceSpan>,
        argmax_mode: ArgmaxMode,
    ) -> Result<Vec<u32>> {
        let m = tokens.len();
        if m == 0 || m > MAX_PREFILL_CHUNK {
            return Err(VulkanEngineError::Model(format!(
                "invalid LLM batch size {m} (must be 1..={MAX_PREFILL_CHUNK})"
            )));
        }
        if argmax_mode == ArgmaxMode::AllRows && m > MAX_SPEC_VERIFY_BATCH {
            return Err(VulkanEngineError::Model(format!(
                "invalid speculative verify batch size {m} (must be 1..={MAX_SPEC_VERIFY_BATCH})"
            )));
        }

        let start_pos = self.kv_cache.advance(m)?;

        let mut raw_ids = Vec::with_capacity(m * 4);
        for &t in tokens {
            raw_ids.extend_from_slice(&t.to_le_bytes());
        }
        self.scratch.token_ids_host.write_bytes(0, &raw_ids)?;

        let cmd = self.ctx.begin_commands()?;

        // 1. Upload token IDs
        let copy_ids = [vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (m * 4) as u64,
        }];
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                cmd,
                self.scratch.token_ids_host.buffer,
                self.scratch.token_ids_dev.buffer,
                &copy_ids,
            );
        }
        self.ctx.cmd_transfer_to_compute_barrier(cmd);

        // 2. Token embedding lookup -> dec_x [m, 1024]
        self.cmd_embed(cmd, m as u32)?;

        // 3. Optional GPU-to-GPU audio embedding splice over <|audio_pad|> positions
        if let Some(AudioSpliceSpan {
            dst_token_offset: dst_tok_off,
            src_frame_offset: src_frame_off,
            count,
        }) = audio_splice
        {
            let row_bytes = (self.hp.llm.embedding_length * 4) as u64;
            // Barrier: embed compute write -> transfer write on dec_x
            let b_c2t = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            unsafe {
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &b_c2t,
                    &[],
                    &[],
                );
                let splice_copy = [vk::BufferCopy {
                    src_offset: (src_frame_off as u64) * row_bytes,
                    dst_offset: (dst_tok_off as u64) * row_bytes,
                    size: (count as u64) * row_bytes,
                }];
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    self.scratch.audio_embeds.buffer,
                    self.scratch.dec_x.buffer,
                    &splice_copy,
                );
            }
            self.ctx.cmd_transfer_to_compute_barrier(cmd);
        } else {
            self.ctx.cmd_compute_barrier(cmd);
        }

        let n_embd = self.hp.llm.embedding_length as u32;
        let n_heads = self.hp.llm.head_count as u32;
        let n_kv_heads = self.hp.llm.head_count_kv as u32;
        let head_dim = self.hp.llm.head_dim as u32;
        let n_ffn = self.hp.llm.feed_forward_length as u32;
        let eps = self.hp.llm.rms_norm_eps;
        let freq_base = self.hp.llm.rope_freq_base;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let m_u32 = m as u32;

        // Initial Layer 0 pre-attention RMSNorm (subsequent layers fuse residual_add + rms_norm!)
        if let Some(first_layer) = self.llm_layers.first() {
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rms_norm,
                &[&self.scratch.dec_x, &first_layer.attn_norm, &self.scratch.dec_norm],
                as_bytes(&RmsNormPush {
                    dim: n_embd,
                    n_rows: m_u32,
                    src_row_offset: 0,
                    eps,
                }),
                (m_u32, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);
        }

        // 4. All 28 Qwen3-0.6B Transformer layers (with fused QK-Norm+RoPE+KVStore, fused Res+RMSNorm, fused SwiGLU)
        let n_layers = self.llm_layers.len();
        for layer_idx in 0..n_layers {
            let layer = &self.llm_layers[layer_idx];
            let kv = self.kv_cache.layer(layer_idx);

            // Q, K, V projections
            self.cmd_llm_matmul(cmd, &self.scratch.dec_norm, &layer.attn_q, &self.scratch.dec_q, m_u32)?;
            self.cmd_llm_matmul(cmd, &self.scratch.dec_norm, &layer.attn_k, &self.scratch.dec_k, m_u32)?;
            self.cmd_llm_matmul(cmd, &self.scratch.dec_norm, &layer.attn_v, &self.scratch.dec_v, m_u32)?;
            self.ctx.cmd_compute_barrier(cmd);

            // Fused per-head Q/K RMSNorm + NeoX RoPE + FP16 KV Cache Store (1 dispatch instead of 5!)
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.qk_norm_rope_kv,
                &[
                    &self.scratch.dec_q,
                    &self.scratch.dec_k,
                    &self.scratch.dec_v,
                    &layer.attn_q_norm,
                    &layer.attn_k_norm,
                    &kv.k,
                    &kv.v,
                ],
                as_bytes(&QkNormRopeKvPush {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    start_pos: start_pos as u32,
                    n_tokens: m_u32,
                    eps,
                    freq_base,
                }),
                (n_heads + n_kv_heads, m_u32, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Causal GQA Attention (Wave32 FlashDecoding for M=1, standard FlashAttention for M>1)
            if m_u32 == 1 && head_dim == 128 {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.gqa_attn_decode,
                    &[&self.scratch.dec_q, &kv.k, &kv.v, &self.scratch.dec_attn],
                    as_bytes(&GqaAttnDecodePush {
                        n_heads,
                        n_kv_heads,
                        seq_len: (start_pos + 1) as u32,
                        scale: attn_scale,
                    }),
                    (n_heads, 1, 1),
                );
            } else {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.gqa_attn,
                    &[&self.scratch.dec_q, &kv.k, &kv.v, &self.scratch.dec_attn],
                    as_bytes(&GqaAttnPush {
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos: start_pos as u32,
                        n_tokens: m_u32,
                        scale: attn_scale,
                    }),
                    (n_heads, m_u32, 1),
                );
            }
            self.ctx.cmd_compute_barrier(cmd);

            // Attention output projection
            self.cmd_llm_matmul(
                cmd,
                &self.scratch.dec_attn,
                &layer.attn_output,
                &self.scratch.dec_proj,
                m_u32,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Fused Residual Add + Pre-FFN RMSNorm (dec_x += dec_proj; dec_norm = rms_norm(dec_x, ffn_norm))
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.res_rms_norm,
                &[
                    &self.scratch.dec_x,
                    &self.scratch.dec_proj,
                    &layer.ffn_norm,
                    &self.scratch.dec_norm,
                ],
                as_bytes(&RmsNormPush {
                    dim: n_embd,
                    n_rows: m_u32,
                    src_row_offset: 0,
                    eps,
                }),
                (m_u32, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // SwiGLU MLP: fused Q4_K Gate+Up+SiLU*Up for M=1 decode, WMMA GEMM + silu_mul for M>1 prefill
            if m_u32 == 1
                && layer.ffn_gate.ggml_type == GgmlType::Q4K
                && layer.ffn_up.ggml_type == GgmlType::Q4K
            {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.matvec_q4k_swiglu,
                    &[
                        &self.scratch.dec_norm,
                        &layer.ffn_gate.buffer,
                        &layer.ffn_up.buffer,
                        &self.scratch.dec_ffn_act,
                    ],
                    as_bytes(&FastMatvecPush {
                        k: layer.ffn_gate.in_dim,
                        n: layer.ffn_gate.out_dim,
                    }),
                    (div_ceil(layer.ffn_gate.out_dim, 16), 1, 1),
                );
                self.ctx.cmd_compute_barrier(cmd);
            } else {
                self.cmd_llm_matmul(
                    cmd,
                    &self.scratch.dec_norm,
                    &layer.ffn_gate,
                    &self.scratch.conv_a,
                    m_u32,
                )?;
                self.cmd_llm_matmul(
                    cmd,
                    &self.scratch.dec_norm,
                    &layer.ffn_up,
                    &self.scratch.conv3_all,
                    m_u32,
                )?;
                self.ctx.cmd_compute_barrier(cmd);

                let ffn_count = m_u32 * n_ffn;
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.silu_mul,
                    &[
                        &self.scratch.conv_a,
                        &self.scratch.conv3_all,
                        &self.scratch.dec_ffn_act,
                    ],
                    as_bytes(&CountPush { count: ffn_count }),
                    (div_ceil(ffn_count, 256), 1, 1),
                );
                self.ctx.cmd_compute_barrier(cmd);
            }

            // FFN down projection
            self.cmd_llm_matmul(
                cmd,
                &self.scratch.dec_ffn_act,
                &layer.ffn_down,
                &self.scratch.dec_proj,
                m_u32,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Fused Residual Add + Next Layer's Pre-Attention RMSNorm (or final output_norm on last layer!)
            if layer_idx + 1 < n_layers {
                let next_norm = &self.llm_layers[layer_idx + 1].attn_norm;
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.res_rms_norm,
                    &[
                        &self.scratch.dec_x,
                        &self.scratch.dec_proj,
                        next_norm,
                        &self.scratch.dec_norm,
                    ],
                    as_bytes(&RmsNormPush {
                        dim: n_embd,
                        n_rows: m_u32,
                        src_row_offset: 0,
                        eps,
                    }),
                    (m_u32, 1, 1),
                );
                self.ctx.cmd_compute_barrier(cmd);
            } else if argmax_mode != ArgmaxMode::None {
                let (n_rows, src_row_offset) = match argmax_mode {
                    ArgmaxMode::LastOnly => (1, m_u32 - 1),
                    ArgmaxMode::AllRows => (m_u32, 0),
                    ArgmaxMode::None => unreachable!(),
                };
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.res_rms_norm,
                    &[
                        &self.scratch.dec_x,
                        &self.scratch.dec_proj,
                        &self.output_norm,
                        &self.scratch.dec_norm,
                    ],
                    as_bytes(&RmsNormPush {
                        dim: n_embd,
                        n_rows,
                        src_row_offset,
                        eps,
                    }),
                    (n_rows, 1, 1),
                );
                self.ctx.cmd_compute_barrier(cmd);
            }
        }

        // 5. LM Head + Argmax (fused single-row fast path or batched WMMA speculative verification)
        let out_count: usize = match argmax_mode {
            ArgmaxMode::None => 0,
            ArgmaxMode::LastOnly => {
                let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                if lm_head.ggml_type == GgmlType::Q4K {
                    let n_groups = div_ceil(lm_head.out_dim, 64);
                    self.ctx.cmd_dispatch(
                        cmd,
                        &self.pipelines.lm_head_q4k,
                        &[
                            &self.scratch.dec_norm,
                            &lm_head.buffer,
                            &self.scratch.argmax_part_vals,
                            &self.scratch.argmax_part_idxs,
                        ],
                        as_bytes(&FastMatvecPush {
                            k: lm_head.in_dim,
                            n: lm_head.out_dim,
                        }),
                        (n_groups, 1, 1),
                    );
                    self.ctx.cmd_compute_barrier(cmd);

                    self.ctx.cmd_dispatch(
                        cmd,
                        &self.pipelines.argmax_reduce,
                        &[
                            &self.scratch.argmax_part_vals,
                            &self.scratch.argmax_part_idxs,
                            &self.scratch.argmax_dev,
                        ],
                        as_bytes(&CountPush { count: n_groups }),
                        (1, 1, 1),
                    );
                } else {
                    self.cmd_llm_matmul(
                        cmd,
                        &self.scratch.dec_norm,
                        lm_head,
                        &self.scratch.dec_logits,
                        1,
                    )?;
                    self.ctx.cmd_compute_barrier(cmd);

                    self.ctx.cmd_dispatch(
                        cmd,
                        &self.pipelines.argmax,
                        &[&self.scratch.dec_logits, &self.scratch.argmax_dev],
                        as_bytes(&CountPush {
                            count: self.hp.llm.vocab_size as u32,
                        }),
                        (1, 1, 1),
                    );
                }
                1
            }
            ArgmaxMode::AllRows => {
                let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                self.cmd_llm_matmul(
                    cmd,
                    &self.scratch.dec_norm,
                    lm_head,
                    &self.scratch.dec_logits,
                    m_u32,
                )?;
                self.ctx.cmd_compute_barrier(cmd);

                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.argmax_batch,
                    &[&self.scratch.dec_logits, &self.scratch.argmax_dev],
                    as_bytes(&ArgmaxBatchPush {
                        vocab_size: self.hp.llm.vocab_size as u32,
                        n_rows: m_u32,
                    }),
                    (m_u32, 1, 1),
                );
                m
            }
        };

        if out_count > 0 {
            self.ctx.cmd_compute_to_transfer_barrier(cmd);
            let copy_argmax = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (out_count * 4) as u64,
            }];
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cmd,
                    self.scratch.argmax_dev.buffer,
                    self.scratch.argmax_host.buffer,
                    &copy_argmax,
                );
            }
        }

        self.ctx.submit_and_wait(cmd)?;

        let mut results = Vec::with_capacity(out_count);
        for i in 0..out_count {
            results.push(self.scratch.argmax_host.read_u32_at(i)?);
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn cmd_gemm_f16(
        &self,
        cmd: vk::CommandBuffer,
        x: &GpuBuffer,
        w: &WeightMatrix,
        bias: Option<&GpuBuffer>,
        y: &GpuBuffer,
        m: u32,
        y_row_offset: u32,
        flags: u32,
    ) {
        let bias_buf = bias.unwrap_or(&self.audio.dummy_bias);
        let push = GemmF16Push {
            m,
            n: w.out_dim,
            k: w.in_dim,
            y_row_offset,
            flags,
        };
        self.ctx.cmd_dispatch(
            cmd,
            &self.pipelines.gemm_f16,
            &[x, &w.buffer, bias_buf, y],
            as_bytes(&push),
            (div_ceil(w.out_dim, 64), div_ceil(m, 64), 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn cmd_audio_linear(
        &self,
        cmd: vk::CommandBuffer,
        x: &GpuBuffer,
        w: &WeightMatrix,
        bias: &GpuBuffer,
        y: &GpuBuffer,
        m: u32,
        flags: u32,
    ) -> Result<()> {
        match w.ggml_type {
            GgmlType::Q8_0 => {
                let push = GemmQ8Push {
                    m,
                    n: w.out_dim,
                    k: w.in_dim,
                    flags,
                };
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.gemm_q8_0,
                    &[x, &w.buffer, bias, y],
                    as_bytes(&push),
                    (div_ceil(w.out_dim, 64), div_ceil(m, 64), 1),
                );
                Ok(())
            }
            GgmlType::F16 => {
                self.cmd_gemm_f16(cmd, x, w, Some(bias), y, m, 0, flags);
                Ok(())
            }
            other => Err(VulkanEngineError::Model(format!(
                "unsupported audio encoder weight type: {other:?}"
            ))),
        }
    }

    fn cmd_llm_matmul(
        &self,
        cmd: vk::CommandBuffer,
        x: &GpuBuffer,
        w: &WeightMatrix,
        y: &GpuBuffer,
        m: u32,
    ) -> Result<()> {
        if m == 1 {
            let (pipeline, rows_per_wg) = match w.ggml_type {
                GgmlType::Q4K => (&self.pipelines.matvec_q4k, 16u32),
                GgmlType::Q6K => (&self.pipelines.matvec_q6k, 8u32),
                other => {
                    return Err(VulkanEngineError::Model(format!(
                        "unsupported ASR decoder matvec weight type: {other:?}"
                    )))
                }
            };
            let push = FastMatvecPush {
                k: w.in_dim,
                n: w.out_dim,
            };
            self.ctx.cmd_dispatch(
                cmd,
                pipeline,
                &[x, &w.buffer, y],
                as_bytes(&push),
                (div_ceil(w.out_dim, rows_per_wg), 1, 1),
            );
            Ok(())
        } else if m <= 16 && matches!(w.ggml_type, GgmlType::Q4K | GgmlType::Q6K) {
            // Small-batch WMMA fast path (BM=32 skipping upper 16 rows when M <= 16, BK=64/128)
            // used by Stage-1-seeded speculative draft verification.
            let pipeline = match w.ggml_type {
                GgmlType::Q4K => &self.pipelines.wmma_q4k,
                GgmlType::Q6K => &self.pipelines.wmma_q6k,
                _ => unreachable!(),
            };
            let push = WmmaQuantPush {
                k: w.in_dim,
                n: w.out_dim,
                m,
            };
            self.ctx.cmd_dispatch(
                cmd,
                pipeline,
                &[x, &w.buffer, y],
                as_bytes(&push),
                (div_ceil(w.out_dim, 32), div_ceil(m, 32), 1),
            );
            Ok(())
        } else {
            let pipeline = match w.ggml_type {
                GgmlType::Q4K => &self.pipelines.gemm_q4k,
                GgmlType::Q6K => &self.pipelines.gemm_q6k,
                GgmlType::Q8_0 => {
                    let push = GemmQ8Push {
                        m,
                        n: w.out_dim,
                        k: w.in_dim,
                        flags: 0,
                    };
                    self.ctx.cmd_dispatch(
                        cmd,
                        &self.pipelines.gemm_q8_0,
                        &[x, &w.buffer, &self.audio.dummy_bias, y],
                        as_bytes(&push),
                        (div_ceil(w.out_dim, 64), div_ceil(m, 64), 1),
                    );
                    return Ok(());
                }
                GgmlType::F16 => {
                    self.cmd_gemm_f16(cmd, x, w, None, y, m, 0, 0);
                    return Ok(());
                }
                other => {
                    return Err(VulkanEngineError::Model(format!(
                        "unsupported ASR decoder GEMM weight type: {other:?}"
                    )))
                }
            };
            let push = GemmQuantPush {
                m,
                n: w.out_dim,
                k: w.in_dim,
            };
            self.ctx.cmd_dispatch(
                cmd,
                pipeline,
                &[x, &w.buffer, y],
                as_bytes(&push),
                (div_ceil(w.out_dim, 64), div_ceil(m, 64), 1),
            );
            Ok(())
        }
    }

    fn cmd_embed(&self, cmd: vk::CommandBuffer, n_tokens: u32) -> Result<()> {
        let n_embd = self.hp.llm.embedding_length as u32;
        let push = EmbedPush { n_embd, n_tokens };
        let (pipe, gx) = match self.token_embd.ggml_type {
            GgmlType::Q4K => (&self.pipelines.embed_q4k, n_embd / 256),
            GgmlType::Q6K => (&self.pipelines.embed_q6k, n_embd / 256),
            GgmlType::F32 => (&self.pipelines.embed_f32, div_ceil(n_embd, 256)),
            other => {
                return Err(VulkanEngineError::Model(format!(
                    "unsupported ASR token_embd quantization type: {other:?}"
                )))
            }
        };
        self.ctx.cmd_dispatch(
            cmd,
            pipe,
            &[
                &self.scratch.token_ids_dev,
                &self.token_embd.buffer,
                &self.scratch.dec_x,
            ],
            as_bytes(&push),
            (gx, n_tokens, 1),
        );
        Ok(())
    }
}

impl SpeculativeTarget for Qwen3AsrGpuModel {
    type Error = VulkanEngineError;

    fn kv_seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        if tokens.len() == 1 {
            self.forward_llm_batch(tokens, None, ArgmaxMode::LastOnly)
        } else {
            self.forward_llm_batch(tokens, None, ArgmaxMode::AllRows)
        }
    }

    fn rollback_kv(&mut self, new_len: usize) -> Result<()> {
        self.kv_cache.truncate(new_len)
    }
}

// ============================================================================
// Top-Level Public `Qwen3AsrEngine` Facade
// ============================================================================

/// Pure-Rust Vulkan 1.3 `Qwen3-ASR-0.6B` GPU second-pass speech recognition engine.
///
/// Runs exact 16 kHz 128-bin Whisper log-mel extraction + full GPU Audio Encoder
/// (`3× Conv2D` + 18-layer Transformer + `896->1024` projector) + `<|audio_pad|>` GPU splice +
/// shared `Qwen3-0.6B` GPU decoder co-resident with `Qwen3-1.7B` inside Radeon 780M Heap 0 VRAM.
pub struct Qwen3AsrEngine {
    ctx: Arc<VulkanContext>,
    model_path: PathBuf,
    config: AsrConfig,
    tokenizer: Qwen3Tokenizer,
    hyperparams: Qwen3AsrHyperParams,
    special_ids: AsrSpecialTokenIds,
    mel_extractor: MelExtractor,
    gpu_model: Option<Qwen3AsrGpuModel>,
    load_ms: f64,
}

impl Qwen3AsrEngine {
    /// Initializes a dedicated Vulkan 1.3 context and loads `Qwen3-ASR-0.6B` into `DEVICE_LOCAL` Heap 0.
    pub fn load(model_path: impl AsRef<Path>, config: AsrConfig) -> Result<Self> {
        let ctx = VulkanContext::new()?;
        Self::load_with_context(ctx, model_path, config)
    }

    /// Loads `Qwen3-ASR-0.6B` onto an existing shared `VulkanContext` (e.g. co-resident with `Qwen3-1.7B`).
    pub fn load_with_context(
        ctx: Arc<VulkanContext>,
        model_path: impl AsRef<Path>,
        config: AsrConfig,
    ) -> Result<Self> {
        let start = Instant::now();
        let path_buf = model_path.as_ref().to_path_buf();
        let gguf = GgufFile::open(&path_buf)?;
        let hyperparams = gguf.qwen3_asr_hyperparams()?;
        let tokenizer = Qwen3Tokenizer::from_gguf(&gguf)?;
        let special_ids = AsrSpecialTokenIds::from_model(&hyperparams, &tokenizer);

        // Prefer baked Whisper mel filterbank & window from GGUF if present; fall back to built-in exact formula.
        let mel_extractor = if gguf.tensor_info("audio.mel_filters").is_some()
            && gguf.tensor_info("audio.mel_window").is_some()
        {
            let filters = gguf.read_tensor_f32("audio.mel_filters")?;
            let window = gguf.read_tensor_f32("audio.mel_window")?;
            MelExtractor::from_filters(&filters, &window, hyperparams.n_mels)?
        } else {
            MelExtractor::whisper_128()
        };

        let gpu_model = Qwen3AsrGpuModel::load(Arc::clone(&ctx), &gguf, config.max_seq_len)?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            ctx,
            model_path: path_buf,
            config,
            tokenizer,
            hyperparams,
            special_ids,
            mel_extractor,
            gpu_model: Some(gpu_model),
            load_ms,
        })
    }

    /// Releases all `Qwen3-ASR-0.6B` GPU weights, KV cache, and scratch buffers from Heap 0 VRAM.
    pub fn unload(&mut self) -> Result<()> {
        if self.gpu_model.is_some() {
            unsafe {
                let _ = self.ctx.device.device_wait_idle();
            }
            self.gpu_model = None;
        }
        Ok(())
    }

    /// Reloads `Qwen3-ASR-0.6B` weights & buffers into Heap 0 VRAM after `unload()`.
    pub fn reload(&mut self) -> Result<()> {
        if self.gpu_model.is_some() {
            return Ok(());
        }
        let start = Instant::now();
        let gguf = GgufFile::open(&self.model_path)?;
        let gpu_model =
            Qwen3AsrGpuModel::load(Arc::clone(&self.ctx), &gguf, self.config.max_seq_len)?;
        self.gpu_model = Some(gpu_model);
        self.load_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    pub fn is_loaded(&self) -> bool {
        self.gpu_model.is_some()
    }

    /// Exact `DEVICE_LOCAL` VRAM bytes owned by this `Qwen3-ASR-0.6B` instance (`0` when unloaded).
    pub fn model_vram_bytes(&self) -> u64 {
        self.gpu_model.as_ref().map_or(0, |m| m.owned_vram_bytes)
    }

    /// Total `DEVICE_LOCAL` VRAM bytes allocated on the underlying `VulkanContext`.
    pub fn estimated_vram_bytes(&self) -> u64 {
        self.ctx.allocated_device_local_bytes()
    }

    pub fn context(&self) -> &Arc<VulkanContext> {
        &self.ctx
    }

    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.device_info
    }

    pub fn hyperparams(&self) -> &Qwen3AsrHyperParams {
        &self.hyperparams
    }

    pub fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Transcribes a 16 kHz mono PCM Segment on the Radeon 780M GPU with Personal Vocabulary bias
    /// and an optional Stage-1 `live_stream_hint` seeding speculative token verification.
    pub fn transcribe_pcm_16k(
        &mut self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        live_stream_hint: Option<&str>,
    ) -> Result<AsrTranscription> {
        let total_start = Instant::now();

        let mel_start = Instant::now();
        let mel = self.mel_extractor.extract(pcm_16k)?;
        let mel_ms = mel_start.elapsed().as_secs_f64() * 1000.0;

        let model = self
            .gpu_model
            .as_mut()
            .ok_or(VulkanEngineError::Unloaded)?;

        let enc_start = Instant::now();
        let audio_frames = model.run_audio_encoder(&mel)?;
        let audio_encoder_ms = enc_start.elapsed().as_secs_f64() * 1000.0;

        // Keep the ChatML system context strictly Personal Vocabulary so greedy output is
        // bit-identical to standard decoding and noisy Stage-1 Live Stream text can never bias recognition.
        // Instead, use Stage-1's Live Stream tokens to seed batched WMMA speculative verification!
        let (prompt_tokens, audio_pad_start) = build_asr_prompt_tokens(
            &self.tokenizer,
            audio_frames,
            vocab,
            self.config.force_language.as_deref(),
            self.special_ids,
        )?;
        let prompt_len = prompt_tokens.len();

        let draft_source_tokens = match live_stream_hint.map(str::trim).filter(|s| !s.is_empty()) {
            Some(hint) => {
                let encoded = self.tokenizer.encode(hint, false)?;
                if encoded.is_empty() {
                    None
                } else {
                    let mut source = Vec::with_capacity(encoded.len() + 1);
                    if let Some(asr_tag) = self.special_ids.asr_text {
                        source.push(asr_tag);
                    }
                    source.extend_from_slice(&encoded);
                    Some(source)
                }
            }
            None => None,
        };

        let tokenizer = &self.tokenizer;
        let (token_ids, prefill_ms, decode_ms) = model.decode_with_spliced_audio(
            &prompt_tokens,
            audio_pad_start,
            audio_frames,
            self.config.max_new_tokens,
            draft_source_tokens.as_deref(),
            |id| tokenizer.is_stop_token(id),
        )?;

        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let raw_text = self.tokenizer.decode_with_special(&token_ids);
        let (language, text) = parse_asr_output(&raw_text, self.config.force_language.as_deref());

        let generated_tokens = token_ids.len();
        let decode_tok_per_sec = decode_tok_per_sec(generated_tokens, decode_ms);

        Ok(AsrTranscription {
            text,
            raw_text,
            language,
            token_ids,
            timings: AsrTimings {
                mel_ms,
                audio_encoder_ms,
                prefill_ms,
                decode_ms,
                total_ms,
                mel_frames: mel.n_frames,
                audio_frames,
                prompt_tokens: prompt_len,
                generated_tokens,
                decode_tok_per_sec,
            },
        })
    }

    /// Runs one native `Qwen3-ASR-0.6B` chunk-based streaming decode pass with official
    /// prefix rollback (`unfixed_chunk_num` cold-start chunks + `unfixed_token_num` rollback).
    ///
    /// `pcm_16k` is the accumulated 16 kHz mono audio for the current Segment so far.
    pub fn transcribe_chunk_step(
        &mut self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        state: &mut Qwen3ChunkStreamState,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<AsrTranscription> {
        let total_start = Instant::now();

        let mel_start = Instant::now();
        let mel = self.mel_extractor.extract(pcm_16k)?;
        let mel_ms = mel_start.elapsed().as_secs_f64() * 1000.0;

        let model = self
            .gpu_model
            .as_mut()
            .ok_or(VulkanEngineError::Unloaded)?;

        let enc_start = Instant::now();
        let audio_frames = model.run_audio_encoder(&mel)?;
        let audio_encoder_ms = enc_start.elapsed().as_secs_f64() * 1000.0;

        let (prompt_lang, prefix_tokens, rollback_tail) = {
            let (lang, prefix, tail) =
                compute_rollback_prefix(state, stream_cfg, self.config.force_language.as_deref());
            (lang.map(str::to_string), prefix.to_vec(), tail.to_vec())
        };

        let (prompt_tokens, audio_pad_start) = build_asr_prompt_tokens_with_prefix(
            &self.tokenizer,
            audio_frames,
            vocab,
            prompt_lang.as_deref(),
            &prefix_tokens,
            self.special_ids,
        )?;
        let prompt_len = prompt_tokens.len();

        let remaining_kv = model.kv_cache.max_seq_len().saturating_sub(prompt_len);
        if remaining_kv == 0 {
            return Err(VulkanEngineError::Model(format!(
                "streaming prompt ({prompt_len}) reached KV cache capacity ({})",
                model.kv_cache.max_seq_len()
            )));
        }
        let max_new_tokens = self.config.max_new_tokens.min(remaining_kv);

        // Reuse the rolled-back tail tokens as speculative draft candidates so unchanged boundary
        // tokens verify in a single batched WMMA pass instead of autoregressive steps.
        let draft_source = (rollback_tail.len() >= 2).then_some(rollback_tail.as_slice());

        let tokenizer = &self.tokenizer;
        let (new_token_ids, prefill_ms, decode_ms) = model.decode_with_spliced_audio(
            &prompt_tokens,
            audio_pad_start,
            audio_frames,
            max_new_tokens,
            draft_source,
            |id| tokenizer.is_stop_token(id),
        )?;

        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let generated_tokens = new_token_ids.len();
        let decode_tok_per_sec = decode_tok_per_sec(generated_tokens, decode_ms);

        let (language, full_text_tokens, text, raw_text) = if let Some(lang) = prompt_lang {
            let mut combined = Vec::with_capacity(prefix_tokens.len() + new_token_ids.len());
            combined.extend_from_slice(&prefix_tokens);
            // Guard against a stray leading `<asr_text>` if the model ever repeats it.
            let tail_slice = match self.special_ids.asr_text {
                Some(tag) if new_token_ids.first() == Some(&tag) => &new_token_ids[1..],
                _ => &new_token_ids[..],
            };
            combined.extend_from_slice(tail_slice);
            let decoded = self.tokenizer.decode(&combined).trim().to_string();
            let raw = format!("language {lang}<asr_text>{decoded}");
            (lang, combined, decoded, raw)
        } else {
            let raw = self.tokenizer.decode_with_special(&new_token_ids);
            let (lang, parsed_text) = parse_asr_output(&raw, None);
            let text_toks = if lang.is_empty() && parsed_text.is_empty() {
                Vec::new()
            } else if let Some(tag_id) = self.special_ids.asr_text {
                if let Some(pos) = new_token_ids.iter().position(|&id| id == tag_id) {
                    new_token_ids[pos + 1..].to_vec()
                } else {
                    self.tokenizer.encode(&parsed_text, false)?
                }
            } else {
                self.tokenizer.encode(&parsed_text, false)?
            };
            let decoded = if text_toks.is_empty() {
                parsed_text
            } else {
                self.tokenizer.decode(&text_toks).trim().to_string()
            };
            (lang, text_toks, decoded, raw)
        };

        // Advance streaming state only once real speech text or language has appeared so leading
        // silence never prematurely consumes `unfixed_chunk_num`.
        if !language.is_empty() {
            state.language = language.clone();
        }
        if !text.is_empty() || !state.text.is_empty() {
            state.text_tokens = full_text_tokens.clone();
            state.text = text.clone();
            state.chunk_id = state.chunk_id.saturating_add(1);
        }

        Ok(AsrTranscription {
            text,
            raw_text,
            language,
            token_ids: full_text_tokens,
            timings: AsrTimings {
                mel_ms,
                audio_encoder_ms,
                prefill_ms,
                decode_ms,
                total_ms,
                mel_frames: mel.n_frames,
                audio_frames,
                prompt_tokens: prompt_len,
                generated_tokens,
                decode_tok_per_sec,
            },
        })
    }

    /// Loads a 16 kHz mono WAV clip from disk and transcribes it on the Radeon 780M GPU.
    pub fn transcribe_wav(
        &mut self,
        wav_path: impl AsRef<Path>,
        vocab: &PersonalVocabulary,
        live_stream_hint: Option<&str>,
    ) -> Result<AsrTranscription> {
        let pcm = load_wav_pcm_16k(wav_path)?;
        self.transcribe_pcm_16k(&pcm, vocab, live_stream_hint)
    }
}

// ============================================================================
// Tensor Upload Helpers
// ============================================================================

/// Uploads a 4D Conv2D weight `[kW=3, kH=3, in_c, out_c]` directly as a 2D `[out_c, in_c*kH*kW]` matrix.
fn upload_conv2d_matrix(
    ctx: &Arc<VulkanContext>,
    gguf: &GgufFile,
    name: &str,
    staging: &mut GpuBuffer,
) -> Result<WeightMatrix> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| VulkanEngineError::Model(format!("missing conv2d tensor '{name}'")))?;
    if info.dims.len() != 4 {
        return Err(VulkanEngineError::Model(format!(
            "expected 4D conv2d tensor for '{name}', got dims {:?}",
            info.dims
        )));
    }
    let in_dim = (info.dims[0] * info.dims[1] * info.dims[2]) as u32;
    let out_dim = info.dims[3] as u32;
    let ggml_type = info.ggml_type;
    let total_bytes = info.byte_size;

    let buffer = ctx.upload_streamed_to_device_local(total_bytes, staging, |chunk_cap, write_fn| {
        gguf.stream_tensor_chunks(name, chunk_cap, |dst_off, chunk| write_fn(dst_off, chunk))
    })?;

    Ok(WeightMatrix {
        buffer,
        ggml_type,
        in_dim,
        out_dim,
    })
}

fn tensors_are_identical(gguf: &GgufFile, name_a: &str, name_b: &str) -> Result<bool> {
    let (Some(a), Some(b)) = (gguf.tensor_info(name_a), gguf.tensor_info(name_b)) else {
        return Ok(false);
    };
    if a.dims != b.dims || a.ggml_type != b.ggml_type || a.byte_size != b.byte_size {
        return Ok(false);
    }
    let bytes_a = gguf.read_tensor_bytes(name_a)?;
    let bytes_b = gguf.read_tensor_bytes(name_b)?;
    Ok(bytes_a == bytes_b)
}
