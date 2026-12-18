use std::sync::Arc;
use std::time::Instant;

use ash::vk;

use crate::gguf::{GgmlType, GgufFile, Qwen3HyperParams};
use crate::kv_cache::KvCache;
use crate::speculative::{
    run_speculative_greedy, SpeculativeConfig, SpeculativeStats, SpeculativeTarget,
};
use crate::tokenizer::PersonalVocabulary;
use crate::vk::memory::MemoryUsage;
use crate::vk::shaders;
use crate::vk::{ComputePipeline, GpuBuffer, VulkanContext};
use crate::{Result, VulkanEngineError};

const MAX_PREFILL_BATCH: usize = 64;
/// Maximum verification batch size (1 pending token + up to 15 drafted tokens = 16 -> 1 WMMA M-tile).
pub const MAX_VERIFY_BATCH: usize = 16;
const MATMUL_ROW_STRIDE: u32 = 32768;
const MATMUL_TILE_M: u32 = 8;

/// Push constant helper converting plain `#[repr(C)]` structs to raw bytes.
fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((val as *const T) as *const u8, std::mem::size_of::<T>())
    }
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
struct RopePush {
    n_heads: u32,
    head_dim: u32,
    start_pos: u32,
    n_tokens: u32,
    freq_base: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvStorePush {
    kv_dim: u32,
    start_pos: u32,
    n_tokens: u32,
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
struct MatvecPush {
    k: u32,
    n: u32,
    m: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WmmaPush {
    k: u32,
    n: u32,
    m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FastMatvecPush {
    k: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxBatchPush {
    vocab_size: u32,
    n_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CountPush {
    count: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    None,
    LastToken,
    AllTokens,
}

struct WeightMatrix {
    buffer: GpuBuffer,
    ggml_type: GgmlType,
    in_dim: u32,
    out_dim: u32,
}

struct LayerWeights {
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

struct Pipelines {
    embed_q6k: ComputePipeline,
    embed_q4k: ComputePipeline,
    embed_f32: ComputePipeline,
    rms_norm: ComputePipeline,
    rope_neox: ComputePipeline,
    kv_store: ComputePipeline,
    gqa_attn: ComputePipeline,
    matvec_q4k: ComputePipeline,
    matvec_q6k: ComputePipeline,
    matvec_f32: ComputePipeline,
    silu_mul: ComputePipeline,
    residual_add: ComputePipeline,
    argmax: ComputePipeline,
    argmax_batch: ComputePipeline,
    // RDNA 3 Wave32 WMMA (`VK_KHR_cooperative_matrix`) + Wave32 decode fast paths
    wmma_q4k: Option<ComputePipeline>,
    wmma_q6k: Option<ComputePipeline>,
    wmma_f32: Option<ComputePipeline>,
    fast_matvec_q4k: Option<ComputePipeline>,
    fast_matvec_q6k: Option<ComputePipeline>,
}

struct ScratchBuffers {
    x: GpuBuffer,
    x_norm: GpuBuffer,
    q: GpuBuffer,
    k: GpuBuffer,
    v: GpuBuffer,
    attn_out: GpuBuffer,
    proj: GpuBuffer,
    gate: GpuBuffer,
    up: GpuBuffer,
    ffn_act: GpuBuffer,
    /// Sized for `[MAX_VERIFY_BATCH, vocab_size]` floats so batched speculative verification runs
    /// LM head + batched argmax in one command buffer submission.
    logits: GpuBuffer,
    token_ids_dev: GpuBuffer,
    token_ids_host: GpuBuffer,
    argmax_dev: GpuBuffer,
    argmax_host: GpuBuffer,
}

#[derive(Debug, Clone)]
pub struct ForwardTimings {
    pub prompt_tokens: usize,
    pub pinned_prefix_tokens: usize,
    pub dynamic_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub system_prefill_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub decode_tok_per_sec: f64,
    pub wmma_active: bool,
    pub speculative: SpeculativeStats,
}

/// GPU-resident Qwen3 GQA Transformer weights, KV cache, pipelines, and scratch activations.
pub struct Qwen3GpuModel {
    ctx: Arc<VulkanContext>,
    hp: Qwen3HyperParams,
    pipelines: Pipelines,
    token_embd: WeightMatrix,
    output_norm: GpuBuffer,
    output_weight: Option<WeightMatrix>,
    layers: Vec<LayerWeights>,
    kv_cache: KvCache,
    scratch: ScratchBuffers,
}

impl Qwen3GpuModel {
    pub fn load(
        ctx: Arc<VulkanContext>,
        gguf: &GgufFile,
        max_seq_len: usize,
    ) -> Result<Self> {
        let hp = gguf.qwen3_hyperparams()?;
        if hp.head_dim > 128 || !hp.head_dim.is_multiple_of(2) {
            return Err(VulkanEngineError::Model(format!(
                "unsupported head_dim={} (must be even and <= 128)",
                hp.head_dim
            )));
        }

        let (wmma_q4k, wmma_q6k, wmma_f32) = if ctx.device_info.cooperative_matrix_wmma {
            (
                Some(ctx.create_compute_pipeline_wave32(
                    shaders::WMMA_Q4K_SPV,
                    3,
                    std::mem::size_of::<WmmaPush>() as u32,
                )?),
                Some(ctx.create_compute_pipeline_wave32(
                    shaders::WMMA_Q6K_SPV,
                    3,
                    std::mem::size_of::<WmmaPush>() as u32,
                )?),
                Some(ctx.create_compute_pipeline_wave32(
                    shaders::WMMA_F32_SPV,
                    3,
                    std::mem::size_of::<WmmaPush>() as u32,
                )?),
            )
        } else {
            (None, None, None)
        };

        let (fast_matvec_q4k, fast_matvec_q6k) = if ctx.device_info.supports_wave32_control {
            (
                Some(ctx.create_compute_pipeline_wave32(
                    shaders::WMMA_MATVEC_Q4K_SPV,
                    3,
                    std::mem::size_of::<FastMatvecPush>() as u32,
                )?),
                Some(ctx.create_compute_pipeline_wave32(
                    shaders::WMMA_MATVEC_Q6K_SPV,
                    3,
                    std::mem::size_of::<FastMatvecPush>() as u32,
                )?),
            )
        } else {
            (None, None)
        };

        let pipelines = Pipelines {
            embed_q6k: ctx.create_compute_pipeline(
                shaders::EMBED_Q6K_SPV,
                3,
                std::mem::size_of::<EmbedPush>() as u32,
            )?,
            embed_q4k: ctx.create_compute_pipeline(
                shaders::EMBED_Q4K_SPV,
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
            rope_neox: ctx.create_compute_pipeline(
                shaders::ROPE_NEOX_SPV,
                1,
                std::mem::size_of::<RopePush>() as u32,
            )?,
            kv_store: ctx.create_compute_pipeline(
                shaders::KV_STORE_SPV,
                4,
                std::mem::size_of::<KvStorePush>() as u32,
            )?,
            gqa_attn: ctx.create_compute_pipeline(
                shaders::GQA_ATTN_SPV,
                4,
                std::mem::size_of::<GqaAttnPush>() as u32,
            )?,
            matvec_q4k: ctx.create_compute_pipeline(
                shaders::MATVEC_Q4K_SPV,
                3,
                std::mem::size_of::<MatvecPush>() as u32,
            )?,
            matvec_q6k: ctx.create_compute_pipeline(
                shaders::MATVEC_Q6K_SPV,
                3,
                std::mem::size_of::<MatvecPush>() as u32,
            )?,
            matvec_f32: ctx.create_compute_pipeline(
                shaders::MATVEC_F32_SPV,
                3,
                std::mem::size_of::<MatvecPush>() as u32,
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
            wmma_q4k,
            wmma_q6k,
            wmma_f32,
            fast_matvec_q4k,
            fast_matvec_q6k,
        };

        let mut staging = ctx.create_staging_upload_buffer()?;

        let token_embd = upload_matrix(&ctx, gguf, "token_embd.weight", &mut staging)?;
        let output_norm = upload_f32_vector(&ctx, gguf, "output_norm.weight", &mut staging)?;
        let output_weight = if gguf.tensor_info("output.weight").is_some() {
            Some(upload_matrix(&ctx, gguf, "output.weight", &mut staging)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(hp.block_count);
        for idx in 0..hp.block_count {
            let p = |suffix: &str| format!("blk.{idx}.{suffix}");
            layers.push(LayerWeights {
                attn_norm: upload_f32_vector(&ctx, gguf, &p("attn_norm.weight"), &mut staging)?,
                attn_q: upload_matrix(&ctx, gguf, &p("attn_q.weight"), &mut staging)?,
                attn_k: upload_matrix(&ctx, gguf, &p("attn_k.weight"), &mut staging)?,
                attn_v: upload_matrix(&ctx, gguf, &p("attn_v.weight"), &mut staging)?,
                attn_q_norm: upload_f32_vector(
                    &ctx,
                    gguf,
                    &p("attn_q_norm.weight"),
                    &mut staging,
                )?,
                attn_k_norm: upload_f32_vector(
                    &ctx,
                    gguf,
                    &p("attn_k_norm.weight"),
                    &mut staging,
                )?,
                attn_output: upload_matrix(&ctx, gguf, &p("attn_output.weight"), &mut staging)?,
                ffn_norm: upload_f32_vector(&ctx, gguf, &p("ffn_norm.weight"), &mut staging)?,
                ffn_gate: upload_matrix(&ctx, gguf, &p("ffn_gate.weight"), &mut staging)?,
                ffn_up: upload_matrix(&ctx, gguf, &p("ffn_up.weight"), &mut staging)?,
                ffn_down: upload_matrix(&ctx, gguf, &p("ffn_down.weight"), &mut staging)?,
            });
        }

        // Release staging buffer now that all model weights live in DEVICE_LOCAL VRAM.
        drop(staging);

        let effective_ctx = max_seq_len.min(hp.context_length);
        let kv_cache = KvCache::new(&ctx, hp.block_count, hp.kv_dim(), effective_ctx)?;

        let q_dim = hp.q_dim();
        let kv_dim = hp.kv_dim();
        let scratch = ScratchBuffers {
            x: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * hp.embedding_length * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            x_norm: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * hp.embedding_length * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            q: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * q_dim * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            k: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * kv_dim * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            v: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * kv_dim * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            attn_out: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * q_dim * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            proj: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * hp.embedding_length * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            gate: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * hp.feed_forward_length * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            up: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * hp.feed_forward_length * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            ffn_act: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * hp.feed_forward_length * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            logits: ctx.allocate_buffer(
                (MAX_VERIFY_BATCH * hp.vocab_size * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            token_ids_dev: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * 4) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            token_ids_host: ctx.allocate_buffer(
                (MAX_PREFILL_BATCH * 4) as u64,
                MemoryUsage::HostUpload,
            )?,
            argmax_dev: ctx.allocate_buffer(
                (MAX_VERIFY_BATCH * 4).max(16) as u64,
                MemoryUsage::DeviceLocal,
            )?,
            argmax_host: ctx.allocate_buffer(
                (MAX_VERIFY_BATCH * 4).max(16) as u64,
                MemoryUsage::HostReadback,
            )?,
        };

        Ok(Self {
            ctx,
            hp,
            pipelines,
            token_embd,
            output_norm,
            output_weight,
            layers,
            kv_cache,
            scratch,
        })
    }

    pub fn hyperparams(&self) -> &Qwen3HyperParams {
        &self.hp
    }

    pub fn kv_cache(&self) -> &KvCache {
        &self.kv_cache
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCache {
        &mut self.kv_cache
    }

    pub fn is_wmma_active(&self) -> bool {
        self.pipelines.wmma_q4k.is_some()
            && self.pipelines.wmma_q6k.is_some()
            && self.pipelines.wmma_f32.is_some()
    }

    pub fn allocated_vram_bytes(&self) -> u64 {
        self.ctx.allocated_device_local_bytes()
    }

    /// Prefills the fixed system prompt + Personal Vocabulary prefix into positions
    /// `0..prefix_tokens.len()` and pins it in VRAM for 0 ms reuse across Revision calls.
    pub fn prefill_and_pin_prefix(
        &mut self,
        vocab: PersonalVocabulary,
        prefix_tokens: Vec<u32>,
    ) -> Result<f64> {
        if prefix_tokens.is_empty() {
            return Err(VulkanEngineError::Model(
                "prefix_tokens cannot be empty".into(),
            ));
        }
        if prefix_tokens.len() >= self.kv_cache.max_seq_len() {
            return Err(VulkanEngineError::Model(format!(
                "pinned prefix ({}) exceeds KV cache capacity ({})",
                prefix_tokens.len(),
                self.kv_cache.max_seq_len()
            )));
        }

        let start = Instant::now();
        self.kv_cache.clear();
        let mut offset = 0usize;
        while offset < prefix_tokens.len() {
            let chunk_end = (offset + MAX_PREFILL_BATCH).min(prefix_tokens.len());
            let _ = self.forward_batch_inner(&prefix_tokens[offset..chunk_end], OutputMode::None)?;
            offset = chunk_end;
        }
        self.kv_cache.pin_current_prefix(vocab, prefix_tokens)?;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }

    /// Runs Revision generation starting from the already-pinned KV prefix (0 ms system prefill).
    ///
    /// Rolls back the KV cache in O(1) to `pinned_prefix_len`, runs batched WMMA prefill ONLY on
    /// `dynamic_tokens`, and decodes via either prompt-lookup speculative copy-decoding
    /// (`speculative = Some(...)`) or standard single-token autoregressive decoding (`None`).
    pub fn generate_from_pinned_prefix(
        &mut self,
        dynamic_tokens: &[u32],
        source_tokens: &[u32],
        max_new_tokens: usize,
        speculative: Option<SpeculativeConfig>,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<(Vec<u32>, ForwardTimings)> {
        if dynamic_tokens.is_empty() {
            return Err(VulkanEngineError::Model(
                "dynamic_tokens cannot be empty".into(),
            ));
        }

        let total_start = Instant::now();
        let pinned_len = self.kv_cache.rollback_to_pinned()?;
        let total_prompt = pinned_len + dynamic_tokens.len();
        if total_prompt + max_new_tokens > self.kv_cache.max_seq_len() {
            return Err(VulkanEngineError::Model(format!(
                "prompt ({total_prompt}) + max_new_tokens ({max_new_tokens}) exceeds KV cache capacity ({})",
                self.kv_cache.max_seq_len()
            )));
        }

        // Prefill ONLY the dynamic suffix tokens via WMMA
        let prefill_start = Instant::now();
        let mut first_token = 0u32;
        let mut offset = 0usize;
        while offset < dynamic_tokens.len() {
            let chunk_end = (offset + MAX_PREFILL_BATCH).min(dynamic_tokens.len());
            let is_last = chunk_end == dynamic_tokens.len();
            let mode = if is_last {
                OutputMode::LastToken
            } else {
                OutputMode::None
            };
            let preds = self.forward_batch_inner(&dynamic_tokens[offset..chunk_end], mode)?;
            if is_last {
                first_token = preds[0];
            }
            offset = chunk_end;
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let decode_start = Instant::now();
        let (generated, spec_stats) = if let Some(mut spec_cfg) = speculative {
            spec_cfg.max_draft_tokens = spec_cfg
                .max_draft_tokens
                .min(MAX_VERIFY_BATCH.saturating_sub(1));
            run_speculative_greedy(
                self,
                source_tokens,
                first_token,
                max_new_tokens,
                spec_cfg,
                is_stop,
            )?
        } else {
            let mut gen = Vec::with_capacity(max_new_tokens);
            let mut next_token = first_token;
            if max_new_tokens > 0 && !is_stop(next_token) {
                gen.push(next_token);
                while gen.len() < max_new_tokens {
                    let tok = self
                        .forward_batch(&[next_token], true)?
                        .expect("decode step always computes argmax");
                    next_token = tok;
                    if is_stop(next_token) {
                        break;
                    }
                    gen.push(next_token);
                }
            }
            (gen, SpeculativeStats::default())
        };
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        let generated_tokens = generated.len();
        let decode_steps = generated_tokens.saturating_sub(1);
        let decode_tok_per_sec = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else if generated_tokens > 0 && decode_ms > 0.0 {
            (generated_tokens as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok((
            generated,
            ForwardTimings {
                prompt_tokens: total_prompt,
                pinned_prefix_tokens: pinned_len,
                dynamic_prompt_tokens: dynamic_tokens.len(),
                generated_tokens,
                system_prefill_ms: 0.0,
                prefill_ms,
                decode_ms,
                total_ms,
                decode_tok_per_sec,
                wmma_active: self.is_wmma_active(),
                speculative: spec_stats,
            },
        ))
    }

    /// Runs full prefill + greedy autoregressive decoding on GPU from position 0, stopping on
    /// `is_stop(token)` or once `max_new_tokens` have been generated.
    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<(Vec<u32>, ForwardTimings)> {
        if prompt_tokens.is_empty() {
            return Err(VulkanEngineError::Model(
                "prompt_tokens cannot be empty".into(),
            ));
        }
        if prompt_tokens.len() + max_new_tokens > self.kv_cache.max_seq_len() {
            return Err(VulkanEngineError::Model(format!(
                "prompt ({}) + max_new_tokens ({}) exceeds KV cache capacity ({})",
                prompt_tokens.len(),
                max_new_tokens,
                self.kv_cache.max_seq_len()
            )));
        }

        let total_start = Instant::now();
        self.kv_cache.clear();

        let prefill_start = Instant::now();
        let mut next_token = 0u32;
        let total_prompt = prompt_tokens.len();
        let mut offset = 0usize;
        while offset < total_prompt {
            let chunk_end = (offset + MAX_PREFILL_BATCH).min(total_prompt);
            let is_last = chunk_end == total_prompt;
            let chunk = &prompt_tokens[offset..chunk_end];
            if let Some(tok) = self.forward_batch(chunk, is_last)? {
                next_token = tok;
            }
            offset = chunk_end;
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let decode_start = Instant::now();
        if max_new_tokens > 0 && !is_stop(next_token) {
            generated.push(next_token);
            while generated.len() < max_new_tokens {
                let tok = self
                    .forward_batch(&[next_token], true)?
                    .expect("decode step always computes argmax");
                next_token = tok;
                if is_stop(next_token) {
                    break;
                }
                generated.push(next_token);
            }
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        let generated_tokens = generated.len();
        let decode_steps = generated_tokens.saturating_sub(1);
        let decode_tok_per_sec = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else if generated_tokens > 0 && decode_ms > 0.0 {
            (generated_tokens as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok((
            generated,
            ForwardTimings {
                prompt_tokens: total_prompt,
                pinned_prefix_tokens: 0,
                dynamic_prompt_tokens: total_prompt,
                generated_tokens,
                system_prefill_ms: 0.0,
                prefill_ms,
                decode_ms,
                total_ms,
                decode_tok_per_sec,
                wmma_active: self.is_wmma_active(),
                speculative: SpeculativeStats::default(),
            },
        ))
    }

    /// Runs a forward pass for `tokens.len() <= MAX_PREFILL_BATCH` tokens in ONE command buffer.
    /// When `compute_next_token` is true, computes final RMSNorm + tied/untied LM head + argmax
    /// on the last token of the batch and returns its greedy token ID.
    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        compute_next_token: bool,
    ) -> Result<Option<u32>> {
        let mode = if compute_next_token {
            OutputMode::LastToken
        } else {
            OutputMode::None
        };
        let preds = self.forward_batch_inner(tokens, mode)?;
        Ok(preds.first().copied())
    }

    /// Runs a batched causal forward pass (`1..=MAX_VERIFY_BATCH`) and returns the greedy argmax
    /// token predicted at EVERY position `0..tokens.len()` in ONE Vulkan command-buffer submission.
    pub fn forward_batch_all_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_BATCH {
            return Err(VulkanEngineError::Model(format!(
                "invalid verify batch size {} (must be 1..={MAX_VERIFY_BATCH})",
                tokens.len()
            )));
        }
        self.forward_batch_inner(tokens, OutputMode::AllTokens)
    }

    fn forward_batch_inner(&mut self, tokens: &[u32], output_mode: OutputMode) -> Result<Vec<u32>> {
        let m = tokens.len();
        if m == 0 || m > MAX_PREFILL_BATCH {
            return Err(VulkanEngineError::Model(format!(
                "invalid batch size {m} (must be 1..={MAX_PREFILL_BATCH})"
            )));
        }
        if output_mode == OutputMode::AllTokens && m > MAX_VERIFY_BATCH {
            return Err(VulkanEngineError::Model(format!(
                "AllTokens batch size {m} exceeds MAX_VERIFY_BATCH ({MAX_VERIFY_BATCH})"
            )));
        }
        for &t in tokens {
            if (t as usize) >= self.hp.vocab_size {
                return Err(VulkanEngineError::Model(format!(
                    "token id {t} out of vocab range {}",
                    self.hp.vocab_size
                )));
            }
        }

        let start_pos = self.kv_cache.advance(m)?;

        let mut raw_ids = [0u8; MAX_PREFILL_BATCH * 4];
        for (idx, &t) in tokens.iter().enumerate() {
            raw_ids[idx * 4..(idx + 1) * 4].copy_from_slice(&t.to_le_bytes());
        }
        self.scratch.token_ids_host.write_bytes(0, &raw_ids[..m * 4])?;

        let cmd = self.ctx.begin_commands()?;

        // 1. Copy token IDs into DEVICE_LOCAL buffer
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

        // 2. Token embedding lookup -> scratch.x [m, n_embd]
        self.cmd_embed(cmd, m as u32)?;
        self.ctx.cmd_compute_barrier(cmd);

        let n_embd = self.hp.embedding_length as u32;
        let n_heads = self.hp.head_count as u32;
        let n_kv_heads = self.hp.head_count_kv as u32;
        let head_dim = self.hp.head_dim as u32;
        let kv_dim = self.hp.kv_dim() as u32;
        let n_ffn = self.hp.feed_forward_length as u32;
        let eps = self.hp.rms_norm_eps;
        let freq_base = self.hp.rope_freq_base;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let m_u32 = m as u32;

        // 3. All Transformer layers
        for layer_idx in 0..self.layers.len() {
            let layer = &self.layers[layer_idx];
            let kv = self.kv_cache.layer(layer_idx);

            // Pre-attention RMSNorm: x -> x_norm
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rms_norm,
                &[&self.scratch.x, &layer.attn_norm, &self.scratch.x_norm],
                as_bytes(&RmsNormPush {
                    dim: n_embd,
                    n_rows: m_u32,
                    src_row_offset: 0,
                    eps,
                }),
                (m_u32, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Q, K, V projections (independent, share x_norm -> WMMA when m >= 2, Wave32 matvec when m == 1)
            self.cmd_matmul(cmd, &self.scratch.x_norm, &layer.attn_q, &self.scratch.q, m_u32)?;
            self.cmd_matmul(cmd, &self.scratch.x_norm, &layer.attn_k, &self.scratch.k, m_u32)?;
            self.cmd_matmul(cmd, &self.scratch.x_norm, &layer.attn_v, &self.scratch.v, m_u32)?;
            self.ctx.cmd_compute_barrier(cmd);

            // Per-head Q/K RMSNorm BEFORE RoPE (in-place on q and k)
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rms_norm,
                &[&self.scratch.q, &layer.attn_q_norm, &self.scratch.q],
                as_bytes(&RmsNormPush {
                    dim: head_dim,
                    n_rows: m_u32 * n_heads,
                    src_row_offset: 0,
                    eps,
                }),
                (m_u32 * n_heads, 1, 1),
            );
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rms_norm,
                &[&self.scratch.k, &layer.attn_k_norm, &self.scratch.k],
                as_bytes(&RmsNormPush {
                    dim: head_dim,
                    n_rows: m_u32 * n_kv_heads,
                    src_row_offset: 0,
                    eps,
                }),
                (m_u32 * n_kv_heads, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // NeoX half-split RoPE on Q and K
            let half_dim = head_dim / 2;
            let rope_gx = div_ceil(half_dim, 64);
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rope_neox,
                &[&self.scratch.q],
                as_bytes(&RopePush {
                    n_heads,
                    head_dim,
                    start_pos: start_pos as u32,
                    n_tokens: m_u32,
                    freq_base,
                }),
                (rope_gx, n_heads, m_u32),
            );
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rope_neox,
                &[&self.scratch.k],
                as_bytes(&RopePush {
                    n_heads: n_kv_heads,
                    head_dim,
                    start_pos: start_pos as u32,
                    n_tokens: m_u32,
                    freq_base,
                }),
                (rope_gx, n_kv_heads, m_u32),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Store K and V into layer FP16-packed KV cache
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.kv_store,
                &[&self.scratch.k, &self.scratch.v, &kv.k, &kv.v],
                as_bytes(&KvStorePush {
                    kv_dim,
                    start_pos: start_pos as u32,
                    n_tokens: m_u32,
                }),
                (div_ceil(kv_dim / 2, 256), m_u32, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Causal GQA Attention -> scratch.attn_out
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.gqa_attn,
                &[&self.scratch.q, &kv.k, &kv.v, &self.scratch.attn_out],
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
            self.ctx.cmd_compute_barrier(cmd);

            // Attention output projection -> scratch.proj
            self.cmd_matmul(
                cmd,
                &self.scratch.attn_out,
                &layer.attn_output,
                &self.scratch.proj,
                m_u32,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Residual add: x += proj
            let embd_count = m_u32 * n_embd;
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.residual_add,
                &[&self.scratch.x, &self.scratch.proj],
                as_bytes(&CountPush { count: embd_count }),
                (div_ceil(embd_count, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // Pre-FFN RMSNorm: x -> x_norm
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.rms_norm,
                &[&self.scratch.x, &layer.ffn_norm, &self.scratch.x_norm],
                as_bytes(&RmsNormPush {
                    dim: n_embd,
                    n_rows: m_u32,
                    src_row_offset: 0,
                    eps,
                }),
                (m_u32, 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // SwiGLU gate and up projections (independent, share x_norm)
            self.cmd_matmul(
                cmd,
                &self.scratch.x_norm,
                &layer.ffn_gate,
                &self.scratch.gate,
                m_u32,
            )?;
            self.cmd_matmul(
                cmd,
                &self.scratch.x_norm,
                &layer.ffn_up,
                &self.scratch.up,
                m_u32,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // SiLU(gate) * up -> ffn_act
            let ffn_count = m_u32 * n_ffn;
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.silu_mul,
                &[&self.scratch.gate, &self.scratch.up, &self.scratch.ffn_act],
                as_bytes(&CountPush { count: ffn_count }),
                (div_ceil(ffn_count, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);

            // FFN down projection -> scratch.proj
            self.cmd_matmul(
                cmd,
                &self.scratch.ffn_act,
                &layer.ffn_down,
                &self.scratch.proj,
                m_u32,
            )?;
            self.ctx.cmd_compute_barrier(cmd);

            // Residual add: x += proj
            self.ctx.cmd_dispatch(
                cmd,
                &self.pipelines.residual_add,
                &[&self.scratch.x, &self.scratch.proj],
                as_bytes(&CountPush { count: embd_count }),
                (div_ceil(embd_count, 256), 1, 1),
            );
            self.ctx.cmd_compute_barrier(cmd);
        }

        // 4. Final RMSNorm + Tied/Untied LM Head + Argmax
        let out_count: usize = match output_mode {
            OutputMode::None => 0,
            OutputMode::LastToken => {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.rms_norm,
                    &[&self.scratch.x, &self.output_norm, &self.scratch.x_norm],
                    as_bytes(&RmsNormPush {
                        dim: n_embd,
                        n_rows: 1,
                        src_row_offset: m_u32 - 1,
                        eps,
                    }),
                    (1, 1, 1),
                );
                self.ctx.cmd_compute_barrier(cmd);

                let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                self.cmd_matmul(cmd, &self.scratch.x_norm, lm_head, &self.scratch.logits, 1)?;
                self.ctx.cmd_compute_barrier(cmd);

                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.argmax,
                    &[&self.scratch.logits, &self.scratch.argmax_dev],
                    as_bytes(&CountPush {
                        count: self.hp.vocab_size as u32,
                    }),
                    (1, 1, 1),
                );
                self.ctx.cmd_compute_to_transfer_barrier(cmd);

                let copy_argmax = [vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: 4,
                }];
                unsafe {
                    self.ctx.device.cmd_copy_buffer(
                        cmd,
                        self.scratch.argmax_dev.buffer,
                        self.scratch.argmax_host.buffer,
                        &copy_argmax,
                    );
                }
                1
            }
            OutputMode::AllTokens => {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.rms_norm,
                    &[&self.scratch.x, &self.output_norm, &self.scratch.x_norm],
                    as_bytes(&RmsNormPush {
                        dim: n_embd,
                        n_rows: m_u32,
                        src_row_offset: 0,
                        eps,
                    }),
                    (m_u32, 1, 1),
                );
                self.ctx.cmd_compute_barrier(cmd);

                let lm_head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                self.cmd_matmul(
                    cmd,
                    &self.scratch.x_norm,
                    lm_head,
                    &self.scratch.logits,
                    m_u32,
                )?;
                self.ctx.cmd_compute_barrier(cmd);

                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.argmax_batch,
                    &[&self.scratch.logits, &self.scratch.argmax_dev],
                    as_bytes(&ArgmaxBatchPush {
                        vocab_size: self.hp.vocab_size as u32,
                        n_rows: m_u32,
                    }),
                    (m_u32, 1, 1),
                );
                self.ctx.cmd_compute_to_transfer_barrier(cmd);

                let copy_argmax = [vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (m * 4) as u64,
                }];
                unsafe {
                    self.ctx.device.cmd_copy_buffer(
                        cmd,
                        self.scratch.argmax_dev.buffer,
                        self.scratch.argmax_host.buffer,
                        &copy_argmax,
                    );
                }
                m
            }
        };

        self.ctx.submit_and_wait(cmd)?;

        let mut preds = Vec::with_capacity(out_count);
        for i in 0..out_count {
            preds.push(self.scratch.argmax_host.read_u32_at(i)?);
        }
        Ok(preds)
    }

    fn cmd_embed(&self, cmd: vk::CommandBuffer, n_tokens: u32) -> Result<()> {
        let n_embd = self.hp.embedding_length as u32;
        let push = EmbedPush { n_embd, n_tokens };
        match self.token_embd.ggml_type {
            GgmlType::Q6K => {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.embed_q6k,
                    &[
                        &self.scratch.token_ids_dev,
                        &self.token_embd.buffer,
                        &self.scratch.x,
                    ],
                    as_bytes(&push),
                    (n_embd / 256, n_tokens, 1),
                );
                Ok(())
            }
            GgmlType::Q4K => {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.embed_q4k,
                    &[
                        &self.scratch.token_ids_dev,
                        &self.token_embd.buffer,
                        &self.scratch.x,
                    ],
                    as_bytes(&push),
                    (n_embd / 256, n_tokens, 1),
                );
                Ok(())
            }
            GgmlType::F32 => {
                self.ctx.cmd_dispatch(
                    cmd,
                    &self.pipelines.embed_f32,
                    &[
                        &self.scratch.token_ids_dev,
                        &self.token_embd.buffer,
                        &self.scratch.x,
                    ],
                    as_bytes(&push),
                    (div_ceil(n_embd, 256), n_tokens, 1),
                );
                Ok(())
            }
            other => Err(VulkanEngineError::Model(format!(
                "unsupported token_embd quantization type: {other:?}"
            ))),
        }
    }

    fn cmd_matmul(
        &self,
        cmd: vk::CommandBuffer,
        x: &GpuBuffer,
        w: &WeightMatrix,
        y: &GpuBuffer,
        m: u32,
    ) -> Result<()> {
        // 1. Batched prefill & speculative verification (m >= 2): RDNA 3 Wave32 WMMA 16x16x16
        if m >= 2 {
            let wmma_pipe = match w.ggml_type {
                GgmlType::Q4K if w.in_dim.is_multiple_of(256) => self.pipelines.wmma_q4k.as_ref(),
                GgmlType::Q6K if w.in_dim.is_multiple_of(256) => self.pipelines.wmma_q6k.as_ref(),
                GgmlType::F32 if w.in_dim.is_multiple_of(4) => self.pipelines.wmma_f32.as_ref(),
                _ => None,
            };
            if let Some(pipeline) = wmma_pipe {
                let gx = div_ceil(w.out_dim, 32);
                let gy = div_ceil(m, 32);
                let push = WmmaPush {
                    k: w.in_dim,
                    n: w.out_dim,
                    m,
                };
                self.ctx
                    .cmd_dispatch(cmd, pipeline, &[x, &w.buffer, y], as_bytes(&push), (gx, gy, 1));
                return Ok(());
            }
        }

        // 2. Single-token decode fast path (m == 1): Wave32 4-row-per-WG coalesced matvec
        if m == 1 && w.in_dim.is_multiple_of(256) {
            let fast_pipe = match w.ggml_type {
                GgmlType::Q4K => self.pipelines.fast_matvec_q4k.as_ref(),
                GgmlType::Q6K => self.pipelines.fast_matvec_q6k.as_ref(),
                _ => None,
            };
            if let Some(pipeline) = fast_pipe {
                let gx = div_ceil(w.out_dim, 4);
                let push = FastMatvecPush {
                    k: w.in_dim,
                    n: w.out_dim,
                };
                self.ctx
                    .cmd_dispatch(cmd, pipeline, &[x, &w.buffer, y], as_bytes(&push), (gx, 1, 1));
                return Ok(());
            }
        }

        // 3. Generic fallback (non-WMMA / non-Wave32 GPUs or F32 single-token)
        let pipeline = match w.ggml_type {
            GgmlType::Q4K => &self.pipelines.matvec_q4k,
            GgmlType::Q6K => &self.pipelines.matvec_q6k,
            GgmlType::F32 => &self.pipelines.matvec_f32,
            other => {
                return Err(VulkanEngineError::Model(format!(
                    "unsupported matmul weight type: {other:?}"
                )))
            }
        };

        let gx = w.out_dim.min(MATMUL_ROW_STRIDE);
        let gy = div_ceil(w.out_dim, MATMUL_ROW_STRIDE);
        let gz = div_ceil(m, MATMUL_TILE_M);
        let push = MatvecPush {
            k: w.in_dim,
            n: w.out_dim,
            m,
            row_stride: MATMUL_ROW_STRIDE,
        };
        self.ctx
            .cmd_dispatch(cmd, pipeline, &[x, &w.buffer, y], as_bytes(&push), (gx, gy, gz));
        Ok(())
    }
}

impl SpeculativeTarget for Qwen3GpuModel {
    type Error = VulkanEngineError;

    fn kv_seq_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        self.forward_batch_all_argmax(tokens)
    }

    fn rollback_kv(&mut self, new_len: usize) -> Result<()> {
        self.kv_cache.truncate(new_len)
    }
}

fn upload_f32_vector(
    ctx: &Arc<VulkanContext>,
    gguf: &GgufFile,
    name: &str,
    staging: &mut GpuBuffer,
) -> Result<GpuBuffer> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| VulkanEngineError::Model(format!("missing tensor '{name}'")))?;
    if info.ggml_type != GgmlType::F32 {
        return Err(VulkanEngineError::Model(format!(
            "expected F32 tensor for '{name}', got {:?}",
            info.ggml_type
        )));
    }
    let bytes = gguf.read_tensor_bytes(name)?;
    ctx.upload_bytes_to_device_local(&bytes, staging)
}

fn upload_matrix(
    ctx: &Arc<VulkanContext>,
    gguf: &GgufFile,
    name: &str,
    staging: &mut GpuBuffer,
) -> Result<WeightMatrix> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| VulkanEngineError::Model(format!("missing tensor '{name}'")))?;
    if info.dims.len() != 2 {
        return Err(VulkanEngineError::Model(format!(
            "expected 2D matrix tensor for '{name}', got dims {:?}",
            info.dims
        )));
    }
    let in_dim = info.dims[0] as u32;
    let out_dim = info.dims[1] as u32;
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

#[inline]
fn div_ceil(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}
