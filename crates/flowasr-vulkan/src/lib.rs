pub mod audio_mel;
pub mod backend;
pub mod gguf;
pub(crate) mod gpu_common;
pub mod kv_cache;
pub mod qwen3;
pub mod qwen3_asr;
pub mod speculative;
pub mod tokenizer;
pub mod vk;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use flowasr_core::domain::{PersonalVocabulary, RevisionOutput as CoreRevisionOutput};
use flowasr_core::text::parse_revision_sentinel;
use thiserror::Error;

use crate::gguf::{GgufFile, Qwen3HyperParams};
use crate::qwen3::{ForwardTimings, Qwen3GpuModel};
use crate::speculative::SpeculativeConfig;
use crate::tokenizer::{Qwen3Tokenizer, REVISION_PROMPT_SUFFIX};
use crate::vk::{GpuDeviceInfo, VulkanContext};
pub use backend::{AsrModelVariant, GpuPipelineTelemetry, VulkanGpuBackend, VulkanGpuConfig};
pub use qwen3_asr::{
    compute_rollback_prefix, AsrConfig, AsrTimings, AsrTranscription, Qwen3AsrEngine,
    Qwen3ChunkStreamConfig, Qwen3ChunkStreamState,
};

#[derive(Debug, Error)]
pub enum VulkanEngineError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF file: {0}")]
    Gguf(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("Vulkan error: {0}")]
    Vulkan(String),
    #[error("model error: {0}")]
    Model(String),
    #[error("GPU model is currently unloaded")]
    Unloaded,
}

pub type Result<T> = std::result::Result<T, VulkanEngineError>;

/// Configuration for loading and running `Qwen3Engine` on the Radeon 780M Vulkan 1.3 GPU.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Maximum context length allocated for the GPU KV cache (default: 2048).
    pub max_seq_len: usize,
    /// Maximum number of generated tokens per Revision pass (default: 128).
    pub max_new_tokens: usize,
    /// Initial Personal Vocabulary whose static system-prompt prefix KV cache is pre-computed and
    /// pinned in VRAM on `load()` (and `reload()`). Defaults to `Some(PersonalVocabulary::default())`.
    pub initial_vocab: Option<PersonalVocabulary>,
    /// Whether the Stage-3 Revision prompt permits newline-separated list output (`Shift+Enter`).
    /// Defaults to `false` (strict single-line safety).
    pub shift_enter_newlines: bool,
    /// Enables prompt-lookup speculative copy-decoding during `revise()` (default: true).
    pub speculative_decoding: bool,
    /// Parameters for prompt-lookup speculative copy-decoding (default: max 15 drafts -> batch <= 16).
    pub speculative_config: SpeculativeConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 2048,
            max_new_tokens: 128,
            initial_vocab: Some(PersonalVocabulary::default()),
            shift_enter_newlines: false,
            speculative_decoding: true,
            speculative_config: SpeculativeConfig::default(),
        }
    }
}

/// Telemetry returned by [`Qwen3Engine::warm_system_prompt`].
#[derive(Debug, Clone)]
pub struct WarmPrefixReport {
    /// True when the exact Personal Vocabulary prefix was already pinned in VRAM (0 ms reuse).
    pub reused: bool,
    /// Number of static system prompt + `<raw>` prefix tokens pinned in VRAM.
    pub prefix_tokens: usize,
    /// Milliseconds spent prefilling the pinned prefix (`0.0` when `reused == true`).
    pub prefill_ms: f64,
    /// True when RDNA 3 `VK_KHR_cooperative_matrix` (WMMA) compute shaders are active.
    pub wmma_active: bool,
}

/// Output and latency breakdown of a single GPU Revision pass.
#[derive(Debug, Clone)]
pub struct VulkanRevisionResult {
    /// Final revised text (trimmed). Equals `"[CLEAR]"` when the speaker requested full cancellation.
    pub text: String,
    /// True if the Revision engine returned the `[CLEAR]` full-cancellation sentinel.
    pub is_clear: bool,
    /// Raw generated token IDs (excluding the terminating stop token).
    pub token_ids: Vec<u32>,
    /// Detailed GPU timing measurements.
    pub timings: ForwardTimings,
}

/// Pure-Rust Vulkan 1.3 Qwen3 GPU inference engine for FlowASR Stage-3 Revision.
///
/// Manages explicit VRAM lifecycle (`load` / `unload` / `reload`), startup pinning of the
/// fixed system-prompt + Personal Vocabulary KV cache (`warm_system_prompt`), RDNA 3 WMMA
/// batched prefill/verification, and bit-identical prompt-lookup speculative copy-decoding.
pub struct Qwen3Engine {
    ctx: Arc<VulkanContext>,
    model_path: PathBuf,
    config: EngineConfig,
    tokenizer: Qwen3Tokenizer,
    cached_suffix_ids: Vec<u32>,
    pinned_prefix_hint: Option<(PersonalVocabulary, bool)>,
    hyperparams: Qwen3HyperParams,
    gpu_model: Option<Qwen3GpuModel>,
    load_ms: f64,
    startup_warm_ms: f64,
}

impl Qwen3Engine {
    /// Initializes Vulkan 1.3 (via system `vulkan-1.dll`), parses the GGUF model and tokenizer,
    /// uploads all weights + KV cache into `DEVICE_LOCAL` VRAM (Heap 0 on Radeon 780M), and
    /// pre-computes + pins the initial system-prompt + Personal Vocabulary prefix KV cache if
    /// configured via `config.initial_vocab`.
    pub fn load(model_path: impl AsRef<Path>, config: EngineConfig) -> Result<Self> {
        let ctx = VulkanContext::new()?;
        Self::load_with_context(ctx, model_path, config)
    }

    /// Loads `Qwen3Engine` onto an existing shared `VulkanContext` (e.g. co-resident with `Qwen3AsrEngine`).
    pub fn load_with_context(
        ctx: Arc<VulkanContext>,
        model_path: impl AsRef<Path>,
        config: EngineConfig,
    ) -> Result<Self> {
        let start = Instant::now();
        let path_buf = model_path.as_ref().to_path_buf();
        let gguf = GgufFile::open(&path_buf)?;
        let hyperparams = gguf.qwen3_hyperparams()?;
        let tokenizer = Qwen3Tokenizer::from_gguf(&gguf)?;
        let cached_suffix_ids = tokenizer.encode(REVISION_PROMPT_SUFFIX, true)?;
        let gpu_model = Qwen3GpuModel::load(Arc::clone(&ctx), &gguf, config.max_seq_len)?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.0;

        let initial_shift_enter = config.shift_enter_newlines;
        let initial_vocab = config.initial_vocab.clone();
        let mut engine = Self {
            ctx,
            model_path: path_buf,
            config,
            tokenizer,
            cached_suffix_ids,
            pinned_prefix_hint: initial_vocab
                .as_ref()
                .map(|v| (v.clone(), initial_shift_enter)),
            hyperparams,
            gpu_model: Some(gpu_model),
            load_ms,
            startup_warm_ms: 0.0,
        };

        if let Some(vocab) = initial_vocab {
            let report = engine.warm_system_prompt(&vocab, initial_shift_enter)?;
            engine.startup_warm_ms = report.prefill_ms;
        }

        Ok(engine)
    }

    pub fn context(&self) -> &Arc<VulkanContext> {
        &self.ctx
    }

    /// Releases all GPU weight, KV cache, and scratch buffers from `DEVICE_LOCAL` VRAM.
    /// After `unload()`, `estimated_vram_bytes()` returns `0`.
    pub fn unload(&mut self) -> Result<()> {
        if self.gpu_model.is_some() {
            unsafe {
                let _ = self.ctx.device.device_wait_idle();
            }
            self.gpu_model = None;
        }
        Ok(())
    }

    /// Reloads the GPU weights and KV cache from the configured GGUF path after `unload()`,
    /// re-pinning the last warmed `(PersonalVocabulary, shift_enter_newlines)` prefix if active.
    pub fn reload(&mut self) -> Result<()> {
        if self.gpu_model.is_some() {
            return Ok(());
        }
        let start = Instant::now();
        let gguf = GgufFile::open(&self.model_path)?;
        let gpu_model = Qwen3GpuModel::load(Arc::clone(&self.ctx), &gguf, self.config.max_seq_len)?;
        self.gpu_model = Some(gpu_model);
        self.load_ms = start.elapsed().as_secs_f64() * 1000.0;

        if let Some((vocab, shift_enter)) = self.pinned_prefix_hint.clone() {
            let report = self.warm_system_prompt(&vocab, shift_enter)?;
            self.startup_warm_ms = report.prefill_ms;
        }
        Ok(())
    }

    pub fn is_loaded(&self) -> bool {
        self.gpu_model.is_some()
    }

    /// Exact number of bytes currently allocated on `DEVICE_LOCAL` VRAM (`0` when unloaded).
    pub fn estimated_vram_bytes(&self) -> u64 {
        self.ctx.allocated_device_local_bytes()
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub fn startup_warm_ms(&self) -> f64 {
        self.startup_warm_ms
    }

    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.device_info
    }

    pub fn hyperparams(&self) -> &Qwen3HyperParams {
        &self.hyperparams
    }

    pub fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Returns true when RDNA 3 `VK_KHR_cooperative_matrix` (WMMA) compute shaders are active.
    pub fn is_wmma_active(&self) -> bool {
        self.gpu_model
            .as_ref()
            .is_some_and(Qwen3GpuModel::is_wmma_active)
    }

    /// Returns true if the GPU KV cache currently holds a pinned system-prompt prefix for `(vocab, shift_enter_newlines)`.
    pub fn is_prefix_pinned_for(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> bool {
        self.gpu_model
            .as_ref()
            .is_some_and(|m| m.kv_cache().matches_pinned_prefix(vocab, shift_enter_newlines))
    }

    /// Number of static prefix tokens currently pinned in GPU KV cache (`0` if unpinned/unloaded).
    pub fn pinned_prefix_tokens(&self) -> usize {
        self.gpu_model
            .as_ref()
            .map_or(0, |m| m.kv_cache().pinned_prefix_len())
    }

    /// Pre-computes and pins the fixed system prompt + Personal Vocabulary prefix KV cache in VRAM.
    ///
    /// When the exact `(vocab, shift_enter_newlines)` is already pinned, returns immediately in `0.0 ms` (`reused = true`).
    /// When either changes (or no prefix is pinned), invalidates the old prefix and pre-computes
    /// the new prefix once via batched WMMA prefill.
    pub fn warm_system_prompt(
        &mut self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<WarmPrefixReport> {
        let model = self
            .gpu_model
            .as_mut()
            .ok_or(VulkanEngineError::Unloaded)?;
        let wmma_active = model.is_wmma_active();

        if model
            .kv_cache()
            .matches_pinned_prefix(vocab, shift_enter_newlines)
        {
            return Ok(WarmPrefixReport {
                reused: true,
                prefix_tokens: model.kv_cache().pinned_prefix_len(),
                prefill_ms: 0.0,
                wmma_active,
            });
        }

        let prefix_ids = self
            .tokenizer
            .encode_revision_prefix(vocab, shift_enter_newlines)?;
        let prefix_tokens = prefix_ids.len();
        let prefill_ms =
            model.prefill_and_pin_prefix(vocab.clone(), shift_enter_newlines, prefix_ids)?;
        self.pinned_prefix_hint = Some((vocab.clone(), shift_enter_newlines));

        Ok(WarmPrefixReport {
            reused: false,
            prefix_tokens,
            prefill_ms,
            wmma_active,
        })
    }

    /// Runs greedy text generation from a formatted prompt string (parsing Qwen3 special tokens).
    pub fn generate_text(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<(String, Vec<u32>, ForwardTimings)> {
        let prompt_ids = self.tokenizer.encode(prompt, true)?;
        let (gen_ids, timings) = self.generate_tokens(&prompt_ids, max_new_tokens)?;
        let text = self.tokenizer.decode(&gen_ids);
        Ok((text, gen_ids, timings))
    }

    /// Runs greedy token generation directly from pre-encoded token IDs.
    pub fn generate_tokens(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<(Vec<u32>, ForwardTimings)> {
        let model = self
            .gpu_model
            .as_mut()
            .ok_or(VulkanEngineError::Unloaded)?;
        let tokenizer = &self.tokenizer;
        model.generate_greedy(prompt_ids, max_new_tokens, |id| {
            tokenizer.is_stop_token(id)
        })
    }

    /// Executes a thinking-disabled `<raw>` Revision pass on the GPU using the pinned system-prompt
    /// and Personal Vocabulary KV cache, WMMA prefill, and (when enabled in `EngineConfig`)
    /// bit-identical prompt-lookup speculative copy-decoding.
    pub fn revise(
        &mut self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<VulkanRevisionResult> {
        self.revise_with_speculative(
            raw_transcript,
            vocab,
            shift_enter_newlines,
            self.config.speculative_decoding,
        )
    }

    /// Executes a Revision pass with speculative decoding explicitly disabled (standard
    /// non-speculative GPU decode, still reusing the pinned KV prefix + WMMA prefill).
    pub fn revise_standard(
        &mut self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<VulkanRevisionResult> {
        self.revise_with_speculative(raw_transcript, vocab, shift_enter_newlines, false)
    }

    /// Executes a Revision pass with explicit control over speculative copy-decoding.
    pub fn revise_with_speculative(
        &mut self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
        use_speculative: bool,
    ) -> Result<VulkanRevisionResult> {
        let warm = self.warm_system_prompt(vocab, shift_enter_newlines)?;
        let transcript_ids = self.tokenizer.encode(raw_transcript, false)?;
        let mut dynamic_ids =
            Vec::with_capacity(transcript_ids.len() + self.cached_suffix_ids.len());
        dynamic_ids.extend_from_slice(&transcript_ids);
        dynamic_ids.extend_from_slice(&self.cached_suffix_ids);

        let speculative = if use_speculative {
            Some(self.config.speculative_config.clone())
        } else {
            None
        };

        let model = self
            .gpu_model
            .as_mut()
            .ok_or(VulkanEngineError::Unloaded)?;
        let tokenizer = &self.tokenizer;
        let (token_ids, mut timings) = model.generate_from_pinned_prefix(
            &dynamic_ids,
            &transcript_ids,
            self.config.max_new_tokens,
            speculative,
            |id| tokenizer.is_stop_token(id),
        )?;

        if !warm.reused {
            timings.system_prefill_ms = warm.prefill_ms;
            timings.total_ms += warm.prefill_ms;
        }

        let decoded = self.tokenizer.decode(&token_ids);
        let (text, is_clear) = match parse_revision_sentinel(&decoded) {
            CoreRevisionOutput::Clear => ("[CLEAR]".to_string(), true),
            CoreRevisionOutput::Text(t) => (t, false),
        };
        Ok(VulkanRevisionResult {
            text,
            is_clear,
            token_ids,
            timings,
        })
    }
}
