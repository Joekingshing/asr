pub mod audio_mel;
pub mod gguf;
pub mod kv_cache;
pub mod qwen3;
pub mod qwen3_asr;
pub mod tokenizer;
pub mod vk;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use thiserror::Error;

use crate::gguf::{GgufFile, Qwen3HyperParams};
use crate::qwen3::{ForwardTimings, Qwen3GpuModel};
use crate::tokenizer::{PersonalVocabulary, Qwen3Tokenizer};
use crate::vk::{GpuDeviceInfo, VulkanContext};
pub use qwen3_asr::{AsrConfig, AsrTimings, AsrTranscription, Qwen3AsrEngine};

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
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 2048,
            max_new_tokens: 128,
        }
    }
}

/// Output and latency breakdown of a single Revision pass.
#[derive(Debug, Clone)]
pub struct RevisionOutput {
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
/// Manages explicit VRAM lifecycle (`load` / `unload` / `reload`) so idle GPU memory can be
/// released cleanly back to `0` bytes allocated on `DEVICE_LOCAL` Heap 0.
pub struct Qwen3Engine {
    ctx: Arc<VulkanContext>,
    model_path: PathBuf,
    config: EngineConfig,
    tokenizer: Qwen3Tokenizer,
    hyperparams: Qwen3HyperParams,
    gpu_model: Option<Qwen3GpuModel>,
    load_ms: f64,
}

impl Qwen3Engine {
    /// Initializes Vulkan 1.3 (via system `vulkan-1.dll`), parses the GGUF model and tokenizer,
    /// and uploads all weights + KV cache into `DEVICE_LOCAL` VRAM (Heap 0 on Radeon 780M).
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
        let gpu_model = Qwen3GpuModel::load(Arc::clone(&ctx), &gguf, config.max_seq_len)?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            ctx,
            model_path: path_buf,
            config,
            tokenizer,
            hyperparams,
            gpu_model: Some(gpu_model),
            load_ms,
        })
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

    /// Reloads the GPU weights and KV cache from the configured GGUF path after `unload()`.
    pub fn reload(&mut self) -> Result<()> {
        if self.gpu_model.is_some() {
            return Ok(());
        }
        let start = Instant::now();
        let gguf = GgufFile::open(&self.model_path)?;
        let gpu_model = Qwen3GpuModel::load(Arc::clone(&self.ctx), &gguf, self.config.max_seq_len)?;
        self.gpu_model = Some(gpu_model);
        self.load_ms = start.elapsed().as_secs_f64() * 1000.0;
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

    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.device_info
    }

    pub fn hyperparams(&self) -> &Qwen3HyperParams {
        &self.hyperparams
    }

    pub fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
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

    /// Executes a full thinking-disabled `<raw>` Revision pass on the GPU with Personal Vocabulary.
    pub fn revise(
        &mut self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
    ) -> Result<RevisionOutput> {
        let prompt_ids = self
            .tokenizer
            .encode_revision_prompt(raw_transcript, vocab)?;
        let (token_ids, timings) = self.generate_tokens(&prompt_ids, self.config.max_new_tokens)?;
        let text = self.tokenizer.decode(&token_ids).trim().to_string();
        let is_clear = text == "[CLEAR]";
        Ok(RevisionOutput {
            text,
            is_clear,
            token_ids,
            timings,
        })
    }
}
