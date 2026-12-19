//! Production Radeon 780M Vulkan 1.3 GPU backend implementing `flowasr-core`'s
//! `SecondPassAsr`, `RevisionEngine`, and `GpuLifecycle` traits with a single shared
//! `VulkanContext` keeping `Qwen3-ASR-0.6B` and `Qwen3-1.7B` co-resident inside Heap 0.

use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use flowasr_core::domain::{PersonalVocabulary, RevisionOutput};
use flowasr_core::traits::{GpuLifecycle, InferenceError, RevisionEngine, SecondPassAsr};

use crate::qwen3::ForwardTimings;
use crate::qwen3_asr::{
    AsrConfig, AsrTimings, AsrTranscription, Qwen3AsrEngine, Qwen3ChunkStreamConfig,
    Qwen3ChunkStreamState,
};
use crate::vk::VulkanContext;
use crate::{EngineConfig, Qwen3Engine, VulkanEngineError};

/// Selects which `Qwen3-ASR` GGUF model variant is loaded into Heap 0 VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrModelVariant {
    Qwen3Asr0_6B,
    Qwen3Asr1_7B,
}

/// Configuration for the co-resident Radeon 780M Vulkan GPU pipeline (`Qwen3-ASR` + `Qwen3-1.7B`).
#[derive(Debug, Clone, Default)]
pub struct VulkanGpuConfig {
    /// Local path to the Stage-2 `Qwen3-ASR-0.6B` GGUF model, or `None` if unavailable/disabled.
    pub second_pass_asr_model: Option<PathBuf>,
    /// Optional local path to the prototype `Qwen3-ASR-1.7B` GGUF model.
    pub second_pass_asr_1_7b_model: Option<PathBuf>,
    /// Local path to the Stage-3 `Qwen3-1.7B` GGUF model, or `None` if unavailable/disabled.
    pub revision_model: Option<PathBuf>,
    /// Initial Personal Vocabulary pinned in the Stage-3 KV cache on load/reload.
    pub initial_vocab: PersonalVocabulary,
    /// Initial `shift_enter_newlines` setting pinned in the Stage-3 KV cache on load/reload.
    pub shift_enter_newlines: bool,
    /// Stage-2 `Qwen3-ASR-0.6B` decoder configuration.
    pub asr_config: AsrConfig,
    /// Stage-3 `Qwen3-1.7B` decoder & speculative copy-decoding configuration.
    pub revision_config: EngineConfig,
}

/// Observable GPU latency and VRAM allocation telemetry for diagnostics and acceptance verification.
#[derive(Debug, Clone, Default)]
pub struct GpuPipelineTelemetry {
    pub last_asr_timings: Option<AsrTimings>,
    pub last_revision_timings: Option<ForwardTimings>,
    pub asr_load_ms: f64,
    pub revision_load_ms: f64,
    pub revision_startup_warm_ms: f64,
    pub device_local_heap_bytes: u64,
    pub asr_vram_bytes: u64,
    pub revision_vram_bytes: u64,
    pub total_vram_bytes: u64,
}

struct GpuEnginesState {
    ctx: Option<Arc<VulkanContext>>,
    asr: Option<Qwen3AsrEngine>,
    active_asr_variant: Option<AsrModelVariant>,
    revision: Option<Qwen3Engine>,
}

/// Thread-safe Radeon 780M Vulkan GPU facade sharing one `VulkanContext` across Stage-2
/// `Qwen3-ASR-0.6B` and Stage-3 `Qwen3-1.7B`.
///
/// All Vulkan queue submissions are strictly serialized through a single `Mutex`, while
/// `is_loaded()` and `estimated_vram_bytes()` remain lock-free so non-blocking parallel
/// hot-reload checks never stall Live Stream typing.
pub struct VulkanGpuBackend {
    config: VulkanGpuConfig,
    state: Mutex<GpuEnginesState>,
    loaded: AtomicBool,
    asr_loaded: AtomicBool,
    vram_bytes: AtomicU64,
    telemetry: Mutex<GpuPipelineTelemetry>,
}

impl VulkanGpuBackend {
    pub fn new(config: VulkanGpuConfig) -> Self {
        Self {
            config,
            state: Mutex::new(GpuEnginesState {
                ctx: None,
                asr: None,
                active_asr_variant: None,
                revision: None,
            }),
            loaded: AtomicBool::new(false),
            asr_loaded: AtomicBool::new(false),
            vram_bytes: AtomicU64::new(0),
            telemetry: Mutex::new(GpuPipelineTelemetry::default()),
        }
    }

    pub fn has_second_pass_asr(&self) -> bool {
        self.config.second_pass_asr_model.is_some()
    }

    pub fn has_asr_1_7b(&self) -> bool {
        self.config.second_pass_asr_1_7b_model.is_some()
    }

    pub fn is_asr_loaded(&self) -> bool {
        self.asr_loaded.load(Ordering::Acquire)
    }

    /// Ensures only `Qwen3-ASR-0.6B` is loaded into Heap 0 VRAM (without loading `Qwen3-1.7B`).
    pub fn ensure_asr_loaded(&self) -> Result<(), InferenceError> {
        self.ensure_asr_variant_loaded(AsrModelVariant::Qwen3Asr0_6B)
    }

    /// Ensures the requested `Qwen3-ASR` variant (`0.6B` or `1.7B`) is loaded in Heap 0 VRAM.
    /// Automatically unloads any previously loaded different ASR variant first so two ASR models
    /// are never co-resident. If Heap 0 is tight while Stage-3 Revision is co-resident, transparently
    /// unloads Revision and retries loading the requested ASR variant.
    pub fn ensure_asr_variant_loaded(&self, variant: AsrModelVariant) -> Result<(), InferenceError> {
        let (asr_path, label) = match variant {
            AsrModelVariant::Qwen3Asr0_6B => (
                self.config.second_pass_asr_model.as_ref(),
                "Qwen3-ASR-0.6B",
            ),
            AsrModelVariant::Qwen3Asr1_7B => (
                self.config.second_pass_asr_1_7b_model.as_ref(),
                "Qwen3-ASR-1.7B",
            ),
        };
        let Some(asr_path) = asr_path else {
            return Err(InferenceError::ModelMissing(format!(
                "{label} model path is not configured or file is missing"
            )));
        };
        if !asr_path.is_file() {
            return Err(InferenceError::ModelMissing(format!(
                "{label} model not found: {}",
                asr_path.display()
            )));
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;

        if st.active_asr_variant == Some(variant)
            && st.asr.as_ref().is_some_and(Qwen3AsrEngine::is_loaded)
        {
            self.sync_state_atomics(&st);
            return Ok(());
        }

        // Switching variants: release previous ASR VRAM completely before loading the new one.
        if st.active_asr_variant != Some(variant) {
            if let Some(ref mut prev) = st.asr {
                let _ = prev.unload();
            }
            st.asr = None;
            st.active_asr_variant = None;
        }

        let ctx = match st.ctx.as_ref() {
            Some(existing) => Arc::clone(existing),
            None => {
                let created = VulkanContext::new().map_err(map_vk_err)?;
                st.ctx = Some(Arc::clone(&created));
                created
            }
        };

        let try_load_asr = |st: &mut GpuEnginesState| -> crate::Result<()> {
            if let Some(ref mut asr) = st.asr {
                asr.reload()
            } else {
                Qwen3AsrEngine::load_with_context(
                    Arc::clone(&ctx),
                    asr_path,
                    self.config.asr_config.clone(),
                )
                .map(|engine| {
                    st.asr = Some(engine);
                    st.active_asr_variant = Some(variant);
                })
            }
        };

        let load_res = match try_load_asr(&mut st) {
            Ok(()) => Ok(()),
            Err(first_err) if st.revision.as_ref().is_some_and(Qwen3Engine::is_loaded) => {
                // Heap 0 fallback: unload Revision to free VRAM and retry loading ASR.
                if let Some(ref mut asr) = st.asr {
                    let _ = asr.unload();
                }
                st.asr = None;
                st.active_asr_variant = None;
                if let Some(ref mut rev) = st.revision {
                    let _ = rev.unload();
                }
                try_load_asr(&mut st).or(Err(first_err))
            }
            Err(err) => Err(err),
        };

        if let Err(err) = load_res {
            if let Some(ref mut asr) = st.asr {
                let _ = asr.unload();
            }
            st.asr = None;
            st.active_asr_variant = None;
            self.sync_state_atomics(&st);
            return Err(map_vk_err(err));
        }

        self.sync_state_atomics(&st);
        Ok(())
    }

    /// Ensures Stage-3 `Qwen3-1.7B` Revision is loaded and its system prompt is warm without
    /// replacing the currently active `Qwen3-ASR` variant (`0.6B` or `1.7B`).
    /// If Heap 0 is too tight for co-residency, automatically unloads ASR first and retries.
    pub fn ensure_revision_loaded(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        let Some(ref rev_path) = self.config.revision_model else {
            return Ok(());
        };
        if !rev_path.is_file() {
            return Err(InferenceError::ModelMissing(format!(
                "Revision model not found: {}",
                rev_path.display()
            )));
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;

        let ctx = match st.ctx.as_ref() {
            Some(existing) => Arc::clone(existing),
            None => {
                let created = VulkanContext::new().map_err(map_vk_err)?;
                st.ctx = Some(Arc::clone(&created));
                created
            }
        };

        if !st.revision.as_ref().is_some_and(Qwen3Engine::is_loaded) {
            let try_load_rev = |st: &mut GpuEnginesState| -> crate::Result<()> {
                if let Some(ref mut rev) = st.revision {
                    rev.reload()
                } else {
                    let mut cfg = self.config.revision_config.clone();
                    cfg.initial_vocab = Some(vocab.clone());
                    cfg.shift_enter_newlines = shift_enter_newlines;
                    Qwen3Engine::load_with_context(Arc::clone(&ctx), rev_path, cfg).map(|engine| {
                        st.revision = Some(engine);
                    })
                }
            };

            let load_res = match try_load_rev(&mut st) {
                Ok(()) => Ok(()),
                Err(first_err) if st.asr.as_ref().is_some_and(Qwen3AsrEngine::is_loaded) => {
                    // Heap 0 fallback: unload ASR to free VRAM and retry loading Revision.
                    if let Some(ref mut rev) = st.revision {
                        let _ = rev.unload();
                    }
                    if let Some(ref mut asr) = st.asr {
                        let _ = asr.unload();
                    }
                    try_load_rev(&mut st).or(Err(first_err))
                }
                Err(err) => Err(err),
            };

            if let Err(err) = load_res {
                if let Some(ref mut rev) = st.revision {
                    let _ = rev.unload();
                }
                self.sync_state_atomics(&st);
                return Err(map_vk_err(err));
            }
        }

        if let Some(ref mut rev) = st.revision {
            let report = rev
                .warm_system_prompt(vocab, shift_enter_newlines)
                .map_err(map_vk_err)?;
            if let Ok(mut tel) = self.telemetry.lock() {
                tel.revision_startup_warm_ms = report.prefill_ms;
            }
        }

        self.sync_state_atomics(&st);
        Ok(())
    }

    /// Runs one native `Qwen3-ASR-0.6B` chunk-based streaming decode pass with prefix rollback.
    pub fn transcribe_chunk_step(
        &self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        stream_state: &mut Qwen3ChunkStreamState,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<AsrTranscription, InferenceError> {
        self.transcribe_chunk_step_for_variant(
            AsrModelVariant::Qwen3Asr0_6B,
            pcm_16k,
            vocab,
            stream_state,
            stream_cfg,
        )
    }

    /// Runs one native `Qwen3-ASR` (`0.6B` or `1.7B`) chunk-based streaming decode pass with
    /// prefix rollback, loading or swapping the requested variant transparently if needed.
    pub fn transcribe_chunk_step_for_variant(
        &self,
        variant: AsrModelVariant,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        stream_state: &mut Qwen3ChunkStreamState,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<AsrTranscription, InferenceError> {
        self.ensure_asr_variant_loaded(variant)?;

        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;
        let asr = st.asr.as_mut().ok_or_else(|| {
            InferenceError::ModelNotLoaded("Qwen3-ASR is not loaded".to_string())
        })?;
        if !asr.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-ASR is currently unloaded".to_string(),
            ));
        }

        let out = asr
            .transcribe_chunk_step(pcm_16k, vocab, stream_state, stream_cfg)
            .map_err(map_vk_err)?;
        if let Ok(mut tel) = self.telemetry.lock() {
            tel.last_asr_timings = Some(out.timings.clone());
        }
        Ok(out)
    }

    pub fn has_revision_engine(&self) -> bool {
        self.config.revision_model.is_some()
    }

    pub fn has_any_model(&self) -> bool {
        self.has_second_pass_asr() || self.has_revision_engine()
    }

    /// Returns a snapshot of the most recent GPU load, inference, and Heap 0 VRAM metrics.
    pub fn telemetry(&self) -> GpuPipelineTelemetry {
        self.telemetry
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default()
    }

    fn sync_state_atomics(&self, st: &GpuEnginesState) {
        let total_vram = st
            .ctx
            .as_ref()
            .map_or(0, |ctx| ctx.allocated_device_local_bytes());
        let asr_vram = st.asr.as_ref().map_or(0, Qwen3AsrEngine::model_vram_bytes);
        let revision_vram = total_vram.saturating_sub(asr_vram);

        let asr_actually_loaded = st.asr.as_ref().is_some_and(Qwen3AsrEngine::is_loaded);
        let asr_ready = match self.config.second_pass_asr_model {
            Some(_) => {
                asr_actually_loaded && st.active_asr_variant == Some(AsrModelVariant::Qwen3Asr0_6B)
            }
            None => true,
        };
        let revision_ready = match self.config.revision_model {
            Some(_) => st.revision.as_ref().is_some_and(Qwen3Engine::is_loaded),
            None => true,
        };
        let is_loaded = self.has_any_model() && asr_ready && revision_ready;

        self.asr_loaded
            .store(asr_actually_loaded, Ordering::Release);
        self.loaded.store(is_loaded, Ordering::Release);
        self.vram_bytes.store(total_vram, Ordering::Release);

        if let Ok(mut tel) = self.telemetry.lock() {
            tel.device_local_heap_bytes = st
                .ctx
                .as_ref()
                .map_or(0, |ctx| ctx.device_info.device_local_heap_bytes);
            tel.asr_vram_bytes = asr_vram;
            tel.revision_vram_bytes = revision_vram;
            tel.total_vram_bytes = total_vram;
            if let Some(asr) = st.asr.as_ref() {
                tel.asr_load_ms = asr.load_ms();
            }
            if let Some(rev) = st.revision.as_ref() {
                tel.revision_load_ms = rev.load_ms();
                tel.revision_startup_warm_ms = rev.startup_warm_ms();
            }
        }
    }
}

impl GpuLifecycle for VulkanGpuBackend {
    fn load(&self) -> Result<(), InferenceError> {
        if !self.has_any_model() {
            self.loaded.store(false, Ordering::Release);
            self.vram_bytes.store(0, Ordering::Release);
            return Ok(());
        }

        // Verify configured GGUF paths exist on disk before initializing Vulkan so missing
        // files produce clean `InferenceError::ModelMissing` diagnostics on all hosts.
        if let Some(ref path) = self.config.revision_model {
            if !path.is_file() {
                return Err(InferenceError::ModelMissing(format!(
                    "Revision model not found: {}",
                    path.display()
                )));
            }
        }
        if let Some(ref path) = self.config.second_pass_asr_model {
            if !path.is_file() {
                return Err(InferenceError::ModelMissing(format!(
                    "Second-pass ASR model not found: {}",
                    path.display()
                )));
            }
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;

        // Fast path: all configured Stage-2 (0.6B) + Stage-3 GPU models are already resident.
        let asr_already = self.config.second_pass_asr_model.is_none()
            || (st.active_asr_variant == Some(AsrModelVariant::Qwen3Asr0_6B)
                && st.asr.as_ref().is_some_and(Qwen3AsrEngine::is_loaded));
        let rev_already = self.config.revision_model.is_none()
            || st.revision.as_ref().is_some_and(Qwen3Engine::is_loaded);
        if asr_already && rev_already {
            self.sync_state_atomics(&st);
            return Ok(());
        }

        // If the 1.7B ASR variant was loaded from chunk mode, release it before loading 0.6B + Revision.
        if st.active_asr_variant == Some(AsrModelVariant::Qwen3Asr1_7B) {
            if let Some(ref mut prev) = st.asr {
                let _ = prev.unload();
            }
            st.asr = None;
            st.active_asr_variant = None;
        }

        let ctx = match st.ctx.as_ref() {
            Some(existing) => Arc::clone(existing),
            None => {
                let created = VulkanContext::new().map_err(map_vk_err)?;
                st.ctx = Some(Arc::clone(&created));
                created
            }
        };

        // Load or reload Stage-3 Revision (`Qwen3-1.7B`) first and pin the system-prompt KV cache.
        if let Some(ref rev_path) = self.config.revision_model {
            let load_res = if let Some(ref mut rev) = st.revision {
                rev.reload()
            } else {
                let mut cfg = self.config.revision_config.clone();
                cfg.initial_vocab = Some(self.config.initial_vocab.clone());
                cfg.shift_enter_newlines = self.config.shift_enter_newlines;
                Qwen3Engine::load_with_context(Arc::clone(&ctx), rev_path, cfg).map(|engine| {
                    st.revision = Some(engine);
                })
            };
            if let Err(err) = load_res {
                if let Some(ref mut asr) = st.asr {
                    let _ = asr.unload();
                }
                if let Some(ref mut rev) = st.revision {
                    let _ = rev.unload();
                }
                self.sync_state_atomics(&st);
                return Err(map_vk_err(err));
            }
        }

        // Load or reload Stage-2 Second-Pass ASR (`Qwen3-ASR-0.6B`) co-resident on the same VulkanContext.
        if let Some(ref asr_path) = self.config.second_pass_asr_model {
            let load_res = if let Some(ref mut asr) = st.asr {
                asr.reload()
            } else {
                Qwen3AsrEngine::load_with_context(
                    Arc::clone(&ctx),
                    asr_path,
                    self.config.asr_config.clone(),
                )
                .map(|engine| {
                    st.asr = Some(engine);
                    st.active_asr_variant = Some(AsrModelVariant::Qwen3Asr0_6B);
                })
            };
            if let Err(err) = load_res {
                // Roll back partially loaded VRAM so failure never leaks Heap 0 memory.
                if let Some(ref mut asr) = st.asr {
                    let _ = asr.unload();
                }
                if let Some(ref mut rev) = st.revision {
                    let _ = rev.unload();
                }
                self.sync_state_atomics(&st);
                return Err(map_vk_err(err));
            }
        }

        self.sync_state_atomics(&st);
        Ok(())
    }

    fn unload(&self) -> Result<(), InferenceError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;

        let mut first_err: Option<VulkanEngineError> = None;
        if let Some(ref mut asr) = st.asr {
            if let Err(e) = asr.unload() {
                first_err = Some(e);
            }
        }
        if let Some(ref mut rev) = st.revision {
            if let Err(e) = rev.unload() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }

        self.sync_state_atomics(&st);
        match first_err {
            Some(err) => Err(map_vk_err(err)),
            None => Ok(()),
        }
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn estimated_vram_bytes(&self) -> u64 {
        self.vram_bytes.load(Ordering::Acquire)
    }
}

impl SecondPassAsr for VulkanGpuBackend {
    fn transcribe_segment(
        &self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        live_stream_hint: Option<&str>,
    ) -> Result<String, InferenceError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;
        let asr = st.asr.as_mut().ok_or_else(|| {
            InferenceError::ModelNotLoaded("Qwen3-ASR-0.6B is not loaded".to_string())
        })?;
        if !asr.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-ASR-0.6B is currently unloaded".to_string(),
            ));
        }

        let out = asr
            .transcribe_pcm_16k(pcm_16k, vocab, live_stream_hint)
            .map_err(map_vk_err)?;
        if let Ok(mut tel) = self.telemetry.lock() {
            tel.last_asr_timings = Some(out.timings);
        }
        Ok(out.text)
    }
}

impl RevisionEngine for VulkanGpuBackend {
    fn warm_system_prompt(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;
        let rev = st.revision.as_mut().ok_or_else(|| {
            InferenceError::ModelNotLoaded("Qwen3-1.7B Revision engine is not loaded".to_string())
        })?;
        if !rev.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-1.7B Revision engine is currently unloaded".to_string(),
            ));
        }

        let report = rev
            .warm_system_prompt(vocab, shift_enter_newlines)
            .map_err(map_vk_err)?;
        if let Ok(mut tel) = self.telemetry.lock() {
            tel.revision_startup_warm_ms = report.prefill_ms;
        }
        Ok(())
    }

    fn revise(
        &self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| InferenceError::Execution("GPU engine state lock poisoned".to_string()))?;
        let rev = st.revision.as_mut().ok_or_else(|| {
            InferenceError::ModelNotLoaded("Qwen3-1.7B Revision engine is not loaded".to_string())
        })?;
        if !rev.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-1.7B Revision engine is currently unloaded".to_string(),
            ));
        }

        let out = rev
            .revise(raw_transcript, vocab, shift_enter_newlines)
            .map_err(map_vk_err)?;
        if let Ok(mut tel) = self.telemetry.lock() {
            tel.last_revision_timings = Some(out.timings);
        }
        if out.is_clear {
            Ok(RevisionOutput::Clear)
        } else {
            Ok(RevisionOutput::Text(out.text))
        }
    }
}

fn map_vk_err(err: VulkanEngineError) -> InferenceError {
    match err {
        VulkanEngineError::Unloaded => {
            InferenceError::ModelNotLoaded("Vulkan GPU model is unloaded".to_string())
        }
        VulkanEngineError::Io(io_err) if io_err.kind() == ErrorKind::NotFound => {
            InferenceError::ModelMissing(io_err.to_string())
        }
        other => InferenceError::Execution(other.to_string()),
    }
}
