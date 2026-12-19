//! Production multi-stage local inference pipeline wiring `Streaming Zipformer` (Stage 1),
//! Radeon 780M Vulkan `Qwen3-ASR-0.6B` (Stage 2), and Radeon 780M Vulkan `Qwen3-1.7B` (Stage 3)
//! behind `flowasr-core`'s `InferenceBackend` seam.

use crate::qwen3_chunk_stream::{Qwen3ChunkStreamingAsr, VulkanVariantChunkRunner};
use flowasr_asr_stream::{StreamingZipformerFactory, VadConfig};
use flowasr_core::config::{AppConfig, ModelPathsConfig};
use flowasr_core::domain::{MemoryMode, PersonalVocabulary, StreamingMode};
use flowasr_core::traits::{
    GpuLifecycle, InferenceBackend, InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr,
    StreamingAsrFactory,
};
use flowasr_vulkan::{
    AsrConfig, AsrModelVariant, EngineConfig, GpuPipelineTelemetry, Qwen3ChunkStreamConfig,
    VulkanGpuBackend, VulkanGpuConfig,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Resolves a configured model path cleanly:
/// - Absolute paths are kept verbatim.
/// - Relative paths check (1) next to `config.toml`, (2) current working directory, and
///   (3) next to the `FlowASR.exe` binary, falling back to `config_dir.join(path)` for clear errors.
pub fn resolve_model_path(configured: &Path, config_path: Option<&Path>) -> PathBuf {
    if configured.is_absolute() {
        return configured.to_path_buf();
    }

    let config_dir = config_path
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty());

    if let Some(dir) = config_dir {
        let candidate = dir.join(configured);
        if candidate.exists() {
            return candidate;
        }
    }

    if configured.exists() {
        return configured.to_path_buf();
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let candidate = exe_dir.join(configured);
            if candidate.exists() {
                return candidate;
            }
        }
    }

    if let Some(dir) = config_dir {
        dir.join(configured)
    } else {
        configured.to_path_buf()
    }
}

/// Manages Stage-1 `StreamingZipformerFactory` residency with warm-resident pooling for
/// `TieredIdleUnload` / `AlwaysResident` and clean unload/reload for `FullUnload`.
struct ManagedStreamingZipformer {
    model_dir: PathBuf,
    vad_config: VadConfig,
    factory: Mutex<Option<StreamingZipformerFactory>>,
    loaded: AtomicBool,
}

impl ManagedStreamingZipformer {
    fn new(model_dir: PathBuf, vad_config: VadConfig) -> Self {
        Self {
            model_dir,
            vad_config,
            factory: Mutex::new(None),
            loaded: AtomicBool::new(false),
        }
    }

    fn preload(&self) -> Result<(), InferenceError> {
        let mut guard = self
            .factory
            .lock()
            .map_err(|_| InferenceError::Execution("streaming ASR lock poisoned".to_string()))?;
        if guard.is_some() {
            self.loaded.store(true, Ordering::Release);
            return Ok(());
        }
        let loaded = StreamingZipformerFactory::load(&self.model_dir, self.vad_config.clone())?;
        *guard = Some(loaded);
        self.loaded.store(true, Ordering::Release);
        Ok(())
    }

    fn unload(&self) -> Result<(), InferenceError> {
        let mut guard = self
            .factory
            .lock()
            .map_err(|_| InferenceError::Execution("streaming ASR lock poisoned".to_string()))?;
        *guard = None;
        self.loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }
}

impl StreamingAsrFactory for ManagedStreamingZipformer {
    fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        let mut guard = self
            .factory
            .lock()
            .map_err(|_| InferenceError::Execution("streaming ASR lock poisoned".to_string()))?;
        if guard.is_none() {
            let loaded =
                StreamingZipformerFactory::load(&self.model_dir, self.vad_config.clone())?;
            *guard = Some(loaded);
            self.loaded.store(true, Ordering::Release);
        }
        guard
            .as_ref()
            .expect("StreamingZipformerFactory must be initialized")
            .create_stream()
    }
}

/// Production 3-stage local inference backend for `FlowASR.exe`:
/// - Stage 1: Statically linked pure-Rust `Streaming Zipformer` Live Stream + pause VAD.
/// - Stage 2: Radeon 780M Vulkan `Qwen3-ASR-0.6B` second-pass Segment ASR with Personal Vocabulary.
/// - Stage 3: Radeon 780M Vulkan `Qwen3-1.7B` Revision and cross-segment Self-Correction.
///
/// Missing GPU models degrade gracefully so Stage-1 Live Stream continues working while
/// surfacing clear, actionable notifications pointing to `config.toml`.
pub struct LocalPipelineBackend {
    resolved_paths: ModelPathsConfig,
    vad_config: VadConfig,
    qwen3_chunk_size_ms: u64,
    qwen3_chunk_stream_config: Qwen3ChunkStreamConfig,
    streaming: ManagedStreamingZipformer,
    gpu: Arc<VulkanGpuBackend>,
    startup_warnings: Vec<String>,
}

impl LocalPipelineBackend {
    /// Builds the production pipeline from `AppConfig`, preloading Stage-1 Streaming Zipformer
    /// when appropriate and validating local model assets without crashing on missing files.
    pub fn from_config(config: &AppConfig, config_path: Option<&Path>) -> Self {
        let streaming_zipformer_dir =
            resolve_model_path(&config.models.streaming_zipformer_dir, config_path);
        let second_pass_asr_model =
            resolve_model_path(&config.models.second_pass_asr_model, config_path);
        let second_pass_asr_1_7b_model =
            resolve_model_path(&config.models.second_pass_asr_1_7b_model, config_path);
        let revision_model = resolve_model_path(&config.models.revision_model, config_path);

        let resolved_paths = ModelPathsConfig {
            streaming_zipformer_dir: streaming_zipformer_dir.clone(),
            second_pass_asr_model: second_pass_asr_model.clone(),
            second_pass_asr_1_7b_model: second_pass_asr_1_7b_model.clone(),
            revision_model: revision_model.clone(),
        };

        let vad_config = VadConfig {
            pause_silence_ms: config.pause_silence_ms,
            long_silence_auto_stop_secs: config.long_silence_auto_stop_secs,
            ..VadConfig::default()
        };

        let mut startup_warnings = Vec::new();
        let streaming =
            ManagedStreamingZipformer::new(streaming_zipformer_dir.clone(), vad_config.clone());

        if config.memory_mode == MemoryMode::FullUnload {
            if !streaming_zipformer_dir.is_dir() {
                startup_warnings.push(format!(
                    "Streaming Zipformer model directory missing at {}. Update [models].streaming_zipformer_dir in config.toml.",
                    streaming_zipformer_dir.display()
                ));
            }
        } else if let Err(err) = streaming.preload() {
            startup_warnings.push(format!(
                "Streaming Zipformer unavailable ({err}). Update [models].streaming_zipformer_dir in config.toml."
            ));
        }

        let asr_path_opt = if second_pass_asr_model.is_file() {
            Some(second_pass_asr_model)
        } else {
            startup_warnings.push(format!(
                "Second-pass ASR model (Qwen3-ASR-0.6B) not found at {}. Live Stream will continue working; update [models].second_pass_asr_model in config.toml to enable GPU second-pass recognition.",
                second_pass_asr_model.display()
            ));
            None
        };

        let asr_1_7b_path_opt = second_pass_asr_1_7b_model
            .is_file()
            .then_some(second_pass_asr_1_7b_model);

        let revision_path_opt = if revision_model.is_file() {
            Some(revision_model)
        } else {
            startup_warnings.push(format!(
                "Revision model (Qwen3-1.7B) not found at {}. Live Stream will continue working; update [models].revision_model in config.toml to enable GPU Revision and Self-Correction.",
                revision_model.display()
            ));
            None
        };

        let gpu = Arc::new(VulkanGpuBackend::new(VulkanGpuConfig {
            second_pass_asr_model: asr_path_opt,
            second_pass_asr_1_7b_model: asr_1_7b_path_opt,
            revision_model: revision_path_opt,
            initial_vocab: config.personal_vocabulary.clone(),
            shift_enter_newlines: config.shift_enter_newlines,
            asr_config: AsrConfig::default(),
            revision_config: EngineConfig {
                shift_enter_newlines: config.shift_enter_newlines,
                ..EngineConfig::default()
            },
        }));

        Self {
            resolved_paths,
            vad_config,
            qwen3_chunk_size_ms: config.qwen3_chunk_size_ms,
            qwen3_chunk_stream_config: Qwen3ChunkStreamConfig {
                unfixed_chunk_num: config.qwen3_unfixed_chunk_num,
                unfixed_token_num: config.qwen3_unfixed_token_num,
            },
            streaming,
            gpu,
            startup_warnings,
        }
    }

    /// Returns the filesystem paths resolved for Stage 1, Stage 2, and Stage 3 models.
    pub fn resolved_paths(&self) -> &ModelPathsConfig {
        &self.resolved_paths
    }

    /// Returns the most recent GPU timing and Heap 0 VRAM telemetry snapshot.
    pub fn gpu_telemetry(&self) -> GpuPipelineTelemetry {
        self.gpu.telemetry()
    }
}

impl InferenceBackend for LocalPipelineBackend {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
        &self.streaming
    }

    fn create_streaming_asr(
        &self,
        mode: StreamingMode,
        vocab: &PersonalVocabulary,
    ) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        match mode {
            StreamingMode::RealtimeZipformer => self.streaming.create_stream(),
            StreamingMode::Qwen3Chunk => {
                if !self.resolved_paths.second_pass_asr_model.is_file() {
                    return Err(InferenceError::ModelMissing(format!(
                        "Qwen3-ASR-0.6B model not found at {}",
                        self.resolved_paths.second_pass_asr_model.display()
                    )));
                }
                let runner = Arc::new(VulkanVariantChunkRunner::new(
                    Arc::clone(&self.gpu),
                    AsrModelVariant::Qwen3Asr0_6B,
                ));
                Ok(Box::new(Qwen3ChunkStreamingAsr::new(
                    runner,
                    self.vad_config.clone(),
                    vocab.clone(),
                    self.qwen3_chunk_size_ms,
                    self.qwen3_chunk_stream_config,
                )))
            }
            StreamingMode::Qwen3Chunk1_7B => {
                if !self.resolved_paths.second_pass_asr_1_7b_model.is_file() {
                    return Err(InferenceError::ModelMissing(format!(
                        "Qwen3-ASR-1.7B model not found at {}",
                        self.resolved_paths.second_pass_asr_1_7b_model.display()
                    )));
                }
                let runner = Arc::new(VulkanVariantChunkRunner::new(
                    Arc::clone(&self.gpu),
                    AsrModelVariant::Qwen3Asr1_7B,
                ));
                Ok(Box::new(Qwen3ChunkStreamingAsr::new(
                    runner,
                    self.vad_config.clone(),
                    vocab.clone(),
                    self.qwen3_chunk_size_ms,
                    self.qwen3_chunk_stream_config,
                )))
            }
        }
    }

    fn preload_asr_for_mode(&self, mode: StreamingMode) -> Result<(), InferenceError> {
        match mode {
            StreamingMode::RealtimeZipformer => Ok(()),
            StreamingMode::Qwen3Chunk => self
                .gpu
                .ensure_asr_variant_loaded(AsrModelVariant::Qwen3Asr0_6B),
            StreamingMode::Qwen3Chunk1_7B => self
                .gpu
                .ensure_asr_variant_loaded(AsrModelVariant::Qwen3Asr1_7B),
        }
    }

    fn ensure_revision_ready(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        self.gpu.ensure_revision_loaded(vocab, shift_enter_newlines)
    }

    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
        self.gpu
            .has_second_pass_asr()
            .then_some(self.gpu.as_ref() as &dyn SecondPassAsr)
    }

    fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
        self.gpu
            .has_revision_engine()
            .then_some(self.gpu.as_ref() as &dyn RevisionEngine)
    }

    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
        self.gpu.as_ref()
    }

    fn unload_streaming_asr(&self) -> Result<(), InferenceError> {
        self.streaming.unload()
    }

    fn is_streaming_asr_loaded(&self) -> bool {
        self.streaming.is_loaded()
    }

    fn startup_warnings(&self) -> Vec<String> {
        self.startup_warnings.clone()
    }
}
