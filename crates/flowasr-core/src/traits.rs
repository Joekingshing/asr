use crate::domain::{
    CapsuleState, PersonalVocabulary, RevisionOutput, Segment, StreamingMode, StreamingUpdate,
    TriggerHotkey,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum HostError {
    #[error("operation aborted by Safety Guard after {completed} completed keystrokes")]
    AbortedBySafetyGuard { completed: usize },
    #[error("OS hook registration failed: {0}")]
    HookRegistration(String),
    #[error("audio capture failed: {0}")]
    AudioCapture(String),
    #[error("input injection failed: {0}")]
    InputInjection(String),
    #[error("desktop host error: {0}")]
    System(String),
}

#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    #[error("model not loaded: {0}")]
    ModelNotLoaded(String),
    #[error("model asset missing: {0}")]
    ModelMissing(String),
    #[error("inference execution failed: {0}")]
    Execution(String),
}

/// Audio stream events produced by `DesktopHost::start_audio_capture`.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioFrameEvent {
    /// 16 kHz mono PCM samples normalized to `[-1.0, 1.0]`.
    Pcm16k(Vec<f32>),
    /// Capture device disconnected or changed unexpectedly.
    DeviceError(String),
    /// Capture stream ended cleanly.
    Ended,
}

/// Handle to an active 16 kHz mono microphone capture stream. Dropping the handle signals
/// the capture producer to stop.
pub struct AudioStreamHandle {
    receiver: Receiver<AudioFrameEvent>,
    stop_signal: Arc<AtomicBool>,
}

impl AudioStreamHandle {
    pub fn new(receiver: Receiver<AudioFrameEvent>, stop_signal: Arc<AtomicBool>) -> Self {
        Self {
            receiver,
            stop_signal,
        }
    }

    pub fn try_recv(&self) -> Result<AudioFrameEvent, TryRecvError> {
        self.receiver.try_recv()
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<AudioFrameEvent, RecvTimeoutError> {
        self.receiver.recv_timeout(timeout)
    }

    pub fn stop(&self) {
        self.stop_signal.store(true, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.stop_signal.load(Ordering::Acquire)
    }

    /// Creates a connected `(Sender, AudioStreamHandle, stop_flag)` tuple for host implementations.
    pub fn channel() -> (
        mpsc::Sender<AudioFrameEvent>,
        Self,
        Arc<AtomicBool>,
    ) {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = Self::new(rx, Arc::clone(&stop));
        (tx, handle, stop)
    }
}

impl Drop for AudioStreamHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Top-level OS abstraction seam encapsulating all Win32/WASAPI interactions:
/// Trigger Hotkey hook, Safety Guard hooks, 16 kHz audio capture, paced Unicode typing,
/// System Tray, auto-start persistence, and bottom status capsule.
pub trait DesktopHost: Send + Sync {
    /// Registers or updates the active Trigger Hotkey with OS key-suppression.
    fn register_trigger_hotkey(&self, hotkey: TriggerHotkey) -> Result<(), HostError>;

    /// Informs the host whether a Dictation Session is currently active (controls `Esc` abort capture).
    fn set_session_active(&self, active: bool);

    /// Lock-free check returning `true` when the user pressed `Esc` to cancel the active
    /// Dictation Session before the controller event loop has drained `HostEvent::CancelRequested`.
    fn is_session_cancelled(&self) -> bool {
        false
    }

    /// Enables or disables Safety Guard monitoring (physical keyboard/mouse/focus change).
    fn set_safety_guard_active(&self, active: bool) -> Result<(), HostError>;

    /// Starts 16 kHz mono audio capture for the current Dictation Session.
    fn start_audio_capture(&self) -> Result<AudioStreamHandle, HostError>;

    /// Types text into the focused input field with per-character pacing and proper UTF-16
    /// surrogate-pair handling. Never emits bare `Enter`.
    /// Returns the number of characters injected, or `Err(HostError::AbortedBySafetyGuard { completed })`.
    fn inject_text_paced(
        &self,
        text: &str,
        pace: Duration,
        shift_enter_newlines: bool,
    ) -> Result<usize, HostError>;

    /// Sends `count` paced Backspace keystrokes.
    /// Returns the number sent, or `Err(HostError::AbortedBySafetyGuard { completed })`.
    fn send_backspaces_paced(&self, count: usize, pace: Duration) -> Result<usize, HostError>;

    /// Reads whether launch-on-login auto-start is currently enabled.
    fn get_auto_start(&self) -> Result<bool, HostError>;

    /// Enables or disables launch-on-login auto-start.
    fn set_auto_start(&self, enabled: bool) -> Result<(), HostError>;

    /// Updates the visual state of the bottom status capsule.
    fn update_capsule(&self, state: CapsuleState);

    /// Lazily opens (or focuses) the Settings window populated with the active Trigger Hotkey
    /// and current Auto-Start state.
    fn show_settings_window(&self, _hotkey: &TriggerHotkey, _auto_start: bool) {}

    /// Synchronizes the System Tray streaming-mode checkmark with the active `StreamingMode`.
    fn sync_streaming_mode(&self, _mode: StreamingMode) {}

    /// Synchronizes the System Tray post-speech Revision toggle checkmark.
    fn sync_revision_enabled(&self, _enabled: bool) {}

    /// Shows a non-intrusive System Tray notification.
    fn notify_tray(&self, title: &str, body: &str);
}

/// Stage-1 streaming ASR recognizer producing incremental Live Stream text and pause-delimited Segments.
pub trait StreamingAsr: Send {
    fn accept_waveform_16k(&mut self, samples: &[f32]) -> Result<StreamingUpdate, InferenceError>;
    fn flush_segment(&mut self) -> Result<Option<Segment>, InferenceError>;
    fn reset(&mut self);
}

/// Factory creating fresh or pooled `StreamingAsr` streams per Dictation Session.
pub trait StreamingAsrFactory: Send + Sync {
    fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError>;
}

/// Stage-2 high-accuracy second-pass speech recognition over a completed Segment.
pub trait SecondPassAsr: Send + Sync {
    fn transcribe_segment(
        &self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        live_stream_hint: Option<&str>,
    ) -> Result<String, InferenceError>;
}

/// Stage-3 local Revision and Self-Correction engine.
pub trait RevisionEngine: Send + Sync {
    fn warm_system_prompt(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<(), InferenceError>;
    fn revise(
        &self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError>;
}

/// GPU VRAM lifecycle management (load on Dictation Session start, unload after idle timeout).
pub trait GpuLifecycle: Send + Sync {
    fn load(&self) -> Result<(), InferenceError>;
    fn unload(&self) -> Result<(), InferenceError>;
    fn is_loaded(&self) -> bool;
    fn estimated_vram_bytes(&self) -> u64;
}

/// Top-level local inference seam unifying Stage-1 Live Stream ASR, Stage-2 Second-Pass ASR,
/// Stage-3 Revision, and GPU memory lifecycle.
pub trait InferenceBackend: Send + Sync {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory;
    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr>;
    fn revision_engine(&self) -> Option<&dyn RevisionEngine>;
    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle;

    /// Creates a `StreamingAsr` instance for the requested `StreamingMode` (defaulting to
    /// `self.streaming_asr().create_stream()` for backends without a dedicated chunk-streaming mode).
    fn create_streaming_asr(
        &self,
        _mode: StreamingMode,
        _vocab: &PersonalVocabulary,
    ) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        self.streaming_asr().create_stream()
    }

    /// Optional lightweight preload hook loading the selected `Qwen3-ASR` variant (`0.6B` or `1.7B`)
    /// for chunk-streaming modes without unnecessarily loading Stage-3 `Qwen3-1.7B`.
    fn preload_asr_for_mode(&self, _mode: StreamingMode) -> Result<(), InferenceError> {
        Ok(())
    }

    /// Ensures the Stage-3 `Qwen3-1.7B` Revision engine is loaded and its system prompt is warm
    /// without disturbing whichever `Qwen3-ASR` variant (`0.6B` or `1.7B`) is currently active.
    fn ensure_revision_ready(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        self.gpu_lifecycle().load()?;
        if let Some(revision) = self.revision_engine() {
            revision.warm_system_prompt(vocab, shift_enter_newlines)?;
        }
        Ok(())
    }

    /// Optional lifecycle hook for `MemoryMode::FullUnload`: unloads Stage-1 Streaming ASR
    /// weights in addition to GPU models. Defaults to a no-op for stateless backends.
    fn unload_streaming_asr(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    /// Returns whether Stage-1 Streaming ASR weights are currently resident in memory.
    /// Defaults to `true` for always-ready or test backends.
    fn is_streaming_asr_loaded(&self) -> bool {
        true
    }

    /// Optional startup diagnostics (e.g. missing local model files or unavailable Vulkan GPU)
    /// surfaced via `DesktopHost::notify_tray` when initializing `DictationController`.
    fn startup_warnings(&self) -> Vec<String> {
        Vec::new()
    }
}
