use crate::config::{AppConfig, ConfigError};
use crate::diff::plan_buffer_diff;
use crate::domain::{
    sanitize_live_stream_text, CapsuleState, DictationSession, HostEvent, InjectedBuffer,
    MemoryMode, PersonalVocabulary, RevisionOutput, Segment, SessionPhase, StreamingMode,
    TriggerMode,
};
use crate::text::{
    format_revision_text, is_session_clear_self_correction, join_session_transcript,
    normalize_personal_vocabulary, parse_revision_sentinel,
};
use crate::traits::{
    AudioFrameEvent, AudioStreamHandle, DesktopHost, HostError, InferenceBackend, InferenceError,
    StreamingAsr,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::TryRecvError;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const PCM_SAMPLE_RATE_HZ: u64 = 16_000;
/// Fallback normalized amplitude threshold calibrated to `PauseSegmentDetector`'s default
/// `speech_rms_threshold = 0.015` (`-36.48 dB` -> `(20*log10(0.015) + 60) / 54 ≈ 0.435`).
/// Used only when a `StreamingAsr` fake omits `StreamingUpdate::is_speech`.
const SILENCE_AUDIO_LEVEL_THRESHOLD: f32 = 0.435;

#[derive(Debug, thiserror::Error)]
pub enum ControllerError {
    #[error(transparent)]
    Host(#[from] HostError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
    #[error(transparent)]
    Config(#[from] ConfigError),
}

struct GpuReloadTask {
    finished: Arc<AtomicBool>,
    handle: JoinHandle<Result<(), InferenceError>>,
}

impl GpuReloadTask {
    fn spawn(
        backend: Arc<dyn InferenceBackend>,
        vocab: PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Self {
        let finished = Arc::new(AtomicBool::new(false));
        let finished_flag = Arc::clone(&finished);
        let handle = thread::Builder::new()
            .name("flowasr-gpu-reload".to_string())
            .spawn(move || {
                let result = (|| {
                    backend.gpu_lifecycle().load()?;
                    if let Some(revision) = backend.revision_engine() {
                        revision.warm_system_prompt(&vocab, shift_enter_newlines)?;
                    }
                    Ok(())
                })();
                finished_flag.store(true, Ordering::Release);
                result
            })
            .expect("spawn flowasr-gpu-reload thread");
        Self { finished, handle }
    }

    fn spawn_for_chunk_mode(
        backend: Arc<dyn InferenceBackend>,
        mode: StreamingMode,
        enable_revision: bool,
        vocab: PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Self {
        let finished = Arc::new(AtomicBool::new(false));
        let finished_flag = Arc::clone(&finished);
        let handle = thread::Builder::new()
            .name("flowasr-asr-preload".to_string())
            .spawn(move || {
                let result = (|| {
                    backend.preload_asr_for_mode(mode)?;
                    if enable_revision && backend.revision_engine().is_some() {
                        backend.ensure_revision_ready(&vocab, shift_enter_newlines)?;
                    }
                    Ok(())
                })();
                finished_flag.store(true, Ordering::Release);
                result
            })
            .expect("spawn flowasr-asr-preload thread");
        Self { finished, handle }
    }

    fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire) || self.handle.is_finished()
    }

    fn join(self) -> Result<(), InferenceError> {
        match self.handle.join() {
            Ok(result) => result,
            Err(_) => Err(InferenceError::Execution(
                "background GPU reload thread panicked".to_string(),
            )),
        }
    }
}

/// All per-session state that lives and dies atomically with a single active Dictation Session.
struct ActiveSessionState {
    session: DictationSession,
    streaming_mode: StreamingMode,
    revision_enabled: bool,
    completed_segments: Vec<Segment>,
    live_audio_level: f32,
    continuous_silence_samples: u64,
    stream: Option<Box<dyn StreamingAsr>>,
    audio: Option<AudioStreamHandle>,
    committed_session_text: String,
    uncommitted_live_text: String,
    gpu_degraded: bool,
}

impl ActiveSessionState {
    fn new(
        id: u64,
        streaming_mode: StreamingMode,
        revision_enabled: bool,
        stream: Box<dyn StreamingAsr>,
        audio: AudioStreamHandle,
    ) -> Self {
        Self {
            session: DictationSession {
                id,
                phase: SessionPhase::Listening,
                injected_buffer: InjectedBuffer::new(),
                segments_completed: 0,
                safety_guard_tripped: false,
            },
            streaming_mode,
            revision_enabled,
            completed_segments: Vec::new(),
            live_audio_level: 0.0,
            continuous_silence_samples: 0,
            stream: Some(stream),
            audio: Some(audio),
            committed_session_text: String::new(),
            uncommitted_live_text: String::new(),
            gpu_degraded: false,
        }
    }
}

/// Orchestrates Dictation Session lifecycle across the `DesktopHost` and `InferenceBackend` seams.
pub struct DictationController {
    config: AppConfig,
    config_path: Option<PathBuf>,
    host: Arc<dyn DesktopHost>,
    backend: Arc<dyn InferenceBackend>,
    active: Option<ActiveSessionState>,
    last_completed_session: Option<DictationSession>,
    last_completed_segments: Vec<Segment>,
    auto_stopped_by_long_silence: bool,
    next_session_id: u64,
    trigger_pressed_at_ms: Option<u64>,
    hybrid_latched_toggle: bool,
    quit_requested: bool,
    last_activity_at: Instant,
    gpu_reload_task: Option<GpuReloadTask>,
    last_gpu_warning: Option<String>,
    last_error_notified: bool,
}

impl DictationController {
    pub fn new(
        config: AppConfig,
        host: Arc<dyn DesktopHost>,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ControllerError> {
        Self::init(config, None, host, backend)
    }

    pub fn with_config_path(
        config: AppConfig,
        config_path: PathBuf,
        host: Arc<dyn DesktopHost>,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ControllerError> {
        Self::init(config, Some(config_path), host, backend)
    }

    fn init(
        config: AppConfig,
        config_path: Option<PathBuf>,
        host: Arc<dyn DesktopHost>,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ControllerError> {
        host.register_trigger_hotkey(config.trigger_hotkey.clone())?;
        host.set_session_active(false);
        host.update_capsule(CapsuleState::Hidden);
        host.sync_streaming_mode(config.streaming_mode);
        host.sync_revision_enabled(config.enable_revision);

        for warning in backend.startup_warnings() {
            host.notify_tray("FlowASR", &warning);
        }

        let mut controller = Self {
            config,
            config_path,
            host,
            backend,
            active: None,
            last_completed_session: None,
            last_completed_segments: Vec::new(),
            auto_stopped_by_long_silence: false,
            next_session_id: 1,
            trigger_pressed_at_ms: None,
            hybrid_latched_toggle: false,
            quit_requested: false,
            last_activity_at: Instant::now(),
            gpu_reload_task: None,
            last_gpu_warning: None,
            last_error_notified: false,
        };

        if controller.config.memory_mode == MemoryMode::AlwaysResident {
            controller.trigger_background_gpu_reload();
        }

        Ok(controller)
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn config_path(&self) -> Option<&Path> {
        self.config_path.as_deref()
    }

    pub fn phase(&self) -> SessionPhase {
        self.active
            .as_ref()
            .map(|a| a.session.phase)
            .unwrap_or(SessionPhase::Idle)
    }

    pub fn active_session(&self) -> Option<&DictationSession> {
        self.active.as_ref().map(|a| &a.session)
    }

    pub fn last_completed_session(&self) -> Option<&DictationSession> {
        self.last_completed_session.as_ref()
    }

    /// Real-time normalized microphone amplitude (`[0.0, 1.0]`) for the active Dictation Session.
    pub fn live_audio_level(&self) -> f32 {
        self.active.as_ref().map(|a| a.live_audio_level).unwrap_or(0.0)
    }

    /// Pause-delimited Segments completed so far during the active Dictation Session.
    pub fn completed_segments(&self) -> &[Segment] {
        self.active
            .as_ref()
            .map(|a| a.completed_segments.as_slice())
            .unwrap_or(&[])
    }

    /// Segments recorded in the most recently completed Dictation Session.
    pub fn last_completed_segments(&self) -> &[Segment] {
        &self.last_completed_segments
    }

    /// Continuous silence duration accumulated in the active Dictation Session.
    pub fn silence_elapsed(&self) -> Duration {
        let samples = self
            .active
            .as_ref()
            .map(|a| a.continuous_silence_samples)
            .unwrap_or(0);
        Duration::from_millis(samples.saturating_mul(1000) / PCM_SAMPLE_RATE_HZ)
    }

    /// Returns `true` if the most recent Dictation Session ended via configured long-silence auto-stop.
    pub fn auto_stopped_by_long_silence(&self) -> bool {
        self.auto_stopped_by_long_silence
    }

    pub fn is_quit_requested(&self) -> bool {
        self.quit_requested
    }

    /// Returns `true` (and resets the flag) if the most recent error returned by `handle_event` or
    /// `pump_audio` already emitted a specific, actionable tray notification.
    pub fn take_last_error_notified(&mut self) -> bool {
        std::mem::replace(&mut self.last_error_notified, false)
    }

    /// Evaluates tiered idle memory unloading against `now` according to `config.memory_mode`
    /// and `config.gpu_idle_unload_secs`. Returns `Ok(true)` if any models were unloaded.
    pub fn poll_idle_lifecycle(&mut self, now: Instant) -> Result<bool, ControllerError> {
        self.reap_finished_gpu_reload();

        if self.active.is_some() || self.gpu_reload_task.is_some() {
            return Ok(false);
        }
        if self.config.memory_mode == MemoryMode::AlwaysResident {
            return Ok(false);
        }

        let timeout = Duration::from_secs(self.config.gpu_idle_unload_secs);
        if now.saturating_duration_since(self.last_activity_at) < timeout {
            return Ok(false);
        }

        let mut unloaded_any = false;
        if self.backend.gpu_lifecycle().is_loaded()
            || self.backend.gpu_lifecycle().estimated_vram_bytes() > 0
        {
            self.backend.gpu_lifecycle().unload()?;
            unloaded_any = true;
        }
        if self.config.memory_mode == MemoryMode::FullUnload
            && self.backend.is_streaming_asr_loaded()
        {
            self.backend.unload_streaming_asr()?;
            unloaded_any = true;
        }
        Ok(unloaded_any)
    }

    /// Convenience wrapper calling [`Self::poll_idle_lifecycle`] with [`Instant::now`].
    pub fn tick_idle_lifecycle(&mut self) -> Result<bool, ControllerError> {
        self.poll_idle_lifecycle(Instant::now())
    }

    /// Processes a single event from `DesktopHost`.
    pub fn handle_event(&mut self, event: HostEvent) -> Result<(), ControllerError> {
        self.last_error_notified = false;
        match event {
            HostEvent::TriggerHotkeyDown {
                is_repeat,
                timestamp_ms,
            } => {
                if is_repeat {
                    return Ok(());
                }
                match self.config.trigger_mode {
                    TriggerMode::Toggle => {
                        if self.active.is_none() {
                            self.start_session()?;
                        } else {
                            self.stop_session()?;
                        }
                    }
                    TriggerMode::PushToTalk => {
                        if self.active.is_none() {
                            self.start_session()?;
                        }
                    }
                    TriggerMode::Hybrid => {
                        if self.active.is_none() {
                            self.trigger_pressed_at_ms = Some(timestamp_ms);
                            self.hybrid_latched_toggle = false;
                            self.start_session()?;
                        } else if self.hybrid_latched_toggle {
                            self.hybrid_latched_toggle = false;
                            self.trigger_pressed_at_ms = None;
                            self.stop_session()?;
                        }
                    }
                }
            }
            HostEvent::TriggerHotkeyUp { timestamp_ms } => match self.config.trigger_mode {
                TriggerMode::Toggle => {}
                TriggerMode::PushToTalk => {
                    if self.active.is_some() {
                        self.stop_session()?;
                    }
                }
                TriggerMode::Hybrid => {
                    if let Some(pressed_at) = self.trigger_pressed_at_ms.take() {
                        if self.active.is_some() {
                            let held_ms = timestamp_ms.saturating_sub(pressed_at);
                            if held_ms >= self.config.hybrid_hold_threshold_ms {
                                self.hybrid_latched_toggle = false;
                                self.stop_session()?;
                            } else {
                                self.hybrid_latched_toggle = true;
                            }
                        }
                    }
                }
            },
            HostEvent::CancelRequested => {
                if self.active.is_some() {
                    self.cancel_session();
                }
            }
            HostEvent::SafetyGuardTriggered(_) => {
                self.mark_safety_guard_tripped();
            }
            HostEvent::TrayQuitRequested => {
                if self.active.is_some() {
                    self.cancel_session();
                }
                if let Some(task) = self.gpu_reload_task.take() {
                    let _ = task.join();
                }
                if self.backend.gpu_lifecycle().is_loaded()
                    || self.backend.gpu_lifecycle().estimated_vram_bytes() > 0
                {
                    let _ = self.backend.gpu_lifecycle().unload();
                }
                self.quit_requested = true;
            }
            HostEvent::TrayOpenSettingsRequested => {
                let auto_start = self.host.get_auto_start()?;
                self.host
                    .show_settings_window(&self.config.trigger_hotkey, auto_start);
            }
            HostEvent::TrayToggleAutoStartRequested => {
                let current = self.host.get_auto_start()?;
                self.host.set_auto_start(!current)?;
            }
            HostEvent::TraySelectStreamingMode(new_mode) => {
                self.config.streaming_mode = new_mode;
                self.host.sync_streaming_mode(new_mode);
                if let Some(path) = self.config_path.as_deref() {
                    AppConfig::persist_streaming_mode(path, new_mode)?;
                }
                let suffix = if self.active.is_some() {
                    " (takes effect on next dictation)"
                } else {
                    ""
                };
                self.host.notify_tray(
                    "FlowASR Streaming Mode",
                    &format!("Active mode: {}{suffix}", new_mode.display_label()),
                );
                if new_mode.is_qwen3_chunk() && self.active.is_none() {
                    self.trigger_background_chunk_preload(new_mode);
                }
            }
            HostEvent::TrayToggleRevisionRequested => {
                let next = !self.config.enable_revision;
                self.config.enable_revision = next;
                self.host.sync_revision_enabled(next);
                if let Some(path) = self.config_path.as_deref() {
                    AppConfig::persist_enable_revision(path, next)?;
                }
                let suffix = if self.active.is_some() {
                    " (takes effect on next dictation)"
                } else {
                    ""
                };
                self.host.notify_tray(
                    "FlowASR Revision",
                    &format!(
                        "Post-Speech Revision (Qwen3-1.7B): {}{suffix}",
                        if next { "Enabled" } else { "Disabled" }
                    ),
                );
                if next && self.active.is_none() && self.config.streaming_mode.is_qwen3_chunk() {
                    let mode = self.config.streaming_mode;
                    self.trigger_background_chunk_preload(mode);
                }
            }
            HostEvent::SettingsTriggerHotkeyChanged(new_hotkey) => {
                self.host.register_trigger_hotkey(new_hotkey.clone())?;
                if let Some(path) = self.config_path.as_deref() {
                    AppConfig::persist_trigger_hotkey(path, &new_hotkey)?;
                }
                self.config.trigger_hotkey = new_hotkey;
            }
            HostEvent::SettingsAutoStartChanged(enabled) => {
                self.host.set_auto_start(enabled)?;
            }
        }
        Ok(())
    }

    /// Drains all currently queued audio frames from the active `AudioStreamHandle`, feeds them
    /// through Stage-1 `StreamingAsr`, and injects paced Live Stream deltas into the active input.
    /// Returns the number of audio frames processed.
    pub fn pump_audio(&mut self) -> Result<usize, ControllerError> {
        self.last_error_notified = false;
        let mut processed = 0usize;
        while self.active.is_some() {
            if self.host.is_session_cancelled() {
                self.cancel_session();
                break;
            }
            let next_event = {
                let Some(audio) = self.active.as_ref().and_then(|a| a.audio.as_ref()) else {
                    break;
                };
                match audio.try_recv() {
                    Ok(ev) => ev,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => AudioFrameEvent::Ended,
                }
            };

            match next_event {
                AudioFrameEvent::Pcm16k(samples) => {
                    processed += 1;
                    self.handle_audio_frame(&samples)?;
                }
                AudioFrameEvent::DeviceError(msg) => {
                    self.cancel_session();
                    self.host.notify_tray("FlowASR Audio", &msg);
                    break;
                }
                AudioFrameEvent::Ended => {
                    if let Some(active) = self.active.as_mut() {
                        active.audio = None;
                    }
                    if self.active.is_some() {
                        self.finalize_session(false)?;
                    }
                    break;
                }
            }
        }
        Ok(processed)
    }

    /// Convenience helper for seam tests with event-queue hosts.
    pub fn drain_events<E>(&mut self, source: &E) -> Result<usize, ControllerError>
    where
        E: HostEventSource,
    {
        let mut count = 0usize;
        while let Some(ev) = source.pop_event() {
            self.handle_event(ev)?;
            count += 1;
        }
        Ok(count)
    }

    fn start_session(&mut self) -> Result<(), ControllerError> {
        self.reap_finished_gpu_reload();
        let mode = self.config.streaming_mode;
        let revision_enabled = self.config.enable_revision;
        let stream = match self
            .backend
            .create_streaming_asr(mode, &self.config.personal_vocabulary)
        {
            Ok(s) => s,
            Err(err) => {
                self.trigger_pressed_at_ms = None;
                self.hybrid_latched_toggle = false;
                let msg = match (&err, mode) {
                    (InferenceError::ModelMissing(detail), StreamingMode::Qwen3Chunk) => format!(
                        "Qwen3-ASR 0.6B chunk streaming unavailable ({detail}). Check [models].second_pass_asr_model in config.toml."
                    ),
                    (InferenceError::ModelMissing(detail), StreamingMode::Qwen3Chunk1_7B) => format!(
                        "Qwen3-ASR 1.7B chunk streaming unavailable ({detail}). Check [models].second_pass_asr_1_7b_model in config.toml."
                    ),
                    (InferenceError::ModelMissing(detail), StreamingMode::RealtimeZipformer) => format!(
                        "Streaming ASR unavailable ({detail}). Check [models].streaming_zipformer_dir in config.toml."
                    ),
                    (other, _) => format!("Streaming ASR failed to start: {other}"),
                };
                self.host.notify_tray("FlowASR Streaming ASR", &msg);
                self.last_error_notified = true;
                return Err(err.into());
            }
        };
        let audio = match self.host.start_audio_capture() {
            Ok(a) => a,
            Err(err) => {
                self.trigger_pressed_at_ms = None;
                self.hybrid_latched_toggle = false;
                return Err(err.into());
            }
        };
        let id = self.next_session_id;
        self.next_session_id += 1;

        self.auto_stopped_by_long_silence = false;
        self.last_activity_at = Instant::now();
        self.active = Some(ActiveSessionState::new(
            id,
            mode,
            revision_enabled,
            stream,
            audio,
        ));

        self.host.set_session_active(true);
        if let Err(err) = self.host.set_safety_guard_active(true) {
            self.teardown_active_session(false);
            return Err(err.into());
        }
        self.host
            .update_capsule(CapsuleState::Listening { audio_level: 0.0 });

        // Kick off non-blocking parallel GPU hot-reload immediately so Live Stream types
        // right away while unloaded GPU models load in the background.
        match mode {
            StreamingMode::RealtimeZipformer => self.trigger_background_gpu_reload(),
            StreamingMode::Qwen3Chunk | StreamingMode::Qwen3Chunk1_7B => {
                self.trigger_background_chunk_preload(mode);
            }
        }
        Ok(())
    }

    fn stop_session(&mut self) -> Result<(), ControllerError> {
        self.finalize_session(true)
    }

    fn finalize_session(&mut self, drain_audio: bool) -> Result<(), ControllerError> {
        if drain_audio {
            // Drain any remaining buffered audio before closing the capture stream.
            let _ = self.pump_audio();
            if self.active.is_none() {
                return Ok(());
            }
        }
        if self.host.is_session_cancelled() {
            self.cancel_session();
            return Ok(());
        }

        if let Some(audio) = self.active.as_mut().and_then(|a| a.audio.take()) {
            audio.stop();
        }
        if let Some(active) = self.active.as_mut() {
            active.session.phase = SessionPhase::Revising;
        }
        self.host.update_capsule(CapsuleState::Revising);

        let result: Result<(), ControllerError> = (|| {
            let flushed_segment =
                if let Some(mut stream) = self.active.as_mut().and_then(|a| a.stream.take()) {
                    stream.flush_segment()?
                } else {
                    None
                };

            if self.host.is_session_cancelled() {
                return Ok(());
            }

            let final_segment = match flushed_segment {
                Some(seg) => Some(seg),
                None => self.active.as_ref().and_then(|active| {
                    (!active.uncommitted_live_text.is_empty()).then(|| Segment {
                        index: active.session.segments_completed,
                        audio_pcm_16k: Vec::new(),
                        live_stream_text: active.uncommitted_live_text.clone(),
                    })
                }),
            };

            if let Some(segment) = final_segment {
                if let Some(active) = self.active.as_mut() {
                    active.completed_segments.push(segment.clone());
                }
                self.revise_segment(&segment)?;
            }
            Ok(())
        })();

        // Always clean up active session state, Safety Guard, capsule, and idle timestamp,
        // even when `flush_segment()` or `revise_segment()` / UIPI `SendInput` fails!
        let cancelled = self.host.is_session_cancelled();
        let record_completed = result.is_ok() && !cancelled;
        self.teardown_active_session(record_completed);
        result
    }

    fn cancel_session(&mut self) {
        self.auto_stopped_by_long_silence = false;
        self.teardown_active_session(false);
    }

    fn teardown_active_session(&mut self, record_completed: bool) {
        if let Some(mut active) = self.active.take() {
            if let Some(audio) = active.audio.take() {
                audio.stop();
            }
            if !record_completed {
                if let Some(mut stream) = active.stream.take() {
                    stream.reset();
                }
            }
            if record_completed {
                self.last_completed_segments = active.completed_segments;
                active.session.phase = SessionPhase::Idle;
                self.last_completed_session = Some(active.session);
            }
        }
        let _ = self.host.set_safety_guard_active(false);
        self.host.set_session_active(false);
        self.host.update_capsule(CapsuleState::Hidden);
        self.trigger_pressed_at_ms = None;
        self.hybrid_latched_toggle = false;
        self.last_activity_at = Instant::now();
    }

    fn handle_audio_frame(&mut self, samples: &[f32]) -> Result<(), ControllerError> {
        let update = match self.active.as_mut().and_then(|a| a.stream.as_mut()) {
            Some(stream) => stream.accept_waveform_16k(samples)?,
            None => return Ok(()),
        };

        let audio_level = if update.audio_level.is_finite() {
            update.audio_level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some(active) = self.active.as_mut() {
            active.live_audio_level = audio_level;
        }
        self.host
            .update_capsule(CapsuleState::Listening { audio_level });

        // Single source of truth for speech activity: prefer Stage-1 pause VAD's `is_speech`
        // verdict when provided, falling back to the VAD-calibrated amplitude threshold.
        let had_speech_activity = match update.is_speech {
            Some(vad_speech) => vad_speech || !update.live_stream_delta.is_empty(),
            None => {
                !update.live_stream_delta.is_empty()
                    || update.completed_segment.is_some()
                    || audio_level >= SILENCE_AUDIO_LEVEL_THRESHOLD
            }
        };

        let safety_guard_tripped = self
            .active
            .as_ref()
            .is_none_or(|a| a.session.safety_guard_tripped);

        if !safety_guard_tripped {
            if let Some(full_live) = update.live_stream_replace {
                let sanitized =
                    sanitize_live_stream_text(&full_live, self.config.shift_enter_newlines);
                let normalized =
                    normalize_personal_vocabulary(&sanitized, &self.config.personal_vocabulary);
                let committed = self
                    .active
                    .as_ref()
                    .map(|a| a.committed_session_text.clone())
                    .unwrap_or_default();
                let target = join_session_transcript(&committed, &normalized);
                let applied = self.apply_minimal_diff_to_host(&target)?;
                if applied {
                    if let Some(active) = self.active.as_mut() {
                        active.uncommitted_live_text = normalized;
                    }
                }
            } else if !update.live_stream_delta.is_empty() {
                let sanitized = sanitize_live_stream_text(
                    &update.live_stream_delta,
                    self.config.shift_enter_newlines,
                );
                let _ = self.inject_text_and_record(&sanitized, true)?;
            }
        }

        if let Some(segment) = update.completed_segment {
            if let Some(active) = self.active.as_mut() {
                active.completed_segments.push(segment.clone());
            }
            let guard_tripped = self
                .active
                .as_ref()
                .is_none_or(|a| a.session.safety_guard_tripped);
            if !guard_tripped {
                self.host.update_capsule(CapsuleState::Revising);
                let revise_res = self.revise_segment(&segment);
                if self.host.is_session_cancelled() {
                    self.cancel_session();
                    return Ok(());
                }
                if let Err(err) = revise_res {
                    if let Some(active) = self.active.as_mut() {
                        active.uncommitted_live_text.clear();
                        if active.session.phase == SessionPhase::Listening {
                            self.host
                                .update_capsule(CapsuleState::Listening { audio_level });
                        }
                    }
                    return Err(err);
                }
                if let Some(active) = self.active.as_ref() {
                    if active.session.phase == SessionPhase::Listening {
                        self.host
                            .update_capsule(CapsuleState::Listening { audio_level });
                    }
                }
            } else if let Some(active) = self.active.as_mut() {
                active.uncommitted_live_text.clear();
            }
        }

        if had_speech_activity {
            if let Some(active) = self.active.as_mut() {
                active.continuous_silence_samples = 0;
            }
        } else {
            let silence_samples = if let Some(active) = self.active.as_mut() {
                active.continuous_silence_samples = active
                    .continuous_silence_samples
                    .saturating_add(samples.len() as u64);
                active.continuous_silence_samples
            } else {
                0
            };
            if let Some(limit_secs) = self.config.long_silence_auto_stop_secs {
                if limit_secs > 0
                    && (update.long_silence_auto_stop
                        || silence_samples >= limit_secs.saturating_mul(PCM_SAMPLE_RATE_HZ))
                {
                    self.auto_stopped_by_long_silence = true;
                    self.finalize_session(false)?;
                }
            }
        }

        Ok(())
    }

    fn revise_segment(&mut self, segment: &Segment) -> Result<(), ControllerError> {
        if self.host.is_session_cancelled() {
            return Ok(());
        }
        if self
            .active
            .as_ref()
            .is_none_or(|a| a.session.safety_guard_tripped)
        {
            if let Some(active) = self.active.as_mut() {
                active.uncommitted_live_text.clear();
            }
            return Ok(());
        }

        let (session_mode, revision_enabled) = self
            .active
            .as_ref()
            .map(|a| (a.streaming_mode, a.revision_enabled))
            .unwrap_or((self.config.streaming_mode, self.config.enable_revision));

        // In Qwen3 chunk-streaming modes (0.6B or 1.7B), Stage-2 second-pass ASR is always
        // skipped because the chunk stream's final flush already ran Qwen3-ASR on the full Segment.
        // Stage-3 Qwen3-1.7B Revision runs iff `revision_enabled` is checked in config / tray menu.
        if session_mode.is_qwen3_chunk() {
            let segment_text = if !segment.live_stream_text.is_empty() {
                segment.live_stream_text.clone()
            } else {
                self.active
                    .as_ref()
                    .map(|a| a.uncommitted_live_text.clone())
                    .unwrap_or_default()
            };
            let committed_snapshot = self
                .active
                .as_ref()
                .map(|a| a.committed_session_text.clone())
                .unwrap_or_default();
            let combined_transcript = join_session_transcript(&committed_snapshot, &segment_text);
            let buffer_empty = self
                .active
                .as_ref()
                .is_none_or(|a| a.session.injected_buffer.is_empty());
            if combined_transcript.is_empty() && buffer_empty {
                if let Some(active) = self.active.as_mut() {
                    active.session.segments_completed += 1;
                    active.uncommitted_live_text.clear();
                }
                return Ok(());
            }

            let target_text = if combined_transcript.is_empty() {
                String::new()
            } else if segment_text.is_empty() {
                committed_snapshot
            } else if revision_enabled {
                let rev_ready = self.ensure_revision_ready_for_chunk_mode();
                if self.host.is_session_cancelled() {
                    return Ok(());
                }
                if self
                    .active
                    .as_ref()
                    .is_none_or(|a| a.session.safety_guard_tripped)
                {
                    if let Some(active) = self.active.as_mut() {
                        active.uncommitted_live_text.clear();
                    }
                    return Ok(());
                }
                match self.compute_revision_outcome(&segment_text, &combined_transcript, rev_ready)
                {
                    RevisionOutput::Clear => String::new(),
                    RevisionOutput::Text(revised) => {
                        let vocab_normalized = normalize_personal_vocabulary(
                            &revised,
                            &self.config.personal_vocabulary,
                        );
                        format_revision_text(&vocab_normalized, self.config.shift_enter_newlines)
                    }
                }
            } else {
                let vocab_normalized = normalize_personal_vocabulary(
                    &combined_transcript,
                    &self.config.personal_vocabulary,
                );
                format_revision_text(&vocab_normalized, self.config.shift_enter_newlines)
            };

            if self.host.is_session_cancelled() {
                return Ok(());
            }

            let applied = self.apply_minimal_diff_to_host(&target_text)?;
            if applied {
                if let Some(active) = self.active.as_mut() {
                    active.committed_session_text = target_text;
                    active.uncommitted_live_text.clear();
                    active.session.segments_completed += 1;
                }
            }
            self.last_activity_at = Instant::now();
            return Ok(());
        }

        let gpu_ready = self.ensure_gpu_ready_for_revision();
        if self.host.is_session_cancelled() {
            return Ok(());
        }

        // Re-check Safety Guard in case the user interacted while awaiting in-flight GPU reload.
        if self
            .active
            .as_ref()
            .is_none_or(|a| a.session.safety_guard_tripped)
        {
            if let Some(active) = self.active.as_mut() {
                active.uncommitted_live_text.clear();
            }
            return Ok(());
        }

        let segment_text = self.resolve_segment_transcript(segment, gpu_ready);
        if self.host.is_session_cancelled() {
            return Ok(());
        }

        let committed_snapshot = self
            .active
            .as_ref()
            .map(|a| a.committed_session_text.clone())
            .unwrap_or_default();
        let combined_transcript = join_session_transcript(&committed_snapshot, &segment_text);

        let buffer_empty = self
            .active
            .as_ref()
            .is_none_or(|a| a.session.injected_buffer.is_empty());
        if combined_transcript.is_empty() && buffer_empty {
            if let Some(active) = self.active.as_mut() {
                active.session.segments_completed += 1;
                active.uncommitted_live_text.clear();
            }
            return Ok(());
        }

        // Never invoke Stage-3 LLM on empty `<raw></raw>`:
        // - If Stage-2 returned empty while Stage-1 injected spurious text, clear deterministically.
        // - If Stage-2 returned empty on a subsequent Segment, preserve already-committed text.
        let revision_outcome = if combined_transcript.is_empty() {
            RevisionOutput::Clear
        } else if segment_text.is_empty() {
            RevisionOutput::Text(committed_snapshot)
        } else if revision_enabled {
            self.compute_revision_outcome(&segment_text, &combined_transcript, gpu_ready)
        } else {
            RevisionOutput::Text(combined_transcript.clone())
        };

        if self.host.is_session_cancelled() {
            return Ok(());
        }

        let target_text = match revision_outcome {
            RevisionOutput::Clear => String::new(),
            RevisionOutput::Text(revised) => {
                let vocab_normalized =
                    normalize_personal_vocabulary(&revised, &self.config.personal_vocabulary);
                format_revision_text(&vocab_normalized, self.config.shift_enter_newlines)
            }
        };

        let applied = self.apply_minimal_diff_to_host(&target_text)?;
        if applied {
            if let Some(active) = self.active.as_mut() {
                active.committed_session_text = target_text;
                active.uncommitted_live_text.clear();
                active.session.segments_completed += 1;
            }
        }
        self.last_activity_at = Instant::now();
        Ok(())
    }

    fn resolve_segment_transcript(&mut self, segment: &Segment, gpu_ready: bool) -> String {
        let live_stream_text = if !segment.live_stream_text.is_empty() {
            segment.live_stream_text.clone()
        } else {
            self.active
                .as_ref()
                .map(|a| a.uncommitted_live_text.clone())
                .unwrap_or_default()
        };

        if gpu_ready {
            if let Some(second_pass) = self.backend.second_pass_asr() {
                if !segment.audio_pcm_16k.is_empty() {
                    let live_stream_hint =
                        (!live_stream_text.is_empty()).then_some(live_stream_text.as_str());
                    match second_pass.transcribe_segment(
                        &segment.audio_pcm_16k,
                        &self.config.personal_vocabulary,
                        live_stream_hint,
                    ) {
                        Ok(recognized) => return recognized,
                        Err(err) => {
                            self.notify_gpu_degradation(&format!(
                                "Second-pass ASR failed ({err}); continuing with Live Stream. Check config.toml."
                            ));
                        }
                    }
                }
            }
        }

        live_stream_text
    }

    fn compute_revision_outcome(
        &mut self,
        segment_text: &str,
        combined_transcript: &str,
        gpu_ready: bool,
    ) -> RevisionOutput {
        let raw_outcome = if gpu_ready {
            if let Some(engine) = self.backend.revision_engine() {
                match engine.revise(
                    combined_transcript,
                    &self.config.personal_vocabulary,
                    self.config.shift_enter_newlines,
                ) {
                    Ok(RevisionOutput::Clear) => RevisionOutput::Clear,
                    Ok(RevisionOutput::Text(text)) => parse_revision_sentinel(&text),
                    Err(err) => {
                        self.notify_gpu_degradation(&format!(
                            "Revision engine failed ({err}); keeping Live Stream text. Check config.toml."
                        ));
                        parse_revision_sentinel(combined_transcript)
                    }
                }
            } else {
                parse_revision_sentinel(combined_transcript)
            }
        } else {
            parse_revision_sentinel(combined_transcript)
        };

        match raw_outcome {
            RevisionOutput::Clear => RevisionOutput::Clear,
            RevisionOutput::Text(text) => {
                if is_session_clear_self_correction(segment_text)
                    || is_session_clear_self_correction(combined_transcript)
                {
                    RevisionOutput::Clear
                } else {
                    RevisionOutput::Text(text)
                }
            }
        }
    }

    fn has_gpu_stages(&self) -> bool {
        self.backend.second_pass_asr().is_some() || self.backend.revision_engine().is_some()
    }

    fn trigger_background_gpu_reload(&mut self) {
        self.reap_finished_gpu_reload();
        if !self.has_gpu_stages() || self.gpu_reload_task.is_some() {
            return;
        }
        if self.backend.gpu_lifecycle().is_loaded() {
            return;
        }
        let task = GpuReloadTask::spawn(
            Arc::clone(&self.backend),
            self.config.personal_vocabulary.clone(),
            self.config.shift_enter_newlines,
        );
        self.gpu_reload_task = Some(task);
    }

    fn trigger_background_chunk_preload(&mut self, mode: StreamingMode) {
        self.reap_finished_gpu_reload();
        if self.gpu_reload_task.is_some() {
            return;
        }
        let task = GpuReloadTask::spawn_for_chunk_mode(
            Arc::clone(&self.backend),
            mode,
            self.config.enable_revision,
            self.config.personal_vocabulary.clone(),
            self.config.shift_enter_newlines,
        );
        self.gpu_reload_task = Some(task);
    }

    fn ensure_revision_ready_for_chunk_mode(&mut self) -> bool {
        if self.backend.revision_engine().is_none() {
            return false;
        }
        if let Some(task) = self.gpu_reload_task.take() {
            while !task.is_finished() {
                if self.host.is_session_cancelled() {
                    self.gpu_reload_task = Some(task);
                    return false;
                }
                thread::sleep(Duration::from_millis(5));
            }
            match task.join() {
                Ok(()) => {
                    self.last_gpu_warning = None;
                    if let Some(active) = self.active.as_mut() {
                        active.gpu_degraded = false;
                    }
                    return true;
                }
                Err(err) => {
                    self.handle_gpu_load_error(err);
                    return false;
                }
            }
        }
        if self.active.as_ref().is_some_and(|a| a.gpu_degraded) {
            return false;
        }
        match self.backend.ensure_revision_ready(
            &self.config.personal_vocabulary,
            self.config.shift_enter_newlines,
        ) {
            Ok(()) => {
                self.last_gpu_warning = None;
                true
            }
            Err(err) => {
                self.handle_gpu_load_error(err);
                false
            }
        }
    }

    fn reap_finished_gpu_reload(&mut self) {
        let done = self
            .gpu_reload_task
            .as_ref()
            .is_some_and(GpuReloadTask::is_finished);
        if !done {
            return;
        }
        if let Some(task) = self.gpu_reload_task.take() {
            match task.join() {
                Ok(()) => {
                    self.last_gpu_warning = None;
                }
                Err(err) => {
                    self.handle_gpu_load_error(err);
                }
            }
        }
    }

    /// Awaits any in-flight background GPU reload before Stage-2 / Stage-3 inference.
    /// Short-circuits immediately if the user presses `Esc` while the reload is running.
    /// Returns `true` if GPU stages are loaded and ready, or `false` to degrade cleanly to Live Stream.
    fn ensure_gpu_ready_for_revision(&mut self) -> bool {
        if !self.has_gpu_stages() {
            return false;
        }

        if let Some(task) = self.gpu_reload_task.take() {
            while !task.is_finished() {
                if self.host.is_session_cancelled() {
                    // Keep the in-flight reload alive so it finishes cleanly without duplicating loads.
                    self.gpu_reload_task = Some(task);
                    return false;
                }
                thread::sleep(Duration::from_millis(5));
            }
            match task.join() {
                Ok(()) => {
                    self.last_gpu_warning = None;
                    if let Some(active) = self.active.as_mut() {
                        active.gpu_degraded = false;
                    }
                    return self.backend.gpu_lifecycle().is_loaded();
                }
                Err(err) => {
                    self.handle_gpu_load_error(err);
                    return false;
                }
            }
        }

        if self.active.as_ref().is_some_and(|a| a.gpu_degraded) {
            return false;
        }

        if self.backend.gpu_lifecycle().is_loaded() {
            return true;
        }

        // Synchronous fallback load if GPU was unloaded outside start_session().
        match self.backend.gpu_lifecycle().load() {
            Ok(()) => {
                if let Some(revision) = self.backend.revision_engine() {
                    let _ = revision.warm_system_prompt(
                        &self.config.personal_vocabulary,
                        self.config.shift_enter_newlines,
                    );
                }
                self.last_gpu_warning = None;
                self.backend.gpu_lifecycle().is_loaded()
            }
            Err(err) => {
                self.handle_gpu_load_error(err);
                false
            }
        }
    }

    fn handle_gpu_load_error(&mut self, err: InferenceError) {
        if let Some(active) = self.active.as_mut() {
            active.gpu_degraded = true;
        }
        self.notify_gpu_degradation(&format!(
            "GPU models unavailable ({err}); Live Stream continues. Check [models] in config.toml."
        ));
    }

    fn notify_gpu_degradation(&mut self, message: &str) {
        if self.last_gpu_warning.as_deref() == Some(message) {
            return;
        }
        self.last_gpu_warning = Some(message.to_string());
        self.host.notify_tray("FlowASR GPU Notice", message);
    }

    /// Injects paced text into the host and updates `InjectedBuffer` (and optionally
    /// `uncommitted_live_text`), recording exact partial progress if aborted by Safety Guard.
    /// Returns `Ok(true)` if fully injected, `Ok(false)` if aborted by Safety Guard.
    fn inject_text_and_record(
        &mut self,
        text: &str,
        append_to_uncommitted: bool,
    ) -> Result<bool, ControllerError> {
        let pace = Duration::from_millis(self.config.typing_pace_ms);
        match self
            .host
            .inject_text_paced(text, pace, self.config.shift_enter_newlines)
        {
            Ok(injected_chars) => {
                let slice: String = text.chars().take(injected_chars).collect();
                if let Some(active) = self.active.as_mut() {
                    if append_to_uncommitted {
                        active.uncommitted_live_text.push_str(&slice);
                    }
                    active.session.injected_buffer.push_str(&slice);
                }
                Ok(true)
            }
            Err(HostError::AbortedBySafetyGuard { completed }) => {
                if completed > 0 {
                    let partial: String = text.chars().take(completed).collect();
                    if let Some(active) = self.active.as_mut() {
                        if append_to_uncommitted {
                            active.uncommitted_live_text.push_str(&partial);
                        }
                        active.session.injected_buffer.push_str(&partial);
                    }
                }
                self.mark_safety_guard_tripped();
                Ok(false)
            }
            Err(other) => Err(other.into()),
        }
    }

    /// Applies the minimal-diff Backspaces + replacement suffix against the current `InjectedBuffer`.
    /// Returns `Ok(true)` if fully applied, `Ok(false)` if aborted by the Safety Guard or `Esc`.
    fn apply_minimal_diff_to_host(&mut self, target: &str) -> Result<bool, ControllerError> {
        if self.host.is_session_cancelled() {
            return Ok(false);
        }
        let diff = match self.active.as_ref() {
            Some(active) if !active.session.safety_guard_tripped => {
                plan_buffer_diff(&active.session.injected_buffer, target)
            }
            _ => return Ok(false),
        };

        if diff.is_empty() {
            return Ok(true);
        }

        let pace = Duration::from_millis(self.config.typing_pace_ms);

        if diff.backspaces > 0 {
            match self.host.send_backspaces_paced(diff.backspaces, pace) {
                Ok(sent) => {
                    if let Some(active) = self.active.as_mut() {
                        active.session.injected_buffer.pop_graphemes(sent);
                    }
                }
                Err(HostError::AbortedBySafetyGuard { completed }) => {
                    if completed > 0 {
                        if let Some(active) = self.active.as_mut() {
                            active.session.injected_buffer.pop_graphemes(completed);
                        }
                    }
                    self.mark_safety_guard_tripped();
                    return Ok(false);
                }
                Err(other) => return Err(other.into()),
            }
        }

        if !diff.replacement_suffix.is_empty() {
            return self.inject_text_and_record(&diff.replacement_suffix, false);
        }

        Ok(true)
    }

    fn mark_safety_guard_tripped(&mut self) {
        if let Some(active) = self.active.as_mut() {
            active.session.safety_guard_tripped = true;
        }
        let _ = self.host.set_safety_guard_active(false);
    }
}

impl Drop for DictationController {
    fn drop(&mut self) {
        if let Some(task) = self.gpu_reload_task.take() {
            let _ = task.join();
        }
    }
}

/// Event source abstraction allowing in-memory test hosts to feed `HostEvent`s cleanly.
pub trait HostEventSource {
    fn pop_event(&self) -> Option<HostEvent>;
}

impl<T: HostEventSource + ?Sized> HostEventSource for Arc<T> {
    fn pop_event(&self) -> Option<HostEvent> {
        (**self).pop_event()
    }
}
