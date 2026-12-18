use crate::config::{AppConfig, ConfigError};
use crate::diff::plan_buffer_diff;
use crate::domain::{
    sanitize_live_stream_text, CapsuleState, DictationSession, HostEvent, InjectedBuffer,
    MemoryMode, RevisionOutput, Segment, SessionPhase, TriggerMode,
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
const SILENCE_AUDIO_LEVEL_THRESHOLD: f32 = 0.02;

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
        vocab: crate::domain::PersonalVocabulary,
    ) -> Self {
        let finished = Arc::new(AtomicBool::new(false));
        let finished_flag = Arc::clone(&finished);
        let handle = thread::Builder::new()
            .name("flowasr-gpu-reload".to_string())
            .spawn(move || {
                let result = (|| {
                    backend.gpu_lifecycle().load()?;
                    if let Some(revision) = backend.revision_engine() {
                        revision.warm_system_prompt(&vocab)?;
                    }
                    Ok(())
                })();
                finished_flag.store(true, Ordering::Release);
                result
            })
            .expect("spawn flowasr-gpu-reload thread");
        Self { finished, handle }
    }

    fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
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

/// Orchestrates Dictation Session lifecycle across the `DesktopHost` and `InferenceBackend` seams.
pub struct DictationController {
    config: AppConfig,
    config_path: Option<PathBuf>,
    host: Arc<dyn DesktopHost>,
    backend: Arc<dyn InferenceBackend>,
    active_session: Option<DictationSession>,
    last_completed_session: Option<DictationSession>,
    completed_segments: Vec<Segment>,
    last_completed_segments: Vec<Segment>,
    live_audio_level: f32,
    continuous_silence_samples: u64,
    auto_stopped_by_long_silence: bool,
    active_stream: Option<Box<dyn StreamingAsr>>,
    active_audio: Option<AudioStreamHandle>,
    committed_session_text: String,
    uncommitted_live_text: String,
    next_session_id: u64,
    trigger_pressed_at_ms: Option<u64>,
    hybrid_latched_toggle: bool,
    quit_requested: bool,
    last_activity_at: Instant,
    gpu_reload_task: Option<GpuReloadTask>,
    session_gpu_degraded: bool,
    last_gpu_warning: Option<String>,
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

        for warning in backend.startup_warnings() {
            host.notify_tray("FlowASR", &warning);
        }

        let mut controller = Self {
            config,
            config_path,
            host,
            backend,
            active_session: None,
            last_completed_session: None,
            completed_segments: Vec::new(),
            last_completed_segments: Vec::new(),
            live_audio_level: 0.0,
            continuous_silence_samples: 0,
            auto_stopped_by_long_silence: false,
            active_stream: None,
            active_audio: None,
            committed_session_text: String::new(),
            uncommitted_live_text: String::new(),
            next_session_id: 1,
            trigger_pressed_at_ms: None,
            hybrid_latched_toggle: false,
            quit_requested: false,
            last_activity_at: Instant::now(),
            gpu_reload_task: None,
            session_gpu_degraded: false,
            last_gpu_warning: None,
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
        self.active_session
            .as_ref()
            .map(|s| s.phase)
            .unwrap_or(SessionPhase::Idle)
    }

    pub fn active_session(&self) -> Option<&DictationSession> {
        self.active_session.as_ref()
    }

    pub fn last_completed_session(&self) -> Option<&DictationSession> {
        self.last_completed_session.as_ref()
    }

    /// Real-time normalized microphone amplitude (`[0.0, 1.0]`) for the active Dictation Session.
    pub fn live_audio_level(&self) -> f32 {
        self.live_audio_level
    }

    /// Pause-delimited Segments completed so far during the active Dictation Session.
    pub fn completed_segments(&self) -> &[Segment] {
        &self.completed_segments
    }

    /// Segments recorded in the most recently completed Dictation Session.
    pub fn last_completed_segments(&self) -> &[Segment] {
        &self.last_completed_segments
    }

    /// Continuous silence duration accumulated in the active Dictation Session.
    pub fn silence_elapsed(&self) -> Duration {
        Duration::from_millis(self.continuous_silence_samples.saturating_mul(1000) / PCM_SAMPLE_RATE_HZ)
    }

    /// Returns `true` if the most recent Dictation Session ended via configured long-silence auto-stop.
    pub fn auto_stopped_by_long_silence(&self) -> bool {
        self.auto_stopped_by_long_silence
    }

    pub fn is_quit_requested(&self) -> bool {
        self.quit_requested
    }

    /// Evaluates tiered idle memory unloading against `now` according to `config.memory_mode`
    /// and `config.gpu_idle_unload_secs`. Returns `Ok(true)` if any models were unloaded.
    pub fn poll_idle_lifecycle(&mut self, now: Instant) -> Result<bool, ControllerError> {
        self.reap_finished_gpu_reload();

        if self.active_session.is_some() || self.gpu_reload_task.is_some() {
            return Ok(false);
        }

        match self.config.memory_mode {
            MemoryMode::AlwaysResident => Ok(false),
            MemoryMode::TieredIdleUnload => {
                let timeout = Duration::from_secs(self.config.gpu_idle_unload_secs);
                if now.saturating_duration_since(self.last_activity_at) < timeout {
                    return Ok(false);
                }
                if self.backend.gpu_lifecycle().is_loaded() {
                    self.backend.gpu_lifecycle().unload()?;
                    return Ok(true);
                }
                Ok(false)
            }
            MemoryMode::FullUnload => {
                let timeout = Duration::from_secs(self.config.gpu_idle_unload_secs);
                if now.saturating_duration_since(self.last_activity_at) < timeout {
                    return Ok(false);
                }
                let mut unloaded_any = false;
                if self.backend.gpu_lifecycle().is_loaded() {
                    self.backend.gpu_lifecycle().unload()?;
                    unloaded_any = true;
                }
                if self.backend.is_streaming_asr_loaded() {
                    self.backend.unload_streaming_asr()?;
                    unloaded_any = true;
                }
                Ok(unloaded_any)
            }
        }
    }

    /// Convenience wrapper calling [`Self::poll_idle_lifecycle`] with [`Instant::now`].
    pub fn tick_idle_lifecycle(&mut self) -> Result<bool, ControllerError> {
        self.poll_idle_lifecycle(Instant::now())
    }

    /// Processes a single event from `DesktopHost`.
    pub fn handle_event(&mut self, event: HostEvent) -> Result<(), ControllerError> {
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
                        if self.active_session.is_none() {
                            self.start_session()?;
                        } else {
                            self.stop_session()?;
                        }
                    }
                    TriggerMode::PushToTalk => {
                        if self.active_session.is_none() {
                            self.start_session()?;
                        }
                    }
                    TriggerMode::Hybrid => {
                        if self.active_session.is_none() {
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
                    if self.active_session.is_some() {
                        self.stop_session()?;
                    }
                }
                TriggerMode::Hybrid => {
                    if let Some(pressed_at) = self.trigger_pressed_at_ms.take() {
                        if self.active_session.is_some() {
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
                if self.active_session.is_some() {
                    self.cancel_session();
                }
            }
            HostEvent::SafetyGuardTriggered(_) => {
                if let Some(session) = self.active_session.as_mut() {
                    session.safety_guard_tripped = true;
                }
                let _ = self.host.set_safety_guard_active(false);
            }
            HostEvent::TrayQuitRequested => {
                if self.active_session.is_some() {
                    self.cancel_session();
                }
                if let Some(task) = self.gpu_reload_task.take() {
                    let _ = task.join();
                }
                if self.backend.gpu_lifecycle().is_loaded() {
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
        let mut processed = 0usize;
        while let Some(audio) = self.active_audio.as_ref() {
            let next_event = match audio.try_recv() {
                Ok(ev) => ev,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => AudioFrameEvent::Ended,
            };

            match next_event {
                AudioFrameEvent::Pcm16k(samples) => {
                    processed += 1;
                    self.handle_audio_frame(&samples)?;
                }
                AudioFrameEvent::DeviceError(msg) => {
                    self.host.notify_tray("FlowASR Audio", &msg);
                    self.cancel_session();
                    self.host
                        .update_capsule(CapsuleState::Error { message: msg });
                    break;
                }
                AudioFrameEvent::Ended => {
                    self.active_audio = None;
                    if self.active_session.is_some() {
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
        let stream = match self.backend.streaming_asr().create_stream() {
            Ok(s) => s,
            Err(err) => {
                self.trigger_pressed_at_ms = None;
                self.hybrid_latched_toggle = false;
                let msg = match &err {
                    InferenceError::ModelMissing(detail) => format!(
                        "Streaming ASR unavailable ({detail}). Check [models].streaming_zipformer_dir in config.toml."
                    ),
                    other => format!("Streaming ASR failed to start: {other}"),
                };
                self.host.notify_tray("FlowASR Streaming ASR", &msg);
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

        self.active_stream = Some(stream);
        self.active_audio = Some(audio);
        self.completed_segments.clear();
        self.live_audio_level = 0.0;
        self.continuous_silence_samples = 0;
        self.auto_stopped_by_long_silence = false;
        self.committed_session_text.clear();
        self.uncommitted_live_text.clear();
        self.session_gpu_degraded = false;
        self.last_activity_at = Instant::now();
        self.active_session = Some(DictationSession {
            id,
            phase: SessionPhase::Listening,
            injected_buffer: InjectedBuffer::new(),
            segments_completed: 0,
            safety_guard_tripped: false,
        });
        self.host.set_session_active(true);
        self.host.set_safety_guard_active(true)?;
        self.host
            .update_capsule(CapsuleState::Listening { audio_level: 0.0 });

        // Kick off non-blocking parallel GPU hot-reload immediately so Live Stream types
        // right away while unloaded GPU models load in the background.
        self.trigger_background_gpu_reload();
        Ok(())
    }

    fn stop_session(&mut self) -> Result<(), ControllerError> {
        self.finalize_session(true)
    }

    fn finalize_session(&mut self, drain_audio: bool) -> Result<(), ControllerError> {
        if drain_audio {
            // Drain any remaining buffered audio before closing the capture stream.
            let _ = self.pump_audio();
            if self.active_session.is_none() {
                return Ok(());
            }
        }
        if let Some(audio) = self.active_audio.take() {
            audio.stop();
        }

        if let Some(session) = self.active_session.as_mut() {
            session.phase = SessionPhase::Revising;
        }
        self.host.update_capsule(CapsuleState::Revising);

        let flushed_segment = if let Some(mut stream) = self.active_stream.take() {
            stream.flush_segment()?
        } else {
            None
        };

        let final_segment = match flushed_segment {
            Some(seg) => Some(seg),
            None if !self.uncommitted_live_text.is_empty() => Some(Segment {
                index: self
                    .active_session
                    .as_ref()
                    .map(|s| s.segments_completed)
                    .unwrap_or(0),
                audio_pcm_16k: Vec::new(),
                live_stream_text: self.uncommitted_live_text.clone(),
            }),
            None => None,
        };

        if let Some(segment) = final_segment {
            self.completed_segments.push(segment.clone());
            self.revise_segment(&segment)?;
        }

        let _ = self.host.set_safety_guard_active(false);
        self.host.set_session_active(false);
        self.host.update_capsule(CapsuleState::Hidden);

        self.live_audio_level = 0.0;
        self.continuous_silence_samples = 0;
        self.last_completed_segments = std::mem::take(&mut self.completed_segments);
        if let Some(mut finished) = self.active_session.take() {
            finished.phase = SessionPhase::Idle;
            self.last_completed_session = Some(finished);
        }
        self.committed_session_text.clear();
        self.uncommitted_live_text.clear();
        self.trigger_pressed_at_ms = None;
        self.hybrid_latched_toggle = false;
        self.last_activity_at = Instant::now();
        Ok(())
    }

    fn cancel_session(&mut self) {
        if let Some(audio) = self.active_audio.take() {
            audio.stop();
        }
        if let Some(mut stream) = self.active_stream.take() {
            stream.reset();
        }
        let _ = self.host.set_safety_guard_active(false);
        self.host.set_session_active(false);
        self.host.update_capsule(CapsuleState::Hidden);
        self.active_session = None;
        self.completed_segments.clear();
        self.live_audio_level = 0.0;
        self.continuous_silence_samples = 0;
        self.auto_stopped_by_long_silence = false;
        self.committed_session_text.clear();
        self.uncommitted_live_text.clear();
        self.trigger_pressed_at_ms = None;
        self.hybrid_latched_toggle = false;
        self.last_activity_at = Instant::now();
    }

    fn handle_audio_frame(&mut self, samples: &[f32]) -> Result<(), ControllerError> {
        let update = match self.active_stream.as_mut() {
            Some(stream) => stream.accept_waveform_16k(samples)?,
            None => return Ok(()),
        };

        let audio_level = if update.audio_level.is_finite() {
            update.audio_level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.live_audio_level = audio_level;
        self.host
            .update_capsule(CapsuleState::Listening { audio_level });

        let had_speech_activity = !update.live_stream_delta.is_empty()
            || update.completed_segment.is_some()
            || audio_level >= SILENCE_AUDIO_LEVEL_THRESHOLD;

        let safety_guard_tripped = self
            .active_session
            .as_ref()
            .map(|s| s.safety_guard_tripped)
            .unwrap_or(true);

        if !safety_guard_tripped && !update.live_stream_delta.is_empty() {
            let sanitized = sanitize_live_stream_text(
                &update.live_stream_delta,
                self.config.shift_enter_newlines,
            );
            let pace = Duration::from_millis(self.config.typing_pace_ms);
            match self
                .host
                .inject_text_paced(&sanitized, pace, self.config.shift_enter_newlines)
            {
                Ok(injected_chars) => {
                    let injected_slice: String = sanitized.chars().take(injected_chars).collect();
                    self.uncommitted_live_text.push_str(&injected_slice);
                    if let Some(session) = self.active_session.as_mut() {
                        session.injected_buffer.push_str(&injected_slice);
                    }
                }
                Err(HostError::AbortedBySafetyGuard) => {
                    if let Some(injected_chars) = self.host.last_aborted_operation_progress() {
                        if injected_chars > 0 {
                            let partial: String = sanitized.chars().take(injected_chars).collect();
                            self.uncommitted_live_text.push_str(&partial);
                            if let Some(session) = self.active_session.as_mut() {
                                session.injected_buffer.push_str(&partial);
                            }
                        }
                    }
                    self.mark_safety_guard_tripped();
                }
                Err(other) => return Err(other.into()),
            }
        }

        if let Some(segment) = update.completed_segment {
            self.completed_segments.push(segment.clone());
            let guard_tripped = self
                .active_session
                .as_ref()
                .map(|s| s.safety_guard_tripped)
                .unwrap_or(true);
            if !guard_tripped {
                self.host.update_capsule(CapsuleState::Revising);
                self.revise_segment(&segment)?;
                if let Some(session) = self.active_session.as_ref() {
                    if session.phase == SessionPhase::Listening {
                        self.host
                            .update_capsule(CapsuleState::Listening { audio_level });
                    }
                }
            } else {
                self.uncommitted_live_text.clear();
            }
        }

        if had_speech_activity {
            self.continuous_silence_samples = 0;
        } else {
            self.continuous_silence_samples = self
                .continuous_silence_samples
                .saturating_add(samples.len() as u64);
            if let Some(limit_secs) = self.config.long_silence_auto_stop_secs {
                if limit_secs > 0
                    && self.continuous_silence_samples
                        >= limit_secs.saturating_mul(PCM_SAMPLE_RATE_HZ)
                {
                    self.auto_stopped_by_long_silence = true;
                    self.finalize_session(false)?;
                }
            }
        }

        Ok(())
    }

    fn revise_segment(&mut self, segment: &Segment) -> Result<(), ControllerError> {
        let Some(session) = self.active_session.as_ref() else {
            return Ok(());
        };
        if session.safety_guard_tripped {
            self.uncommitted_live_text.clear();
            return Ok(());
        }

        let gpu_ready = self.ensure_gpu_ready_for_revision();

        // Re-check Safety Guard in case the user interacted while awaiting in-flight GPU reload.
        if self
            .active_session
            .as_ref()
            .is_none_or(|s| s.safety_guard_tripped)
        {
            self.uncommitted_live_text.clear();
            return Ok(());
        }

        let segment_text = self.resolve_segment_transcript(segment, gpu_ready);
        let combined_transcript =
            join_session_transcript(&self.committed_session_text, &segment_text);

        let buffer_empty = self
            .active_session
            .as_ref()
            .is_none_or(|s| s.injected_buffer.is_empty());
        if combined_transcript.is_empty() && buffer_empty {
            if let Some(s) = self.active_session.as_mut() {
                s.segments_completed += 1;
            }
            self.uncommitted_live_text.clear();
            return Ok(());
        }

        let revision_outcome =
            self.compute_revision_outcome(&segment_text, &combined_transcript, gpu_ready);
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
            self.committed_session_text = target_text;
            self.uncommitted_live_text.clear();
            if let Some(s) = self.active_session.as_mut() {
                s.segments_completed += 1;
            }
        }
        self.last_activity_at = Instant::now();
        Ok(())
    }

    fn resolve_segment_transcript(&mut self, segment: &Segment, gpu_ready: bool) -> String {
        let draft = if !segment.live_stream_text.is_empty() {
            segment.live_stream_text.clone()
        } else {
            self.uncommitted_live_text.clone()
        };

        if gpu_ready {
            if let Some(second_pass) = self.backend.second_pass_asr() {
                if !segment.audio_pcm_16k.is_empty() {
                    let draft_hint = (!draft.is_empty()).then_some(draft.as_str());
                    match second_pass.transcribe_segment(
                        &segment.audio_pcm_16k,
                        &self.config.personal_vocabulary,
                        draft_hint,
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

        draft
    }

    fn compute_revision_outcome(
        &mut self,
        segment_text: &str,
        combined_transcript: &str,
        gpu_ready: bool,
    ) -> RevisionOutput {
        let raw_outcome = if gpu_ready {
            if let Some(engine) = self.backend.revision_engine() {
                match engine.revise(combined_transcript, &self.config.personal_vocabulary) {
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
        );
        self.gpu_reload_task = Some(task);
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
                    self.session_gpu_degraded = true;
                    self.notify_gpu_degradation(&format!(
                        "GPU models unavailable ({err}); Live Stream continues. Check [models] in config.toml."
                    ));
                }
            }
        }
    }

    /// Awaits any in-flight background GPU reload before Stage-2 / Stage-3 inference.
    /// Returns `true` if GPU stages are loaded and ready, or `false` to degrade cleanly to Live Stream.
    fn ensure_gpu_ready_for_revision(&mut self) -> bool {
        if !self.has_gpu_stages() {
            return false;
        }

        if let Some(task) = self.gpu_reload_task.take() {
            match task.join() {
                Ok(()) => {
                    self.last_gpu_warning = None;
                    self.session_gpu_degraded = false;
                    return self.backend.gpu_lifecycle().is_loaded();
                }
                Err(err) => {
                    self.session_gpu_degraded = true;
                    self.notify_gpu_degradation(&format!(
                        "GPU models unavailable ({err}); Live Stream continues. Check [models] in config.toml."
                    ));
                    return false;
                }
            }
        }

        if self.session_gpu_degraded {
            return false;
        }

        if self.backend.gpu_lifecycle().is_loaded() {
            return true;
        }

        // Synchronous fallback load if GPU was unloaded outside start_session().
        match self.backend.gpu_lifecycle().load() {
            Ok(()) => {
                if let Some(revision) = self.backend.revision_engine() {
                    let _ = revision.warm_system_prompt(&self.config.personal_vocabulary);
                }
                self.last_gpu_warning = None;
                self.backend.gpu_lifecycle().is_loaded()
            }
            Err(err) => {
                self.session_gpu_degraded = true;
                self.notify_gpu_degradation(&format!(
                    "GPU models unavailable ({err}); Live Stream continues. Check [models] in config.toml."
                ));
                false
            }
        }
    }

    fn notify_gpu_degradation(&mut self, message: &str) {
        if self.last_gpu_warning.as_deref() == Some(message) {
            return;
        }
        self.last_gpu_warning = Some(message.to_string());
        self.host.notify_tray("FlowASR GPU Notice", message);
    }

    /// Applies the minimal-diff Backspaces + replacement suffix against the current `InjectedBuffer`.
    /// Returns `Ok(true)` if fully applied, `Ok(false)` if aborted by the Safety Guard.
    fn apply_minimal_diff_to_host(&mut self, target: &str) -> Result<bool, ControllerError> {
        let diff = match self.active_session.as_ref() {
            Some(session) if !session.safety_guard_tripped => {
                plan_buffer_diff(&session.injected_buffer, target)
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
                    if let Some(session) = self.active_session.as_mut() {
                        session.injected_buffer.pop_graphemes(sent);
                    }
                }
                Err(HostError::AbortedBySafetyGuard) => {
                    if let Some(sent) = self.host.last_aborted_operation_progress() {
                        if sent > 0 {
                            if let Some(session) = self.active_session.as_mut() {
                                session.injected_buffer.pop_graphemes(sent);
                            }
                        }
                    }
                    self.mark_safety_guard_tripped();
                    return Ok(false);
                }
                Err(other) => return Err(other.into()),
            }
        }

        if !diff.replacement_suffix.is_empty() {
            match self.host.inject_text_paced(
                &diff.replacement_suffix,
                pace,
                self.config.shift_enter_newlines,
            ) {
                Ok(injected_chars) => {
                    if let Some(session) = self.active_session.as_mut() {
                        let slice: String = diff
                            .replacement_suffix
                            .chars()
                            .take(injected_chars)
                            .collect();
                        session.injected_buffer.push_str(&slice);
                    }
                }
                Err(HostError::AbortedBySafetyGuard) => {
                    if let Some(injected_chars) = self.host.last_aborted_operation_progress() {
                        if injected_chars > 0 {
                            if let Some(session) = self.active_session.as_mut() {
                                let slice: String = diff
                                    .replacement_suffix
                                    .chars()
                                    .take(injected_chars)
                                    .collect();
                                session.injected_buffer.push_str(&slice);
                            }
                        }
                    }
                    self.mark_safety_guard_tripped();
                    return Ok(false);
                }
                Err(other) => return Err(other.into()),
            }
        }

        Ok(true)
    }

    fn mark_safety_guard_tripped(&mut self) {
        if let Some(session) = self.active_session.as_mut() {
            session.safety_guard_tripped = true;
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
