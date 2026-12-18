use crate::config::AppConfig;
use crate::domain::{
    sanitize_live_stream_text, CapsuleState, DictationSession, HostEvent, InjectedBuffer, Segment,
    SessionPhase, TriggerMode,
};
use crate::traits::{
    AudioFrameEvent, AudioStreamHandle, DesktopHost, HostError, InferenceBackend, InferenceError,
    StreamingAsr,
};
use std::sync::mpsc::TryRecvError;
use std::sync::Arc;
use std::time::Duration;

const PCM_SAMPLE_RATE_HZ: u64 = 16_000;
const SILENCE_AUDIO_LEVEL_THRESHOLD: f32 = 0.02;

#[derive(Debug, thiserror::Error)]
pub enum ControllerError {
    #[error(transparent)]
    Host(#[from] HostError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
}

/// Orchestrates Dictation Session lifecycle across the `DesktopHost` and `InferenceBackend` seams.
pub struct DictationController {
    config: AppConfig,
    host: Arc<dyn DesktopHost>,
    backend: Arc<dyn InferenceBackend>,
    active_session: Option<DictationSession>,
    last_completed_session: Option<DictationSession>,
    completed_segments: Vec<Segment>,
    last_completed_segments: Vec<Segment>,
    current_segment_live_text: String,
    live_audio_level: f32,
    continuous_silence_samples: u64,
    auto_stopped_by_long_silence: bool,
    active_stream: Option<Box<dyn StreamingAsr>>,
    active_audio: Option<AudioStreamHandle>,
    next_session_id: u64,
    trigger_pressed_at_ms: Option<u64>,
    hybrid_latched_toggle: bool,
    quit_requested: bool,
}

impl DictationController {
    pub fn new(
        config: AppConfig,
        host: Arc<dyn DesktopHost>,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ControllerError> {
        host.register_trigger_hotkey(config.trigger_hotkey.clone())?;
        host.set_session_active(false);
        host.update_capsule(CapsuleState::Hidden);

        Ok(Self {
            config,
            host,
            backend,
            active_session: None,
            last_completed_session: None,
            completed_segments: Vec::new(),
            last_completed_segments: Vec::new(),
            current_segment_live_text: String::new(),
            live_audio_level: 0.0,
            continuous_silence_samples: 0,
            auto_stopped_by_long_silence: false,
            active_stream: None,
            active_audio: None,
            next_session_id: 1,
            trigger_pressed_at_ms: None,
            hybrid_latched_toggle: false,
            quit_requested: false,
        })
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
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
                self.quit_requested = true;
            }
            HostEvent::TrayOpenSettingsRequested => {}
            HostEvent::TrayToggleAutoStartRequested => {
                let current = self.host.get_auto_start()?;
                self.host.set_auto_start(!current)?;
            }
            HostEvent::SettingsTriggerHotkeyChanged(new_hotkey) => {
                self.host.register_trigger_hotkey(new_hotkey.clone())?;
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
        let stream = match self.backend.streaming_asr().create_stream() {
            Ok(s) => s,
            Err(err) => {
                self.trigger_pressed_at_ms = None;
                self.hybrid_latched_toggle = false;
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
        self.current_segment_live_text.clear();
        self.live_audio_level = 0.0;
        self.continuous_silence_samples = 0;
        self.auto_stopped_by_long_silence = false;
        self.active_session = Some(DictationSession {
            id,
            phase: SessionPhase::Listening,
            injected_buffer: InjectedBuffer::new(),
            segments_completed: 0,
            safety_guard_tripped: false,
        });
        self.host.set_session_active(true);
        self.host
            .update_capsule(CapsuleState::Listening { audio_level: 0.0 });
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

        if let Some(mut stream) = self.active_stream.take() {
            if let Ok(Some(segment)) = stream.flush_segment() {
                self.inject_trailing_segment_suffix(&segment.live_stream_text)?;
                self.completed_segments.push(segment);
                if let Some(session) = self.active_session.as_mut() {
                    session.segments_completed += 1;
                }
            }
        }

        let _ = self.host.set_safety_guard_active(false);
        self.host.set_session_active(false);
        self.host.update_capsule(CapsuleState::Hidden);

        self.live_audio_level = 0.0;
        self.continuous_silence_samples = 0;
        self.current_segment_live_text.clear();
        self.last_completed_segments = std::mem::take(&mut self.completed_segments);
        if let Some(mut finished) = self.active_session.take() {
            finished.phase = SessionPhase::Idle;
            self.last_completed_session = Some(finished);
        }
        self.trigger_pressed_at_ms = None;
        self.hybrid_latched_toggle = false;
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
        self.current_segment_live_text.clear();
        self.live_audio_level = 0.0;
        self.continuous_silence_samples = 0;
        self.auto_stopped_by_long_silence = false;
        self.trigger_pressed_at_ms = None;
        self.hybrid_latched_toggle = false;
    }

    fn inject_live_delta(&mut self, delta: &str) -> Result<(), ControllerError> {
        if delta.is_empty() {
            return Ok(());
        }
        if self
            .active_session
            .as_ref()
            .is_some_and(|s| s.safety_guard_tripped)
        {
            return Ok(());
        }
        let sanitized = sanitize_live_stream_text(delta, self.config.shift_enter_newlines);
        let pace = Duration::from_millis(self.config.typing_pace_ms);
        match self
            .host
            .inject_text_paced(&sanitized, pace, self.config.shift_enter_newlines)
        {
            Ok(injected_chars) => {
                if let Some(session) = self.active_session.as_mut() {
                    let injected_slice: String = sanitized.chars().take(injected_chars).collect();
                    session.injected_buffer.push_str(&injected_slice);
                }
                self.current_segment_live_text.push_str(delta);
                Ok(())
            }
            Err(HostError::AbortedBySafetyGuard) => {
                if let Some(session) = self.active_session.as_mut() {
                    session.safety_guard_tripped = true;
                }
                Ok(())
            }
            Err(other) => Err(other.into()),
        }
    }

    fn inject_trailing_segment_suffix(&mut self, full_segment_text: &str) -> Result<(), ControllerError> {
        if let Some(suffix) = full_segment_text.strip_prefix(&self.current_segment_live_text) {
            if !suffix.is_empty() {
                self.inject_live_delta(suffix)?;
            }
        }
        Ok(())
    }

    fn handle_audio_frame(&mut self, samples: &[f32]) -> Result<(), ControllerError> {
        let update = match self.active_stream.as_mut() {
            Some(stream) => stream.accept_waveform_16k(samples)?,
            None => return Ok(()),
        };

        self.live_audio_level = update.audio_level.clamp(0.0, 1.0);
        self.host.update_capsule(CapsuleState::Listening {
            audio_level: self.live_audio_level,
        });

        let had_speech_activity = !update.live_stream_delta.is_empty()
            || update.completed_segment.is_some()
            || self.live_audio_level >= SILENCE_AUDIO_LEVEL_THRESHOLD;

        self.inject_live_delta(&update.live_stream_delta)?;

        if let Some(segment) = update.completed_segment {
            self.inject_trailing_segment_suffix(&segment.live_stream_text)?;
            self.completed_segments.push(segment);
            self.current_segment_live_text.clear();
            if let Some(session) = self.active_session.as_mut() {
                session.segments_completed += 1;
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
                    && self.continuous_silence_samples >= limit_secs.saturating_mul(PCM_SAMPLE_RATE_HZ)
                {
                    self.auto_stopped_by_long_silence = true;
                    self.finalize_session(false)?;
                }
            }
        }

        Ok(())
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
