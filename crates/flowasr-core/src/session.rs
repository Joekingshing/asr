use crate::config::{AppConfig, ConfigError};
use crate::domain::{
    sanitize_live_stream_text, CapsuleState, DictationSession, HostEvent, InjectedBuffer,
    SessionPhase, TriggerMode,
};
use crate::traits::{
    AudioFrameEvent, AudioStreamHandle, DesktopHost, HostError, InferenceBackend, InferenceError,
    StreamingAsr,
};
use std::path::{Path, PathBuf};
use std::sync::mpsc::TryRecvError;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum ControllerError {
    #[error(transparent)]
    Host(#[from] HostError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
    #[error(transparent)]
    Config(#[from] ConfigError),
}

/// Orchestrates Dictation Session lifecycle across the `DesktopHost` and `InferenceBackend` seams.
pub struct DictationController {
    config: AppConfig,
    config_path: Option<PathBuf>,
    host: Arc<dyn DesktopHost>,
    backend: Arc<dyn InferenceBackend>,
    active_session: Option<DictationSession>,
    last_completed_session: Option<DictationSession>,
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

        Ok(Self {
            config,
            config_path,
            host,
            backend,
            active_session: None,
            last_completed_session: None,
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
        let stream = self.backend.streaming_asr().create_stream()?;
        let audio = self.host.start_audio_capture()?;
        let id = self.next_session_id;
        self.next_session_id += 1;

        self.active_stream = Some(stream);
        self.active_audio = Some(audio);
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
        // Drain any remaining buffered audio before closing the capture stream.
        let _ = self.pump_audio();
        if let Some(audio) = self.active_audio.take() {
            audio.stop();
        }

        if let Some(session) = self.active_session.as_mut() {
            session.phase = SessionPhase::Revising;
        }
        self.host.update_capsule(CapsuleState::Revising);

        if let Some(mut stream) = self.active_stream.take() {
            if let Ok(Some(_segment)) = stream.flush_segment() {
                if let Some(session) = self.active_session.as_mut() {
                    session.segments_completed += 1;
                }
            }
        }

        let _ = self.host.set_safety_guard_active(false);
        self.host.set_session_active(false);
        self.host.update_capsule(CapsuleState::Hidden);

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
        self.trigger_pressed_at_ms = None;
        self.hybrid_latched_toggle = false;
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
        self.host
            .update_capsule(CapsuleState::Listening { audio_level });

        if !update.live_stream_delta.is_empty() {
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
                    if let Some(session) = self.active_session.as_mut() {
                        let injected_slice: String =
                            sanitized.chars().take(injected_chars).collect();
                        session.injected_buffer.push_str(&injected_slice);
                    }
                }
                Err(HostError::AbortedBySafetyGuard) => {
                    if let Some(session) = self.active_session.as_mut() {
                        session.safety_guard_tripped = true;
                    }
                }
                Err(other) => return Err(other.into()),
            }
        }

        if update.completed_segment.is_some() {
            if let Some(session) = self.active_session.as_mut() {
                session.segments_completed += 1;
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
