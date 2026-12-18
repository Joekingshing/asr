pub mod hotkey;
pub mod injector;
pub mod safety_guard;
pub mod tray;

#[cfg(windows)]
pub mod host {
    use crate::hotkey::{HookSharedState, KeyboardHookGuard};
    use crate::injector::PacedInjector;
    use crate::safety_guard::{current_foreground_hwnd, SafetyGuardHooks, SafetyGuardState};
    use crate::tray::win32_tray::{SystemTray, TrayMessenger};
    use flowasr_core::domain::{CapsuleState, HostEvent, TriggerHotkey};
    use flowasr_core::traits::{AudioFrameEvent, AudioStreamHandle, DesktopHost, HostError};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    const NO_ABORTED_PROGRESS: usize = usize::MAX;

    /// Native Windows 11 implementation of the `DesktopHost` seam.
    pub struct Win32DesktopHost {
        hook_shared: Arc<HookSharedState>,
        safety_guard: Arc<SafetyGuardState>,
        _hook_guard: KeyboardHookGuard,
        _safety_guard_hooks: SafetyGuardHooks,
        injector: PacedInjector,
        last_aborted_progress: AtomicUsize,
        tray_messenger: TrayMessenger,
        auto_start_stub: AtomicBool,
        placeholder_tick_interval: Duration,
    }

    impl Win32DesktopHost {
        /// Initializes the native Windows System Tray (on the current thread) and installs
        /// the dedicated `WH_KEYBOARD_LL` Trigger Hotkey hook plus the `WH_MOUSE_LL` and
        /// `EVENT_SYSTEM_FOREGROUND` Safety Guard hooks.
        pub fn start(
            initial_hotkey: TriggerHotkey,
        ) -> Result<(Arc<Self>, Receiver<HostEvent>, SystemTray), HostError> {
            let (event_tx, event_rx) = mpsc::channel::<HostEvent>();
            let (tray, tray_messenger) = SystemTray::create(event_tx.clone())?;
            let safety_guard = Arc::new(SafetyGuardState::new());
            let hook_shared = Arc::new(HookSharedState::new(
                &initial_hotkey,
                Arc::clone(&safety_guard),
            ));
            let hook_guard = KeyboardHookGuard::spawn(Arc::clone(&hook_shared), event_tx.clone())?;
            let safety_guard_hooks = SafetyGuardHooks::spawn(Arc::clone(&safety_guard), event_tx)?;

            let host = Arc::new(Self {
                hook_shared,
                safety_guard,
                _hook_guard: hook_guard,
                _safety_guard_hooks: safety_guard_hooks,
                injector: PacedInjector::new(),
                last_aborted_progress: AtomicUsize::new(NO_ABORTED_PROGRESS),
                tray_messenger,
                auto_start_stub: AtomicBool::new(false),
                placeholder_tick_interval: Duration::from_millis(220),
            });

            Ok((host, event_rx, tray))
        }

        /// Exposes the shared lock-free Safety Guard state for diagnostic/seam testing.
        pub fn safety_guard_state(&self) -> &Arc<SafetyGuardState> {
            &self.safety_guard
        }

        /// Requests the System Tray message loop to exit cleanly.
        pub fn request_tray_shutdown(&self) {
            self.tray_messenger.request_shutdown();
        }
    }

    impl DesktopHost for Win32DesktopHost {
        fn register_trigger_hotkey(&self, hotkey: TriggerHotkey) -> Result<(), HostError> {
            self.hook_shared
                .trigger_vk
                .store(hotkey.primary_vk(), Ordering::Release);
            Ok(())
        }

        fn set_session_active(&self, active: bool) {
            self.hook_shared
                .session_active
                .store(active, Ordering::Release);
            if active {
                self.safety_guard.reset_cancel();
                self.last_aborted_progress
                    .store(NO_ABORTED_PROGRESS, Ordering::Release);
            }
        }

        fn set_safety_guard_active(&self, active: bool) -> Result<(), HostError> {
            if active {
                self.last_aborted_progress
                    .store(NO_ABORTED_PROGRESS, Ordering::Release);
                self.safety_guard.arm(current_foreground_hwnd());
            } else {
                self.safety_guard.disarm();
            }
            Ok(())
        }

        fn start_audio_capture(&self) -> Result<AudioStreamHandle, HostError> {
            // Walking-skeleton placeholder audio ticker (replaced by WASAPI capture in Ticket #6).
            let (tx, handle, stop_flag) = AudioStreamHandle::channel();
            let interval = self.placeholder_tick_interval;
            thread::Builder::new()
                .name("flowasr-skeleton-audio-ticker".to_string())
                .spawn(move || {
                    while !stop_flag.load(Ordering::Acquire) {
                        if tx.send(AudioFrameEvent::Pcm16k(vec![0.0; 1600])).is_err() {
                            break;
                        }
                        let mut slept = Duration::ZERO;
                        let step = Duration::from_millis(20);
                        while slept < interval && !stop_flag.load(Ordering::Acquire) {
                            thread::sleep(step);
                            slept += step;
                        }
                    }
                    let _ = tx.send(AudioFrameEvent::Ended);
                })
                .map_err(|e| {
                    HostError::AudioCapture(format!("failed to start audio ticker thread: {e}"))
                })?;

            Ok(handle)
        }

        fn inject_text_paced(
            &self,
            text: &str,
            pace: Duration,
            shift_enter_newlines: bool,
        ) -> Result<usize, HostError> {
            self.last_aborted_progress
                .store(NO_ABORTED_PROGRESS, Ordering::Release);
            self.injector
                .inject_text_paced_with_progress(
                    text,
                    pace,
                    shift_enter_newlines,
                    self.safety_guard.cancel_flag(),
                )
                .map_err(|(completed, err)| {
                    if matches!(err, HostError::AbortedBySafetyGuard) {
                        self.last_aborted_progress
                            .store(completed, Ordering::Release);
                    }
                    err
                })
        }

        fn send_backspaces_paced(&self, count: usize, pace: Duration) -> Result<usize, HostError> {
            self.last_aborted_progress
                .store(NO_ABORTED_PROGRESS, Ordering::Release);
            self.injector
                .send_backspaces_paced_with_progress(count, pace, self.safety_guard.cancel_flag())
                .map_err(|(completed, err)| {
                    if matches!(err, HostError::AbortedBySafetyGuard) {
                        self.last_aborted_progress
                            .store(completed, Ordering::Release);
                    }
                    err
                })
        }

        fn last_aborted_operation_progress(&self) -> Option<usize> {
            let val = self.last_aborted_progress.load(Ordering::Acquire);
            (val != NO_ABORTED_PROGRESS).then_some(val)
        }

        fn get_auto_start(&self) -> Result<bool, HostError> {
            Ok(self.auto_start_stub.load(Ordering::Acquire))
        }

        fn set_auto_start(&self, enabled: bool) -> Result<(), HostError> {
            self.auto_start_stub.store(enabled, Ordering::Release);
            Ok(())
        }

        fn update_capsule(&self, state: CapsuleState) {
            self.tray_messenger.update_capsule(&state);
        }

        fn notify_tray(&self, title: &str, body: &str) {
            self.tray_messenger.notify(title, body);
        }
    }
}

#[cfg(windows)]
pub use host::Win32DesktopHost;
