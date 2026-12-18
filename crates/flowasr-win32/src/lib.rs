pub mod hotkey;
pub mod injector;
pub mod tray;

#[cfg(windows)]
pub mod host {
    use crate::hotkey::{HookSharedState, KeyboardHookGuard};
    use crate::injector::PacedInjector;
    use crate::tray::win32_tray::{SystemTray, TrayMessenger};
    use flowasr_core::domain::{CapsuleState, HostEvent, TriggerHotkey};
    use flowasr_core::traits::{AudioFrameEvent, AudioStreamHandle, DesktopHost, HostError};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    /// Native Windows 11 implementation of the `DesktopHost` seam.
    pub struct Win32DesktopHost {
        hook_shared: Arc<HookSharedState>,
        _hook_guard: KeyboardHookGuard,
        injector: PacedInjector,
        tray_messenger: TrayMessenger,
        auto_start_stub: AtomicBool,
        placeholder_tick_interval: Duration,
    }

    impl Win32DesktopHost {
        /// Initializes the native Windows System Tray (on the current thread) and installs
        /// the dedicated `WH_KEYBOARD_LL` Trigger Hotkey hook thread.
        pub fn start(
            initial_hotkey: TriggerHotkey,
        ) -> Result<(Arc<Self>, Receiver<HostEvent>, SystemTray), HostError> {
            let (event_tx, event_rx) = mpsc::channel::<HostEvent>();
            let (tray, tray_messenger) = SystemTray::create(event_tx.clone())?;
            let hook_shared = Arc::new(HookSharedState::new(&initial_hotkey));
            let hook_guard = KeyboardHookGuard::spawn(Arc::clone(&hook_shared), event_tx)?;

            let host = Arc::new(Self {
                hook_shared,
                _hook_guard: hook_guard,
                injector: PacedInjector::new(),
                tray_messenger,
                auto_start_stub: AtomicBool::new(false),
                placeholder_tick_interval: Duration::from_millis(220),
            });

            Ok((host, event_rx, tray))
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
                self.hook_shared
                    .safety_guard_cancel
                    .store(false, Ordering::Release);
            }
        }

        fn set_safety_guard_active(&self, active: bool) -> Result<(), HostError> {
            if active {
                self.hook_shared
                    .safety_guard_cancel
                    .store(false, Ordering::Release);
            }
            self.hook_shared
                .safety_guard_active
                .store(active, Ordering::Release);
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
            self.injector.inject_text_paced(
                text,
                pace,
                shift_enter_newlines,
                &self.hook_shared.safety_guard_cancel,
            )
        }

        fn send_backspaces_paced(&self, count: usize, pace: Duration) -> Result<usize, HostError> {
            self.injector.send_backspaces_paced(
                count,
                pace,
                &self.hook_shared.safety_guard_cancel,
            )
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
