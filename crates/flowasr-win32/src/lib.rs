pub mod audio;
pub mod autostart;
pub mod capsule;
pub mod hotkey;
pub mod injector;
pub mod safety_guard;
pub mod settings_window;
pub mod tray;
#[cfg(windows)]
pub(crate) mod win32_util;

#[cfg(windows)]
pub mod host {
    use crate::audio::win32_wasapi;
    use crate::autostart::win32_autostart::AutoStartRegistry;
    use crate::hotkey::{HookSharedState, KeyboardHookGuard};
    use crate::injector::PacedInjector;
    use crate::safety_guard::{current_foreground_hwnd, SafetyGuardHooks, SafetyGuardState};
    use crate::tray::win32_tray::{SystemTray, TrayMessenger};
    use flowasr_core::domain::{CapsuleState, HostEvent, StreamingMode, TriggerHotkey};
    use flowasr_core::traits::{AudioStreamHandle, DesktopHost, HostError};
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Receiver};
    use std::sync::Arc;
    use std::time::Duration;

    /// Native Windows 11 implementation of the `DesktopHost` seam.
    pub struct Win32DesktopHost {
        hook_shared: Arc<HookSharedState>,
        safety_guard: Arc<SafetyGuardState>,
        _hook_guard: KeyboardHookGuard,
        _safety_guard_hooks: SafetyGuardHooks,
        injector: PacedInjector,
        tray_messenger: TrayMessenger,
        autostart: AutoStartRegistry,
    }

    impl Win32DesktopHost {
        /// Initializes the native Windows System Tray (on the current thread), bottom status
        /// capsule, lazily-created Settings window, current-user Windows `Run` auto-start
        /// persistence, the dedicated `WH_KEYBOARD_LL` Trigger Hotkey hook thread, and the
        /// `WH_MOUSE_LL` / `EVENT_SYSTEM_FOREGROUND` Safety Guard hooks.
        pub fn start(
            initial_hotkey: TriggerHotkey,
        ) -> Result<(Arc<Self>, Receiver<HostEvent>, SystemTray), HostError> {
            Self::start_with_autostart(initial_hotkey, AutoStartRegistry::new())
        }

        /// Initializes `Win32DesktopHost` using a custom `AutoStartRegistry` target (enables
        /// isolated registry tests without modifying the user's real `FlowASR` Run entry).
        pub fn start_with_autostart(
            initial_hotkey: TriggerHotkey,
            autostart: AutoStartRegistry,
        ) -> Result<(Arc<Self>, Receiver<HostEvent>, SystemTray), HostError> {
            let (event_tx, event_rx) = mpsc::channel::<HostEvent>();
            let initial_auto_start = autostart.is_enabled().unwrap_or(false);
            let safety_guard = Arc::new(SafetyGuardState::new());
            let hook_shared = Arc::new(HookSharedState::new(
                &initial_hotkey,
                Arc::clone(&safety_guard),
            ));
            let (tray, tray_messenger) = SystemTray::create(
                event_tx.clone(),
                initial_hotkey,
                initial_auto_start,
                Arc::clone(&hook_shared.capture_target_hwnd),
            )?;
            let hook_guard = KeyboardHookGuard::spawn(Arc::clone(&hook_shared), event_tx.clone())?;
            let safety_guard_hooks = SafetyGuardHooks::spawn(Arc::clone(&safety_guard), event_tx)?;

            let host = Arc::new(Self {
                hook_shared,
                safety_guard,
                _hook_guard: hook_guard,
                _safety_guard_hooks: safety_guard_hooks,
                injector: PacedInjector::new(),
                tray_messenger,
                autostart,
            });

            Ok((host, event_rx, tray))
        }

        /// Returns whether the System Tray menu's `Auto-Start on Login` item is currently checked.
        pub fn is_tray_auto_start_checked(&self) -> bool {
            self.tray_messenger.is_auto_start_checked()
        }

        /// Exposes the shared lock-free Safety Guard state for diagnostic/seam testing.
        pub fn safety_guard_state(&self) -> &Arc<SafetyGuardState> {
            &self.safety_guard
        }

        /// Exposes the shared lock-free keyboard hook state for diagnostic/seam testing.
        pub fn hook_shared_state(&self) -> &Arc<HookSharedState> {
            &self.hook_shared
        }

        /// Requests the System Tray message loop to exit cleanly.
        pub fn request_tray_shutdown(&self) {
            self.tray_messenger.request_shutdown();
        }
    }

    impl DesktopHost for Win32DesktopHost {
        fn register_trigger_hotkey(&self, hotkey: TriggerHotkey) -> Result<(), HostError> {
            self.hook_shared
                .trigger_hotkey_encoded
                .store(hotkey.encode_atomic(), Ordering::Release);
            self.tray_messenger.sync_hotkey(&hotkey);
            Ok(())
        }

        fn set_session_active(&self, active: bool) {
            if active {
                self.hook_shared
                    .session_cancelled
                    .store(false, Ordering::Release);
                self.safety_guard.reset_cancel();
            }
            self.hook_shared
                .session_active
                .store(active, Ordering::Release);
        }

        fn is_session_cancelled(&self) -> bool {
            self.hook_shared.session_cancelled.load(Ordering::Acquire)
        }

        fn set_safety_guard_active(&self, active: bool) -> Result<(), HostError> {
            if active {
                self.safety_guard.arm(current_foreground_hwnd());
            } else {
                self.safety_guard.disarm();
            }
            Ok(())
        }

        fn start_audio_capture(&self) -> Result<AudioStreamHandle, HostError> {
            win32_wasapi::start_wasapi_capture()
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
                self.safety_guard.cancel_flag(),
            )
        }

        fn send_backspaces_paced(&self, count: usize, pace: Duration) -> Result<usize, HostError> {
            self.injector
                .send_backspaces_paced(count, pace, self.safety_guard.cancel_flag())
        }

        fn get_auto_start(&self) -> Result<bool, HostError> {
            self.autostart.is_enabled()
        }

        fn set_auto_start(&self, enabled: bool) -> Result<(), HostError> {
            if let Err(err) = self.autostart.set_enabled_for_current_exe(enabled) {
                // Revert any optimistic Settings checkbox / tray visual state to match real registry state.
                let actual = self.autostart.is_enabled().unwrap_or(!enabled);
                self.tray_messenger.sync_auto_start(actual);
                return Err(err);
            }
            self.tray_messenger.sync_auto_start(enabled);
            Ok(())
        }

        fn update_capsule(&self, state: CapsuleState) {
            self.tray_messenger.update_capsule(&state);
        }

        fn show_settings_window(&self, hotkey: &TriggerHotkey, auto_start: bool) {
            self.tray_messenger.open_settings(hotkey, auto_start);
        }

        fn sync_streaming_mode(&self, mode: StreamingMode) {
            self.tray_messenger.sync_streaming_mode(mode);
        }

        fn sync_revision_enabled(&self, enabled: bool) {
            self.tray_messenger.sync_revision_enabled(enabled);
        }

        fn notify_tray(&self, title: &str, body: &str) {
            self.tray_messenger.notify(title, body);
        }
    }
}

#[cfg(windows)]
pub use host::Win32DesktopHost;
#[cfg(windows)]
pub use tray::win32_tray::{
    notify_existing_instance_to_open_settings, InstanceAcquisition, SingleInstanceGuard,
};
