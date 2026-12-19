use flowasr_core::domain::{
    HookDecision, KeyboardHookPolicy, TriggerHotkey, FLOWASR_INJECT_MAGIC,
};

/// Result of processing a single low-level keyboard event in `HookInputProcessor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookProcessResult {
    /// Pass key through without emitting any host event.
    PassThrough,
    /// Suppress key at the OS level without emitting a host event (e.g. captured-key repeat/up).
    Suppress,
    /// Captured a valid Trigger Hotkey VK for the Settings window at `capture_hwnd` (suppress OS key).
    CapturedForSettings { capture_hwnd: usize, vk: u16 },
    /// Standard `KeyboardHookPolicy` evaluation outcome.
    Policy(HookDecision),
}

/// Pure, cross-platform low-level keyboard hook event processor handling loopback filtering,
/// Settings hotkey capture (including held-key auto-repeat and matching key-up absorption),
/// live hotkey reload (primary VK + modifiers), `Esc` cancel, and Safety Guard physical keys.
#[derive(Debug, Clone)]
pub struct HookInputProcessor {
    policy: KeyboardHookPolicy,
    captured_vk_pending_up: Option<u16>,
}

impl HookInputProcessor {
    pub fn new(initial_encoded_hotkey: u64) -> Self {
        let mut policy = KeyboardHookPolicy::new(0);
        policy.set_encoded_hotkey(initial_encoded_hotkey);
        Self {
            policy,
            captured_vk_pending_up: None,
        }
    }

    pub fn from_hotkey(hotkey: &TriggerHotkey) -> Self {
        Self::new(hotkey.encode_atomic())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_key(
        &mut self,
        vk: u16,
        is_down: bool,
        extra_info: usize,
        capture_hwnd: usize,
        configured_encoded_hotkey: u64,
        session_active: bool,
        safety_guard_active: bool,
        timestamp_ms: u64,
    ) -> HookProcessResult {
        // Ignore FlowASR's own synthetic SendInput keystrokes completely.
        if extra_info == FLOWASR_INJECT_MAGIC {
            return HookProcessResult::PassThrough;
        }

        // Absorb any held-key auto-repeat WM_KEYDOWN and the matching WM_KEYUP of a key just
        // captured inside Settings BEFORE `policy.evaluate` so auto-repeat cannot accidentally
        // start a Dictation Session or leave `policy.trigger_held` stuck `true`.
        if self.captured_vk_pending_up == Some(vk) {
            if !is_down {
                self.captured_vk_pending_up = None;
            }
            return HookProcessResult::Suppress;
        }

        // While the Settings window is capturing a new single-key Trigger Hotkey, intercept
        // the exact physical VK (distinguishing Right Alt / CapsLock / F8 / etc.) and suppress
        // its OS side effect.
        if capture_hwnd != 0 {
            if is_down {
                if vk == 0 || (0x01..=0x06).contains(&vk) || vk > 0xFE {
                    return HookProcessResult::PassThrough;
                }
                self.captured_vk_pending_up = Some(vk);
                return HookProcessResult::CapturedForSettings { capture_hwnd, vk };
            }
            return HookProcessResult::PassThrough;
        }

        if self.policy.encoded_hotkey() != configured_encoded_hotkey {
            self.policy.set_encoded_hotkey(configured_encoded_hotkey);
        }

        HookProcessResult::Policy(self.policy.evaluate(
            vk,
            is_down,
            extra_info,
            session_active,
            safety_guard_active,
            timestamp_ms,
        ))
    }
}

#[cfg(windows)]
mod win32_hotkey {
    use super::{HookInputProcessor, HookProcessResult};
    use crate::safety_guard::SafetyGuardState;
    use crate::win32_util::Win32HookThread;
    use flowasr_core::domain::{HostEvent, TriggerHotkey};
    use flowasr_core::traits::HostError;
    use std::cell::RefCell;
    use std::panic::catch_unwind;
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::Arc;
    use windows_sys::Win32::Foundation::{GetLastError, HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, PostMessageW, SetWindowsHookExW, UnhookWindowsHookEx, HHOOK,
        KBDLLHOOKSTRUCT, WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP,
    };

    /// Shared lock-free state read inside the Win32 `WH_KEYBOARD_LL` callback.
    pub struct HookSharedState {
        /// Atomically packed `(primary_vk, [mod0, mod1, mod2])` via `TriggerHotkey::encode_atomic`.
        pub trigger_hotkey_encoded: AtomicU64,
        pub session_active: AtomicBool,
        /// Tripped immediately inside `WH_KEYBOARD_LL` on `Esc` while `session_active` is true,
        /// allowing `DictationController` to short-circuit pending GPU work before draining events.
        pub session_cancelled: AtomicBool,
        pub safety_guard: Arc<SafetyGuardState>,
        /// Non-zero Settings window `HWND` while interactively capturing a new single-key Trigger Hotkey.
        pub capture_target_hwnd: Arc<AtomicUsize>,
    }

    impl HookSharedState {
        pub fn new(initial_hotkey: &TriggerHotkey, safety_guard: Arc<SafetyGuardState>) -> Self {
            Self {
                trigger_hotkey_encoded: AtomicU64::new(initial_hotkey.encode_atomic()),
                session_active: AtomicBool::new(false),
                session_cancelled: AtomicBool::new(false),
                safety_guard,
                capture_target_hwnd: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    struct HookThreadContext {
        processor: HookInputProcessor,
        shared: Arc<HookSharedState>,
        event_tx: Sender<HostEvent>,
    }

    thread_local! {
        static HOOK_CONTEXT: RefCell<Option<HookThreadContext>> = const { RefCell::new(None) };
    }

    struct KeyboardHookCleanup(HHOOK);

    impl Drop for KeyboardHookCleanup {
        fn drop(&mut self) {
            unsafe {
                UnhookWindowsHookEx(self.0);
            }
            HOOK_CONTEXT.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    /// Manages a dedicated Win32 message-pump thread running a global `WH_KEYBOARD_LL` hook
    /// for Trigger Hotkey suppression, active-session `Esc` cancellation, and Safety Guard
    /// physical keyboard detection.
    pub struct KeyboardHookGuard {
        _thread: Win32HookThread,
    }

    impl KeyboardHookGuard {
        pub fn spawn(
            shared: Arc<HookSharedState>,
            event_tx: Sender<HostEvent>,
        ) -> Result<Self, HostError> {
            let thread = Win32HookThread::spawn("flowasr-keyboard-hook", move || unsafe {
                let initial_encoded = shared.trigger_hotkey_encoded.load(Ordering::Acquire);
                HOOK_CONTEXT.with(|cell| {
                    *cell.borrow_mut() = Some(HookThreadContext {
                        processor: HookInputProcessor::new(initial_encoded),
                        shared,
                        event_tx,
                    });
                });

                let hmod = GetModuleHandleW(null_mut());
                let hhook = SetWindowsHookExW(
                    WH_KEYBOARD_LL,
                    Some(low_level_keyboard_proc),
                    hmod,
                    0,
                );
                if hhook.is_null() {
                    let err = GetLastError();
                    HOOK_CONTEXT.with(|cell| {
                        *cell.borrow_mut() = None;
                    });
                    return Err(HostError::HookRegistration(format!(
                        "SetWindowsHookExW(WH_KEYBOARD_LL) failed with Win32 error {err}"
                    )));
                }

                Ok(KeyboardHookCleanup(hhook))
            })?;

            Ok(Self { _thread: thread })
        }
    }

    unsafe extern "system" fn low_level_keyboard_proc(
        code: i32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        use crate::settings_window::win32_settings::WM_SETTINGS_CAPTURED_VK;

        if code < 0 {
            return CallNextHookEx(null_mut(), code, wparam, lparam);
        }

        let is_down = match wparam as u32 {
            WM_KEYDOWN | WM_SYSKEYDOWN => true,
            WM_KEYUP | WM_SYSKEYUP => false,
            _ => return CallNextHookEx(null_mut(), code, wparam, lparam),
        };

        let suppress = catch_unwind(|| {
            let kbd = &*(lparam as *const KBDLLHOOKSTRUCT);
            HOOK_CONTEXT.with(|cell| {
                let mut borrow = cell.borrow_mut();
                let Some(ctx) = borrow.as_mut() else {
                    return false;
                };

                let vk = kbd.vkCode as u16;
                let capture_hwnd = ctx.shared.capture_target_hwnd.load(Ordering::Acquire);
                let configured = ctx.shared.trigger_hotkey_encoded.load(Ordering::Acquire);
                let session_active = ctx.shared.session_active.load(Ordering::Acquire);
                let safety_guard_active = ctx.shared.safety_guard.is_active();

                match ctx.processor.process_key(
                    vk,
                    is_down,
                    kbd.dwExtraInfo,
                    capture_hwnd,
                    configured,
                    session_active,
                    safety_guard_active,
                    kbd.time as u64,
                ) {
                    HookProcessResult::PassThrough => false,
                    HookProcessResult::Suppress => true,
                    HookProcessResult::CapturedForSettings { capture_hwnd, vk } => {
                        ctx.shared.capture_target_hwnd.store(0, Ordering::Release);
                        PostMessageW(capture_hwnd as HWND, WM_SETTINGS_CAPTURED_VK, vk as usize, 0);
                        true
                    }
                    HookProcessResult::Policy(decision) => {
                        match decision.event {
                            Some(HostEvent::SafetyGuardTriggered(reason)) => {
                                if ctx.shared.safety_guard.trip_if_active() {
                                    let _ =
                                        ctx.event_tx.send(HostEvent::SafetyGuardTriggered(reason));
                                }
                            }
                            Some(HostEvent::CancelRequested) => {
                                ctx.shared.session_cancelled.store(true, Ordering::Release);
                                ctx.shared.safety_guard.cancel_immediately();
                                let _ = ctx.event_tx.send(HostEvent::CancelRequested);
                            }
                            Some(ev) => {
                                let _ = ctx.event_tx.send(ev);
                            }
                            None => {}
                        }
                        decision.suppress_os_key
                    }
                }
            })
        })
        .unwrap_or(false);

        if suppress {
            1
        } else {
            CallNextHookEx(null_mut(), code, wparam, lparam)
        }
    }
}

#[cfg(windows)]
pub use win32_hotkey::{HookSharedState, KeyboardHookGuard};
