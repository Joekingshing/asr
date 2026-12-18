#[cfg(windows)]
use crate::safety_guard::SafetyGuardState;
#[cfg(windows)]
use flowasr_core::domain::{HostEvent, KeyboardHookPolicy, TriggerHotkey};
#[cfg(windows)]
use flowasr_core::traits::HostError;
#[cfg(windows)]
use std::cell::RefCell;
#[cfg(windows)]
use std::panic::catch_unwind;
#[cfg(windows)]
use std::ptr::null_mut;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
#[cfg(windows)]
use std::sync::mpsc::{self, Sender};
#[cfg(windows)]
use std::sync::Arc;
#[cfg(windows)]
use std::thread::{self, JoinHandle};

/// Shared lock-free state read inside the Win32 `WH_KEYBOARD_LL` callback.
#[cfg(windows)]
pub struct HookSharedState {
    pub trigger_vk: AtomicU16,
    pub session_active: AtomicBool,
    pub safety_guard: Arc<SafetyGuardState>,
    /// Non-zero Settings window `HWND` while interactively capturing a new single-key Trigger Hotkey.
    pub capture_target_hwnd: Arc<AtomicUsize>,
}

#[cfg(windows)]
impl HookSharedState {
    pub fn new(initial_hotkey: &TriggerHotkey, safety_guard: Arc<SafetyGuardState>) -> Self {
        Self {
            trigger_vk: AtomicU16::new(initial_hotkey.primary_vk()),
            session_active: AtomicBool::new(false),
            safety_guard,
            capture_target_hwnd: Arc::new(AtomicUsize::new(0)),
        }
    }
}

#[cfg(windows)]
struct HookThreadContext {
    policy: KeyboardHookPolicy,
    shared: Arc<HookSharedState>,
    event_tx: Sender<HostEvent>,
    captured_vk_pending_up: Option<u16>,
}

#[cfg(windows)]
thread_local! {
    static HOOK_CONTEXT: RefCell<Option<HookThreadContext>> = const { RefCell::new(None) };
}

/// Manages a dedicated Win32 message-pump thread running a global `WH_KEYBOARD_LL` hook
/// for single-key Trigger Hotkey suppression, active-session `Esc` cancellation, and
/// Safety Guard physical keyboard detection.
#[cfg(windows)]
pub struct KeyboardHookGuard {
    thread_id: u32,
    join_handle: Option<JoinHandle<()>>,
}

#[cfg(windows)]
impl KeyboardHookGuard {
    pub fn spawn(
        shared: Arc<HookSharedState>,
        event_tx: Sender<HostEvent>,
    ) -> Result<Self, HostError> {
        use windows_sys::Win32::Foundation::GetLastError;
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, GetMessageW, PeekMessageW, SetWindowsHookExW, TranslateMessage,
            UnhookWindowsHookEx, MSG, PM_NOREMOVE, WH_KEYBOARD_LL,
        };

        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<u32, HostError>>(1);

        let join_handle = thread::Builder::new()
            .name("flowasr-keyboard-hook".to_string())
            .spawn(move || unsafe {
                // Force creation of the thread message queue before reporting readiness.
                let mut init_msg: MSG = std::mem::zeroed();
                PeekMessageW(&mut init_msg, null_mut(), 0, 0, PM_NOREMOVE);

                let thread_id = GetCurrentThreadId();
                let initial_vk = shared.trigger_vk.load(Ordering::Acquire);
                HOOK_CONTEXT.with(|cell| {
                    *cell.borrow_mut() = Some(HookThreadContext {
                        policy: KeyboardHookPolicy::new(initial_vk),
                        shared,
                        event_tx,
                        captured_vk_pending_up: None,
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
                    let _ = ready_tx.send(Err(HostError::HookRegistration(format!(
                        "SetWindowsHookExW(WH_KEYBOARD_LL) failed with Win32 error {err}"
                    ))));
                    return;
                }

                let _ = ready_tx.send(Ok(thread_id));

                let mut msg: MSG = std::mem::zeroed();
                while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                UnhookWindowsHookEx(hhook);
                HOOK_CONTEXT.with(|cell| {
                    *cell.borrow_mut() = None;
                });
            })
            .map_err(|e| HostError::HookRegistration(format!("failed to spawn hook thread: {e}")))?;

        let thread_id = ready_rx
            .recv()
            .map_err(|_| HostError::HookRegistration("hook thread exited prematurely".into()))??;

        Ok(Self {
            thread_id,
            join_handle: Some(join_handle),
        })
    }
}

#[cfg(windows)]
impl Drop for KeyboardHookGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::UI::WindowsAndMessaging::{PostThreadMessageW, WM_QUIT};
        unsafe {
            PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0);
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(windows)]
unsafe extern "system" fn low_level_keyboard_proc(
    code: i32,
    wparam: windows_sys::Win32::Foundation::WPARAM,
    lparam: windows_sys::Win32::Foundation::LPARAM,
) -> windows_sys::Win32::Foundation::LRESULT {
    use crate::settings_window::win32_settings::WM_SETTINGS_CAPTURED_VK;
    use flowasr_core::domain::FLOWASR_INJECT_MAGIC;
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, PostMessageW, KBDLLHOOKSTRUCT, WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN,
        WM_SYSKEYUP,
    };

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

            // Ignore FlowASR's own synthetic SendInput keystrokes completely.
            if kbd.dwExtraInfo == FLOWASR_INJECT_MAGIC {
                return false;
            }

            // Absorb the matching key-up of a key just captured inside Settings.
            if !is_down && ctx.captured_vk_pending_up == Some(vk) {
                ctx.captured_vk_pending_up = None;
                return true;
            }

            // While the Settings window is capturing a new single-key Trigger Hotkey, intercept
            // the exact physical VK (distinguishing Right Alt / CapsLock / F8 / etc.) and suppress
            // its OS side effect.
            let capture_hwnd = ctx.shared.capture_target_hwnd.load(Ordering::Acquire);
            if capture_hwnd != 0 {
                if is_down {
                    if vk == 0 || (0x01..=0x06).contains(&vk) || vk > 0xFE {
                        return false;
                    }
                    ctx.captured_vk_pending_up = Some(vk);
                    ctx.shared.capture_target_hwnd.store(0, Ordering::Release);
                    PostMessageW(capture_hwnd as HWND, WM_SETTINGS_CAPTURED_VK, vk as usize, 0);
                    return true;
                }
                return false;
            }

            let configured_vk = ctx.shared.trigger_vk.load(Ordering::Acquire);
            if ctx.policy.trigger_vk() != configured_vk {
                ctx.policy.set_trigger_vk(configured_vk);
            }

            let session_active = ctx.shared.session_active.load(Ordering::Acquire);
            let safety_guard_active = ctx.shared.safety_guard.is_active();
            let decision = ctx.policy.evaluate(
                vk,
                is_down,
                kbd.dwExtraInfo,
                session_active,
                safety_guard_active,
                kbd.time as u64,
            );

            match decision.event {
                Some(HostEvent::SafetyGuardTriggered(reason)) => {
                    if ctx.shared.safety_guard.trip_if_active() {
                        let _ = ctx.event_tx.send(HostEvent::SafetyGuardTriggered(reason));
                    }
                }
                Some(HostEvent::CancelRequested) => {
                    ctx.shared.safety_guard.cancel_immediately();
                    let _ = ctx.event_tx.send(HostEvent::CancelRequested);
                }
                Some(ev) => {
                    let _ = ctx.event_tx.send(ev);
                }
                None => {}
            }

            decision.suppress_os_key
        })
    })
    .unwrap_or(false);

    if suppress {
        1
    } else {
        CallNextHookEx(null_mut(), code, wparam, lparam)
    }
}
