use flowasr_core::domain::{HostEvent, SafetyGuardEvent, FLOWASR_INJECT_MAGIC};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Win32 mouse message constants mirrored for cross-platform Safety Guard policy evaluation.
pub const WM_MOUSEMOVE_MSG: u32 = 0x0200;
pub const WM_LBUTTONDOWN_MSG: u32 = 0x0201;
pub const WM_RBUTTONDOWN_MSG: u32 = 0x0204;
pub const WM_MBUTTONDOWN_MSG: u32 = 0x0207;
pub const WM_MOUSEWHEEL_MSG: u32 = 0x020A;
pub const WM_XBUTTONDOWN_MSG: u32 = 0x020B;
pub const WM_MOUSEHWHEEL_MSG: u32 = 0x020E;

/// Returns `true` for mouse interactions that can move focus, reposition the text caret,
/// or scroll/interact with UI (clicks and scroll wheel). Passive cursor movement (`WM_MOUSEMOVE`)
/// is excluded so slight accidental mouse drift does not abort Revision.
pub const fn is_safety_guard_mouse_message(msg: u32) -> bool {
    matches!(
        msg,
        WM_LBUTTONDOWN_MSG
            | WM_RBUTTONDOWN_MSG
            | WM_MBUTTONDOWN_MSG
            | WM_XBUTTONDOWN_MSG
            | WM_MOUSEWHEEL_MSG
            | WM_MOUSEHWHEEL_MSG
    )
}

/// Lock-free atomic state shared across all three Safety Guard hooks (`WH_KEYBOARD_LL`,
/// `WH_MOUSE_LL`, `EVENT_SYSTEM_FOREGROUND`) and `PacedInjector`.
///
/// Every method performs strictly lock-free atomic operations so low-level Win32 hook callbacks
/// never block or risk exceeding Windows's hook timeout.
#[derive(Debug, Default)]
pub struct SafetyGuardState {
    active: AtomicBool,
    cancelled: AtomicBool,
    armed_foreground_hwnd: AtomicUsize,
}

impl SafetyGuardState {
    pub const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            armed_foreground_hwnd: AtomicUsize::new(0),
        }
    }

    /// Arms the Safety Guard for a Dictation Session, recording the active foreground window handle
    /// and clearing any previous cancellation latch.
    pub fn arm(&self, current_foreground_hwnd: usize) {
        self.active.store(false, Ordering::Release);
        self.armed_foreground_hwnd
            .store(current_foreground_hwnd, Ordering::Release);
        self.cancelled.store(false, Ordering::Release);
        self.active.store(true, Ordering::Release);
    }

    /// Disarms the Safety Guard when a Dictation Session ends or after handling a trip.
    pub fn disarm(&self) {
        self.active.store(false, Ordering::Release);
    }

    /// Clears the cancellation latch (used when starting a fresh Dictation Session).
    pub fn reset_cancel(&self) {
        self.cancelled.store(false, Ordering::Release);
    }

    /// Immediately latches the cancellation flag (e.g. on `Esc` cancel) so any in-flight paced
    /// Backspace or text injection aborts before the very next keystroke.
    pub fn cancel_immediately(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Returns the Safety Guard atomic cancellation flag inspected before every individual
    /// Backspace and character inside `PacedInjector`.
    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.cancelled
    }

    /// Atomically trips the Safety Guard if currently active.
    ///
    /// Returns `true` only on the first trip of the current armed cycle (preventing channel event
    /// storms on rapid input), while immediately latching `cancelled = true` for `PacedInjector`.
    pub fn trip_if_active(&self) -> bool {
        if !self.active.load(Ordering::Acquire) {
            return false;
        }
        !self.cancelled.swap(true, Ordering::AcqRel)
    }

    /// Evaluates a `WH_MOUSE_LL` message and returns a `SafetyGuardTriggered(MouseInteraction)`
    /// event on the first real user mouse interaction while armed.
    pub fn evaluate_mouse_event(&self, msg: u32, extra_info: usize) -> Option<HostEvent> {
        if extra_info == FLOWASR_INJECT_MAGIC {
            return None;
        }
        if !is_safety_guard_mouse_message(msg) {
            return None;
        }
        if self.trip_if_active() {
            Some(HostEvent::SafetyGuardTriggered(
                SafetyGuardEvent::MouseInteraction,
            ))
        } else {
            None
        }
    }

    /// Evaluates an `EVENT_SYSTEM_FOREGROUND` notification and returns a
    /// `SafetyGuardTriggered(ForegroundWindowChanged)` event when focus moves to a different
    /// window while armed.
    pub fn evaluate_foreground_change(&self, new_hwnd: usize) -> Option<HostEvent> {
        if new_hwnd == 0 || !self.active.load(Ordering::Acquire) {
            return None;
        }
        let armed = self.armed_foreground_hwnd.load(Ordering::Acquire);
        if armed != 0 && new_hwnd == armed {
            return None;
        }
        if self.trip_if_active() {
            Some(HostEvent::SafetyGuardTriggered(
                SafetyGuardEvent::ForegroundWindowChanged,
            ))
        } else {
            None
        }
    }
}

#[cfg(windows)]
pub use win32_safety_guard::{current_foreground_hwnd, SafetyGuardHooks};

#[cfg(windows)]
mod win32_safety_guard {
    use super::SafetyGuardState;
    use flowasr_core::domain::HostEvent;
    use flowasr_core::traits::HostError;
    use std::cell::RefCell;
    use std::panic::catch_unwind;
    use std::ptr::null_mut;
    use std::sync::mpsc::{self, Sender};
    use std::sync::Arc;
    use std::thread::{self, JoinHandle};
    use windows_sys::Win32::Foundation::{GetLastError, HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetForegroundWindow, GetMessageW, PeekMessageW,
        PostThreadMessageW, SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx,
        EVENT_SYSTEM_FOREGROUND, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE, WH_MOUSE_LL,
        WINEVENT_OUTOFCONTEXT, WM_QUIT,
    };

    struct SafetyGuardThreadContext {
        state: Arc<SafetyGuardState>,
        event_tx: Sender<HostEvent>,
    }

    thread_local! {
        static SAFETY_GUARD_CONTEXT: RefCell<Option<SafetyGuardThreadContext>> =
            const { RefCell::new(None) };
    }

    /// Returns the current Win32 foreground window handle encoded as a `usize`.
    pub fn current_foreground_hwnd() -> usize {
        unsafe { GetForegroundWindow() as usize }
    }

    /// Dedicated Win32 hook thread owning global `WH_MOUSE_LL` and
    /// `SetWinEventHook(EVENT_SYSTEM_FOREGROUND)` hooks for the **Safety Guard**.
    ///
    /// Both hooks share `Arc<SafetyGuardState>` with `KeyboardHookGuard` (`WH_KEYBOARD_LL`) and
    /// `PacedInjector`, providing lock-free atomic cancellation before any subsequent Backspace
    /// or character is injected.
    pub struct SafetyGuardHooks {
        thread_id: u32,
        join_handle: Option<JoinHandle<()>>,
    }

    impl SafetyGuardHooks {
        pub fn spawn(
            state: Arc<SafetyGuardState>,
            event_tx: Sender<HostEvent>,
        ) -> Result<Self, HostError> {
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<u32, HostError>>(1);

            let join_handle = thread::Builder::new()
                .name("flowasr-safety-guard".to_string())
                .spawn(move || unsafe {
                    // Force creation of the thread message queue before reporting readiness.
                    let mut init_msg: MSG = std::mem::zeroed();
                    PeekMessageW(&mut init_msg, null_mut(), 0, 0, PM_NOREMOVE);

                    let thread_id = GetCurrentThreadId();
                    SAFETY_GUARD_CONTEXT.with(|cell| {
                        *cell.borrow_mut() = Some(SafetyGuardThreadContext { state, event_tx });
                    });

                    let hmod = GetModuleHandleW(null_mut());
                    let mouse_hook =
                        SetWindowsHookExW(WH_MOUSE_LL, Some(low_level_mouse_proc), hmod, 0);
                    if mouse_hook.is_null() {
                        let err = GetLastError();
                        SAFETY_GUARD_CONTEXT.with(|cell| {
                            *cell.borrow_mut() = None;
                        });
                        let _ = ready_tx.send(Err(HostError::HookRegistration(format!(
                            "SetWindowsHookExW(WH_MOUSE_LL) failed with Win32 error {err}"
                        ))));
                        return;
                    }

                    let fg_hook = SetWinEventHook(
                        EVENT_SYSTEM_FOREGROUND,
                        EVENT_SYSTEM_FOREGROUND,
                        null_mut(),
                        Some(win_event_foreground_proc),
                        0,
                        0,
                        WINEVENT_OUTOFCONTEXT,
                    );
                    if fg_hook.is_null() {
                        let err = GetLastError();
                        UnhookWindowsHookEx(mouse_hook);
                        SAFETY_GUARD_CONTEXT.with(|cell| {
                            *cell.borrow_mut() = None;
                        });
                        let _ = ready_tx.send(Err(HostError::HookRegistration(format!(
                            "SetWinEventHook(EVENT_SYSTEM_FOREGROUND) failed with Win32 error {err}"
                        ))));
                        return;
                    }

                    let _ = ready_tx.send(Ok(thread_id));

                    let mut msg: MSG = std::mem::zeroed();
                    while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }

                    UnhookWinEvent(fg_hook);
                    UnhookWindowsHookEx(mouse_hook);
                    SAFETY_GUARD_CONTEXT.with(|cell| {
                        *cell.borrow_mut() = None;
                    });
                })
                .map_err(|e| {
                    HostError::HookRegistration(format!(
                        "failed to spawn Safety Guard hook thread: {e}"
                    ))
                })?;

            let thread_id = ready_rx.recv().map_err(|_| {
                HostError::HookRegistration("Safety Guard hook thread exited prematurely".into())
            })??;

            Ok(Self {
                thread_id,
                join_handle: Some(join_handle),
            })
        }
    }

    impl Drop for SafetyGuardHooks {
        fn drop(&mut self) {
            unsafe {
                PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0);
            }
            if let Some(handle) = self.join_handle.take() {
                let _ = handle.join();
            }
        }
    }

    unsafe extern "system" fn low_level_mouse_proc(
        code: i32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if code < 0 {
            return CallNextHookEx(null_mut(), code, wparam, lparam);
        }

        let _ = catch_unwind(|| {
            let ms = &*(lparam as *const MSLLHOOKSTRUCT);
            SAFETY_GUARD_CONTEXT.with(|cell| {
                let borrow = cell.borrow();
                let Some(ctx) = borrow.as_ref() else {
                    return;
                };
                if let Some(ev) = ctx
                    .state
                    .evaluate_mouse_event(wparam as u32, ms.dwExtraInfo)
                {
                    let _ = ctx.event_tx.send(ev);
                }
            });
        });

        // Never suppress user mouse interactions.
        CallNextHookEx(null_mut(), code, wparam, lparam)
    }

    unsafe extern "system" fn win_event_foreground_proc(
        _hook: HWINEVENTHOOK,
        event: u32,
        hwnd: HWND,
        _id_object: i32,
        _id_child: i32,
        _id_event_thread: u32,
        _event_time: u32,
    ) {
        if event != EVENT_SYSTEM_FOREGROUND {
            return;
        }
        let _ = catch_unwind(|| {
            SAFETY_GUARD_CONTEXT.with(|cell| {
                let borrow = cell.borrow();
                let Some(ctx) = borrow.as_ref() else {
                    return;
                };
                if let Some(ev) = ctx.state.evaluate_foreground_change(hwnd as usize) {
                    let _ = ctx.event_tx.send(ev);
                }
            });
        });
    }
}
