use flowasr_core::domain::{
    FLOWASR_INJECT_MAGIC, VK_BACK_CODE, VK_RETURN_CODE, VK_SHIFT_CODE,
};
use flowasr_core::traits::HostError;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Platform-independent description of a single low-level keyboard event inside a `SendInput` batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEventKind {
    UnicodeDown(u16),
    UnicodeUp(u16),
    VirtualKeyDown(u16),
    VirtualKeyUp(u16),
}

/// One synthetic keystroke event tagged with `extra_info` (`FLOWASR_INJECT_MAGIC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyEvent {
    pub kind: KeyEventKind,
    pub extra_info: usize,
}

/// Atomic sequence of keyboard events submitted in a single `SendInput` call prior to pacing sleep.
/// Non-BMP characters emit both UTF-16 surrogate code units inside one `InputBatch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputBatch {
    pub events: Vec<KeyEvent>,
}

/// Converts text into per-character atomic `SendInput` batches with UTF-16 surrogate splitting
/// and single-line safety (bare `Enter` is never emitted).
pub fn plan_text_batches(text: &str, shift_enter_newlines: bool) -> Vec<InputBatch> {
    let mut batches = Vec::new();
    let mut chars = text.chars().peekable();

    while let Some(c) = chars.next() {
        let is_newline = match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                true
            }
            '\n' => true,
            _ => false,
        };

        if is_newline {
            if shift_enter_newlines {
                batches.push(InputBatch {
                    events: vec![
                        KeyEvent {
                            kind: KeyEventKind::VirtualKeyDown(VK_SHIFT_CODE),
                            extra_info: FLOWASR_INJECT_MAGIC,
                        },
                        KeyEvent {
                            kind: KeyEventKind::VirtualKeyDown(VK_RETURN_CODE),
                            extra_info: FLOWASR_INJECT_MAGIC,
                        },
                        KeyEvent {
                            kind: KeyEventKind::VirtualKeyUp(VK_RETURN_CODE),
                            extra_info: FLOWASR_INJECT_MAGIC,
                        },
                        KeyEvent {
                            kind: KeyEventKind::VirtualKeyUp(VK_SHIFT_CODE),
                            extra_info: FLOWASR_INJECT_MAGIC,
                        },
                    ],
                });
            } else {
                batches.push(unicode_char_batch(' '));
            }
        } else {
            batches.push(unicode_char_batch(c));
        }
    }

    batches
}

/// Converts a Backspace count into atomic per-keystroke `VK_BACK` batches tagged with
/// `FLOWASR_INJECT_MAGIC`.
pub fn plan_backspace_batches(count: usize) -> Vec<InputBatch> {
    (0..count)
        .map(|_| InputBatch {
            events: vec![
                KeyEvent {
                    kind: KeyEventKind::VirtualKeyDown(VK_BACK_CODE),
                    extra_info: FLOWASR_INJECT_MAGIC,
                },
                KeyEvent {
                    kind: KeyEventKind::VirtualKeyUp(VK_BACK_CODE),
                    extra_info: FLOWASR_INJECT_MAGIC,
                },
            ],
        })
        .collect()
}

fn unicode_char_batch(c: char) -> InputBatch {
    let mut utf16 = [0u16; 2];
    let units = c.encode_utf16(&mut utf16);
    let mut events = Vec::with_capacity(units.len() * 2);
    for &unit in units.iter() {
        events.push(KeyEvent {
            kind: KeyEventKind::UnicodeDown(unit),
            extra_info: FLOWASR_INJECT_MAGIC,
        });
        events.push(KeyEvent {
            kind: KeyEventKind::UnicodeUp(unit),
            extra_info: FLOWASR_INJECT_MAGIC,
        });
    }
    InputBatch { events }
}

/// Paced Unicode and Backspace injector enforcing Safety Guard cancellation between batches.
#[derive(Debug, Default, Clone, Copy)]
pub struct PacedInjector;

impl PacedInjector {
    pub const fn new() -> Self {
        Self
    }

    /// Dispatches planned batches via a custom sink (used both by Win32 `SendInput` and tests),
    /// checking `cancel_flag` before every individual batch and sleeping `pace` between batches
    /// using a high-resolution Windows waitable timer (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`,
    /// with scoped `timeBeginPeriod(1)` fallback) so 6 ms pacing is not quantized to 15.6 ms.
    ///
    /// On Safety Guard abort, returns `Err(HostError::AbortedBySafetyGuard { completed })` so
    /// callers can keep `InjectedBuffer` exact without any side-channel state.
    pub fn dispatch_batches<F>(
        batches: &[InputBatch],
        pace: Duration,
        cancel_flag: &AtomicBool,
        mut send_batch: F,
    ) -> Result<usize, HostError>
    where
        F: FnMut(&InputBatch) -> Result<(), HostError>,
    {
        let pacer = if batches.len() > 1 && !pace.is_zero() {
            Some(HighResPacer::new())
        } else {
            None
        };

        let mut completed = 0usize;
        for (idx, batch) in batches.iter().enumerate() {
            if cancel_flag.load(Ordering::Acquire) {
                return Err(HostError::AbortedBySafetyGuard { completed });
            }
            send_batch(batch)?;
            completed += 1;

            let has_more = idx + 1 < batches.len();
            if has_more && !pace.is_zero() {
                if let Some(ref p) = pacer {
                    p.sleep(pace);
                } else {
                    std::thread::sleep(pace);
                }
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(HostError::AbortedBySafetyGuard { completed });
                }
            }
        }
        Ok(completed)
    }

    #[cfg(windows)]
    pub fn inject_text_paced(
        &self,
        text: &str,
        pace: Duration,
        shift_enter_newlines: bool,
        cancel_flag: &AtomicBool,
    ) -> Result<usize, HostError> {
        let batches = plan_text_batches(text, shift_enter_newlines);
        Self::dispatch_batches(&batches, pace, cancel_flag, send_batch_win32)
    }

    #[cfg(windows)]
    pub fn send_backspaces_paced(
        &self,
        count: usize,
        pace: Duration,
        cancel_flag: &AtomicBool,
    ) -> Result<usize, HostError> {
        let batches = plan_backspace_batches(count);
        Self::dispatch_batches(&batches, pace, cancel_flag, send_batch_win32)
    }
}

/// High-resolution per-character pacer avoiding Windows's default 15.625 ms timer tick quantization.
#[cfg(windows)]
struct HighResPacer {
    inner: HighResPacerInner,
}

#[cfg(windows)]
enum HighResPacerInner {
    WaitableTimer(windows_sys::Win32::Foundation::HANDLE),
    TimePeriod {
        hmod: windows_sys::Win32::Foundation::HMODULE,
        end_period: Option<unsafe extern "system" fn(u32) -> u32>,
    },
    PlainSleep,
}

#[cfg(windows)]
impl HighResPacer {
    fn new() -> Self {
        use crate::win32_util::to_wide_null;
        use std::ptr::{null, null_mut};
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows_sys::Win32::System::Threading::{
            CreateWaitableTimerExW, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS,
        };

        unsafe {
            let timer = CreateWaitableTimerExW(
                null(),
                null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            );
            if !timer.is_null() {
                return Self {
                    inner: HighResPacerInner::WaitableTimer(timer),
                };
            }

            // Fallback on older Windows builds lacking CREATE_WAITABLE_TIMER_HIGH_RESOLUTION:
            // dynamically load winmm.dll and bracket sleeps with timeBeginPeriod(1)/timeEndPeriod(1).
            type TimePeriodFn = unsafe extern "system" fn(u32) -> u32;
            let dll_name = to_wide_null("winmm.dll");
            let hmod = LoadLibraryW(dll_name.as_ptr());
            if !hmod.is_null() {
                let begin = GetProcAddress(hmod, c"timeBeginPeriod".as_ptr().cast())
                    .map(|p| std::mem::transmute::<_, TimePeriodFn>(p));
                let end = GetProcAddress(hmod, c"timeEndPeriod".as_ptr().cast())
                    .map(|p| std::mem::transmute::<_, TimePeriodFn>(p));
                if let (Some(begin_fn), Some(end_fn)) = (begin, end) {
                    if begin_fn(1) == 0 {
                        return Self {
                            inner: HighResPacerInner::TimePeriod {
                                hmod,
                                end_period: Some(end_fn),
                            },
                        };
                    }
                }
                FreeLibrary(hmod);
            }
            let _ = null_mut::<std::ffi::c_void>();
            Self {
                inner: HighResPacerInner::PlainSleep,
            }
        }
    }

    fn sleep(&self, duration: Duration) {
        use std::ptr::null;
        use windows_sys::Win32::System::Threading::{
            SetWaitableTimer, WaitForSingleObject, INFINITE,
        };

        match self.inner {
            HighResPacerInner::WaitableTimer(handle) => {
                // Negative due time = relative delay in 100-nanosecond ticks.
                let ticks_100ns = (duration.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64;
                let due_time = -ticks_100ns;
                let ok = unsafe { SetWaitableTimer(handle, &due_time, 0, None, null(), 0) };
                if ok != 0 {
                    unsafe {
                        WaitForSingleObject(handle, INFINITE);
                    }
                } else {
                    std::thread::sleep(duration);
                }
            }
            HighResPacerInner::TimePeriod { .. } | HighResPacerInner::PlainSleep => {
                std::thread::sleep(duration);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for HighResPacer {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::{CloseHandle, FreeLibrary};

        unsafe {
            match self.inner {
                HighResPacerInner::WaitableTimer(handle) => {
                    if !handle.is_null() {
                        CloseHandle(handle);
                    }
                }
                HighResPacerInner::TimePeriod { hmod, end_period } => {
                    if let Some(end_fn) = end_period {
                        let _ = end_fn(1);
                    }
                    if !hmod.is_null() {
                        FreeLibrary(hmod);
                    }
                }
                HighResPacerInner::PlainSleep => {}
            }
        }
    }
}

#[cfg(not(windows))]
struct HighResPacer;

#[cfg(not(windows))]
impl HighResPacer {
    fn new() -> Self {
        Self
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

#[cfg(windows)]
pub mod win32_input {
    use super::{InputBatch, KeyEventKind};
    use flowasr_core::traits::HostError;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
    };

    /// Converts an `InputBatch` into Win32 `INPUT` records suitable for a single `SendInput` call.
    pub fn to_win32_inputs(batch: &InputBatch) -> Vec<INPUT> {
        batch
            .events
            .iter()
            .map(|ev| {
                let (w_vk, w_scan, dw_flags) = match ev.kind {
                    KeyEventKind::UnicodeDown(unit) => (0, unit, KEYEVENTF_UNICODE),
                    KeyEventKind::UnicodeUp(unit) => {
                        (0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
                    }
                    KeyEventKind::VirtualKeyDown(vk) => (vk, 0, 0),
                    KeyEventKind::VirtualKeyUp(vk) => (vk, 0, KEYEVENTF_KEYUP),
                };

                INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: w_vk,
                            wScan: w_scan,
                            dwFlags: dw_flags,
                            time: 0,
                            dwExtraInfo: ev.extra_info,
                        },
                    },
                }
            })
            .collect()
    }

    pub fn send_batch_win32(batch: &InputBatch) -> Result<(), HostError> {
        let inputs = to_win32_inputs(batch);
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<INPUT>() as i32,
            )
        };
        if sent != inputs.len() as u32 {
            return Err(HostError::InputInjection(format!(
                "SendInput delivered {sent} of {} events (possible UIPI restriction)",
                inputs.len()
            )));
        }
        Ok(())
    }
}

#[cfg(windows)]
use win32_input::send_batch_win32;
