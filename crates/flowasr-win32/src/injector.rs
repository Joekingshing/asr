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
    /// checking `cancel_flag` before every individual batch and sleeping `pace` between batches.
    /// On error, returns `(completed_batches, error)` so callers can keep `InjectedBuffer` exact.
    pub fn dispatch_batches_with_progress<F>(
        batches: &[InputBatch],
        pace: Duration,
        cancel_flag: &AtomicBool,
        mut send_batch: F,
    ) -> Result<usize, (usize, HostError)>
    where
        F: FnMut(&InputBatch) -> Result<(), HostError>,
    {
        let mut completed = 0usize;
        for (idx, batch) in batches.iter().enumerate() {
            if cancel_flag.load(Ordering::Acquire) {
                return Err((completed, HostError::AbortedBySafetyGuard));
            }
            if let Err(err) = send_batch(batch) {
                return Err((completed, err));
            }
            completed += 1;

            let has_more = idx + 1 < batches.len();
            if has_more && !pace.is_zero() {
                std::thread::sleep(pace);
                if cancel_flag.load(Ordering::Acquire) {
                    return Err((completed, HostError::AbortedBySafetyGuard));
                }
            }
        }
        Ok(completed)
    }

    /// Dispatches planned batches via a custom sink (used both by Win32 `SendInput` and tests),
    /// checking `cancel_flag` before every batch and sleeping `pace` between batches.
    pub fn dispatch_batches<F>(
        batches: &[InputBatch],
        pace: Duration,
        cancel_flag: &AtomicBool,
        send_batch: F,
    ) -> Result<usize, HostError>
    where
        F: FnMut(&InputBatch) -> Result<(), HostError>,
    {
        Self::dispatch_batches_with_progress(batches, pace, cancel_flag, send_batch)
            .map_err(|(_, err)| err)
    }

    #[cfg(windows)]
    pub fn inject_text_paced(
        &self,
        text: &str,
        pace: Duration,
        shift_enter_newlines: bool,
        cancel_flag: &AtomicBool,
    ) -> Result<usize, HostError> {
        self.inject_text_paced_with_progress(text, pace, shift_enter_newlines, cancel_flag)
            .map_err(|(_, err)| err)
    }

    #[cfg(windows)]
    pub fn inject_text_paced_with_progress(
        &self,
        text: &str,
        pace: Duration,
        shift_enter_newlines: bool,
        cancel_flag: &AtomicBool,
    ) -> Result<usize, (usize, HostError)> {
        let batches = plan_text_batches(text, shift_enter_newlines);
        Self::dispatch_batches_with_progress(&batches, pace, cancel_flag, send_batch_win32)
    }

    #[cfg(windows)]
    pub fn send_backspaces_paced(
        &self,
        count: usize,
        pace: Duration,
        cancel_flag: &AtomicBool,
    ) -> Result<usize, HostError> {
        self.send_backspaces_paced_with_progress(count, pace, cancel_flag)
            .map_err(|(_, err)| err)
    }

    #[cfg(windows)]
    pub fn send_backspaces_paced_with_progress(
        &self,
        count: usize,
        pace: Duration,
        cancel_flag: &AtomicBool,
    ) -> Result<usize, (usize, HostError)> {
        let batches = plan_backspace_batches(count);
        Self::dispatch_batches_with_progress(&batches, pace, cancel_flag, send_batch_win32)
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
