use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;
use unicode_segmentation::UnicodeSegmentation;

/// Loopback tag placed in Win32 `KEYBDINPUT.dwExtraInfo` on every keystroke injected by FlowASR.
/// Low-level keyboard hooks inspect this tag so synthetic typing never triggers the Trigger Hotkey
/// or trips the Safety Guard.
pub const FLOWASR_INJECT_MAGIC: usize = 0x464C_4F57_4153_5201;

/// Win32 virtual key code for `Escape`.
pub const VK_ESCAPE_CODE: u16 = 0x1B;
/// Win32 virtual key code for `Backspace`.
pub const VK_BACK_CODE: u16 = 0x08;
/// Win32 virtual key code for `Return` (`Enter`).
pub const VK_RETURN_CODE: u16 = 0x0D;
/// Win32 virtual key code for `Shift`.
pub const VK_SHIFT_CODE: u16 = 0x10;

/// Single keyboard key supported for a Trigger Hotkey.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TriggerKey {
    RightAlt,
    LeftAlt,
    RightCtrl,
    LeftCtrl,
    RightShift,
    LeftShift,
    CapsLock,
    Pause,
    ScrollLock,
    Insert,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    F13,
    F14,
    F15,
    F16,
    F17,
    F18,
    F19,
    F20,
    F21,
    F22,
    F23,
    F24,
    /// Any other Win32 virtual-key code (0x01..=0xFE).
    VirtualKey(u16),
}

impl TriggerKey {
    /// Returns the Windows virtual-key code (`VK_*`) for this key.
    pub const fn vk_code(self) -> u16 {
        match self {
            Self::RightAlt => 0xA5,   // VK_RMENU
            Self::LeftAlt => 0xA4,    // VK_LMENU
            Self::RightCtrl => 0xA3,  // VK_RCONTROL
            Self::LeftCtrl => 0xA2,   // VK_LCONTROL
            Self::RightShift => 0xA1, // VK_RSHIFT
            Self::LeftShift => 0xA0,  // VK_LSHIFT
            Self::CapsLock => 0x14,   // VK_CAPITAL
            Self::Pause => 0x13,      // VK_PAUSE
            Self::ScrollLock => 0x91, // VK_SCROLL
            Self::Insert => 0x2D,     // VK_INSERT
            Self::F1 => 0x70,
            Self::F2 => 0x71,
            Self::F3 => 0x72,
            Self::F4 => 0x73,
            Self::F5 => 0x74,
            Self::F6 => 0x75,
            Self::F7 => 0x76,
            Self::F8 => 0x77,
            Self::F9 => 0x78,
            Self::F10 => 0x79,
            Self::F11 => 0x7A,
            Self::F12 => 0x7B,
            Self::F13 => 0x7C,
            Self::F14 => 0x7D,
            Self::F15 => 0x7E,
            Self::F16 => 0x7F,
            Self::F17 => 0x80,
            Self::F18 => 0x81,
            Self::F19 => 0x82,
            Self::F20 => 0x83,
            Self::F21 => 0x84,
            Self::F22 => 0x85,
            Self::F23 => 0x86,
            Self::F24 => 0x87,
            Self::VirtualKey(vk) => vk,
        }
    }

    /// Converts a Windows virtual-key code into a `TriggerKey`.
    pub const fn from_vk_code(vk: u16) -> Option<Self> {
        if vk == 0 || vk > 0xFE {
            return None;
        }
        Some(match vk {
            0xA5 => Self::RightAlt,
            0xA4 => Self::LeftAlt,
            0xA3 => Self::RightCtrl,
            0xA2 => Self::LeftCtrl,
            0xA1 => Self::RightShift,
            0xA0 => Self::LeftShift,
            0x14 => Self::CapsLock,
            0x13 => Self::Pause,
            0x91 => Self::ScrollLock,
            0x2D => Self::Insert,
            0x70 => Self::F1,
            0x71 => Self::F2,
            0x72 => Self::F3,
            0x73 => Self::F4,
            0x74 => Self::F5,
            0x75 => Self::F6,
            0x76 => Self::F7,
            0x77 => Self::F8,
            0x78 => Self::F9,
            0x79 => Self::F10,
            0x7A => Self::F11,
            0x7B => Self::F12,
            0x7C => Self::F13,
            0x7D => Self::F14,
            0x7E => Self::F15,
            0x7F => Self::F16,
            0x80 => Self::F17,
            0x81 => Self::F18,
            0x82 => Self::F19,
            0x83 => Self::F20,
            0x84 => Self::F21,
            0x85 => Self::F22,
            0x86 => Self::F23,
            0x87 => Self::F24,
            other => Self::VirtualKey(other),
        })
    }
}

impl fmt::Display for TriggerKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RightAlt => f.write_str("Right Alt"),
            Self::LeftAlt => f.write_str("Left Alt"),
            Self::RightCtrl => f.write_str("Right Ctrl"),
            Self::LeftCtrl => f.write_str("Left Ctrl"),
            Self::RightShift => f.write_str("Right Shift"),
            Self::LeftShift => f.write_str("Left Shift"),
            Self::CapsLock => f.write_str("CapsLock"),
            Self::Pause => f.write_str("Pause"),
            Self::ScrollLock => f.write_str("ScrollLock"),
            Self::Insert => f.write_str("Insert"),
            Self::F1 => f.write_str("F1"),
            Self::F2 => f.write_str("F2"),
            Self::F3 => f.write_str("F3"),
            Self::F4 => f.write_str("F4"),
            Self::F5 => f.write_str("F5"),
            Self::F6 => f.write_str("F6"),
            Self::F7 => f.write_str("F7"),
            Self::F8 => f.write_str("F8"),
            Self::F9 => f.write_str("F9"),
            Self::F10 => f.write_str("F10"),
            Self::F11 => f.write_str("F11"),
            Self::F12 => f.write_str("F12"),
            Self::F13 => f.write_str("F13"),
            Self::F14 => f.write_str("F14"),
            Self::F15 => f.write_str("F15"),
            Self::F16 => f.write_str("F16"),
            Self::F17 => f.write_str("F17"),
            Self::F18 => f.write_str("F18"),
            Self::F19 => f.write_str("F19"),
            Self::F20 => f.write_str("F20"),
            Self::F21 => f.write_str("F21"),
            Self::F22 => f.write_str("F22"),
            Self::F23 => f.write_str("F23"),
            Self::F24 => f.write_str("F24"),
            Self::VirtualKey(vk) => write!(f, "VK_0x{vk:02X}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid Trigger Hotkey '{0}'")]
pub struct ParseTriggerHotkeyError(pub String);

impl FromStr for TriggerKey {
    type Err = ParseTriggerHotkeyError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        let normalized: String = trimmed
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
            .flat_map(char::to_lowercase)
            .collect();

        let key = match normalized.as_str() {
            "rightalt" | "ralt" | "vkrmenu" | "rmenu" => Self::RightAlt,
            "leftalt" | "lalt" | "vklmenu" | "lmenu" => Self::LeftAlt,
            "rightctrl" | "rightcontrol" | "rctrl" | "vkrcontrol" => Self::RightCtrl,
            "leftctrl" | "leftcontrol" | "lctrl" | "vklcontrol" => Self::LeftCtrl,
            "rightshift" | "rshift" | "vkrshift" => Self::RightShift,
            "leftshift" | "lshift" | "vklshift" => Self::LeftShift,
            "capslock" | "caps" | "vkcapital" => Self::CapsLock,
            "pause" | "pausebreak" | "vkpause" => Self::Pause,
            "scrolllock" | "vkscroll" => Self::ScrollLock,
            "insert" | "ins" | "vkinsert" => Self::Insert,
            "f1" => Self::F1,
            "f2" => Self::F2,
            "f3" => Self::F3,
            "f4" => Self::F4,
            "f5" => Self::F5,
            "f6" => Self::F6,
            "f7" => Self::F7,
            "f8" => Self::F8,
            "f9" => Self::F9,
            "f10" => Self::F10,
            "f11" => Self::F11,
            "f12" => Self::F12,
            "f13" => Self::F13,
            "f14" => Self::F14,
            "f15" => Self::F15,
            "f16" => Self::F16,
            "f17" => Self::F17,
            "f18" => Self::F18,
            "f19" => Self::F19,
            "f20" => Self::F20,
            "f21" => Self::F21,
            "f22" => Self::F22,
            "f23" => Self::F23,
            "f24" => Self::F24,
            _ => {
                if let Some(hex) = trimmed
                    .strip_prefix("VK_0x")
                    .or_else(|| trimmed.strip_prefix("vk_0x"))
                    .or_else(|| trimmed.strip_prefix("0x"))
                {
                    if let Ok(code) = u16::from_str_radix(hex, 16) {
                        if let Some(k) = Self::from_vk_code(code) {
                            return Ok(k);
                        }
                    }
                }
                return Err(ParseTriggerHotkeyError(raw.to_string()));
            }
        };
        Ok(key)
    }
}

/// The user-configured Trigger Hotkey (single key or key combination) that starts and stops a
/// Dictation Session.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TriggerHotkey {
    pub key: TriggerKey,
    pub modifiers: Vec<TriggerKey>,
}

impl TriggerHotkey {
    pub const fn single(key: TriggerKey) -> Self {
        Self {
            key,
            modifiers: Vec::new(),
        }
    }

    pub const fn right_alt() -> Self {
        Self::single(TriggerKey::RightAlt)
    }

    pub fn is_single_key(&self) -> bool {
        self.modifiers.is_empty()
    }

    pub const fn primary_vk(&self) -> u16 {
        self.key.vk_code()
    }
}

impl Default for TriggerHotkey {
    fn default() -> Self {
        Self::right_alt()
    }
}

impl fmt::Display for TriggerHotkey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for modifier in &self.modifiers {
            write!(f, "{modifier}+")?;
        }
        write!(f, "{}", self.key)
    }
}

impl FromStr for TriggerHotkey {
    type Err = ParseTriggerHotkeyError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ParseTriggerHotkeyError(raw.to_string()));
        }
        let parts: Vec<&str> = trimmed.split('+').map(str::trim).collect();
        if parts.iter().any(|p| p.is_empty()) {
            return Err(ParseTriggerHotkeyError(raw.to_string()));
        }
        let (&last, prefix) = parts
            .split_last()
            .ok_or_else(|| ParseTriggerHotkeyError(raw.to_string()))?;
        let key = TriggerKey::from_str(last).map_err(|_| ParseTriggerHotkeyError(raw.to_string()))?;
        let mut modifiers = Vec::with_capacity(prefix.len());
        for part in prefix {
            let m = TriggerKey::from_str(part)
                .map_err(|_| ParseTriggerHotkeyError(raw.to_string()))?;
            modifiers.push(m);
        }
        Ok(Self { key, modifiers })
    }
}

impl Serialize for TriggerHotkey {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for TriggerHotkey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        TriggerHotkey::from_str(&s).map_err(serde::de::Error::custom)
    }
}

/// How the Trigger Hotkey activates and stops a Dictation Session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum TriggerMode {
    /// Press once to start a Dictation Session, press again to stop (default).
    #[default]
    Toggle,
    /// Hold to dictate, release to stop.
    PushToTalk,
    /// Short tap latches into Toggle mode; holding past threshold stops on release.
    Hybrid,
}

/// Model memory residency strategy for local inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryMode {
    /// Streaming ASR stays warm; GPU models unload after idle timeout (default).
    #[default]
    #[serde(
        alias = "idle_unload",
        alias = "idle-unload",
        alias = "tiered_idle_unload"
    )]
    TieredIdleUnload,
    /// Keep all models resident indefinitely.
    #[serde(alias = "always_resident")]
    AlwaysResident,
    /// Unload all models (GPU and streaming ASR) after idle timeout.
    #[serde(alias = "full_unload")]
    FullUnload,
}

/// User-maintained domain terms and proper nouns supplied to bias recognition and Revision
/// against mishearing specialized words.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PersonalVocabulary {
    terms: Vec<String>,
}

impl PersonalVocabulary {
    pub fn new(terms: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let terms = terms
            .into_iter()
            .map(Into::into)
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        Self { terms }
    }

    pub fn terms(&self) -> &[String] {
        &self.terms
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn as_prompt_list(&self) -> String {
        self.terms.join(", ")
    }
}

impl Default for PersonalVocabulary {
    fn default() -> Self {
        Self::new([
            "Antigravity",
            "Typeless",
            "Rust",
            "ASR",
            "grill-with-docs",
            "sherpa-onnx",
            "FlowASR",
        ])
    }
}

/// Exact sequence of characters already typed into the active input field during the current
/// Dictation Session, tracked so a Revision knows what may be safely rewritten.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InjectedBuffer {
    text: String,
}

impl InjectedBuffer {
    pub fn new() -> Self {
        Self {
            text: String::new(),
        }
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    /// Number of extended Unicode grapheme clusters currently in the Injected Buffer.
    /// Matches Backspace granularity on Windows Terminal and standard input controls.
    pub fn grapheme_len(&self) -> usize {
        self.text.graphemes(true).count()
    }

    pub fn push_str(&mut self, delta: &str) {
        self.text.push_str(delta);
    }

    /// Removes up to `count` trailing extended grapheme clusters and returns the number removed.
    pub fn pop_graphemes(&mut self, count: usize) -> usize {
        if count == 0 || self.text.is_empty() {
            return 0;
        }
        let boundaries: Vec<usize> = self
            .text
            .grapheme_indices(true)
            .map(|(idx, _)| idx)
            .collect();
        let total = boundaries.len();
        let to_remove = count.min(total);
        let new_byte_len = if to_remove == total {
            0
        } else {
            boundaries[total - to_remove]
        };
        self.text.truncate(new_byte_len);
        to_remove
    }

    pub fn clear(&mut self) {
        self.text.clear();
    }
}

/// Pause-delimited stretch of speech within a Dictation Session that triggers high-accuracy
/// second-pass recognition and fast Revision.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub index: usize,
    pub audio_pcm_16k: Vec<f32>,
    pub live_stream_text: String,
}

/// Incremental output returned by `StreamingAsr::accept_waveform_16k`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StreamingUpdate {
    /// Incremental Live Stream text to type directly into the active input field.
    pub live_stream_delta: String,
    /// Optional completed pause-delimited Segment ready for second-pass recognition + Revision.
    pub completed_segment: Option<Segment>,
    /// Normalized audio amplitude in `[0.0, 1.0]` for visual status feedback.
    pub audio_level: f32,
}

/// Output produced by a `RevisionEngine` over a Segment or Dictation Session transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevisionOutput {
    /// Revised single-line text ready for minimal-diff suffix replacement.
    Text(String),
    /// Explicit `[CLEAR]` sentinel indicating spoken Self-Correction cleared the whole sentence.
    Clear,
}

/// Lifecycle phase of a Dictation Session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPhase {
    Idle,
    Listening,
    Revising,
}

/// Continuous voice-input run from activation by the Trigger Hotkey until dictation stops and
/// final Revision completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictationSession {
    pub id: u64,
    pub phase: SessionPhase,
    pub injected_buffer: InjectedBuffer,
    pub segments_completed: usize,
    pub safety_guard_tripped: bool,
}

/// Visual state of the bottom status capsule.
#[derive(Debug, Clone, PartialEq)]
pub enum CapsuleState {
    Hidden,
    Listening { audio_level: f32 },
    Revising,
    Error { message: String },
}

/// Event raised by the Safety Guard when manual input or focus change invalidates the
/// Injected Buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyGuardEvent {
    PhysicalKeyPressed,
    MouseInteraction,
    ForegroundWindowChanged,
}

/// Events delivered from `DesktopHost` into `DictationController`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostEvent {
    TriggerHotkeyDown { is_repeat: bool, timestamp_ms: u64 },
    TriggerHotkeyUp { timestamp_ms: u64 },
    CancelRequested,
    SafetyGuardTriggered(SafetyGuardEvent),
    TrayQuitRequested,
    TrayOpenSettingsRequested,
    TrayToggleAutoStartRequested,
    SettingsTriggerHotkeyChanged(TriggerHotkey),
    SettingsAutoStartChanged(bool),
}

/// Sanitizes Live Stream text for safe terminal/chat input.
///
/// When `shift_enter_newlines` is `false` (default), line breaks (`\r\n`, `\n`, `\r`) are
/// collapsed to single spaces so bare `Enter` is never emitted. When `shift_enter_newlines` is
/// `true`, `\r\n` and `\r` are normalized to `\n` so the host emits `Shift+Enter`.
pub fn sanitize_live_stream_text(text: &str, shift_enter_newlines: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                if shift_enter_newlines {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            '\n' => {
                if shift_enter_newlines {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Pure low-level keyboard decision shared by Win32 `WH_KEYBOARD_LL` and in-memory seam fakes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookDecision {
    pub suppress_os_key: bool,
    pub event: Option<HostEvent>,
}

/// Stateful, lock-free-compatible low-level keyboard policy for Trigger Hotkey suppression,
/// loopback filtering via `FLOWASR_INJECT_MAGIC`, active-session `Esc` cancellation, and
/// Safety Guard physical key detection.
#[derive(Debug, Clone)]
pub struct KeyboardHookPolicy {
    trigger_vk: u16,
    trigger_held: bool,
    esc_suppressed: bool,
}

impl KeyboardHookPolicy {
    pub const fn new(trigger_vk: u16) -> Self {
        Self {
            trigger_vk,
            trigger_held: false,
            esc_suppressed: false,
        }
    }

    pub fn set_trigger_vk(&mut self, trigger_vk: u16) {
        self.trigger_vk = trigger_vk;
        self.trigger_held = false;
    }

    pub const fn trigger_vk(&self) -> u16 {
        self.trigger_vk
    }

    pub fn evaluate(
        &mut self,
        vk_code: u16,
        is_down: bool,
        extra_info: usize,
        session_active: bool,
        safety_guard_active: bool,
        timestamp_ms: u64,
    ) -> HookDecision {
        // Ignore our own synthetic SendInput keystrokes completely.
        if extra_info == FLOWASR_INJECT_MAGIC {
            return HookDecision {
                suppress_os_key: false,
                event: None,
            };
        }

        // Configured single-key Trigger Hotkey: suppress OS behavior on BOTH down and up.
        if vk_code == self.trigger_vk {
            if is_down {
                let is_repeat = self.trigger_held;
                self.trigger_held = true;
                return HookDecision {
                    suppress_os_key: true,
                    event: Some(HostEvent::TriggerHotkeyDown {
                        is_repeat,
                        timestamp_ms,
                    }),
                };
            } else {
                self.trigger_held = false;
                return HookDecision {
                    suppress_os_key: true,
                    event: Some(HostEvent::TriggerHotkeyUp { timestamp_ms }),
                };
            }
        }

        // Escape cancels an active Dictation Session and is suppressed only while active
        // (including the matching key-up of a suppressed Escape key-down).
        if vk_code == VK_ESCAPE_CODE {
            if is_down && session_active {
                self.esc_suppressed = true;
                return HookDecision {
                    suppress_os_key: true,
                    event: Some(HostEvent::CancelRequested),
                };
            }
            if !is_down && self.esc_suppressed {
                self.esc_suppressed = false;
                return HookDecision {
                    suppress_os_key: true,
                    event: None,
                };
            }
            return HookDecision {
                suppress_os_key: false,
                event: None,
            };
        }

        // Physical keystrokes during active Safety Guard trip the guard without suppressing user typing.
        if safety_guard_active && is_down {
            return HookDecision {
                suppress_os_key: false,
                event: Some(HostEvent::SafetyGuardTriggered(
                    SafetyGuardEvent::PhysicalKeyPressed,
                )),
            };
        }

        HookDecision {
            suppress_os_key: false,
            event: None,
        }
    }
}
