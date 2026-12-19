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

/// Default Personal Vocabulary terms shipped with FlowASR.
pub const DEFAULT_PERSONAL_VOCABULARY: &[&str] = &[
    "Antigravity",
    "Typeless",
    "Rust",
    "ASR",
    "grill-with-docs",
    "sherpa-onnx",
    "FlowASR",
];

macro_rules! define_trigger_keys {
    (
        $(
            $variant:ident => ($vk:expr, $display:expr, [ $($alias:expr),+ ])
        ),+ $(,)?
    ) => {
        /// Single keyboard key supported for a Trigger Hotkey.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum TriggerKey {
            $( $variant, )+
            /// Any other Win32 virtual-key code (0x01..=0xFE).
            VirtualKey(u16),
        }

        impl TriggerKey {
            /// Returns the Windows virtual-key code (`VK_*`) for this key.
            pub const fn vk_code(self) -> u16 {
                match self {
                    $( Self::$variant => $vk, )+
                    Self::VirtualKey(vk) => vk,
                }
            }

            /// Converts a Windows virtual-key code into a `TriggerKey`.
            pub const fn from_vk_code(vk: u16) -> Option<Self> {
                if vk == 0 || vk > 0xFE {
                    return None;
                }
                Some(match vk {
                    $( $vk => Self::$variant, )+
                    other => Self::VirtualKey(other),
                })
            }
        }

        impl fmt::Display for TriggerKey {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $( Self::$variant => f.write_str($display), )+
                    Self::VirtualKey(vk) => write!(f, "VK_0x{vk:02X}"),
                }
            }
        }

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
                    $( $( $alias )|+ => Self::$variant, )+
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
    };
}

define_trigger_keys! {
    RightAlt   => (0xA5, "Right Alt",   ["rightalt", "ralt", "vkrmenu", "rmenu"]),
    LeftAlt    => (0xA4, "Left Alt",    ["leftalt", "lalt", "vklmenu", "lmenu"]),
    RightCtrl  => (0xA3, "Right Ctrl",  ["rightctrl", "rightcontrol", "rctrl", "vkrcontrol"]),
    LeftCtrl   => (0xA2, "Left Ctrl",   ["leftctrl", "leftcontrol", "lctrl", "vklcontrol"]),
    RightShift => (0xA1, "Right Shift", ["rightshift", "rshift", "vkrshift"]),
    LeftShift  => (0xA0, "Left Shift",  ["leftshift", "lshift", "vklshift"]),
    CapsLock   => (0x14, "CapsLock",    ["capslock", "caps", "vkcapital"]),
    Pause      => (0x13, "Pause",       ["pause", "pausebreak", "vkpause"]),
    ScrollLock => (0x91, "ScrollLock",  ["scrolllock", "vkscroll"]),
    Insert     => (0x2D, "Insert",      ["insert", "ins", "vkinsert"]),
    F1         => (0x70, "F1",          ["f1"]),
    F2         => (0x71, "F2",          ["f2"]),
    F3         => (0x72, "F3",          ["f3"]),
    F4         => (0x73, "F4",          ["f4"]),
    F5         => (0x74, "F5",          ["f5"]),
    F6         => (0x75, "F6",          ["f6"]),
    F7         => (0x76, "F7",          ["f7"]),
    F8         => (0x77, "F8",          ["f8"]),
    F9         => (0x78, "F9",          ["f9"]),
    F10        => (0x79, "F10",         ["f10"]),
    F11        => (0x7A, "F11",         ["f11"]),
    F12        => (0x7B, "F12",         ["f12"]),
    F13        => (0x7C, "F13",         ["f13"]),
    F14        => (0x7D, "F14",         ["f14"]),
    F15        => (0x7E, "F15",         ["f15"]),
    F16        => (0x7F, "F16",         ["f16"]),
    F17        => (0x80, "F17",         ["f17"]),
    F18        => (0x81, "F18",         ["f18"]),
    F19        => (0x82, "F19",         ["f19"]),
    F20        => (0x83, "F20",         ["f20"]),
    F21        => (0x84, "F21",         ["f21"]),
    F22        => (0x85, "F22",         ["f22"]),
    F23        => (0x86, "F23",         ["f23"]),
    F24        => (0x87, "F24",         ["f24"]),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid Trigger Hotkey '{0}'")]
pub struct ParseTriggerHotkeyError(pub String);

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

    /// Packs `(primary_vk, up to 3 modifier VKs)` into one atomic `u64` for lock-free hook sync.
    pub fn encode_atomic(&self) -> u64 {
        let mut packed = u64::from(self.key.vk_code());
        let mut slot = 0usize;
        for m in &self.modifiers {
            let vk = m.vk_code();
            if vk == 0 || vk == self.key.vk_code() {
                continue;
            }
            if slot < 3 {
                packed |= u64::from(vk) << (16 * (slot + 1));
                slot += 1;
            }
        }
        packed
    }

    /// Unpacks `(primary_vk, [mod0, mod1, mod2])` from `encode_atomic`. Zero entries are unused.
    pub const fn decode_atomic(packed: u64) -> (u16, [u16; 3]) {
        let primary = (packed & 0xFFFF) as u16;
        let m0 = ((packed >> 16) & 0xFFFF) as u16;
        let m1 = ((packed >> 32) & 0xFFFF) as u16;
        let m2 = ((packed >> 48) & 0xFFFF) as u16;
        (primary, [m0, m1, m2])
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
            if m.vk_code() == key.vk_code() {
                return Err(ParseTriggerHotkeyError(raw.to_string()));
            }
            if !modifiers.iter().any(|existing: &TriggerKey| existing.vk_code() == m.vk_code()) {
                modifiers.push(m);
            }
        }
        if modifiers.len() > 3 {
            return Err(ParseTriggerHotkeyError(raw.to_string()));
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

/// Live-streaming speech recognition mode selectable via `config.toml` or System Tray menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StreamingMode {
    /// Default 3-stage pipeline: real-time Streaming Zipformer + Qwen3-ASR second-pass + optional Revision.
    #[default]
    #[serde(rename = "realtime", alias = "zipformer", alias = "streaming")]
    RealtimeZipformer,
    /// Prototype native `Qwen3-ASR-0.6B` chunk-based streaming with prefix rollback.
    #[serde(rename = "qwen3-chunk", alias = "qwen3_chunk", alias = "chunk")]
    Qwen3Chunk,
    /// Prototype native `Qwen3-ASR-1.7B` chunk-based streaming with prefix rollback.
    #[serde(
        rename = "qwen3-chunk-1.7b",
        alias = "qwen3_chunk_1_7b",
        alias = "qwen3-1.7b",
        alias = "chunk-1.7b"
    )]
    Qwen3Chunk1_7B,
}

impl StreamingMode {
    pub const fn as_config_str(self) -> &'static str {
        match self {
            Self::RealtimeZipformer => "realtime",
            Self::Qwen3Chunk => "qwen3-chunk",
            Self::Qwen3Chunk1_7B => "qwen3-chunk-1.7b",
        }
    }

    pub const fn display_label(self) -> &'static str {
        match self {
            Self::RealtimeZipformer => "Realtime Streaming (Zipformer)",
            Self::Qwen3Chunk => "Chunk Streaming (Qwen3-ASR 0.6B)",
            Self::Qwen3Chunk1_7B => "Chunk Streaming (Qwen3-ASR 1.7B)",
        }
    }

    pub const fn is_qwen3_chunk(self) -> bool {
        matches!(self, Self::Qwen3Chunk | Self::Qwen3Chunk1_7B)
    }
}

impl fmt::Display for StreamingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_label())
    }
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
        Self::new(DEFAULT_PERSONAL_VOCABULARY.iter().copied())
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
    /// Optional full replacement text for the current uncommitted Segment (used by chunk-based
    /// streaming with prefix rollback, applied via minimal-diff Backspace + paced Unicode typing).
    pub live_stream_replace: Option<String>,
    /// Optional completed pause-delimited Segment ready for second-pass recognition + Revision.
    pub completed_segment: Option<Segment>,
    /// Normalized audio amplitude in `[0.0, 1.0]` for visual status feedback.
    pub audio_level: f32,
    /// Optional speech-activity verdict from the Stage-1 pause VAD (`Some(true)` = active speech,
    /// `Some(false)` = silence / ambient noise below VAD speech threshold, `None` = unspecified).
    pub is_speech: Option<bool>,
    /// `true` when the Stage-1 pause VAD detected continuous silence reaching `long_silence_auto_stop_secs`.
    pub long_silence_auto_stop: bool,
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
    TraySelectStreamingMode(StreamingMode),
    TrayToggleRevisionRequested,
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

/// Stateful, lock-free-compatible low-level keyboard policy for Trigger Hotkey suppression
/// (both single keys and modifier combinations), loopback filtering via `FLOWASR_INJECT_MAGIC`,
/// active-session `Esc` cancellation, and Safety Guard physical key detection.
#[derive(Debug, Clone)]
pub struct KeyboardHookPolicy {
    trigger_vk: u16,
    required_modifiers: [u16; 3],
    held_vks: [u64; 4],
    trigger_held: bool,
    esc_suppressed: bool,
}

impl KeyboardHookPolicy {
    pub const fn new(trigger_vk: u16) -> Self {
        Self {
            trigger_vk,
            required_modifiers: [0; 3],
            held_vks: [0; 4],
            trigger_held: false,
            esc_suppressed: false,
        }
    }

    pub fn from_hotkey(hotkey: &TriggerHotkey) -> Self {
        let mut policy = Self::new(hotkey.primary_vk());
        policy.set_trigger_hotkey(hotkey);
        policy
    }

    pub fn set_trigger_vk(&mut self, trigger_vk: u16) {
        self.trigger_vk = trigger_vk;
        self.required_modifiers = [0; 3];
        self.trigger_held = false;
    }

    pub fn set_trigger_hotkey(&mut self, hotkey: &TriggerHotkey) {
        self.set_encoded_hotkey(hotkey.encode_atomic());
    }

    pub fn set_encoded_hotkey(&mut self, encoded: u64) {
        let (primary, mods) = TriggerHotkey::decode_atomic(encoded);
        self.trigger_vk = primary;
        self.required_modifiers = mods;
        self.trigger_held = false;
    }

    pub const fn encoded_hotkey(&self) -> u64 {
        (self.trigger_vk as u64)
            | ((self.required_modifiers[0] as u64) << 16)
            | ((self.required_modifiers[1] as u64) << 32)
            | ((self.required_modifiers[2] as u64) << 48)
    }

    pub const fn trigger_vk(&self) -> u16 {
        self.trigger_vk
    }

    fn has_no_modifiers(&self) -> bool {
        self.required_modifiers == [0; 3]
    }

    fn is_required_modifier(&self, vk_code: u16) -> bool {
        vk_code != 0 && self.required_modifiers.contains(&vk_code)
    }

    fn set_vk_held(&mut self, vk_code: u16, held: bool) {
        if vk_code < 256 {
            let word = (vk_code / 64) as usize;
            let mask = 1u64 << (vk_code % 64);
            if held {
                self.held_vks[word] |= mask;
            } else {
                self.held_vks[word] &= !mask;
            }
        }
    }

    fn is_vk_held(&self, vk_code: u16) -> bool {
        if vk_code < 256 {
            let word = (vk_code / 64) as usize;
            let mask = 1u64 << (vk_code % 64);
            (self.held_vks[word] & mask) != 0
        } else {
            false
        }
    }

    fn modifiers_satisfied(&self) -> bool {
        self.required_modifiers
            .iter()
            .all(|&m| m == 0 || self.is_vk_held(m))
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

        // Configured Trigger Hotkey (single key or modifier+key): suppress OS behavior on down/up
        // only when all required modifiers are held (or completing an already-engaged trigger).
        if vk_code == self.trigger_vk {
            if is_down {
                if self.trigger_held || self.modifiers_satisfied() {
                    let is_repeat = self.trigger_held;
                    self.trigger_held = true;
                    return HookDecision {
                        suppress_os_key: true,
                        event: Some(HostEvent::TriggerHotkeyDown {
                            is_repeat,
                            timestamp_ms,
                        }),
                    };
                }
            } else if self.trigger_held || self.has_no_modifiers() {
                self.trigger_held = false;
                return HookDecision {
                    suppress_os_key: true,
                    event: Some(HostEvent::TriggerHotkeyUp { timestamp_ms }),
                };
            } else {
                return HookDecision {
                    suppress_os_key: false,
                    event: None,
                };
            }
        } else {
            self.set_vk_held(vk_code, is_down);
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
        // Modifiers belonging to the active Trigger Hotkey combo do not trip Safety Guard so the
        // user can press e.g. `Left Ctrl+F8` to stop dictation without cancelling Revision.
        if safety_guard_active && is_down && !self.is_required_modifier(vk_code) {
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
