use crate::domain::{MemoryMode, PersonalVocabulary, StreamingMode, TriggerHotkey, TriggerMode};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_TYPING_PACE_MS: u64 = 6;
pub const DEFAULT_HYBRID_HOLD_THRESHOLD_MS: u64 = 300;
pub const DEFAULT_PAUSE_SILENCE_MS: u64 = 800;
pub const DEFAULT_GPU_IDLE_UNLOAD_SECS: u64 = 300;
pub const DEFAULT_QWEN3_CHUNK_SIZE_MS: u64 = 1500;
pub const DEFAULT_QWEN3_UNFIXED_CHUNK_NUM: usize = 2;
pub const DEFAULT_QWEN3_UNFIXED_TOKEN_NUM: usize = 5;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write config file {path}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse config file {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: Box<toml::de::Error>,
    },
    #[error("failed to serialize config: {0}")]
    Serialize(#[from] toml::ser::Error),
}

/// Local model asset paths configured in `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelPathsConfig {
    #[serde(alias = "streaming_asr_dir")]
    pub streaming_zipformer_dir: PathBuf,
    pub second_pass_asr_model: PathBuf,
    pub second_pass_asr_1_7b_model: PathBuf,
    pub revision_model: PathBuf,
}

impl Default for ModelPathsConfig {
    fn default() -> Self {
        Self {
            streaming_zipformer_dir: PathBuf::from("models/streaming-zipformer-bilingual-zh-en"),
            second_pass_asr_model: PathBuf::from("models/qwen3-asr-0.6b-q4_k.gguf"),
            second_pass_asr_1_7b_model: PathBuf::from("models/qwen3-asr-1.7b-q4_k.gguf"),
            revision_model: PathBuf::from("models/Qwen3-1.7B-Q4_K_M.gguf"),
        }
    }
}

/// Top-level FlowASR configuration loaded from `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Single key (default `Right Alt`) or combo that starts and stops a Dictation Session.
    pub trigger_hotkey: TriggerHotkey,
    /// Activation behavior: `toggle` (default), `push-to-talk`, or `hybrid`.
    pub trigger_mode: TriggerMode,
    /// Hold duration (ms) that distinguishes hold vs tap in `hybrid` trigger mode.
    pub hybrid_hold_threshold_ms: u64,
    /// Per-character pacing delay (ms) for Unicode Live Stream injection (recommended 5-8 ms).
    pub typing_pace_ms: u64,
    /// Emit `Shift+Enter` for explicit line breaks instead of spaces. Bare `Enter` is never emitted.
    pub shift_enter_newlines: bool,
    /// Pause duration (ms) delimiting a Segment for second-pass ASR and Revision.
    pub pause_silence_ms: u64,
    /// Optional long-silence timeout (seconds) to automatically stop a Dictation Session.
    pub long_silence_auto_stop_secs: Option<u64>,
    /// Memory residency mode: `tiered-idle-unload` (`idle_unload`, default),
    /// `always-resident` (`always_resident`), or `full-unload` (`full_unload`).
    pub memory_mode: MemoryMode,
    /// Idle duration (seconds) before unloading GPU models from VRAM (default 300 s = 5 min).
    #[serde(alias = "idle_unload_secs")]
    pub gpu_idle_unload_secs: u64,
    /// Live-streaming recognition mode: `realtime`, `qwen3-chunk` (0.6B), or `qwen3-chunk-1.7b` (1.7B).
    pub streaming_mode: StreamingMode,
    /// Whether Stage-3 post-speech Revision (`Qwen3-1.7B` Self-Correction) runs after each Segment.
    pub enable_revision: bool,
    /// Audio step duration (ms) between chunk-streaming updates in `qwen3-chunk*` modes (default: 1500 ms).
    pub qwen3_chunk_size_ms: u64,
    /// Initial chunks decoded without prefix locking in `qwen3-chunk` mode (official default: 2).
    pub qwen3_unfixed_chunk_num: usize,
    /// Trailing tokens rolled back on each subsequent chunk in `qwen3-chunk` mode (official default: 5).
    pub qwen3_unfixed_token_num: usize,
    /// User-maintained domain terms and proper nouns for recognition and Revision casing.
    pub personal_vocabulary: PersonalVocabulary,
    /// Local filesystem paths for offline ASR and Revision models.
    pub models: ModelPathsConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            trigger_hotkey: TriggerHotkey::default(),
            trigger_mode: TriggerMode::Toggle,
            hybrid_hold_threshold_ms: DEFAULT_HYBRID_HOLD_THRESHOLD_MS,
            typing_pace_ms: DEFAULT_TYPING_PACE_MS,
            shift_enter_newlines: false,
            pause_silence_ms: DEFAULT_PAUSE_SILENCE_MS,
            long_silence_auto_stop_secs: None,
            memory_mode: MemoryMode::TieredIdleUnload,
            gpu_idle_unload_secs: DEFAULT_GPU_IDLE_UNLOAD_SECS,
            streaming_mode: StreamingMode::RealtimeZipformer,
            enable_revision: true,
            qwen3_chunk_size_ms: DEFAULT_QWEN3_CHUNK_SIZE_MS,
            qwen3_unfixed_chunk_num: DEFAULT_QWEN3_UNFIXED_CHUNK_NUM,
            qwen3_unfixed_token_num: DEFAULT_QWEN3_UNFIXED_TOKEN_NUM,
            personal_vocabulary: PersonalVocabulary::default(),
            models: ModelPathsConfig::default(),
        }
    }
}

impl AppConfig {
    /// Returns the commented default `config.toml` content written when no config file exists yet.
    pub fn default_commented_toml() -> &'static str {
        r#"# FlowASR Configuration
# All dictation, recognition, and Revision run 100% locally.

# Trigger Hotkey that starts and stops a Dictation Session.
# Supported single keys include: "Right Alt", "CapsLock", "F8", "Pause", "ScrollLock", "Insert",
# "F1"-"F24", or any Win32 virtual key hex code like "VK_0xA5".
trigger_hotkey = "Right Alt"

# Trigger mode: "toggle" (press to start, press again to stop),
# "push-to-talk" (hold to dictate), or "hybrid" (tap to toggle, hold to push-to-talk).
trigger_mode = "toggle"

# Hold duration (ms) separating tap vs hold when trigger_mode = "hybrid".
hybrid_hold_threshold_ms = 300

# Per-character pacing delay (ms) for Unicode Live Stream typing (recommended: 5-8 ms).
typing_pace_ms = 6

# Single-line safety: bare Enter is NEVER emitted during dictation or Revision.
# Set to true to emit Shift+Enter for line breaks instead of collapsing them to spaces.
shift_enter_newlines = false

# Pause duration (ms) that ends a Segment and triggers second-pass ASR + Revision.
pause_silence_ms = 800

# Optional long-silence timeout (seconds) to automatically stop an active Dictation Session.
# Uncomment to enable:
# long_silence_auto_stop_secs = 30

# Model residency strategy:
#   "tiered-idle-unload" (alias: "idle_unload", default) - Stage-1 streaming ASR stays warm; GPU models unload after idle timeout.
#   "always-resident"    (alias: "always_resident")      - Keep GPU and streaming models resident until app exit.
#   "full-unload"        (alias: "full_unload")          - Unload both GPU models and streaming ASR after idle timeout.
memory_mode = "tiered-idle-unload"

# Idle duration (seconds) before unloading models according to memory_mode (alias: idle_unload_secs; default: 300 = 5 minutes).
gpu_idle_unload_secs = 300

# Live-streaming recognition mode (also switchable live from the System Tray menu):
#   "realtime"         (default) - Stage-1 Streaming Zipformer + Stage-2 Qwen3-ASR 0.6B.
#   "qwen3-chunk"                - Prototype native Qwen3-ASR-0.6B chunk streaming with prefix rollback.
#   "qwen3-chunk-1.7b"           - Prototype native Qwen3-ASR-1.7B chunk streaming with prefix rollback.
streaming_mode = "realtime"

# Enable Stage-3 post-speech Revision (Qwen3-1.7B spoken Self-Correction & punctuation).
# Switchable anytime from the System Tray menu in all streaming modes.
enable_revision = true

# Chunk-streaming parameters for streaming_mode = "qwen3-chunk" / "qwen3-chunk-1.7b":
qwen3_chunk_size_ms = 1500
qwen3_unfixed_chunk_num = 2
qwen3_unfixed_token_num = 5

# Personal Vocabulary: domain terms and proper nouns preserved with exact spelling and casing.
personal_vocabulary = [
    "Antigravity",
    "Typeless",
    "Rust",
    "ASR",
    "grill-with-docs",
    "sherpa-onnx",
    "FlowASR",
]

[models]
# Local model paths (relative paths resolve next to config.toml or the executable; no in-app downloader).
# Stage-1 Streaming Zipformer directory (alias: streaming_asr_dir):
streaming_zipformer_dir = "models/streaming-zipformer-bilingual-zh-en"
# Stage-2 Radeon 780M Vulkan GPU Qwen3-ASR-0.6B GGUF model:
second_pass_asr_model = "models/qwen3-asr-0.6b-q4_k.gguf"
# Optional prototype Radeon 780M Vulkan GPU Qwen3-ASR-1.7B GGUF model:
second_pass_asr_1_7b_model = "models/qwen3-asr-1.7b-q4_k.gguf"
# Stage-3 Radeon 780M Vulkan GPU Qwen3-1.7B GGUF Revision model:
revision_model = "models/Qwen3-1.7B-Q4_K_M.gguf"
"#
    }

    /// Loads `config.toml` from `path`, or creates a commented default file if absent.
    pub fn load_or_create(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            ensure_parent_dir(path)?;
            fs::write(path, Self::default_commented_toml()).map_err(|source| {
                ConfigError::Write {
                    path: path.to_path_buf(),
                    source,
                }
            })?;
            return Ok(Self::default());
        }

        let content = fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        toml::from_str(&content).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })
    }

    /// Saves the current configuration to `path`.
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        ensure_parent_dir(path)?;
        let body = toml::to_string_pretty(self)?;
        fs::write(path, body).map_err(|source| ConfigError::Write {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Updates `trigger_hotkey` in `config.toml` at `path`, preserving existing comments,
    /// formatting, and all other fields. If `path` does not exist yet, creates a commented
    /// default `config.toml` with the new Trigger Hotkey.
    pub fn persist_trigger_hotkey(
        path: &Path,
        hotkey: &TriggerHotkey,
    ) -> Result<(), ConfigError> {
        ensure_parent_dir(path)?;

        let existing = if path.exists() {
            fs::read_to_string(path).map_err(|source| ConfigError::Read {
                path: path.to_path_buf(),
                source,
            })?
        } else {
            Self::default_commented_toml().to_string()
        };

        let updated = update_top_level_toml_string(&existing, "trigger_hotkey", &hotkey.to_string());

        // Validate that the updated file parses cleanly before overwriting disk.
        let _: Self = toml::from_str(&updated).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;

        fs::write(path, updated).map_err(|source| ConfigError::Write {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Updates `streaming_mode` in `config.toml` at `path`, preserving existing comments,
    /// formatting, and all other fields.
    pub fn persist_streaming_mode(
        path: &Path,
        mode: StreamingMode,
    ) -> Result<(), ConfigError> {
        ensure_parent_dir(path)?;

        let existing = if path.exists() {
            fs::read_to_string(path).map_err(|source| ConfigError::Read {
                path: path.to_path_buf(),
                source,
            })?
        } else {
            Self::default_commented_toml().to_string()
        };

        let updated = update_top_level_toml_string(&existing, "streaming_mode", mode.as_config_str());

        let _: Self = toml::from_str(&updated).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;

        fs::write(path, updated).map_err(|source| ConfigError::Write {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Updates `enable_revision` in `config.toml` at `path`, preserving existing comments,
    /// formatting, and all other fields.
    pub fn persist_enable_revision(path: &Path, enabled: bool) -> Result<(), ConfigError> {
        ensure_parent_dir(path)?;

        let existing = if path.exists() {
            fs::read_to_string(path).map_err(|source| ConfigError::Read {
                path: path.to_path_buf(),
                source,
            })?
        } else {
            Self::default_commented_toml().to_string()
        };

        let updated = update_top_level_toml_raw(
            &existing,
            "enable_revision",
            if enabled { "true" } else { "false" },
        );

        let _: Self = toml::from_str(&updated).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;

        fs::write(path, updated).map_err(|source| ConfigError::Write {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Resolves the default `config.toml` location:
    /// 1. `FLOWASR_CONFIG` environment variable if set.
    /// 2. `%APPDATA%\FlowASR\config.toml` on Windows if `APPDATA` is present.
    /// 3. `./config.toml` fallback.
    pub fn default_config_path() -> PathBuf {
        if let Ok(explicit) = std::env::var("FLOWASR_CONFIG") {
            if !explicit.trim().is_empty() {
                return PathBuf::from(explicit);
            }
        }
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("FlowASR").join("config.toml");
            }
        }
        PathBuf::from("config.toml")
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), ConfigError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| ConfigError::Write {
                path: path.to_path_buf(),
                source,
            })?;
        }
    }
    Ok(())
}

fn escape_toml_basic_string(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            other => escaped.push(other),
        }
    }
    escaped
}

fn extract_inline_comment(value_and_comment: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let bytes = value_and_comment.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' => {
                    // Preserve any spaces immediately preceding '#'.
                    let mut start = i;
                    while start > 0 && (bytes[start - 1] == b' ' || bytes[start - 1] == b'\t') {
                        start -= 1;
                    }
                    return &value_and_comment[start..];
                }
                _ => {}
            }
        }
        i += 1;
    }
    ""
}

fn update_top_level_toml_string(content: &str, key: &str, new_value: &str) -> String {
    let formatted_value = format!("\"{}\"", escape_toml_basic_string(new_value));
    update_top_level_toml_raw(content, key, &formatted_value)
}

fn update_top_level_toml_raw(content: &str, key: &str, formatted_value: &str) -> String {
    let line_ending = if content.contains("\r\n") { "\r\n" } else { "\n" };

    let mut out = String::with_capacity(content.len() + formatted_value.len() + 32);
    let mut replaced = false;
    let mut in_table = false;
    let mut in_multiline_double = false;
    let mut in_multiline_single = false;

    for raw_line in content.split_inclusive('\n') {
        let (line_no_nl, nl) = if let Some(stripped) = raw_line.strip_suffix("\r\n") {
            (stripped, "\r\n")
        } else if let Some(stripped) = raw_line.strip_suffix('\n') {
            (stripped, "\n")
        } else {
            (raw_line, "")
        };

        let trimmed = line_no_nl.trim_start();
        let indent_len = line_no_nl.len() - trimmed.len();
        let indent = &line_no_nl[..indent_len];

        if !in_multiline_double && !in_multiline_single && !in_table {
            if trimmed.starts_with('[') && !trimmed.starts_with("[[") || trimmed.starts_with("[[") {
                if !replaced {
                    out.push_str(&format!("{key} = {formatted_value}{line_ending}"));
                    replaced = true;
                }
                in_table = true;
                out.push_str(raw_line);
                continue;
            }

            if !replaced && !trimmed.starts_with('#') {
                if let Some((lhs, rhs)) = trimmed.split_once('=') {
                    if lhs.trim() == key {
                        let inline_comment = extract_inline_comment(rhs);
                        out.push_str(&format!(
                            "{indent}{key} = {formatted_value}{inline_comment}{nl}"
                        ));
                        replaced = true;
                        continue;
                    }
                }
            }
        }

        // Track triple-quoted multiline strings so keys inside strings are never matched.
        if !in_multiline_single {
            let count = line_no_nl.matches("\"\"\"").count();
            if count % 2 == 1 {
                in_multiline_double = !in_multiline_double;
            }
        }
        if !in_multiline_double {
            let count = line_no_nl.matches("'''").count();
            if count % 2 == 1 {
                in_multiline_single = !in_multiline_single;
            }
        }

        out.push_str(raw_line);
    }

    if !replaced {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push_str(line_ending);
        }
        out.push_str(&format!("{key} = {formatted_value}{line_ending}"));
    }

    out
}
