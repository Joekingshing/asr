use crate::domain::{MemoryMode, PersonalVocabulary, TriggerHotkey, TriggerMode};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_TYPING_PACE_MS: u64 = 6;
pub const DEFAULT_HYBRID_HOLD_THRESHOLD_MS: u64 = 300;
pub const DEFAULT_PAUSE_SILENCE_MS: u64 = 800;
pub const DEFAULT_GPU_IDLE_UNLOAD_SECS: u64 = 300;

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
    pub streaming_zipformer_dir: PathBuf,
    pub second_pass_asr_model: PathBuf,
    pub revision_model: PathBuf,
}

impl Default for ModelPathsConfig {
    fn default() -> Self {
        Self {
            streaming_zipformer_dir: PathBuf::from("models/streaming-zipformer-bilingual-zh-en"),
            second_pass_asr_model: PathBuf::from("models/qwen3-asr-0.6b-q4_k.gguf"),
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
    /// Memory residency mode: `tiered-idle-unload` (default), `always-resident`, or `full-unload`.
    pub memory_mode: MemoryMode,
    /// Idle duration (seconds) before unloading GPU models from VRAM (default 300 s = 5 min).
    pub gpu_idle_unload_secs: u64,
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

# Model residency strategy: "tiered-idle-unload" (default), "always-resident", or "full-unload".
memory_mode = "tiered-idle-unload"

# Idle duration (seconds) before unloading GPU models from VRAM (default: 300 = 5 minutes).
gpu_idle_unload_secs = 300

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
# Local model paths (no in-app model downloader).
streaming_zipformer_dir = "models/streaming-zipformer-bilingual-zh-en"
second_pass_asr_model = "models/qwen3-asr-0.6b-q4_k.gguf"
revision_model = "models/Qwen3-1.7B-Q4_K_M.gguf"
"#
    }

    /// Loads `config.toml` from `path`, or creates a commented default file if absent.
    pub fn load_or_create(path: &Path) -> Result<Self, ConfigError> {
        if !path.exists() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|source| ConfigError::Write {
                        path: path.to_path_buf(),
                        source,
                    })?;
                }
            }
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
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| ConfigError::Write {
                    path: path.to_path_buf(),
                    source,
                })?;
            }
        }
        let body = toml::to_string_pretty(self)?;
        fs::write(path, body).map_err(|source| ConfigError::Write {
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
