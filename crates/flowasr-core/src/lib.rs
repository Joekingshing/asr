pub mod config;
pub mod diff;
pub mod domain;
pub mod session;
pub mod testing;
pub mod text;
pub mod traits;

pub use config::{
    AppConfig, ConfigError, ModelPathsConfig, DEFAULT_QWEN3_CHUNK_SIZE_MS,
    DEFAULT_QWEN3_UNFIXED_CHUNK_NUM, DEFAULT_QWEN3_UNFIXED_TOKEN_NUM,
};
pub use diff::{plan_buffer_diff, plan_minimal_diff, DiffEdit};
pub use domain::{
    sanitize_live_stream_text, CapsuleState, DictationSession, HookDecision, HostEvent,
    InjectedBuffer, KeyboardHookPolicy, MemoryMode, PersonalVocabulary, RevisionOutput,
    SafetyGuardEvent, Segment, SessionPhase, StreamingMode, StreamingUpdate, TriggerHotkey,
    TriggerKey, TriggerMode, DEFAULT_PERSONAL_VOCABULARY, FLOWASR_INJECT_MAGIC, VK_BACK_CODE,
    VK_ESCAPE_CODE, VK_RETURN_CODE, VK_SHIFT_CODE,
};
pub use session::{ControllerError, DictationController, HostEventSource};
pub use text::{
    format_revision_text, is_session_clear_self_correction, join_session_transcript,
    normalize_personal_vocabulary, parse_revision_sentinel,
};
pub use traits::{
    AudioFrameEvent, AudioStreamHandle, DesktopHost, GpuLifecycle, HostError, InferenceBackend,
    InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr, StreamingAsrFactory,
};
