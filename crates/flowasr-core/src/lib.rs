pub mod config;
pub mod domain;
pub mod placeholder;
pub mod session;
pub mod testing;
pub mod traits;

pub use config::{AppConfig, ConfigError, ModelPathsConfig};
pub use domain::{
    sanitize_live_stream_text, CapsuleState, DictationSession, HookDecision, HostEvent,
    InjectedBuffer, KeyboardHookPolicy, MemoryMode, PersonalVocabulary, RevisionOutput,
    SafetyGuardEvent, Segment, SessionPhase, StreamingUpdate, TriggerHotkey, TriggerKey,
    TriggerMode, FLOWASR_INJECT_MAGIC, VK_BACK_CODE, VK_ESCAPE_CODE, VK_RETURN_CODE,
    VK_SHIFT_CODE,
};
pub use placeholder::PlaceholderInferenceBackend;
pub use session::{ControllerError, DictationController, HostEventSource};
pub use traits::{
    AudioFrameEvent, AudioStreamHandle, DesktopHost, GpuLifecycle, HostError, InferenceBackend,
    InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr, StreamingAsrFactory,
};
