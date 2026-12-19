use crate::domain::{
    CapsuleState, HookDecision, HostEvent, InjectedBuffer, KeyboardHookPolicy, PersonalVocabulary,
    RevisionOutput, SafetyGuardEvent, Segment, StreamingMode, StreamingUpdate, TriggerHotkey,
    FLOWASR_INJECT_MAGIC,
};
use crate::session::HostEventSource;
use crate::traits::{
    AudioFrameEvent, AudioStreamHandle, DesktopHost, GpuLifecycle, HostError, InferenceBackend,
    InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr, StreamingAsrFactory,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Record of a single paced keystroke batch injected into the simulated target input box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimulatedKeystroke {
    UnicodeChar {
        ch: char,
        utf16_units: usize,
        pace: Duration,
        extra_info: usize,
    },
    ShiftEnter {
        pace: Duration,
        extra_info: usize,
    },
    Backspace {
        pace: Duration,
        extra_info: usize,
    },
}

/// Deterministic simulated Windows target input box (modeling Windows Terminal / ConPTY / Win32 Edit).
#[derive(Debug, Default, Clone)]
pub struct SimulatedInputBox {
    buffer: InjectedBuffer,
    keystrokes: Vec<SimulatedKeystroke>,
    raw_enter_count: usize,
    shift_enter_count: usize,
    backspace_count: usize,
}

impl SimulatedInputBox {
    pub fn text(&self) -> &str {
        self.buffer.as_str()
    }

    pub fn keystrokes(&self) -> &[SimulatedKeystroke] {
        &self.keystrokes
    }

    pub fn raw_enter_count(&self) -> usize {
        self.raw_enter_count
    }

    pub fn shift_enter_count(&self) -> usize {
        self.shift_enter_count
    }

    pub fn backspace_count(&self) -> usize {
        self.backspace_count
    }

    fn apply_char(&mut self, ch: char, pace: Duration, shift_enter_newlines: bool) {
        if ch == '\n' {
            if shift_enter_newlines {
                self.buffer.push_str("\n");
                self.shift_enter_count += 1;
                self.keystrokes.push(SimulatedKeystroke::ShiftEnter {
                    pace,
                    extra_info: FLOWASR_INJECT_MAGIC,
                });
            } else {
                self.buffer.push_str(" ");
                self.keystrokes.push(SimulatedKeystroke::UnicodeChar {
                    ch: ' ',
                    utf16_units: 1,
                    pace,
                    extra_info: FLOWASR_INJECT_MAGIC,
                });
            }
            return;
        }
        let mut s = [0u8; 4];
        self.buffer.push_str(ch.encode_utf8(&mut s));
        self.keystrokes.push(SimulatedKeystroke::UnicodeChar {
            ch,
            utf16_units: ch.len_utf16(),
            pace,
            extra_info: FLOWASR_INJECT_MAGIC,
        });
    }

    fn apply_backspace(&mut self, pace: Duration) {
        self.buffer.pop_graphemes(1);
        self.backspace_count += 1;
        self.keystrokes.push(SimulatedKeystroke::Backspace {
            pace,
            extra_info: FLOWASR_INJECT_MAGIC,
        });
    }
}

struct FakeHostState {
    registered_hotkey: Option<TriggerHotkey>,
    hook_policy: KeyboardHookPolicy,
    session_active: bool,
    safety_guard_active: bool,
    safety_guard_cancel: bool,
    mid_backspace_abort: Option<(usize, SafetyGuardEvent, Option<String>)>,
    auto_start: bool,
    auto_start_error: Option<String>,
    tray_auto_start_checked: bool,
    tray_streaming_mode: StreamingMode,
    tray_revision_enabled: bool,
    settings_window_open: bool,
    settings_displayed_hotkey: Option<TriggerHotkey>,
    settings_auto_start_checked: bool,
    capsule_history: Vec<CapsuleState>,
    notifications: Vec<(String, String)>,
    events: VecDeque<HostEvent>,
    input_box: SimulatedInputBox,
    audio_sender: Option<Sender<AudioFrameEvent>>,
    audio_stop_flag: Option<Arc<AtomicBool>>,
    start_audio_error: Option<String>,
    input_injection_error: Option<String>,
    abort_injection_after_chars: Option<usize>,
}

/// Deterministic in-memory `DesktopHost` fake with a simulated target input box and shared
/// `KeyboardHookPolicy` for fast, zero-GUI seam integration tests.
pub struct FakeDesktopHost {
    state: Mutex<FakeHostState>,
    session_cancelled: AtomicBool,
}

impl FakeDesktopHost {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(FakeHostState {
                registered_hotkey: None,
                hook_policy: KeyboardHookPolicy::from_hotkey(&TriggerHotkey::default()),
                session_active: false,
                safety_guard_active: false,
                safety_guard_cancel: false,
                mid_backspace_abort: None,
                auto_start: false,
                auto_start_error: None,
                tray_auto_start_checked: false,
                tray_streaming_mode: StreamingMode::RealtimeZipformer,
                tray_revision_enabled: true,
                settings_window_open: false,
                settings_displayed_hotkey: None,
                settings_auto_start_checked: false,
                capsule_history: Vec::new(),
                notifications: Vec::new(),
                events: VecDeque::new(),
                input_box: SimulatedInputBox::default(),
                audio_sender: None,
                audio_stop_flag: None,
                start_audio_error: None,
                input_injection_error: None,
                abort_injection_after_chars: None,
            }),
            session_cancelled: AtomicBool::new(false),
        }
    }

    pub fn registered_trigger_hotkey(&self) -> Option<TriggerHotkey> {
        self.state.lock().unwrap().registered_hotkey.clone()
    }

    pub fn is_settings_window_open(&self) -> bool {
        self.state.lock().unwrap().settings_window_open
    }

    pub fn settings_displayed_hotkey(&self) -> Option<TriggerHotkey> {
        self.state.lock().unwrap().settings_displayed_hotkey.clone()
    }

    pub fn settings_auto_start_checked(&self) -> bool {
        self.state.lock().unwrap().settings_auto_start_checked
    }

    pub fn tray_auto_start_checked(&self) -> bool {
        self.state.lock().unwrap().tray_auto_start_checked
    }

    pub fn tray_streaming_mode(&self) -> StreamingMode {
        self.state.lock().unwrap().tray_streaming_mode
    }

    pub fn tray_revision_enabled(&self) -> bool {
        self.state.lock().unwrap().tray_revision_enabled
    }

    pub fn close_settings_window(&self) {
        self.state.lock().unwrap().settings_window_open = false;
    }

    pub fn last_capsule_state(&self) -> Option<CapsuleState> {
        self.state.lock().unwrap().capsule_history.last().cloned()
    }

    pub fn capsule_history(&self) -> Vec<CapsuleState> {
        self.state.lock().unwrap().capsule_history.clone()
    }

    pub fn notifications(&self) -> Vec<(String, String)> {
        self.state.lock().unwrap().notifications.clone()
    }

    pub fn input_box_snapshot(&self) -> SimulatedInputBox {
        self.state.lock().unwrap().input_box.clone()
    }

    /// Seeds text already present in the target input box before FlowASR begins typing
    /// (or simulates user-typed text outside FlowASR's `InjectedBuffer`).
    pub fn seed_existing_input_text(&self, text: &str) {
        self.state.lock().unwrap().input_box.buffer.push_str(text);
    }

    pub fn is_audio_capture_stopped(&self) -> bool {
        self.state
            .lock()
            .unwrap()
            .audio_stop_flag
            .as_ref()
            .map(|flag| flag.load(Ordering::Acquire))
            .unwrap_or(true)
    }

    pub fn set_abort_injection_after_chars(&self, limit: Option<usize>) {
        self.state.lock().unwrap().abort_injection_after_chars = limit;
    }

    pub fn press_physical_key(&self, vk_code: u16, timestamp_ms: u64) -> HookDecision {
        self.simulate_key(vk_code, true, 0, timestamp_ms)
    }

    pub fn release_physical_key(&self, vk_code: u16, timestamp_ms: u64) -> HookDecision {
        self.simulate_key(vk_code, false, 0, timestamp_ms)
    }

    pub fn simulate_key(
        &self,
        vk_code: u16,
        is_down: bool,
        extra_info: usize,
        timestamp_ms: u64,
    ) -> HookDecision {
        let mut st = self.state.lock().unwrap();
        let session_active = st.session_active;
        let safety_guard_active = st.safety_guard_active;
        let decision = st.hook_policy.evaluate(
            vk_code,
            is_down,
            extra_info,
            session_active,
            safety_guard_active,
            timestamp_ms,
        );
        if let Some(ev) = decision.event.clone() {
            if matches!(ev, HostEvent::CancelRequested) {
                self.session_cancelled.store(true, Ordering::Release);
            }
            if matches!(
                ev,
                HostEvent::SafetyGuardTriggered(_) | HostEvent::CancelRequested
            ) {
                st.safety_guard_cancel = true;
            }
            st.events.push_back(ev);
        }
        decision
    }

    /// Simulates a physical mouse click/wheel interaction (`WH_MOUSE_LL`).
    /// Trips Safety Guard immediately when active, returning the queued event.
    pub fn trigger_mouse_interaction(&self) -> Option<HostEvent> {
        let mut st = self.state.lock().unwrap();
        if !st.safety_guard_active {
            return None;
        }
        st.safety_guard_cancel = true;
        let ev = HostEvent::SafetyGuardTriggered(SafetyGuardEvent::MouseInteraction);
        st.events.push_back(ev.clone());
        Some(ev)
    }

    /// Simulates an active foreground-window focus change (`EVENT_SYSTEM_FOREGROUND`).
    /// Trips Safety Guard immediately when active, returning the queued event.
    pub fn trigger_foreground_window_change(&self) -> Option<HostEvent> {
        let mut st = self.state.lock().unwrap();
        if !st.safety_guard_active {
            return None;
        }
        st.safety_guard_cancel = true;
        let ev = HostEvent::SafetyGuardTriggered(SafetyGuardEvent::ForegroundWindowChanged);
        st.events.push_back(ev.clone());
        Some(ev)
    }

    /// Schedules a Safety Guard interruption right after `after_backspaces` Backspaces are sent
    /// in the next `send_backspaces_paced` batch. If `user_typed_text` is provided, appends it
    /// to the simulated input box at the exact moment of interruption.
    pub fn schedule_mid_backspace_safety_guard(
        &self,
        after_backspaces: usize,
        event: SafetyGuardEvent,
        user_typed_text: Option<&str>,
    ) {
        self.state.lock().unwrap().mid_backspace_abort =
            Some((after_backspaces, event, user_typed_text.map(str::to_string)));
    }

    pub fn push_host_event(&self, event: HostEvent) {
        self.state.lock().unwrap().events.push_back(event);
    }

    pub fn push_audio_frame(&self, samples: Vec<f32>) {
        if let Some(tx) = self.state.lock().unwrap().audio_sender.as_ref() {
            let _ = tx.send(AudioFrameEvent::Pcm16k(samples));
        }
    }

    pub fn push_audio_error(&self, message: impl Into<String>) {
        if let Some(tx) = self.state.lock().unwrap().audio_sender.as_ref() {
            let _ = tx.send(AudioFrameEvent::DeviceError(message.into()));
        }
    }

    pub fn disconnect_audio_stream(&self) {
        self.state.lock().unwrap().audio_sender = None;
    }

    pub fn set_start_audio_error(&self, message: Option<String>) {
        self.state.lock().unwrap().start_audio_error = message;
    }

    pub fn set_input_injection_error(&self, message: Option<String>) {
        self.state.lock().unwrap().input_injection_error = message;
    }

    pub fn set_auto_start_error(&self, message: Option<String>) {
        self.state.lock().unwrap().auto_start_error = message;
    }

    pub fn is_safety_guard_active(&self) -> bool {
        self.state.lock().unwrap().safety_guard_active
    }

    pub fn is_session_active_flag(&self) -> bool {
        self.state.lock().unwrap().session_active
    }
}

impl Default for FakeDesktopHost {
    fn default() -> Self {
        Self::new()
    }
}

impl HostEventSource for FakeDesktopHost {
    fn pop_event(&self) -> Option<HostEvent> {
        self.state.lock().unwrap().events.pop_front()
    }
}

impl DesktopHost for FakeDesktopHost {
    fn register_trigger_hotkey(&self, hotkey: TriggerHotkey) -> Result<(), HostError> {
        let mut st = self.state.lock().unwrap();
        st.hook_policy.set_trigger_hotkey(&hotkey);
        if st.settings_window_open {
            st.settings_displayed_hotkey = Some(hotkey.clone());
        }
        st.registered_hotkey = Some(hotkey);
        Ok(())
    }

    fn set_session_active(&self, active: bool) {
        let mut st = self.state.lock().unwrap();
        if active {
            self.session_cancelled.store(false, Ordering::Release);
            st.safety_guard_cancel = false;
        }
        st.session_active = active;
    }

    fn is_session_cancelled(&self) -> bool {
        self.session_cancelled.load(Ordering::Acquire)
    }

    fn set_safety_guard_active(&self, active: bool) -> Result<(), HostError> {
        let mut st = self.state.lock().unwrap();
        if active {
            st.safety_guard_cancel = false;
        }
        st.safety_guard_active = active;
        Ok(())
    }

    fn start_audio_capture(&self) -> Result<AudioStreamHandle, HostError> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.start_audio_error.clone() {
            return Err(HostError::AudioCapture(err));
        }
        let (tx, handle, stop_flag) = AudioStreamHandle::channel();
        st.audio_sender = Some(tx);
        st.audio_stop_flag = Some(stop_flag);
        Ok(handle)
    }

    fn inject_text_paced(
        &self,
        text: &str,
        pace: Duration,
        shift_enter_newlines: bool,
    ) -> Result<usize, HostError> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.input_injection_error.clone() {
            return Err(HostError::InputInjection(err));
        }
        let limit = st.abort_injection_after_chars;
        let mut injected = 0usize;
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if st.safety_guard_cancel {
                return Err(HostError::AbortedBySafetyGuard {
                    completed: injected,
                });
            }
            if let Some(max) = limit {
                if injected >= max {
                    st.safety_guard_cancel = true;
                    return Err(HostError::AbortedBySafetyGuard {
                        completed: injected,
                    });
                }
            }
            let normalized = if c == '\r' {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                '\n'
            } else {
                c
            };
            st.input_box.apply_char(normalized, pace, shift_enter_newlines);
            injected += 1;
        }
        Ok(injected)
    }

    fn send_backspaces_paced(&self, count: usize, pace: Duration) -> Result<usize, HostError> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.input_injection_error.clone() {
            return Err(HostError::InputInjection(err));
        }
        let limit = st.abort_injection_after_chars;
        let mut sent = 0usize;
        for _ in 0..count {
            if st.safety_guard_cancel {
                return Err(HostError::AbortedBySafetyGuard { completed: sent });
            }
            if let Some((after, _, _)) = st.mid_backspace_abort {
                if sent >= after {
                    if let Some((_, ev, user_text)) = st.mid_backspace_abort.take() {
                        st.safety_guard_cancel = true;
                        st.events.push_back(HostEvent::SafetyGuardTriggered(ev));
                        if let Some(text) = user_text {
                            st.input_box.buffer.push_str(&text);
                        }
                    }
                    return Err(HostError::AbortedBySafetyGuard { completed: sent });
                }
            }
            if let Some(max) = limit {
                if sent >= max {
                    st.safety_guard_cancel = true;
                    return Err(HostError::AbortedBySafetyGuard { completed: sent });
                }
            }
            st.input_box.apply_backspace(pace);
            sent += 1;
        }
        Ok(sent)
    }

    fn get_auto_start(&self) -> Result<bool, HostError> {
        Ok(self.state.lock().unwrap().auto_start)
    }

    fn set_auto_start(&self, enabled: bool) -> Result<(), HostError> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.auto_start_error.clone() {
            if st.settings_window_open {
                st.settings_auto_start_checked = st.auto_start;
            }
            return Err(HostError::System(err));
        }
        st.auto_start = enabled;
        st.tray_auto_start_checked = enabled;
        if st.settings_window_open {
            st.settings_auto_start_checked = enabled;
        }
        Ok(())
    }

    fn update_capsule(&self, state: CapsuleState) {
        self.state.lock().unwrap().capsule_history.push(state);
    }

    fn sync_streaming_mode(&self, mode: StreamingMode) {
        self.state.lock().unwrap().tray_streaming_mode = mode;
    }

    fn sync_revision_enabled(&self, enabled: bool) {
        self.state.lock().unwrap().tray_revision_enabled = enabled;
    }

    fn show_settings_window(&self, hotkey: &TriggerHotkey, auto_start: bool) {
        let mut st = self.state.lock().unwrap();
        st.settings_window_open = true;
        st.settings_displayed_hotkey = Some(hotkey.clone());
        st.settings_auto_start_checked = auto_start;
    }

    fn notify_tray(&self, title: &str, body: &str) {
        self.state
            .lock()
            .unwrap()
            .notifications
            .push((title.to_string(), body.to_string()));
    }
}

/// Scripted in-memory `StreamingAsr` fake returning queued `StreamingUpdate`s on each audio frame.
pub struct ScriptedStreamingFactory {
    script: Mutex<VecDeque<StreamingUpdate>>,
    flush_segment: Mutex<Option<Segment>>,
    flush_error: Mutex<Option<String>>,
}

impl ScriptedStreamingFactory {
    pub fn new(updates: Vec<StreamingUpdate>) -> Self {
        Self {
            script: Mutex::new(updates.into()),
            flush_segment: Mutex::new(None),
            flush_error: Mutex::new(None),
        }
    }

    pub fn enqueue_update(&self, update: StreamingUpdate) {
        self.script.lock().unwrap().push_back(update);
    }

    pub fn set_flush_segment(&self, segment: Option<Segment>) {
        *self.flush_segment.lock().unwrap() = segment;
    }

    pub fn set_flush_error(&self, message: Option<String>) {
        *self.flush_error.lock().unwrap() = message;
    }
}

struct ScriptedStream {
    updates: VecDeque<StreamingUpdate>,
    flush_segment: Option<Segment>,
    flush_error: Option<String>,
}

impl StreamingAsr for ScriptedStream {
    fn accept_waveform_16k(&mut self, _samples: &[f32]) -> Result<StreamingUpdate, InferenceError> {
        Ok(self.updates.pop_front().unwrap_or_default())
    }

    fn flush_segment(&mut self) -> Result<Option<Segment>, InferenceError> {
        if let Some(msg) = self.flush_error.take() {
            return Err(InferenceError::Execution(msg));
        }
        Ok(self.flush_segment.take())
    }

    fn reset(&mut self) {
        self.updates.clear();
        self.flush_segment = None;
        self.flush_error = None;
    }
}

impl StreamingAsrFactory for ScriptedStreamingFactory {
    fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        let updates = self.script.lock().unwrap().clone();
        let flush_segment = self.flush_segment.lock().unwrap().clone();
        let flush_error = self.flush_error.lock().unwrap().clone();
        Ok(Box::new(ScriptedStream {
            updates,
            flush_segment,
            flush_error,
        }))
    }
}

/// Deterministic in-memory `GpuLifecycle` fake tracking load/unload transitions.
pub struct FakeGpuLifecycle {
    loaded: AtomicBool,
    estimated_vram_bytes: u64,
}

impl FakeGpuLifecycle {
    pub fn new(estimated_vram_bytes: u64) -> Self {
        Self {
            loaded: AtomicBool::new(false),
            estimated_vram_bytes,
        }
    }
}

impl GpuLifecycle for FakeGpuLifecycle {
    fn load(&self) -> Result<(), InferenceError> {
        self.loaded.store(true, Ordering::Release);
        Ok(())
    }

    fn unload(&self) -> Result<(), InferenceError> {
        self.loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn estimated_vram_bytes(&self) -> u64 {
        self.estimated_vram_bytes
    }
}

/// Deterministic in-memory `InferenceBackend` fake for fast seam tests without model weights.
pub struct FakeInferenceBackend {
    streaming: ScriptedStreamingFactory,
    second_pass: Option<Box<dyn SecondPassAsr>>,
    revision: Option<Box<dyn RevisionEngine>>,
    gpu: FakeGpuLifecycle,
}

impl FakeInferenceBackend {
    pub fn new() -> Self {
        Self {
            streaming: ScriptedStreamingFactory::new(Vec::new()),
            second_pass: None,
            revision: None,
            gpu: FakeGpuLifecycle::new(0),
        }
    }

    pub fn with_streaming_updates(updates: Vec<StreamingUpdate>) -> Self {
        Self {
            streaming: ScriptedStreamingFactory::new(updates),
            second_pass: None,
            revision: None,
            gpu: FakeGpuLifecycle::new(0),
        }
    }

    pub fn with_live_stream_deltas(deltas: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let updates = deltas
            .into_iter()
            .map(|d| StreamingUpdate {
                live_stream_delta: d.into(),
                completed_segment: None,
                audio_level: 0.4,
                ..StreamingUpdate::default()
            })
            .collect();
        Self {
            streaming: ScriptedStreamingFactory::new(updates),
            second_pass: None,
            revision: None,
            gpu: FakeGpuLifecycle::new(0),
        }
    }

    pub fn with_second_pass(mut self, engine: Box<dyn SecondPassAsr>) -> Self {
        self.second_pass = Some(engine);
        self
    }

    pub fn with_revision(mut self, engine: Box<dyn RevisionEngine>) -> Self {
        self.revision = Some(engine);
        self
    }

    pub fn streaming_factory(&self) -> &ScriptedStreamingFactory {
        &self.streaming
    }
}

impl Default for FakeInferenceBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for FakeInferenceBackend {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
        &self.streaming
    }

    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
        self.second_pass.as_deref()
    }

    fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
        self.revision.as_deref()
    }

    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
        &self.gpu
    }
}

/// Simple deterministic `RevisionEngine` fake for tests needing Stage-3 stub responses.
pub struct StaticRevisionEngine {
    pub output: RevisionOutput,
}

impl RevisionEngine for StaticRevisionEngine {
    fn warm_system_prompt(
        &self,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        Ok(())
    }

    fn revise(
        &self,
        _raw_transcript: &str,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError> {
        Ok(self.output.clone())
    }
}
