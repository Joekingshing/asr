use flowasr_core::config::AppConfig;
use flowasr_core::domain::{
    CapsuleState, MemoryMode, PersonalVocabulary, RevisionOutput, Segment, SessionPhase,
    StreamingUpdate, TriggerHotkey, TriggerKey, TriggerMode, VK_ESCAPE_CODE,
};
use flowasr_core::session::DictationController;
use flowasr_core::testing::{
    FakeDesktopHost, FakeGpuLifecycle, FakeInferenceBackend, ScriptedStreamingFactory,
    StaticRevisionEngine,
};
use flowasr_core::text::join_session_transcript;
use flowasr_core::traits::{
    GpuLifecycle, InferenceBackend, InferenceError, RevisionEngine, SecondPassAsr,
    StreamingAsrFactory,
};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct RecordingAsrAndRevisionBackend {
    streaming: ScriptedStreamingFactory,
    gpu: Arc<FakeGpuLifecycle>,
    asr: Option<Box<dyn SecondPassAsr>>,
    revision: Option<Box<dyn RevisionEngine>>,
}

impl InferenceBackend for RecordingAsrAndRevisionBackend {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
        &self.streaming
    }

    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
        self.asr.as_deref()
    }

    fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
        self.revision.as_deref()
    }

    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
        self.gpu.as_ref()
    }
}

struct BlockingGpu {
    loaded: AtomicBool,
    load_calls: AtomicUsize,
    gate: Arc<(Mutex<(bool, bool)>, Condvar)>, // (hold, entered)
}

impl BlockingGpu {
    fn new() -> Self {
        Self {
            loaded: AtomicBool::new(false),
            load_calls: AtomicUsize::new(0),
            gate: Arc::new((Mutex::new((true, false)), Condvar::new())),
        }
    }

    fn wait_entered(&self) -> bool {
        let (lock, cvar) = &*self.gate;
        let st = lock.lock().unwrap();
        let (st, _) = cvar
            .wait_timeout_while(st, Duration::from_secs(2), |s| !s.1)
            .unwrap();
        st.1
    }

    fn release(&self) {
        let (lock, cvar) = &*self.gate;
        let mut st = lock.lock().unwrap();
        st.0 = false;
        cvar.notify_all();
    }
}

impl GpuLifecycle for BlockingGpu {
    fn load(&self) -> Result<(), InferenceError> {
        self.load_calls.fetch_add(1, Ordering::AcqRel);
        let (lock, cvar) = &*self.gate;
        let mut st = lock.lock().unwrap();
        st.1 = true;
        cvar.notify_all();
        while st.0 {
            st = cvar.wait(st).unwrap();
        }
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
        if self.is_loaded() {
            1_500_000_000
        } else {
            0
        }
    }
}

struct CustomGpuBackend {
    streaming: ScriptedStreamingFactory,
    gpu: Arc<dyn GpuLifecycle>,
    asr: Option<Box<dyn SecondPassAsr>>,
    revision: Option<Box<dyn RevisionEngine>>,
}

impl InferenceBackend for CustomGpuBackend {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
        &self.streaming
    }

    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
        self.asr.as_deref()
    }

    fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
        self.revision.as_deref()
    }

    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
        self.gpu.as_ref()
    }
}

struct HookedSecondPass<F: Fn(&[f32]) -> String + Send + Sync> {
    calls: Arc<AtomicUsize>,
    func: F,
}

impl<F: Fn(&[f32]) -> String + Send + Sync> SecondPassAsr for HookedSecondPass<F> {
    fn transcribe_segment(
        &self,
        pcm_16k: &[f32],
        _vocab: &PersonalVocabulary,
        _live_stream_hint: Option<&str>,
    ) -> Result<String, InferenceError> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        Ok((self.func)(pcm_16k))
    }
}

struct HookedRevision<F: Fn(&str, bool) -> RevisionOutput + Send + Sync> {
    calls: Arc<AtomicUsize>,
    warm_flags: Arc<Mutex<Vec<bool>>>,
    revise_flags: Arc<Mutex<Vec<bool>>>,
    func: F,
}

impl<F: Fn(&str, bool) -> RevisionOutput + Send + Sync> RevisionEngine for HookedRevision<F> {
    fn warm_system_prompt(
        &self,
        _vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        self.warm_flags.lock().unwrap().push(shift_enter_newlines);
        Ok(())
    }

    fn revise(
        &self,
        raw_transcript: &str,
        _vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        self.revise_flags.lock().unwrap().push(shift_enter_newlines);
        Ok((self.func)(raw_transcript, shift_enter_newlines))
    }
}

// ============================================================================
// C1: finalize_session & handle_audio_frame never wedge on UIPI / flush errors
// ============================================================================

#[test]
fn c1_finalize_session_cleans_up_atomically_on_uipi_input_injection_error_and_allows_idle_unload() {
    let gpu = Arc::new(FakeGpuLifecycle::new(1_800_000_000));
    gpu.load().unwrap();

    let streaming = ScriptedStreamingFactory::new(vec![StreamingUpdate {
        live_stream_delta: "测试蓝色".to_string(),
        completed_segment: None,
        audio_level: 0.5,
        ..StreamingUpdate::default()
    }]);
    streaming.set_flush_segment(Some(Segment {
        index: 0,
        audio_pcm_16k: vec![0.1; 160],
        live_stream_text: "测试蓝色".to_string(),
    }));

    let backend = Arc::new(RecordingAsrAndRevisionBackend {
        streaming,
        gpu: Arc::clone(&gpu),
        asr: None,
        revision: Some(Box::new(StaticRevisionEngine {
            output: RevisionOutput::Text("测试绿色。".to_string()),
        })),
    });

    let config = AppConfig {
        trigger_mode: TriggerMode::PushToTalk,
        memory_mode: MemoryMode::TieredIdleUnload,
        gpu_idle_unload_secs: 60,
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init");

    // Start PushToTalk session and stream initial Live Stream text.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("live stream");

    // Simulate elevated window (UIPI): SendInput returns HostError::InputInjection during Revision.
    host.set_input_injection_error(Some("UIPI blocked SendInput".to_string()));
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 500);
    let err = controller.drain_events(&host);
    assert!(err.is_err(), "UIPI error must propagate to caller");
    assert!(
        !controller.take_last_error_notified(),
        "InputInjection error was not pre-notified by controller"
    );

    // Every single per-session invariant MUST be restored cleanly!
    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(controller.active_session().is_none());
    assert!(!host.is_safety_guard_active());
    assert!(!host.is_session_active_flag());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
    assert!(host.is_audio_capture_stopped());

    // Idle VRAM unload MUST NOT be permanently blocked!
    let after_idle = Instant::now() + Duration::from_secs(65);
    assert!(
        controller
            .poll_idle_lifecycle(after_idle)
            .expect("poll idle after UIPI failure"),
        "idle VRAM unload must still run after UIPI finalize failure"
    );
    assert!(!gpu.is_loaded());

    // Next PushToTalk press MUST start a new session cleanly without requiring Esc!
    host.set_input_injection_error(None);
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 1000);
    controller
        .drain_events(&host)
        .expect("fresh session after UIPI recovery");
    assert_eq!(controller.phase(), SessionPhase::Listening);
}

#[test]
fn c1_finalize_session_cleans_up_atomically_on_flush_segment_error() {
    let gpu = Arc::new(FakeGpuLifecycle::new(1_000_000_000));
    gpu.load().unwrap();

    let streaming = ScriptedStreamingFactory::new(Vec::new());
    streaming.set_flush_error(Some("synthetic flush failure".to_string()));

    let backend = Arc::new(RecordingAsrAndRevisionBackend {
        streaming,
        gpu: Arc::clone(&gpu),
        asr: None,
        revision: None,
    });

    let config = AppConfig {
        trigger_mode: TriggerMode::Toggle,
        gpu_idle_unload_secs: 30,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 20);
    controller.drain_events(&host).expect("start");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 120);
    let err = controller.drain_events(&host);
    assert!(err.is_err(), "flush_segment error must propagate");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(controller.active_session().is_none());
    assert!(!host.is_safety_guard_active());
    assert!(!host.is_session_active_flag());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
    assert!(controller
        .poll_idle_lifecycle(Instant::now() + Duration::from_secs(35))
        .expect("idle unload works after flush error"));
    assert!(!gpu.is_loaded());
}

#[test]
fn c1_handle_audio_frame_restores_listening_capsule_when_mid_session_revision_hits_uipi_error() {
    let host = Arc::new(FakeDesktopHost::new());
    let backend = FakeInferenceBackend::new().with_revision(Box::new(StaticRevisionEngine {
        output: RevisionOutput::Text("绿色。".to_string()),
    }));
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "蓝色".to_string(),
        completed_segment: None,
        audio_level: 0.5,
        ..StreamingUpdate::default()
    });
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: String::new(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 160],
            live_stream_text: "蓝色".to_string(),
        }),
        audio_level: 0.3,
        ..StreamingUpdate::default()
    });

    let mut controller = DictationController::new(
        AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        },
        host.clone(),
        Arc::new(backend),
    )
    .expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("frame 1");

    // Inject UIPI failure on pause-Segment Revision -> must restore Listening capsule, not stick on Revising!
    host.set_input_injection_error(Some("UIPI blocked".to_string()));
    host.push_audio_frame(vec![0.1; 160]);
    assert!(controller.pump_audio().is_err());
    assert_eq!(controller.phase(), SessionPhase::Listening);
    assert_eq!(
        host.last_capsule_state(),
        Some(CapsuleState::Listening { audio_level: 0.3 }),
        "capsule must return from Revising to Listening when pause-Segment Revision errors"
    );
}

// ============================================================================
// C2: Ambient room noise below VAD threshold triggers long_silence_auto_stop
// ============================================================================

#[test]
fn c2_ambient_room_noise_below_vad_threshold_triggers_long_silence_auto_stop() {
    let config = AppConfig {
        long_silence_auto_stop_secs: Some(2),
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());

    // Realistic ambient laptop room noise (~-45 dB, RMS ~0.0056 -> audio_level ~0.278 < 0.435):
    // Both explicit VAD (`is_speech: Some(false)`) and fallback (`is_speech: None`) must count as silence!
    for i in 0..4 {
        backend.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: String::new(),
            live_stream_replace: None,
            completed_segment: None,
            audio_level: 0.28,
            is_speech: if i < 2 { Some(false) } else { None },
            long_silence_auto_stop: false,
        });
    }

    let mut controller = DictationController::new(config, host.clone(), backend).expect("init");
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start");

    for _ in 0..4 {
        host.push_audio_frame(vec![0.005; 8000]); // 4 x 0.5s = 2.0s ambient room noise
    }
    controller.pump_audio().expect("pump ambient room noise");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(
        controller.auto_stopped_by_long_silence(),
        "realistic -45 dB ambient room noise must still trigger long_silence_auto_stop_secs"
    );
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
}

// ============================================================================
// C7: Esc immediately short-circuits cold GPU reload, Stage-2, Stage-3, and empty-diff
// ============================================================================

#[test]
fn c7_esc_immediately_short_circuits_cold_gpu_reload_and_hides_capsule() {
    let gpu = Arc::new(BlockingGpu::new());
    let asr_calls = Arc::new(AtomicUsize::new(0));
    let rev_calls = Arc::new(AtomicUsize::new(0));

    let streaming = ScriptedStreamingFactory::new(vec![StreamingUpdate {
        live_stream_delta: "你好".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 160],
            live_stream_text: "你好".to_string(),
        }),
        audio_level: 0.5,
        ..StreamingUpdate::default()
    }]);

    let backend = Arc::new(CustomGpuBackend {
        streaming,
        gpu: gpu.clone(),
        asr: Some(Box::new(HookedSecondPass {
            calls: Arc::clone(&asr_calls),
            func: |_| "你好。".to_string(),
        })),
        revision: Some(Box::new(HookedRevision {
            calls: Arc::clone(&rev_calls),
            warm_flags: Arc::new(Mutex::new(Vec::new())),
            revise_flags: Arc::new(Mutex::new(Vec::new())),
            func: |raw, _| RevisionOutput::Text(raw.to_string()),
        })),
    });

    let host = Arc::new(FakeDesktopHost::new());
    let mut controller = DictationController::new(
        AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        },
        host.clone(),
        backend,
    )
    .expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 20);
    controller.drain_events(&host).expect("start");
    assert!(gpu.wait_entered(), "GPU reload thread must enter load()");

    // Spawn a thread that presses Esc 20 ms later while GPU reload stays blocked indefinitely!
    let host_for_esc = Arc::clone(&host);
    let esc_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        host_for_esc.press_physical_key(VK_ESCAPE_CODE, 50);
    });

    host.push_audio_frame(vec![0.1; 160]);
    let t0 = Instant::now();
    controller
        .pump_audio()
        .expect("Esc must short-circuit GPU reload wait cleanly");
    let elapsed = t0.elapsed();
    esc_thread.join().unwrap();

    assert!(
        elapsed < Duration::from_millis(250),
        "Esc must short-circuit blocked GPU reload promptly, took {elapsed:?}"
    );
    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
    assert_eq!(
        asr_calls.load(Ordering::Acquire),
        0,
        "Stage-2 ASR must not run after Esc"
    );
    assert_eq!(
        rev_calls.load(Ordering::Acquire),
        0,
        "Stage-3 Revision must not run after Esc"
    );

    // Release the background GPU thread so Drop joins cleanly without leaking.
    gpu.release();
}

#[test]
fn c7_esc_during_stage2_skips_stage3_and_esc_on_empty_diff_still_cancels_and_hides_capsule() {
    // Part A: Esc arrives while Stage-2 ASR is executing -> Stage-3 never runs, capsule hides!
    {
        let host = Arc::new(FakeDesktopHost::new());
        let host_for_asr = Arc::clone(&host);
        let asr_calls = Arc::new(AtomicUsize::new(0));
        let rev_calls = Arc::new(AtomicUsize::new(0));
        let gpu = Arc::new(FakeGpuLifecycle::new(1_000_000_000));
        gpu.load().unwrap();

        let streaming = ScriptedStreamingFactory::new(vec![
            StreamingUpdate {
                live_stream_delta: "测试".to_string(),
                completed_segment: Some(Segment {
                    index: 0,
                    audio_pcm_16k: vec![0.1; 160],
                    live_stream_text: "测试".to_string(),
                }),
                audio_level: 0.4,
                ..StreamingUpdate::default()
            },
            StreamingUpdate {
                live_stream_delta: "不应该继续输出".to_string(),
                completed_segment: None,
                audio_level: 0.4,
                ..StreamingUpdate::default()
            },
        ]);

        let backend = Arc::new(RecordingAsrAndRevisionBackend {
            streaming,
            gpu,
            asr: Some(Box::new(HookedSecondPass {
                calls: Arc::clone(&asr_calls),
                func: move |_| {
                    // User hits Esc mid-Stage-2 ASR!
                    host_for_asr.press_physical_key(VK_ESCAPE_CODE, 80);
                    "测试。".to_string()
                },
            })),
            revision: Some(Box::new(HookedRevision {
                calls: Arc::clone(&rev_calls),
                warm_flags: Arc::new(Mutex::new(Vec::new())),
                revise_flags: Arc::new(Mutex::new(Vec::new())),
                func: |raw, _| RevisionOutput::Text(raw.to_string()),
            })),
        });

        let mut controller = DictationController::new(
            AppConfig {
                typing_pace_ms: 0,
                ..AppConfig::default()
            },
            host.clone(),
            backend,
        )
        .expect("init");

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        controller.drain_events(&host).expect("start");
        // Queue TWO audio frames; second frame MUST NOT be processed after Esc!
        host.push_audio_frame(vec![0.1; 160]);
        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("pump");

        assert_eq!(asr_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            rev_calls.load(Ordering::Acquire),
            0,
            "Stage-3 Revision must be skipped when Esc arrived during Stage-2 ASR"
        );
        assert_eq!(controller.phase(), SessionPhase::Idle);
        assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
        assert_eq!(
            host.input_box_snapshot().text(),
            "测试",
            "queued frames after Esc must not continue injecting"
        );
    }

    // Part B: Esc arrives during Stage-3 Revision when diff is EMPTY -> must NOT flip back to Listening!
    {
        let host = Arc::new(FakeDesktopHost::new());
        let host_for_rev = Arc::clone(&host);
        let rev_calls = Arc::new(AtomicUsize::new(0));
        let gpu = Arc::new(FakeGpuLifecycle::new(1_000_000_000));
        gpu.load().unwrap();

        let streaming = ScriptedStreamingFactory::new(vec![StreamingUpdate {
            live_stream_delta: "完全一致".to_string(),
            completed_segment: Some(Segment {
                index: 0,
                audio_pcm_16k: vec![0.1; 160],
                live_stream_text: "完全一致".to_string(),
            }),
            audio_level: 0.4,
            ..StreamingUpdate::default()
        }]);

        let backend = Arc::new(RecordingAsrAndRevisionBackend {
            streaming,
            gpu,
            asr: None,
            revision: Some(Box::new(HookedRevision {
                calls: Arc::clone(&rev_calls),
                warm_flags: Arc::new(Mutex::new(Vec::new())),
                revise_flags: Arc::new(Mutex::new(Vec::new())),
                func: move |raw, _| {
                    host_for_rev.press_physical_key(VK_ESCAPE_CODE, 90);
                    // Returns identical text -> empty diff!
                    RevisionOutput::Text(raw.to_string())
                },
            })),
        });

        let mut controller = DictationController::new(
            AppConfig {
                typing_pace_ms: 0,
                ..AppConfig::default()
            },
            host.clone(),
            backend,
        )
        .expect("init");

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        controller.drain_events(&host).expect("start");
        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("pump");

        assert_eq!(rev_calls.load(Ordering::Acquire), 1);
        assert_eq!(controller.phase(), SessionPhase::Idle);
        assert_eq!(
            host.last_capsule_state(),
            Some(CapsuleState::Hidden),
            "Esc during empty-diff pause-Segment Revision must hide capsule instead of flipping to Listening"
        );
    }
}

// ============================================================================
// C8: Empty Stage-2 ASR transcript clears spurious Stage-1 text without LLM call
// ============================================================================

#[test]
fn c8_empty_stage2_asr_with_non_empty_injected_buffer_clears_without_calling_stage3_llm() {
    let gpu = Arc::new(FakeGpuLifecycle::new(1_000_000_000));
    gpu.load().unwrap();
    let asr_calls = Arc::new(AtomicUsize::new(0));
    let rev_calls = Arc::new(AtomicUsize::new(0));

    let streaming = ScriptedStreamingFactory::new(vec![StreamingUpdate {
        live_stream_delta: "嗯".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.02; 1600],
            live_stream_text: "嗯".to_string(),
        }),
        audio_level: 0.3,
        ..StreamingUpdate::default()
    }]);

    let backend = Arc::new(RecordingAsrAndRevisionBackend {
        streaming,
        gpu,
        asr: Some(Box::new(HookedSecondPass {
            calls: Arc::clone(&asr_calls),
            func: |_| String::new(), // Stage-2 detects non-speech (`language None<asr_text>` -> "")
        })),
        revision: Some(Box::new(HookedRevision {
            calls: Arc::clone(&rev_calls),
            warm_flags: Arc::new(Mutex::new(Vec::new())),
            revise_flags: Arc::new(Mutex::new(Vec::new())),
            func: |_, _| panic!("Stage-3 LLM MUST NOT be called on empty <raw></raw>!"),
        })),
    });

    let host = Arc::new(FakeDesktopHost::new());
    host.seed_existing_input_text("> ");
    let mut controller = DictationController::new(
        AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        },
        host.clone(),
        backend,
    )
    .expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.02; 1600]);
    controller.pump_audio().expect("pump empty second pass");

    assert_eq!(asr_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        rev_calls.load(Ordering::Acquire),
        0,
        "Qwen3-1.7B must never be invoked on empty <raw></raw>"
    );
    assert_eq!(
        host.input_box_snapshot().text(),
        "> ",
        "spurious Stage-1 text must be erased deterministically while preserving pre-existing text"
    );
    assert_eq!(host.input_box_snapshot().backspace_count(), 1);
    assert!(controller
        .active_session()
        .unwrap()
        .injected_buffer
        .is_empty());
}

// ============================================================================
// C9: Modifier-combo TriggerHotkey (e.g. "Left Ctrl+F8") enforced end-to-end
// ============================================================================

#[test]
fn c9_modifier_combo_trigger_hotkey_requires_modifiers_and_does_not_suppress_bare_primary_key() {
    let combo = TriggerHotkey::from_str("Left Ctrl+F8").expect("parse Left Ctrl+F8");
    assert_eq!(combo.key, TriggerKey::F8);
    assert_eq!(combo.modifiers, vec![TriggerKey::LeftCtrl]);

    let config = AppConfig {
        trigger_hotkey: combo,
        trigger_mode: TriggerMode::Toggle,
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas(["你好"]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // 1. Bare F8 without Left Ctrl MUST NOT be suppressed and MUST NOT start dictation!
    let bare_down = host.press_physical_key(TriggerKey::F8.vk_code(), 10);
    let bare_up = host.release_physical_key(TriggerKey::F8.vk_code(), 20);
    assert!(!bare_down.suppress_os_key, "bare F8 down must pass through");
    assert!(!bare_up.suppress_os_key, "bare F8 up must pass through");
    controller.drain_events(&host).expect("ignore bare F8");
    assert_eq!(controller.phase(), SessionPhase::Idle);

    // 2. Wrong modifier (Right Ctrl + F8) MUST NOT trigger!
    host.press_physical_key(TriggerKey::RightCtrl.vk_code(), 30);
    let wrong_mod_f8 = host.press_physical_key(TriggerKey::F8.vk_code(), 40);
    assert!(!wrong_mod_f8.suppress_os_key);
    host.release_physical_key(TriggerKey::F8.vk_code(), 50);
    host.release_physical_key(TriggerKey::RightCtrl.vk_code(), 60);
    controller.drain_events(&host).expect("ignore wrong modifier");
    assert_eq!(controller.phase(), SessionPhase::Idle);

    // 3. Correct combo (Left Ctrl + F8) suppresses F8 and starts Dictation Session!
    let ctrl_down = host.press_physical_key(TriggerKey::LeftCtrl.vk_code(), 100);
    assert!(
        !ctrl_down.suppress_os_key,
        "modifier key Left Ctrl itself must not be suppressed"
    );
    let combo_down = host.press_physical_key(TriggerKey::F8.vk_code(), 110);
    assert!(combo_down.suppress_os_key, "Left Ctrl+F8 must suppress F8");
    // Release Left Ctrl BEFORE releasing F8 -> F8 key-up must still be suppressed cleanly!
    host.release_physical_key(TriggerKey::LeftCtrl.vk_code(), 120);
    let combo_up = host.release_physical_key(TriggerKey::F8.vk_code(), 130);
    assert!(combo_up.suppress_os_key);
    controller.drain_events(&host).expect("start via combo");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("stream text");
    assert_eq!(host.input_box_snapshot().text(), "你好");

    // 4. Stopping via Left Ctrl+F8 while Safety Guard is active MUST NOT trip Safety Guard on Left Ctrl!
    let stop_ctrl = host.press_physical_key(TriggerKey::LeftCtrl.vk_code(), 300);
    assert!(
        stop_ctrl.event.is_none(),
        "holding required modifier Left Ctrl must not trip Safety Guard before F8 is pressed"
    );
    let stop_f8 = host.press_physical_key(TriggerKey::F8.vk_code(), 310);
    assert!(stop_f8.suppress_os_key);
    host.release_physical_key(TriggerKey::F8.vk_code(), 320);
    host.release_physical_key(TriggerKey::LeftCtrl.vk_code(), 330);
    controller.drain_events(&host).expect("stop via combo");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(
        !controller
            .last_completed_session()
            .expect("completed")
            .safety_guard_tripped,
        "stopping with Left Ctrl+F8 must not falsely trip Safety Guard"
    );
}

// ============================================================================
// C10: join_session_transcript avoids spaces between CJK & closing punctuation
// ============================================================================

#[test]
fn c10_join_session_transcript_avoids_spurious_spaces_between_cjk_and_closing_punctuation() {
    assert_eq!(
        join_session_transcript("今天天气不错", "我们去散步吧"),
        "今天天气不错我们去散步吧"
    );
    assert_eq!(
        join_session_transcript("支持单键（右 Alt）", "然后开始听写"),
        "支持单键（右 Alt）然后开始听写"
    );
    assert_eq!(
        join_session_transcript("他说「你好」", "接着走了"),
        "他说「你好」接着走了"
    );
    assert_eq!(
        join_session_transcript("标题『一』", "正文"),
        "标题『一』正文"
    );
    assert_eq!(
        join_session_transcript("【注意】", "延迟低于一秒"),
        "【注意】延迟低于一秒"
    );
    assert_eq!(
        join_session_transcript("保留“原意”", "不要改写"),
        "保留“原意”不要改写"
    );
    // Chinese-English and English-English boundaries still keep a clean single ASCII space.
    assert_eq!(join_session_transcript("使用", "Rust"), "使用 Rust");
    assert_eq!(join_session_transcript("Rust", "语言"), "Rust 语言");
    assert_eq!(join_session_transcript("Hello", "world"), "Hello world");
}

// ============================================================================
// A1: shift_enter_newlines is threaded through RevisionEngine warm & revise
// ============================================================================

#[test]
fn a1_controller_threads_shift_enter_newlines_to_revision_engine_warm_and_revise() {
    let gpu = Arc::new(FakeGpuLifecycle::new(1_000_000_000));
    let warm_flags = Arc::new(Mutex::new(Vec::new()));
    let revise_flags = Arc::new(Mutex::new(Vec::new()));

    let streaming = ScriptedStreamingFactory::new(vec![StreamingUpdate {
        live_stream_delta: "第一点和第二点".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 160],
            live_stream_text: "第一点和第二点".to_string(),
        }),
        audio_level: 0.4,
        ..StreamingUpdate::default()
    }]);

    let backend = Arc::new(RecordingAsrAndRevisionBackend {
        streaming,
        gpu: Arc::clone(&gpu),
        asr: None,
        revision: Some(Box::new(HookedRevision {
            calls: Arc::new(AtomicUsize::new(0)),
            warm_flags: Arc::clone(&warm_flags),
            revise_flags: Arc::clone(&revise_flags),
            func: |_, shift_enter| {
                if shift_enter {
                    RevisionOutput::Text("1. 第一点\n2. 第二点".to_string())
                } else {
                    RevisionOutput::Text("1. 第一点 2. 第二点".to_string())
                }
            },
        })),
    });

    let host = Arc::new(FakeDesktopHost::new());
    let config = AppConfig {
        shift_enter_newlines: true,
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("pump");

    assert_eq!(*warm_flags.lock().unwrap(), vec![true]);
    assert_eq!(*revise_flags.lock().unwrap(), vec![true]);
    let input = host.input_box_snapshot();
    assert_eq!(input.text(), "1. 第一点\n2. 第二点");
    assert_eq!(input.shift_enter_count(), 1);
    assert_eq!(input.raw_enter_count(), 0);
}
