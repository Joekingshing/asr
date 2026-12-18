use flowasr_core::config::AppConfig;
use flowasr_core::diff::plan_minimal_diff;
use flowasr_core::domain::{
    CapsuleState, HostEvent, MemoryMode, PersonalVocabulary, RevisionOutput, SafetyGuardEvent,
    Segment, SessionPhase, StreamingUpdate, TriggerKey, VK_ESCAPE_CODE,
};
use flowasr_core::session::DictationController;
use flowasr_core::testing::{FakeDesktopHost, ScriptedStreamingFactory};
use flowasr_core::traits::{
    GpuLifecycle, InferenceBackend, InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr,
    StreamingAsrFactory,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct GatedGpuLifecycle {
    loaded: AtomicBool,
    vram_when_loaded: u64,
    load_calls: AtomicUsize,
    unload_calls: AtomicUsize,
    fail_next_load: Mutex<Option<InferenceError>>,
    gate: Arc<(Mutex<GateState>, Condvar)>,
}

struct GateState {
    hold_load: bool,
    load_entered: bool,
}

impl GatedGpuLifecycle {
    fn new(initially_loaded: bool, vram_when_loaded: u64) -> Self {
        Self {
            loaded: AtomicBool::new(initially_loaded),
            vram_when_loaded,
            load_calls: AtomicUsize::new(0),
            unload_calls: AtomicUsize::new(0),
            fail_next_load: Mutex::new(None),
            gate: Arc::new((
                Mutex::new(GateState {
                    hold_load: false,
                    load_entered: false,
                }),
                Condvar::new(),
            )),
        }
    }

    fn set_hold_load(&self, hold: bool) {
        let (lock, cvar) = &*self.gate;
        let mut st = lock.lock().unwrap();
        st.hold_load = hold;
        if !hold {
            cvar.notify_all();
        }
    }

    fn wait_until_load_entered(&self, timeout: Duration) -> bool {
        let (lock, cvar) = &*self.gate;
        let st = lock.lock().unwrap();
        let (st, _) = cvar
            .wait_timeout_while(st, timeout, |s| !s.load_entered)
            .unwrap();
        st.load_entered
    }

    fn load_calls(&self) -> usize {
        self.load_calls.load(Ordering::Acquire)
    }

    fn unload_calls(&self) -> usize {
        self.unload_calls.load(Ordering::Acquire)
    }

    fn set_fail_next_load(&self, err: Option<InferenceError>) {
        *self.fail_next_load.lock().unwrap() = err;
    }

    fn gate_clone(&self) -> Arc<(Mutex<GateState>, Condvar)> {
        Arc::clone(&self.gate)
    }
}

impl GpuLifecycle for GatedGpuLifecycle {
    fn load(&self) -> Result<(), InferenceError> {
        self.load_calls.fetch_add(1, Ordering::AcqRel);
        {
            let (lock, cvar) = &*self.gate;
            let mut st = lock.lock().unwrap();
            st.load_entered = true;
            cvar.notify_all();
            while st.hold_load {
                st = cvar.wait(st).unwrap();
            }
        }
        if let Some(err) = self.fail_next_load.lock().unwrap().take() {
            self.loaded.store(false, Ordering::Release);
            return Err(err);
        }
        self.loaded.store(true, Ordering::Release);
        Ok(())
    }

    fn unload(&self) -> Result<(), InferenceError> {
        self.unload_calls.fetch_add(1, Ordering::AcqRel);
        self.loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn estimated_vram_bytes(&self) -> u64 {
        if self.is_loaded() {
            self.vram_when_loaded
        } else {
            0
        }
    }
}

struct RecordingSecondPass {
    gpu: Arc<GatedGpuLifecycle>,
    seen_live_stream_hints: Arc<Mutex<Vec<Option<String>>>>,
    output: Mutex<Result<String, String>>,
}

impl SecondPassAsr for RecordingSecondPass {
    fn transcribe_segment(
        &self,
        _pcm_16k: &[f32],
        _vocab: &PersonalVocabulary,
        live_stream_hint: Option<&str>,
    ) -> Result<String, InferenceError> {
        if !self.gpu.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-ASR-0.6B is unloaded".to_string(),
            ));
        }
        self.seen_live_stream_hints
            .lock()
            .unwrap()
            .push(live_stream_hint.map(str::to_string));
        match &*self.output.lock().unwrap() {
            Ok(text) => Ok(text.clone()),
            Err(msg) => Err(InferenceError::Execution(msg.clone())),
        }
    }
}

struct RecordingRevision {
    gpu: Arc<GatedGpuLifecycle>,
    warm_calls: Arc<AtomicUsize>,
    seen_inputs: Arc<Mutex<Vec<String>>>,
    seen_shift_enter: Arc<Mutex<Vec<bool>>>,
    output: Mutex<Result<RevisionOutput, String>>,
}

impl RevisionEngine for RecordingRevision {
    fn warm_system_prompt(
        &self,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        if !self.gpu.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-1.7B is unloaded".to_string(),
            ));
        }
        self.warm_calls.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn revise(
        &self,
        raw_transcript: &str,
        _vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError> {
        if !self.gpu.is_loaded() {
            return Err(InferenceError::ModelNotLoaded(
                "Qwen3-1.7B is unloaded".to_string(),
            ));
        }
        self.seen_inputs
            .lock()
            .unwrap()
            .push(raw_transcript.to_string());
        self.seen_shift_enter
            .lock()
            .unwrap()
            .push(shift_enter_newlines);
        match &*self.output.lock().unwrap() {
            Ok(out) => Ok(out.clone()),
            Err(msg) => Err(InferenceError::Execution(msg.clone())),
        }
    }
}

struct TrackedStreamingFactory {
    inner: ScriptedStreamingFactory,
    loaded: AtomicBool,
    missing_error: Mutex<Option<String>>,
}

impl TrackedStreamingFactory {
    fn new() -> Self {
        Self {
            inner: ScriptedStreamingFactory::new(Vec::new()),
            loaded: AtomicBool::new(true),
            missing_error: Mutex::new(None),
        }
    }
}

impl StreamingAsrFactory for TrackedStreamingFactory {
    fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        if let Some(msg) = self.missing_error.lock().unwrap().clone() {
            self.loaded.store(false, Ordering::Release);
            return Err(InferenceError::ModelMissing(msg));
        }
        self.loaded.store(true, Ordering::Release);
        self.inner.create_stream()
    }
}

struct TestPipelineBackend {
    streaming: TrackedStreamingFactory,
    gpu: Arc<GatedGpuLifecycle>,
    second_pass: Option<RecordingSecondPass>,
    revision: Option<RecordingRevision>,
    warnings: Vec<String>,
}

impl InferenceBackend for TestPipelineBackend {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
        &self.streaming
    }

    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
        self.second_pass.as_ref().map(|s| s as &dyn SecondPassAsr)
    }

    fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
        self.revision.as_ref().map(|r| r as &dyn RevisionEngine)
    }

    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
        self.gpu.as_ref()
    }

    fn unload_streaming_asr(&self) -> Result<(), InferenceError> {
        self.streaming.loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn is_streaming_asr_loaded(&self) -> bool {
        self.streaming.loaded.load(Ordering::Acquire)
    }

    fn startup_warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }
}

#[test]
fn full_three_stage_pipeline_passes_live_stream_hint_and_applies_minimal_diff_revision() {
    let gpu = Arc::new(GatedGpuLifecycle::new(true, 2_100_000_000));
    let seen_hints = Arc::new(Mutex::new(Vec::new()));
    let seen_rev_inputs = Arc::new(Mutex::new(Vec::new()));
    let seen_shift_enter = Arc::new(Mutex::new(Vec::new()));
    let warm_calls = Arc::new(AtomicUsize::new(0));

    let backend = Arc::new(TestPipelineBackend {
        streaming: TrackedStreamingFactory::new(),
        gpu: Arc::clone(&gpu),
        second_pass: Some(RecordingSecondPass {
            gpu: Arc::clone(&gpu),
            seen_live_stream_hints: Arc::clone(&seen_hints),
            output: Mutex::new(Ok(
                "我想用 Rust 写一个类似 Typeless 的本地 ASR 工具，响应速度要在一秒以内。"
                    .to_string(),
            )),
        }),
        revision: Some(RecordingRevision {
            gpu: Arc::clone(&gpu),
            warm_calls: Arc::clone(&warm_calls),
            seen_inputs: Arc::clone(&seen_rev_inputs),
            seen_shift_enter: Arc::clone(&seen_shift_enter),
            output: Mutex::new(Ok(RevisionOutput::Text(
                "我想用 rust 写一个类似 typeless 的本地 asr 工具，响应速度要在一秒以内。"
                    .to_string(),
            ))),
        }),
        warnings: Vec::new(),
    });

    let live_stream_text = "我想用 REST写一个类似 TYPLACE的本地 ASR工具响应速度要在一秒以内";
    backend.streaming.inner.enqueue_update(StreamingUpdate {
        live_stream_delta: live_stream_text.to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.15; 3200],
            live_stream_text: live_stream_text.to_string(),
        }),
        audio_level: 0.6,
        ..StreamingUpdate::default()
    });

    let host = Arc::new(FakeDesktopHost::new());
    let config = AppConfig {
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start");

    host.push_audio_frame(vec![0.15; 1600]);
    controller.pump_audio().expect("pump full 3-stage segment");

    let expected = "我想用 Rust 写一个类似 Typeless 的本地 ASR 工具，响应速度要在一秒以内。";
    let expected_diff = plan_minimal_diff(live_stream_text, expected);

    let input = host.input_box_snapshot();
    assert_eq!(input.text(), expected);
    assert_eq!(input.raw_enter_count(), 0);
    assert_eq!(input.backspace_count(), expected_diff.backspaces);
    assert_eq!(
        *seen_hints.lock().unwrap(),
        vec![Some(live_stream_text.to_string())],
        "Stage-2 SecondPassAsr must receive Stage-1 Live Stream text as live_stream_hint"
    );
    assert_eq!(
        *seen_rev_inputs.lock().unwrap(),
        vec!["我想用 Rust 写一个类似 Typeless 的本地 ASR 工具，响应速度要在一秒以内。".to_string()]
    );
    assert_eq!(*seen_shift_enter.lock().unwrap(), vec![false]);
}

#[test]
fn tiered_idle_unload_reclaims_gpu_and_trigger_hotkey_hot_reloads_in_parallel_with_live_stream() {
    let gpu = Arc::new(GatedGpuLifecycle::new(true, 2_048_000_000));
    let seen_hints = Arc::new(Mutex::new(Vec::new()));
    let seen_rev_inputs = Arc::new(Mutex::new(Vec::new()));
    let warm_calls = Arc::new(AtomicUsize::new(0));

    let backend = Arc::new(TestPipelineBackend {
        streaming: TrackedStreamingFactory::new(),
        gpu: Arc::clone(&gpu),
        second_pass: Some(RecordingSecondPass {
            gpu: Arc::clone(&gpu),
            seen_live_stream_hints: Arc::clone(&seen_hints),
            output: Mutex::new(Ok(
                "把这个按钮改成蓝色，点击弹出一个确认框。不对，改成绿色吧。".to_string(),
            )),
        }),
        revision: Some(RecordingRevision {
            gpu: Arc::clone(&gpu),
            warm_calls: Arc::clone(&warm_calls),
            seen_inputs: Arc::clone(&seen_rev_inputs),
            seen_shift_enter: Arc::new(Mutex::new(Vec::new())),
            output: Mutex::new(Ok(RevisionOutput::Text(
                "把这个按钮改成绿色，点击弹出一个确认框。".to_string(),
            ))),
        }),
        warnings: Vec::new(),
    });

    backend.streaming.inner.enqueue_update(StreamingUpdate {
        live_stream_delta: "把这个按钮改成蓝色".to_string(),
        completed_segment: None,
        audio_level: 0.5,
        ..StreamingUpdate::default()
    });
    backend.streaming.inner.enqueue_update(StreamingUpdate {
        live_stream_delta: "，点击弹出一个确认框，不对，改成绿色吧".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.2; 3200],
            live_stream_text: "把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧".to_string(),
        }),
        audio_level: 0.0,
        ..StreamingUpdate::default()
    });

    let host = Arc::new(FakeDesktopHost::new());
    let config = AppConfig {
        typing_pace_ms: 0,
        memory_mode: MemoryMode::TieredIdleUnload,
        gpu_idle_unload_secs: 300,
        ..AppConfig::default()
    };
    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init");

    // 1. Before 5-minute idle timeout: GPU and Stage-1 remain loaded.
    let before_timeout = Instant::now() + Duration::from_secs(299);
    assert!(!controller
        .poll_idle_lifecycle(before_timeout)
        .expect("poll before timeout"));
    assert!(backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 2_048_000_000);
    assert!(backend.is_streaming_asr_loaded());

    // 2. Past 5-minute idle timeout: GPU unloads to 0 B VRAM while Stage-1 stays warm.
    let after_timeout = Instant::now() + Duration::from_secs(301);
    assert!(controller
        .poll_idle_lifecycle(after_timeout)
        .expect("poll after timeout"));
    assert!(!backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
    assert_eq!(gpu.unload_calls(), 1);
    assert!(
        backend.is_streaming_asr_loaded(),
        "TieredIdleUnload must keep Stage-1 streaming ASR warm"
    );

    // 3. Arm load gate so GPU reload stays in-flight when Trigger Hotkey is pressed.
    gpu.set_hold_load(true);
    let t_press = Instant::now();
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 1000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 1030);
    controller.drain_events(&host).expect("start session non-blocking");
    assert!(
        t_press.elapsed() < Duration::from_millis(200),
        "Trigger Hotkey must start Live Stream immediately without blocking on GPU reload"
    );
    assert_eq!(controller.phase(), SessionPhase::Listening);
    assert!(
        gpu.wait_until_load_entered(Duration::from_secs(2)),
        "background GPU hot-reload must begin immediately on Trigger Hotkey"
    );
    assert!(
        !backend.gpu_lifecycle().is_loaded(),
        "GPU should still be loading in parallel"
    );

    // 4. Live Stream types immediately while GPU is still loading in parallel!
    host.push_audio_frame(vec![0.2; 1600]);
    controller.pump_audio().expect("live stream while gpu reloads");
    assert_eq!(host.input_box_snapshot().text(), "把这个按钮改成蓝色");
    assert!(!backend.gpu_lifecycle().is_loaded());

    // 5. Segment finishes while GPU hot-reload is still in-flight: release gate shortly after
    //    so controller cleanly awaits the in-flight reload without deadlocking or duplicating loads.
    let gate = gpu.gate_clone();
    let releaser = thread::spawn(move || {
        thread::sleep(Duration::from_millis(40));
        let (lock, cvar) = &*gate;
        let mut st = lock.lock().unwrap();
        st.hold_load = false;
        cvar.notify_all();
    });

    host.push_audio_frame(vec![0.0; 1600]);
    controller
        .pump_audio()
        .expect("segment awaits in-flight reload and revises");
    releaser.join().unwrap();

    assert!(backend.gpu_lifecycle().is_loaded());
    assert_eq!(gpu.load_calls(), 1, "must NOT duplicate GPU loads");
    assert!(
        warm_calls.load(Ordering::Acquire) >= 1,
        "background reload should warm pinned system prompt KV cache"
    );
    assert_eq!(
        host.input_box_snapshot().text(),
        "把这个按钮改成绿色，点击弹出一个确认框。"
    );
}

#[test]
fn memory_modes_always_resident_never_unloads_and_full_unload_reclaims_and_reloads_both() {
    // Part A: AlwaysResident keeps GPU and Stage-1 resident indefinitely.
    {
        let gpu = Arc::new(GatedGpuLifecycle::new(false, 2_000_000_000));
        let backend = Arc::new(TestPipelineBackend {
            streaming: TrackedStreamingFactory::new(),
            gpu: Arc::clone(&gpu),
            second_pass: None,
            revision: Some(RecordingRevision {
                gpu: Arc::clone(&gpu),
                warm_calls: Arc::new(AtomicUsize::new(0)),
                seen_inputs: Arc::new(Mutex::new(Vec::new())),
                seen_shift_enter: Arc::new(Mutex::new(Vec::new())),
                output: Mutex::new(Ok(RevisionOutput::Text("ok".to_string()))),
            }),
            warnings: Vec::new(),
        });
        let host = Arc::new(FakeDesktopHost::new());
        let config = AppConfig {
            memory_mode: MemoryMode::AlwaysResident,
            gpu_idle_unload_secs: 1,
            ..AppConfig::default()
        };
        let mut controller =
            DictationController::new(config, host, backend.clone()).expect("init always resident");
        // Wait briefly for startup background preload to complete.
        let deadline = Instant::now() + Duration::from_secs(2);
        while !backend.gpu_lifecycle().is_loaded() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            backend.gpu_lifecycle().is_loaded(),
            "AlwaysResident should keep GPU loaded"
        );

        let far_future = Instant::now() + Duration::from_secs(3600);
        assert!(!controller
            .poll_idle_lifecycle(far_future)
            .expect("poll always resident"));
        assert!(backend.gpu_lifecycle().is_loaded());
        assert!(backend.is_streaming_asr_loaded());
        assert_eq!(gpu.unload_calls(), 0);
    }

    // Part B: FullUnload unloads BOTH GPU and Stage-1 streaming ASR after idle timeout and
    // reloads both cleanly on the next Trigger Hotkey.
    {
        let gpu = Arc::new(GatedGpuLifecycle::new(true, 2_000_000_000));
        let backend = Arc::new(TestPipelineBackend {
            streaming: TrackedStreamingFactory::new(),
            gpu: Arc::clone(&gpu),
            second_pass: None,
            revision: Some(RecordingRevision {
                gpu: Arc::clone(&gpu),
                warm_calls: Arc::new(AtomicUsize::new(0)),
                seen_inputs: Arc::new(Mutex::new(Vec::new())),
                seen_shift_enter: Arc::new(Mutex::new(Vec::new())),
                output: Mutex::new(Ok(RevisionOutput::Text("重新加载成功。".to_string()))),
            }),
            warnings: Vec::new(),
        });
        backend.streaming.inner.enqueue_update(StreamingUpdate {
            live_stream_delta: "重新加载成功".to_string(),
            completed_segment: Some(Segment {
                index: 0,
                audio_pcm_16k: vec![0.1; 1600],
                live_stream_text: "重新加载成功".to_string(),
            }),
            audio_level: 0.4,
            ..StreamingUpdate::default()
        });

        let host = Arc::new(FakeDesktopHost::new());
        let config = AppConfig {
            typing_pace_ms: 0,
            memory_mode: MemoryMode::FullUnload,
            gpu_idle_unload_secs: 60,
            ..AppConfig::default()
        };
        let mut controller =
            DictationController::new(config, host.clone(), backend.clone()).expect("init full");

        let after_timeout = Instant::now() + Duration::from_secs(61);
        assert!(controller
            .poll_idle_lifecycle(after_timeout)
            .expect("full unload"));
        assert!(!backend.gpu_lifecycle().is_loaded());
        assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
        assert!(
            !backend.is_streaming_asr_loaded(),
            "FullUnload must also unload Stage-1 streaming ASR"
        );

        // Next Trigger Hotkey reloads both Stage-1 and GPU cleanly.
        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("restart after full unload");
        assert!(backend.is_streaming_asr_loaded());

        host.push_audio_frame(vec![0.1; 1600]);
        controller.pump_audio().expect("pump after full reload");
        assert!(backend.gpu_lifecycle().is_loaded());
        assert_eq!(host.input_box_snapshot().text(), "重新加载成功。");
    }
}

#[test]
fn esc_during_hot_reload_and_mid_revision_safety_guard_abort_never_duplicate_or_leak_gpu_state() {
    let gpu = Arc::new(GatedGpuLifecycle::new(false, 2_000_000_000));
    let backend = Arc::new(TestPipelineBackend {
        streaming: TrackedStreamingFactory::new(),
        gpu: Arc::clone(&gpu),
        second_pass: None,
        revision: Some(RecordingRevision {
            gpu: Arc::clone(&gpu),
            warm_calls: Arc::new(AtomicUsize::new(0)),
            seen_inputs: Arc::new(Mutex::new(Vec::new())),
            seen_shift_enter: Arc::new(Mutex::new(Vec::new())),
            output: Mutex::new(Ok(RevisionOutput::Text(
                "把这个按钮改成绿色，点击弹出一个确认框。".to_string(),
            ))),
        }),
        warnings: Vec::new(),
    });
    backend.streaming.inner.enqueue_update(StreamingUpdate {
        live_stream_delta: "把这个按钮改成蓝色，点击弹出一个确认框".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 1600],
            live_stream_text: "把这个按钮改成蓝色，点击弹出一个确认框".to_string(),
        }),
        audio_level: 0.4,
        ..StreamingUpdate::default()
    });

    let host = Arc::new(FakeDesktopHost::new());
    let config = AppConfig {
        typing_pace_ms: 0,
        memory_mode: MemoryMode::TieredIdleUnload,
        ..AppConfig::default()
    };
    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init");

    // 1. Start session while GPU reload is held -> immediately Esc cancel -> immediately restart:
    //    must not deadlock AND must reuse the single in-flight reload (zero duplicate loads).
    gpu.set_hold_load(true);
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start 1");
    assert!(gpu.wait_until_load_entered(Duration::from_secs(2)));

    host.press_physical_key(VK_ESCAPE_CODE, 50);
    host.release_physical_key(VK_ESCAPE_CODE, 70);
    controller.drain_events(&host).expect("esc cancel during reload");
    assert_eq!(controller.phase(), SessionPhase::Idle);

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 120);
    controller.drain_events(&host).expect("start 2 reuses in-flight reload");
    assert_eq!(gpu.load_calls(), 1, "restarting during reload must not spawn duplicate load");

    // 2. Release reload and trip Safety Guard mid-Backspace during Revision -> clean abort.
    gpu.set_hold_load(false);
    host.schedule_mid_backspace_safety_guard(2, SafetyGuardEvent::PhysicalKeyPressed, Some("!"));
    host.push_audio_frame(vec![0.1; 1600]);
    controller.pump_audio().expect("mid-revision safety guard abort");
    assert!(controller.active_session().unwrap().safety_guard_tripped);
    assert_eq!(host.input_box_snapshot().backspace_count(), 2);

    // Stop session cleanly, then verify next session works cleanly on the same GPU state.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 300);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 320);
    controller.drain_events(&host).expect("stop after safety guard");

    // Start Session 3 -> fresh clean Revision succeeds!
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 500);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 520);
    controller.drain_events(&host).expect("start 3");
    host.push_audio_frame(vec![0.1; 1600]);
    controller.pump_audio().expect("session 3 succeeds cleanly");
    assert!(!controller.active_session().unwrap().safety_guard_tripped);
    assert!(host
        .input_box_snapshot()
        .text()
        .ends_with("把这个按钮改成绿色，点击弹出一个确认框。"));

    // Quit unloads GPU cleanly to 0 B VRAM.
    host.push_host_event(HostEvent::TrayQuitRequested);
    controller.drain_events(&host).expect("quit");
    assert!(!backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
}

#[test]
fn graceful_fallback_keeps_live_stream_working_and_notifies_tray_on_missing_or_failing_models() {
    // Part A: Startup warnings + GPU load failure degrade gracefully to Live Stream + tray notice.
    {
        let gpu = Arc::new(GatedGpuLifecycle::new(false, 0));
        gpu.set_fail_next_load(Some(InferenceError::ModelMissing(
            "Qwen3-1.7B-Q4_K_M.gguf not found (check models.revision_model in config.toml)"
                .to_string(),
        )));

        let backend = Arc::new(TestPipelineBackend {
            streaming: TrackedStreamingFactory::new(),
            gpu: Arc::clone(&gpu),
            second_pass: Some(RecordingSecondPass {
                gpu: Arc::clone(&gpu),
                seen_live_stream_hints: Arc::new(Mutex::new(Vec::new())),
                output: Mutex::new(Ok("unused".to_string())),
            }),
            revision: Some(RecordingRevision {
                gpu: Arc::clone(&gpu),
                warm_calls: Arc::new(AtomicUsize::new(0)),
                seen_inputs: Arc::new(Mutex::new(Vec::new())),
                seen_shift_enter: Arc::new(Mutex::new(Vec::new())),
                output: Mutex::new(Ok(RevisionOutput::Text("unused".to_string()))),
            }),
            warnings: vec![
                "Second-pass ASR model missing; check config.toml. Live Stream remains active."
                    .to_string(),
            ],
        });
        backend.streaming.inner.enqueue_update(StreamingUpdate {
            live_stream_delta: "仅流式降级输出".to_string(),
            completed_segment: Some(Segment {
                index: 0,
                audio_pcm_16k: vec![0.1; 1600],
                live_stream_text: "仅流式降级输出".to_string(),
            }),
            audio_level: 0.4,
            ..StreamingUpdate::default()
        });

        let host = Arc::new(FakeDesktopHost::new());
        let config = AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        };
        let mut controller =
            DictationController::new(config, host.clone(), backend).expect("init");

        // Startup warning delivered immediately via DesktopHost::notify_tray.
        assert!(
            host.notifications()
                .iter()
                .any(|(_, body)| body.contains("config.toml")),
            "startup warning should notify tray pointing to config.toml"
        );

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("start");

        host.push_audio_frame(vec![0.1; 1600]);
        controller
            .pump_audio()
            .expect("GPU failure must degrade gracefully to Live Stream");

        // Live Stream output preserved, controller stays healthy, tray notified about GPU failure.
        assert_eq!(host.input_box_snapshot().text(), "仅流式降级输出");
        assert_eq!(controller.phase(), SessionPhase::Listening);
        assert!(
            host.notifications()
                .iter()
                .any(|(_, body)| body.contains("Qwen3-1.7B") || body.contains("config.toml")),
            "GPU load failure must emit helpful tray notification: {:?}",
            host.notifications()
        );

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 200);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 220);
        controller.drain_events(&host).expect("stop cleanly");
        assert_eq!(controller.phase(), SessionPhase::Idle);
        assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
    }

    // Part B: Missing Streaming Zipformer notifies tray clearly without crashing.
    {
        let gpu = Arc::new(GatedGpuLifecycle::new(false, 0));
        let streaming = TrackedStreamingFactory::new();
        *streaming.missing_error.lock().unwrap() = Some(
            "Streaming Zipformer directory not found (check models.streaming_zipformer_dir in config.toml)"
                .to_string(),
        );
        let backend = Arc::new(TestPipelineBackend {
            streaming,
            gpu,
            second_pass: None,
            revision: None,
            warnings: Vec::new(),
        });

        let host = Arc::new(FakeDesktopHost::new());
        let mut controller =
            DictationController::new(AppConfig::default(), host.clone(), backend).expect("init");

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        let res = controller.drain_events(&host);
        assert!(res.is_err(), "missing streaming model should return error");
        assert_eq!(controller.phase(), SessionPhase::Idle);
        assert!(
            host.notifications()
                .iter()
                .any(|(_, body)| body.contains("config.toml") && body.contains("Zipformer")),
            "missing streaming ASR must emit tray notification pointing to config.toml: {:?}",
            host.notifications()
        );
    }
}
