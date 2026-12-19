use flowasr_app::LocalPipelineBackend;
use flowasr_core::config::{AppConfig, ModelPathsConfig};
use flowasr_core::domain::{
    HostEvent, MemoryMode, SafetyGuardEvent, SessionPhase, TriggerKey,
};
use flowasr_core::session::DictationController;
use flowasr_core::testing::FakeDesktopHost;
use flowasr_core::traits::InferenceBackend;
use flowasr_vulkan::audio_mel::load_wav_pcm_16k;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn bench_root() -> PathBuf {
    std::env::var_os("FLOWASR_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("flowasr-bench"))
}

fn real_model_paths() -> ModelPathsConfig {
    let root = bench_root();
    ModelPathsConfig {
        streaming_zipformer_dir: std::env::var("FLOWASR_ZIPFORMER_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                root.join("models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20")
            }),
        second_pass_asr_model: std::env::var("FLOWASR_QWEN3_ASR_GGUF")
            .map(PathBuf::from)
            .unwrap_or_else(|_| root.join("models/qwen3-asr-0.6b-q4_k.gguf")),
        second_pass_asr_1_7b_model: std::env::var("FLOWASR_QWEN3_ASR_1_7B_GGUF")
            .map(PathBuf::from)
            .unwrap_or_else(|_| root.join("models/qwen3-asr-1.7b-q4_k.gguf")),
        revision_model: std::env::var("FLOWASR_QWEN3_1_7B_GGUF")
            .map(PathBuf::from)
            .unwrap_or_else(|_| root.join("models/Qwen3-1.7B-Q4_K_M.gguf")),
    }
}

fn wav_test_fix() -> PathBuf {
    bench_root().join("asr-test/test_fix.wav")
}

fn wav_test_tech() -> PathBuf {
    bench_root().join("asr-test/test_tech.wav")
}

fn wav_zh() -> PathBuf {
    bench_root().join(
        "asr-test/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/test_wavs/zh.wav",
    )
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU, Streaming Zipformer, Qwen3-ASR-0.6B, Qwen3-1.7B, and benchmark WAVs"]
fn radeon_780m_full_pipeline_test_fix_and_test_tech_under_1s() {
    let config = AppConfig {
        typing_pace_ms: 6,
        memory_mode: MemoryMode::TieredIdleUnload,
        models: real_model_paths(),
        ..AppConfig::default()
    };

    let t_backend = Instant::now();
    let backend = Arc::new(LocalPipelineBackend::from_config(&config, None));
    assert!(
        backend.startup_warnings().is_empty(),
        "unexpected startup warnings: {:?}",
        backend.startup_warnings()
    );
    assert!(backend.is_streaming_asr_loaded());
    assert!(backend.second_pass_asr().is_some());
    assert!(backend.revision_engine().is_some());

    // Load both GPU models co-resident on the shared VulkanContext and warm GPU shader caches.
    backend
        .gpu_lifecycle()
        .load()
        .expect("load co-resident Qwen3-ASR-0.6B + Qwen3-1.7B on Radeon 780M");
    let tel = backend.gpu_telemetry();
    let total_vram = backend.gpu_lifecycle().estimated_vram_bytes();
    println!(
        "[Setup] Stage1+2+3 ready in {:.1}ms | Heap0 VRAM: 1.7B={:.1} MiB + ASR-0.6B={:.1} MiB = {:.1} MiB / {:.1} MiB ({:.1}%)",
        t_backend.elapsed().as_secs_f64() * 1000.0,
        tel.revision_vram_bytes as f64 / (1024.0 * 1024.0),
        tel.asr_vram_bytes as f64 / (1024.0 * 1024.0),
        total_vram as f64 / (1024.0 * 1024.0),
        tel.device_local_heap_bytes as f64 / (1024.0 * 1024.0),
        (total_vram as f64 / tel.device_local_heap_bytes as f64) * 100.0,
    );
    assert!(total_vram > 1_500_000_000);
    assert!(
        total_vram < tel.device_local_heap_bytes,
        "co-resident VRAM ({total_vram}) must stay within Radeon 780M 3.75 GiB Heap 0 ({})",
        tel.device_local_heap_bytes
    );

    // One short warm-up inference so AMD shader caches & GPU clocks are at warm steady state.
    let zh_pcm = load_wav_pcm_16k(wav_zh()).expect("load zh.wav");
    let _ = backend
        .second_pass_asr()
        .unwrap()
        .transcribe_segment(&zh_pcm, &config.personal_vocabulary, None)
        .expect("warmup ASR");
    let _ = backend
        .revision_engine()
        .unwrap()
        .revise(
            "今天天气不错我们去散步吧",
            &config.personal_vocabulary,
            config.shift_enter_newlines,
        )
        .expect("warmup Revision");

    // ------------------------------------------------------------------------
    // Clip 1: test_fix.wav — cross-clause Self-Correction E2E
    // ------------------------------------------------------------------------
    {
        let fix_pcm = load_wav_pcm_16k(wav_test_fix()).expect("load test_fix.wav");
        let host = Arc::new(FakeDesktopHost::new());
        let mut controller =
            DictationController::new(config.clone(), host.clone(), backend.clone())
                .expect("init controller for test_fix");

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("start test_fix");
        assert_eq!(controller.phase(), SessionPhase::Listening);

        let mut incremental_steps = 0usize;
        let mut prev_len = 0usize;
        for frame in fix_pcm.chunks(640) {
            host.push_audio_frame(frame.to_vec());
            controller.pump_audio().expect("pump test_fix");
            let cur_len = host.input_box_snapshot().text().len();
            if cur_len > prev_len {
                incremental_steps += 1;
                prev_len = cur_len;
            }
        }
        let live_before_stop = host.input_box_snapshot().text().to_string();
        assert!(
            incremental_steps >= 3 && !live_before_stop.is_empty(),
            "Live Stream must type incrementally during speech (steps={incremental_steps}, live={live_before_stop:?})"
        );
        let keystrokes_before_stop = host.input_box_snapshot().keystrokes().len();

        // Stop hotkey -> Stage-1 flush + Stage-2 Qwen3-ASR-0.6B + Stage-3 Qwen3-1.7B + minimal-diff Backspace!
        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 9030);
        let t_post_speech = Instant::now();
        controller.drain_events(&host).expect("stop & revise test_fix");
        let post_speech_ms = t_post_speech.elapsed().as_secs_f64() * 1000.0;

        let snap = host.input_box_snapshot();
        let diff_keystrokes = snap.keystrokes().len().saturating_sub(keystrokes_before_stop);
        let projected_pace_ms = (diff_keystrokes as f64) * (config.typing_pace_ms as f64);
        let projected_total_ms = post_speech_ms + projected_pace_ms;
        let tel_fix = backend.gpu_telemetry();
        let asr_t = tel_fix.last_asr_timings.as_ref().expect("ASR timings");
        let rev_t = tel_fix
            .last_revision_timings
            .as_ref()
            .expect("Revision timings");
        let stage1_flush_and_diff_ms = (post_speech_ms - asr_t.total_ms - rev_t.total_ms).max(0.0);

        println!(
            "[E2E test_fix.wav]\n  live_before_stop = {:?}\n  final_input_box  = {:?}\n  Stage-1 flush+diff = {:.1}ms | Stage-2 ASR = {:.1}ms (mel={:.1}, enc={:.1}, pre={:.1}, dec={:.1}) | Stage-3 Revision = {:.1}ms (sys={:.1}, dyn={:.1}, dec={:.1}, spec={}/{}) | diff_keys={} (backspaces={}) | post_speech_wall = {:.1}ms (with 6ms/key pace = {:.1}ms)",
            live_before_stop,
            snap.text(),
            stage1_flush_and_diff_ms,
            asr_t.total_ms,
            asr_t.mel_ms,
            asr_t.audio_encoder_ms,
            asr_t.prefill_ms,
            asr_t.decode_ms,
            rev_t.total_ms,
            rev_t.system_prefill_ms,
            rev_t.prefill_ms,
            rev_t.decode_ms,
            rev_t.speculative.accepted_tokens,
            rev_t.speculative.drafted_tokens,
            diff_keystrokes,
            snap.backspace_count(),
            post_speech_ms,
            projected_total_ms,
        );

        assert_eq!(snap.text(), "把这个按钮改成绿色，点击弹出一个确认框。");
        assert_eq!(snap.raw_enter_count(), 0);
        assert_eq!(controller.phase(), SessionPhase::Idle);
        assert!(
            asr_t.total_ms < 300.0,
            "Stage-2 ASR on test_fix.wav ({:.1}ms) must stay < 300 ms",
            asr_t.total_ms
        );
        assert!(
            post_speech_ms < 1000.0,
            "test_fix.wav post-speech wall latency ({:.1}ms) exceeded < 1000 ms gate!",
            post_speech_ms
        );
        assert!(
            projected_total_ms < 1000.0,
            "test_fix.wav projected 6ms-paced post-speech latency ({:.1}ms) exceeded < 1000 ms gate!",
            projected_total_ms
        );
    }

    // ------------------------------------------------------------------------
    // Clip 2: test_tech.wav — Chinese-English Personal Vocabulary E2E
    // ------------------------------------------------------------------------
    {
        let tech_pcm = load_wav_pcm_16k(wav_test_tech()).expect("load test_tech.wav");
        let host = Arc::new(FakeDesktopHost::new());
        let mut controller =
            DictationController::new(config.clone(), host.clone(), backend.clone())
                .expect("init controller for test_tech");

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("start test_tech");

        let mut incremental_steps = 0usize;
        let mut prev_len = 0usize;
        let mut live_during_speech = String::new();
        let mut pause_segment_wall_ms: Option<f64> = None;
        let mut pause_segment_diff_keys: usize = 0;

        for frame in tech_pcm.chunks(640) {
            let segs_before = controller.completed_segments().len();
            let keys_before = host.input_box_snapshot().keystrokes().len();
            host.push_audio_frame(frame.to_vec());
            let t_frame = Instant::now();
            controller.pump_audio().expect("pump test_tech");
            let frame_ms = t_frame.elapsed().as_secs_f64() * 1000.0;

            let segs_after = controller.completed_segments().len();
            if segs_after > segs_before {
                pause_segment_wall_ms = Some(frame_ms);
                pause_segment_diff_keys = host
                    .input_box_snapshot()
                    .keystrokes()
                    .len()
                    .saturating_sub(keys_before);
            } else {
                let text_now = host.input_box_snapshot().text().to_string();
                if text_now.len() > prev_len {
                    incremental_steps += 1;
                    prev_len = text_now.len();
                    live_during_speech = text_now;
                }
            }
        }
        assert!(
            incremental_steps >= 3 && !live_during_speech.is_empty(),
            "Live Stream must type incrementally during test_tech speech (steps={incremental_steps}, live={live_during_speech:?})"
        );
        let keystrokes_before_stop = host.input_box_snapshot().keystrokes().len();

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 9030);
        let t_post_speech = Instant::now();
        controller
            .drain_events(&host)
            .expect("stop & revise test_tech");
        let stop_wall_ms = t_post_speech.elapsed().as_secs_f64() * 1000.0;

        let snap = host.input_box_snapshot();
        let (post_speech_ms, diff_keystrokes, trigger_kind) = match pause_segment_wall_ms {
            Some(seg_ms) => (seg_ms, pause_segment_diff_keys, "pause-Segment"),
            None => (
                stop_wall_ms,
                snap.keystrokes().len().saturating_sub(keystrokes_before_stop),
                "stop-hotkey",
            ),
        };
        let projected_pace_ms = (diff_keystrokes as f64) * (config.typing_pace_ms as f64);
        let projected_total_ms = post_speech_ms + projected_pace_ms;
        let tel_tech = backend.gpu_telemetry();
        let asr_t = tel_tech.last_asr_timings.as_ref().expect("ASR timings");
        let rev_t = tel_tech
            .last_revision_timings
            .as_ref()
            .expect("Revision timings");
        let stage1_flush_and_diff_ms = (post_speech_ms - asr_t.total_ms - rev_t.total_ms).max(0.0);

        println!(
            "[E2E test_tech.wav ({trigger_kind})]\n  live_during_speech = {:?}\n  final_input_box    = {:?}\n  Stage-1+diff = {:.1}ms | Stage-2 ASR = {:.1}ms (mel={:.1}, enc={:.1}, pre={:.1}, dec={:.1}) | Stage-3 Revision = {:.1}ms (sys={:.1}, dyn={:.1}, dec={:.1}, spec={}/{}) | diff_keys={} (backspaces={}) | post_speech_wall = {:.1}ms (with 6ms/key pace = {:.1}ms)",
            live_during_speech,
            snap.text(),
            stage1_flush_and_diff_ms,
            asr_t.total_ms,
            asr_t.mel_ms,
            asr_t.audio_encoder_ms,
            asr_t.prefill_ms,
            asr_t.decode_ms,
            rev_t.total_ms,
            rev_t.system_prefill_ms,
            rev_t.prefill_ms,
            rev_t.decode_ms,
            rev_t.speculative.accepted_tokens,
            rev_t.speculative.drafted_tokens,
            diff_keystrokes,
            snap.backspace_count(),
            post_speech_ms,
            projected_total_ms,
        );

        assert!(
            snap.text().contains("Rust")
                && snap.text().contains("Typeless")
                && snap.text().contains("ASR")
                && snap.text().contains("一秒以内"),
            "test_tech.wav must contain exact Rust, Typeless, ASR, got {:?}",
            snap.text()
        );
        assert_eq!(snap.raw_enter_count(), 0);
        assert_eq!(controller.phase(), SessionPhase::Idle);
        assert!(
            asr_t.total_ms < 300.0,
            "Stage-2 ASR on test_tech.wav ({:.1}ms) must stay < 300 ms",
            asr_t.total_ms
        );
        assert!(
            post_speech_ms < 1000.0,
            "test_tech.wav post-speech wall latency ({:.1}ms) exceeded < 1000 ms gate!",
            post_speech_ms
        );
        assert!(
            projected_total_ms < 1000.0,
            "test_tech.wav projected 6ms-paced post-speech latency ({:.1}ms) exceeded < 1000 ms gate!",
            projected_total_ms
        );
    }

    backend.gpu_lifecycle().unload().expect("final GPU unload");
    assert!(!backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU, Streaming Zipformer, Qwen3-ASR-0.6B, Qwen3-1.7B, and benchmark WAVs"]
fn radeon_780m_idle_unload_parallel_hot_reload_and_safety_guard_abort_e2e() {
    let config = AppConfig {
        typing_pace_ms: 0,
        memory_mode: MemoryMode::TieredIdleUnload,
        gpu_idle_unload_secs: 300,
        models: real_model_paths(),
        ..AppConfig::default()
    };

    let backend = Arc::new(LocalPipelineBackend::from_config(&config, None));
    let host = Arc::new(FakeDesktopHost::new());
    let mut controller =
        DictationController::new(config.clone(), host.clone(), backend.clone()).expect("init");

    // 1. Load co-resident models, verify VRAM, then trigger idle unload -> 0 B VRAM.
    backend.gpu_lifecycle().load().expect("initial GPU load");
    let vram_loaded = backend.gpu_lifecycle().estimated_vram_bytes();
    assert!(vram_loaded > 1_500_000_000);
    assert!(backend.is_streaming_asr_loaded());

    assert!(controller
        .poll_idle_lifecycle(Instant::now() + Duration::from_secs(301))
        .expect("idle unload"));
    assert!(!backend.gpu_lifecycle().is_loaded());
    assert_eq!(
        backend.gpu_lifecycle().estimated_vram_bytes(),
        0,
        "idle unload must drop Heap 0 VRAM back to 0 B"
    );
    assert!(
        backend.is_streaming_asr_loaded(),
        "TieredIdleUnload must keep Streaming Zipformer warm after GPU idle unload"
    );

    // 2. Press Trigger Hotkey while GPU is unloaded -> non-blocking parallel background hot-reload!
    let fix_pcm = load_wav_pcm_16k(wav_test_fix()).expect("load test_fix.wav");
    let t_start = Instant::now();
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 130);
    controller
        .drain_events(&host)
        .expect("Trigger Hotkey starts immediately without waiting for GPU reload");
    let hotkey_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Hot-Reload] Trigger Hotkey start_session returned in {:.2}ms (GPU loaded={})",
        hotkey_ms,
        backend.gpu_lifecycle().is_loaded()
    );
    assert!(
        hotkey_ms < 250.0,
        "Trigger Hotkey must return non-blockingly while GPU hot-reloads in background (took {hotkey_ms:.1}ms)"
    );

    // Stream audio while GPU reloads in parallel -> Live Stream types immediately!
    for frame in fix_pcm.chunks(640) {
        host.push_audio_frame(frame.to_vec());
        controller.pump_audio().expect("pump live stream during reload");
    }
    assert!(
        !host.input_box_snapshot().text().is_empty(),
        "Live Stream must type during parallel GPU hot-reload"
    );

    // Stop hotkey awaits in-flight reload cleanly and applies full Revision!
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 9030);
    controller
        .drain_events(&host)
        .expect("stop awaits reload and revises");
    assert!(backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), vram_loaded);
    assert_eq!(
        host.input_box_snapshot().text(),
        "把这个按钮改成绿色，点击弹出一个确认框。"
    );

    // 3. Mid-Revision Safety Guard abort on real GPU pipeline -> zero crash, zero VRAM leak!
    let host2 = Arc::new(FakeDesktopHost::new());
    let mut controller2 =
        DictationController::new(config.clone(), host2.clone(), backend.clone()).expect("init 2");
    host2.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host2.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller2.drain_events(&host2).expect("start 2");
    for frame in fix_pcm.chunks(640) {
        host2.push_audio_frame(frame.to_vec());
        controller2.pump_audio().expect("pump 2");
    }
    host2.schedule_mid_backspace_safety_guard(3, SafetyGuardEvent::PhysicalKeyPressed, Some("USER"));
    host2.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
    host2.release_physical_key(TriggerKey::RightAlt.vk_code(), 9030);
    controller2
        .drain_events(&host2)
        .expect("mid-Revision Safety Guard abort must not crash");

    assert_eq!(host2.input_box_snapshot().backspace_count(), 3);
    assert!(host2.input_box_snapshot().text().ends_with("USER"));
    assert!(controller2
        .last_completed_session()
        .expect("session 2")
        .safety_guard_tripped);
    assert_eq!(
        backend.gpu_lifecycle().estimated_vram_bytes(),
        vram_loaded,
        "Safety Guard mid-Revision abort must not leak or corrupt GPU VRAM"
    );

    // 4. Subsequent Dictation Session succeeds cleanly on the same warm GPU models!
    let tech_pcm = load_wav_pcm_16k(wav_test_tech()).expect("load test_tech.wav");
    let host3 = Arc::new(FakeDesktopHost::new());
    let mut controller3 =
        DictationController::new(config, host3.clone(), backend.clone()).expect("init 3");
    host3.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host3.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller3.drain_events(&host3).expect("start 3");
    for frame in tech_pcm.chunks(640) {
        host3.push_audio_frame(frame.to_vec());
        controller3.pump_audio().expect("pump 3");
    }
    host3.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
    host3.release_physical_key(TriggerKey::RightAlt.vk_code(), 9030);
    controller3
        .drain_events(&host3)
        .expect("next session after Safety Guard must succeed cleanly");
    assert!(
        host3.input_box_snapshot().text().contains("Rust")
            && host3.input_box_snapshot().text().contains("Typeless")
            && host3.input_box_snapshot().text().contains("ASR"),
        "post-Safety-Guard session got unexpected text: {:?}",
        host3.input_box_snapshot().text()
    );

    // 5. Quit cleanly releases all VRAM back to 0 B.
    host3.push_host_event(HostEvent::TrayQuitRequested);
    controller3.drain_events(&host3).expect("quit");
    assert!(!backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
}

#[test]
#[ignore = "requires local Streaming Zipformer model and test_fix.wav"]
fn real_zipformer_gracefully_continues_live_stream_when_gpu_models_are_missing() {
    let paths = real_model_paths();
    let config = AppConfig {
        typing_pace_ms: 0,
        models: ModelPathsConfig {
            streaming_zipformer_dir: paths.streaming_zipformer_dir,
            second_pass_asr_model: PathBuf::from("/nonexistent/qwen3-asr-0.6b-q4_k.gguf"),
            second_pass_asr_1_7b_model: PathBuf::from("/nonexistent/qwen3-asr-1.7b-q4_k.gguf"),
            revision_model: PathBuf::from("/nonexistent/Qwen3-1.7B-Q4_K_M.gguf"),
        },
        ..AppConfig::default()
    };

    let backend = Arc::new(LocalPipelineBackend::from_config(&config, None));
    assert!(backend.is_streaming_asr_loaded());
    assert!(backend.second_pass_asr().is_none());
    assert!(backend.revision_engine().is_none());

    let host = Arc::new(FakeDesktopHost::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init degraded");
    assert!(
        host.notifications()
            .iter()
            .any(|(_, b)| b.contains("config.toml") && b.contains("Live Stream")),
        "missing GPU models must notify tray: {:?}",
        host.notifications()
    );

    let fix_pcm = load_wav_pcm_16k(wav_test_fix()).expect("load test_fix.wav");
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start degraded");

    for frame in fix_pcm.chunks(640) {
        host.push_audio_frame(frame.to_vec());
        controller.pump_audio().expect("pump degraded");
    }

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 9030);
    controller.drain_events(&host).expect("stop degraded");

    let text = host.input_box_snapshot().text().to_string();
    println!("[Degraded Live Stream only] text={text:?}");
    assert!(
        text.contains("把这个按钮改成蓝色") && text.contains("改成绿色吧"),
        "Stage-1 Live Stream must keep working when GPU models are missing: {text:?}"
    );
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
}
