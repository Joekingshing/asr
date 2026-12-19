use flowasr_app::{ChunkAsrStepRunner, Qwen3ChunkStreamingAsr};
use flowasr_asr_stream::VadConfig;
use flowasr_core::config::AppConfig;
use flowasr_core::domain::{
    HostEvent, PersonalVocabulary, RevisionOutput, StreamingMode, StreamingUpdate, TriggerKey,
};
use flowasr_core::session::DictationController;
use flowasr_core::testing::{FakeDesktopHost, FakeGpuLifecycle, ScriptedStreamingFactory};
use flowasr_core::traits::{
    GpuLifecycle, InferenceBackend, InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr,
    StreamingAsrFactory,
};
use flowasr_vulkan::{compute_rollback_prefix, Qwen3ChunkStreamConfig, Qwen3ChunkStreamState};
use flowasr_win32::tray::{
    tray_menu_items_with_mode, TrayMenuItem, ID_MENU_MODE_QWEN3_CHUNK, ID_MENU_MODE_REALTIME,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[test]
fn compute_rollback_prefix_respects_cold_start_and_token_rollback_window() {
    let cfg = Qwen3ChunkStreamConfig {
        unfixed_chunk_num: 2,
        unfixed_token_num: 3,
    };

    let mut state = Qwen3ChunkStreamState {
        chunk_id: 0,
        language: "Chinese".to_string(),
        text_tokens: vec![10, 11, 12, 13, 14],
        text: "你好世界啊".to_string(),
    };
    assert_eq!(compute_rollback_prefix(&state, cfg, None), (None, &[][..], &[][..]));

    state.chunk_id = 1;
    assert_eq!(compute_rollback_prefix(&state, cfg, None), (None, &[][..], &[][..]));

    state.chunk_id = 2;
    assert_eq!(
        compute_rollback_prefix(&state, cfg, None),
        (Some("Chinese"), &[10, 11][..], &[12, 13, 14][..])
    );

    // Short transcript (<= unfixed_token_num) locks language with empty prefix and keeps full tail.
    state.text_tokens = vec![10, 11];
    assert_eq!(
        compute_rollback_prefix(&state, cfg, None),
        (Some("Chinese"), &[][..], &[10, 11][..])
    );
}

struct FakeChunkRunner {
    steps: Mutex<Vec<(String, Vec<u32>)>>,
    call_count: AtomicUsize,
}

impl FakeChunkRunner {
    fn new(steps: Vec<(&str, Vec<u32>)>) -> Self {
        Self {
            steps: Mutex::new(
                steps
                    .into_iter()
                    .map(|(t, ids)| (t.to_string(), ids))
                    .collect(),
            ),
            call_count: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.call_count.load(Ordering::Acquire)
    }
}

impl ChunkAsrStepRunner for FakeChunkRunner {
    fn transcribe_chunk_step(
        &self,
        _pcm_16k: &[f32],
        _vocab: &PersonalVocabulary,
        state: &mut Qwen3ChunkStreamState,
        _stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<String, InferenceError> {
        let idx = self.call_count.fetch_add(1, Ordering::AcqRel);
        let guard = self.steps.lock().unwrap();
        let (text, tokens) = guard
            .get(idx)
            .or_else(|| guard.last())
            .cloned()
            .unwrap_or_default();
        state.language = "Chinese".to_string();
        state.text_tokens = tokens;
        state.text = text.clone();
        state.chunk_id += 1;
        Ok(text)
    }
}

struct CountingSecondPass(Arc<AtomicUsize>);
impl SecondPassAsr for CountingSecondPass {
    fn transcribe_segment(
        &self,
        _pcm_16k: &[f32],
        _vocab: &PersonalVocabulary,
        _hint: Option<&str>,
    ) -> Result<String, InferenceError> {
        self.0.fetch_add(1, Ordering::AcqRel);
        Ok("STAGE2_SHOULD_RUN_ONLY_IN_REALTIME".to_string())
    }
}

struct CountingRevision(Arc<AtomicUsize>);
impl RevisionEngine for CountingRevision {
    fn warm_system_prompt(
        &self,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        Ok(())
    }

    fn revise(
        &self,
        raw_transcript: &str,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError> {
        self.0.fetch_add(1, Ordering::AcqRel);
        Ok(RevisionOutput::Text(format!("{raw_transcript} [REVISED]")))
    }
}

struct DualModeTestBackend {
    realtime: ScriptedStreamingFactory,
    chunk_runner: Arc<FakeChunkRunner>,
    second_pass: CountingSecondPass,
    revision: CountingRevision,
    gpu: FakeGpuLifecycle,
    preload_asr_calls: AtomicUsize,
}

impl InferenceBackend for DualModeTestBackend {
    fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
        &self.realtime
    }

    fn create_streaming_asr(
        &self,
        mode: StreamingMode,
        vocab: &PersonalVocabulary,
    ) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        match mode {
            StreamingMode::RealtimeZipformer => self.realtime.create_stream(),
            StreamingMode::Qwen3Chunk => Ok(Box::new(Qwen3ChunkStreamingAsr::new(
                Arc::clone(&self.chunk_runner),
                VadConfig {
                    pause_silence_ms: 400,
                    ..VadConfig::default()
                },
                vocab.clone(),
                500, // 500 ms chunk step for fast deterministic test
                Qwen3ChunkStreamConfig::default(),
            ))),
        }
    }

    fn preload_asr_only(&self) -> Result<(), InferenceError> {
        self.preload_asr_calls.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
        Some(&self.second_pass)
    }

    fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
        Some(&self.revision)
    }

    fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
        &self.gpu
    }
}

#[test]
fn qwen3_chunk_mode_streams_with_minimal_diff_rollback_and_skips_stage2_and_stage3() {
    let tmp = std::env::temp_dir().join(format!(
        "flowasr_chunk_mode_test_{}_{}.toml",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    let _ = std::fs::remove_file(&tmp);

    let config = AppConfig::load_or_create(&tmp).expect("create config");
    assert_eq!(config.streaming_mode, StreamingMode::RealtimeZipformer);

    let host = Arc::new(FakeDesktopHost::new());
    let stage2_calls = Arc::new(AtomicUsize::new(0));
    let stage3_calls = Arc::new(AtomicUsize::new(0));
    let chunk_runner = Arc::new(FakeChunkRunner::new(vec![
        // Chunk 0: initial partial with a typo at the tail ("测式")
        ("我想去测式", vec![1, 2, 3, 4, 5]),
        // Chunk 1: rollback corrects "式" -> "试" and appends "一下"
        ("我想去测试一下", vec![1, 2, 3, 4, 6, 7, 8]),
        // Final flush on stop: settles final punctuation
        ("我想去测试一下。", vec![1, 2, 3, 4, 6, 7, 8, 9]),
    ]));

    let backend = Arc::new(DualModeTestBackend {
        realtime: ScriptedStreamingFactory::new(vec![StreamingUpdate {
            live_stream_delta: "实时".to_string(),
            audio_level: 0.5,
            ..StreamingUpdate::default()
        }]),
        chunk_runner: Arc::clone(&chunk_runner),
        second_pass: CountingSecondPass(Arc::clone(&stage2_calls)),
        revision: CountingRevision(Arc::clone(&stage3_calls)),
        gpu: FakeGpuLifecycle::new(1024),
        preload_asr_calls: AtomicUsize::new(0),
    });

    let mut controller =
        DictationController::with_config_path(config, tmp.clone(), host.clone(), backend.clone())
            .expect("init controller");
    assert_eq!(host.tray_streaming_mode(), StreamingMode::RealtimeZipformer);

    // 1. Switch live to Qwen3Chunk via System Tray event -> syncs tray and persists config.toml.
    controller
        .handle_event(HostEvent::TraySelectStreamingMode(
            StreamingMode::Qwen3Chunk,
        ))
        .expect("switch to qwen3-chunk");
    assert_eq!(controller.config().streaming_mode, StreamingMode::Qwen3Chunk);
    assert_eq!(host.tray_streaming_mode(), StreamingMode::Qwen3Chunk);
    let reloaded = AppConfig::load_or_create(&tmp).expect("reload persisted config");
    assert_eq!(reloaded.streaming_mode, StreamingMode::Qwen3Chunk);

    // 2. Start dictation in Qwen3Chunk mode and feed voiced PCM frames crossing 2 chunks (500ms each).
    controller
        .handle_event(HostEvent::TriggerHotkeyDown {
            is_repeat: false,
            timestamp_ms: 100,
        })
        .expect("start qwen3 chunk session");

    let voiced_100ms = vec![0.15f32; 1600];
    // Feed 500ms of speech to trigger Chunk 0.
    for _ in 0..5 {
        host.push_audio_frame(voiced_100ms.clone());
        controller.pump_audio().expect("pump");
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while host.input_box_snapshot().text() != "我想去测式" && Instant::now() < deadline {
        host.push_audio_frame(vec![0.05f32; 160]);
        controller.pump_audio().expect("poll partial 0");
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(host.input_box_snapshot().text(), "我想去测式");

    // Feed another 500ms of speech to trigger Chunk 1 (rollback "式" -> "试一下").
    for _ in 0..5 {
        host.push_audio_frame(voiced_100ms.clone());
        controller.pump_audio().expect("pump");
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while host.input_box_snapshot().text() != "我想去测试一下" && Instant::now() < deadline {
        host.push_audio_frame(vec![0.05f32; 160]);
        controller.pump_audio().expect("poll partial 1");
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(host.input_box_snapshot().text(), "我想去测试一下");
    // Minimal diff must have backspaced only the 1 replaced character ("式")!
    assert_eq!(host.input_box_snapshot().backspace_count(), 1);

    // 3. Stop dictation -> final flush settles "。" without calling Stage-2 or Stage-3!
    controller
        .handle_event(HostEvent::TriggerHotkeyDown {
            is_repeat: false,
            timestamp_ms: 1500,
        })
        .expect("stop qwen3 chunk session");
    assert_eq!(host.input_box_snapshot().text(), "我想去测试一下。");
    assert_eq!(stage2_calls.load(Ordering::Acquire), 0);
    assert_eq!(stage3_calls.load(Ordering::Acquire), 0);
    assert!(chunk_runner.calls() >= 2);

    // 4. Switch back live to RealtimeZipformer -> Stage-2 and Stage-3 run as usual!
    controller
        .handle_event(HostEvent::TraySelectStreamingMode(
            StreamingMode::RealtimeZipformer,
        ))
        .expect("switch back to realtime");
    assert_eq!(host.tray_streaming_mode(), StreamingMode::RealtimeZipformer);
    let reloaded2 = AppConfig::load_or_create(&tmp).expect("reload realtime config");
    assert_eq!(reloaded2.streaming_mode, StreamingMode::RealtimeZipformer);

    // Verify tray menu model reflects active checkmark cleanly.
    let menu_chunk = tray_menu_items_with_mode("FlowASR — Idle", false, StreamingMode::Qwen3Chunk);
    assert!(menu_chunk.contains(&TrayMenuItem::Action {
        id: ID_MENU_MODE_REALTIME,
        label: StreamingMode::RealtimeZipformer.display_label().to_string(),
        enabled: true,
        checked: false,
    }));
    assert!(menu_chunk.contains(&TrayMenuItem::Action {
        id: ID_MENU_MODE_QWEN3_CHUNK,
        label: StreamingMode::Qwen3Chunk.display_label().to_string(),
        enabled: true,
        checked: true,
    }));

    let _ = TriggerKey::RightAlt;
    let _ = std::fs::remove_file(&tmp);
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU, qwen3-asr-0.6b-q4_k.gguf, and test_tech.wav"]
fn radeon_780m_real_qwen3_chunk_streaming_with_prefix_rollback_e2e() {
    use flowasr_vulkan::audio_mel::load_wav_pcm_16k;
    use flowasr_vulkan::{AsrConfig, VulkanGpuBackend, VulkanGpuConfig};
    use std::path::PathBuf;

    let model_path = PathBuf::from(
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\qwen3-asr-0.6b-q4_k.gguf",
    );
    let wav_path =
        PathBuf::from(r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\test_tech.wav");

    let pcm = load_wav_pcm_16k(&wav_path).expect("load test_tech.wav");
    let vocab = PersonalVocabulary::default();
    let gpu = VulkanGpuBackend::new(VulkanGpuConfig {
        second_pass_asr_model: Some(model_path),
        revision_model: None,
        initial_vocab: vocab.clone(),
        shift_enter_newlines: false,
        asr_config: AsrConfig::default(),
        revision_config: Default::default(),
    });

    gpu.ensure_asr_loaded().expect("load Qwen3-ASR-0.6B only");
    assert!(gpu.is_asr_loaded());

    let cfg = Qwen3ChunkStreamConfig::default();
    let mut state = Qwen3ChunkStreamState::default();
    let step = 24_000usize; // 1.5s chunks at 16 kHz

    let mut end = step.min(pcm.len());
    let mut chunk_idx = 0usize;
    loop {
        let out = gpu
            .transcribe_chunk_step(&pcm[..end], &vocab, &mut state, cfg)
            .expect("chunk step");
        eprintln!(
            "[chunk #{chunk_idx} {:.2}s] total={:.1}ms (enc={:.1}ms, prefill={:.1}ms, decode={:.1}ms, gen={} tok) lang={} text={:?}",
            end as f64 / 16_000.0,
            out.timings.total_ms,
            out.timings.audio_encoder_ms,
            out.timings.prefill_ms,
            out.timings.decode_ms,
            out.timings.generated_tokens,
            out.language,
            out.text
        );
        assert!(!out.text.is_empty() || end < 24_000);
        if end >= pcm.len() {
            break;
        }
        end = (end + step).min(pcm.len());
        chunk_idx += 1;
    }

    assert!(!state.text.is_empty(), "final chunk stream text must be non-empty");
    assert!(
        state.chunk_id >= 3,
        "test_tech.wav should exercise both cold-start and prefix-rollback chunks"
    );
    gpu.unload().expect("unload ASR");
}
