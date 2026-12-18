use flowasr_asr_stream::{decode_tokens_to_text, StreamingZipformerFactory, VadConfig};
use flowasr_core::traits::{InferenceError, StreamingAsrFactory};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn read_wav_pcm_16k_mono(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..pos + size]);
            break;
        }
        pos += size + (size & 1);
    }

    assert_eq!(sample_rate, 16_000, "expected 16 kHz WAV: {}", path.display());
    assert_eq!(channels, 1, "expected mono WAV: {}", path.display());
    assert_eq!(bits_per_sample, 16, "expected 16-bit PCM WAV: {}", path.display());

    let raw = data_slice.expect("missing WAV data subchunk");
    raw.chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
        .collect()
}

fn bench_root() -> PathBuf {
    if let Ok(explicit) = std::env::var("FLOWASR_BENCH_DIR") {
        return PathBuf::from(explicit);
    }
    if cfg!(windows) {
        PathBuf::from(r"C:\Users\joe\AppData\Local\Temp\flowasr-bench")
    } else {
        PathBuf::from("/mnt/c/Users/joe/AppData/Local/Temp/flowasr-bench")
    }
}

#[test]
fn zipformer_factory_returns_model_missing_for_absent_directory() {
    let err = StreamingZipformerFactory::load(
        Path::new("/nonexistent/flowasr_zipformer_dir"),
        VadConfig::default(),
    )
    .err()
    .expect("missing dir must return error");
    assert!(
        matches!(err, InferenceError::ModelMissing(_)),
        "expected ModelMissing, got {err:?}"
    );
}

#[test]
fn token_decoder_formats_bilingual_sentencepiece_and_skips_special_symbols() {
    let table = vec![
        "<blk>".to_string(),
        "<sos/eos>".to_string(),
        "<unk>".to_string(),
        "我".to_string(),
        "用".to_string(),
        "\u{2581}RUST".to_string(),
        "写".to_string(),
        "\u{2581}A".to_string(),
        "SR".to_string(),
        "#0".to_string(),
    ];

    let text = decode_tokens_to_text(&table, &[0, 3, 4, 5, 6, 7, 8, 9, 1, 2]);
    assert_eq!(text, "我用 RUST写 ASR");

    let leading_en = decode_tokens_to_text(&table, &[5, 7, 8]);
    assert_eq!(leading_en, "RUST ASR");
}

#[ignore = "requires downloaded sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 and local benchmark WAVs"]
#[test]
fn real_zipformer_streams_all_four_benchmark_wavs_accurately_under_150ms() {
    let root = bench_root();
    let model_dir = root.join("models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20");
    let sv_wavs = root.join("asr-test/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/test_wavs");
    let clips = [
        ("zh.wav", sv_wavs.join("zh.wav")),
        ("en.wav", sv_wavs.join("en.wav")),
        ("test_fix.wav", root.join("asr-test/test_fix.wav")),
        ("test_tech.wav", root.join("asr-test/test_tech.wav")),
    ];

    let t_load = Instant::now();
    let factory =
        StreamingZipformerFactory::load(&model_dir, VadConfig::default()).expect("load Zipformer");
    let weight_mb = factory.estimated_weight_bytes() as f64 / (1024.0 * 1024.0);
    let kernels = factory.gemm_kernel_info();
    println!(
        "Loaded warm StreamingZipformerFactory in {:?} | weights={weight_mb:.1} MiB | kernels={kernels:?}",
        t_load.elapsed()
    );

    for (label, wav_path) in &clips {
        let pcm = read_wav_pcm_16k_mono(wav_path);
        let t_create = Instant::now();
        let mut stream = factory.create_stream().expect("create warm stream");
        let create_us = t_create.elapsed().as_micros();
        assert!(
            create_us < 50_000,
            "warm stream creation should have zero cold-start delay (got {create_us} us)"
        );

        let mut live_text = String::new();
        let mut compute_calls = Vec::new();
        let mut first_char_compute_ms = None;

        // Feed in realistic 40 ms (640-sample) WASAPI microphone packets.
        for frame in pcm.chunks(640) {
            let t0 = Instant::now();
            let upd = stream.accept_waveform_16k(frame).expect("accept frame");
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if dt_ms > 2.0 {
                // Only record frames that triggered an encoder forward pass.
                compute_calls.push(dt_ms);
            }
            if !upd.live_stream_delta.is_empty() {
                if first_char_compute_ms.is_none() {
                    first_char_compute_ms = Some(dt_ms);
                }
                live_text.push_str(&upd.live_stream_delta);
            }
        }

        let flushed = stream.flush_segment().expect("flush segment");
        let final_text = flushed
            .as_ref()
            .map(|s| s.live_stream_text.clone())
            .unwrap_or_else(|| live_text.clone());

        let avg_ms = if compute_calls.is_empty() {
            0.0
        } else {
            compute_calls.iter().sum::<f64>() / compute_calls.len() as f64
        };
        let max_ms = compute_calls.iter().copied().fold(0.0f64, f64::max);

        println!(
            "[{label}] audio={:.2}s | stream_create={create_us}us | encoder_steps={} | avg={avg_ms:.1}ms max={max_ms:.1}ms | first_char_step={:?}ms | live=\"{live_text}\" | final=\"{final_text}\"",
            pcm.len() as f64 / 16_000.0,
            compute_calls.len(),
            first_char_compute_ms
        );

        assert!(!final_text.trim().is_empty(), "{label} produced empty transcript");
        assert!(
            avg_ms < 150.0,
            "{label} average incremental latency must be < 150 ms, got {avg_ms:.1} ms"
        );

        match *label {
            "zh.wav" => {
                assert!(
                    final_text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
                    "zh.wav must contain Mandarin characters: {final_text}"
                );
            }
            "en.wav" => {
                let upper = final_text.to_uppercase();
                assert!(
                    upper.contains("THE") || upper.contains("A") || upper.contains("IS"),
                    "en.wav must produce recognizable English words: {final_text}"
                );
            }
            "test_fix.wav" => {
                // Ground truth: "把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧。"
                assert!(
                    final_text.contains("按钮") && final_text.contains("蓝色") && final_text.contains("绿色"),
                    "test_fix.wav accuracy check failed: {final_text}"
                );
            }
            "test_tech.wav" => {
                // Ground truth: "我想用 Rust 写一个类似 Typeless 的本地 ASR 工具，响应速度要在一秒以内。"
                assert!(
                    final_text.contains("本地") && final_text.contains("工具") && final_text.contains("一秒以内"),
                    "test_tech.wav accuracy check failed: {final_text}"
                );
            }
            _ => {}
        }
    }
}

#[ignore = "requires downloaded sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 and local benchmark WAVs"]
#[test]
fn real_zipformer_emits_two_clean_segments_across_pause_without_clipping_final_syllables() {
    let root = bench_root();
    let model_dir = root.join("models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20");
    let fix_pcm = read_wav_pcm_16k_mono(&root.join("asr-test/test_fix.wav"));
    let tech_pcm = read_wav_pcm_16k_mono(&root.join("asr-test/test_tech.wav"));

    let vad_cfg = VadConfig {
        pause_silence_ms: 800,
        ..VadConfig::default()
    };
    let factory = StreamingZipformerFactory::load(&model_dir, vad_cfg).expect("load Zipformer");
    let mut stream = factory.create_stream().expect("create stream");

    // Concatenate clip 1 + 1.1 s natural pause + clip 2.
    let mut combined = Vec::with_capacity(fix_pcm.len() + 17_600 + tech_pcm.len());
    combined.extend_from_slice(&fix_pcm);
    combined.resize(combined.len() + 17_600, 0.0);
    combined.extend_from_slice(&tech_pcm);

    let mut segments = Vec::new();
    for frame in combined.chunks(640) {
        let upd = stream.accept_waveform_16k(frame).expect("accept");
        if let Some(seg) = upd.completed_segment {
            segments.push(seg);
        }
    }
    if let Some(last) = stream.flush_segment().expect("flush") {
        segments.push(last);
    }

    println!("Multi-segment pause test emitted {} segments:", segments.len());
    for seg in &segments {
        println!(
            "  Segment #{}: {:.2}s PCM ({} samples) -> \"{}\"",
            seg.index,
            seg.audio_pcm_16k.len() as f64 / 16_000.0,
            seg.audio_pcm_16k.len(),
            seg.live_stream_text
        );
    }

    assert!(
        segments.len() >= 2,
        "1.1 s pause between two clips must emit >= 2 Segments, got {}",
        segments.len()
    );
    assert!(
        segments[0].live_stream_text.contains("绿色") && segments[0].audio_pcm_16k.len() > 32_000,
        "Segment 0 must retain final syllables and PCM slice: {:?}",
        segments[0].live_stream_text
    );
    let last = segments.last().unwrap();
    assert!(
        last.live_stream_text.contains("一秒以内") && last.audio_pcm_16k.len() > 32_000,
        "Final Segment must retain final syllables without clipping: {:?}",
        last.live_stream_text
    );
}

#[ignore = "requires downloaded sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 and local benchmark WAVs"]
#[test]
fn real_zipformer_drives_dictation_controller_live_stream_and_segment_capture_end_to_end() {
    use flowasr_core::config::AppConfig;
    use flowasr_core::domain::{SessionPhase, TriggerKey};
    use flowasr_core::session::DictationController;
    use flowasr_core::testing::{FakeDesktopHost, FakeGpuLifecycle};
    use flowasr_core::traits::{GpuLifecycle, InferenceBackend, RevisionEngine, SecondPassAsr};
    use std::sync::Arc;

    struct ZipformerOnlyBackend {
        factory: StreamingZipformerFactory,
        gpu: FakeGpuLifecycle,
    }

    impl InferenceBackend for ZipformerOnlyBackend {
        fn streaming_asr(&self) -> &dyn StreamingAsrFactory {
            &self.factory
        }
        fn second_pass_asr(&self) -> Option<&dyn SecondPassAsr> {
            None
        }
        fn revision_engine(&self) -> Option<&dyn RevisionEngine> {
            None
        }
        fn gpu_lifecycle(&self) -> &dyn GpuLifecycle {
            &self.gpu
        }
    }

    let root = bench_root();
    let model_dir = root.join("models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20");
    let fix_pcm = read_wav_pcm_16k_mono(&root.join("asr-test/test_fix.wav"));

    let factory =
        StreamingZipformerFactory::load(&model_dir, VadConfig::default()).expect("load Zipformer");
    let backend = Arc::new(ZipformerOnlyBackend {
        factory,
        gpu: FakeGpuLifecycle::new(0),
    });
    let host = Arc::new(FakeDesktopHost::new());
    let config = AppConfig {
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // Start Dictation Session via Right Alt.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 40);
    controller.drain_events(&host).expect("start");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    let mut saw_nonzero_amplitude = false;
    for packet in fix_pcm.chunks(640) {
        host.push_audio_frame(packet.to_vec());
        controller.pump_audio().expect("pump");
        if controller.live_audio_level() > 0.1 {
            saw_nonzero_amplitude = true;
        }
    }
    assert!(saw_nonzero_amplitude, "live mic amplitude must be updated during speech");

    // Stop Dictation Session via Right Alt -> flushes final syllables into target input box.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 9000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 9040);
    controller.drain_events(&host).expect("stop");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    let typed = host.input_box_snapshot().text().to_string();
    println!("[DictationController E2E] typed=\"{typed}\"");
    assert!(
        typed.contains("把这个按钮改成蓝色") && typed.contains("改成绿色吧"),
        "end-to-end Live Stream typed unexpected text: {typed}"
    );
    assert_eq!(host.input_box_snapshot().raw_enter_count(), 0);
    assert!(!controller.last_completed_segments().is_empty());
    assert!(
        controller.last_completed_segments()[0].audio_pcm_16k.len() > 32_000,
        "completed Segment must carry raw 16 kHz PCM audio slice"
    );
}
