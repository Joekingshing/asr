use flowasr_asr_stream::{PauseSegmentDetector, VadConfig};
use std::f32::consts::PI;

fn sine_frame(freq_hz: f32, amplitude: f32, sample_count: usize, start_idx: usize) -> Vec<f32> {
    (0..sample_count)
        .map(|i| {
            let t = (start_idx + i) as f32 / 16_000.0;
            amplitude * (2.0 * PI * freq_hz * t).sin()
        })
        .collect()
}

fn silence_frame(sample_count: usize) -> Vec<f32> {
    vec![0.0; sample_count]
}

#[test]
fn pause_vad_emits_segment_after_configured_silence_preserving_onset_and_final_syllable_tail() {
    let config = VadConfig {
        pause_silence_ms: 800,
        pre_speech_lookback_ms: 200,
        tail_padding_ms: 250,
        ..VadConfig::default()
    };
    let mut vad = PauseSegmentDetector::new(config);

    // 400 ms of quiet pre-speech ambience with a soft marker right before onset (100 ms before).
    let quiet_lead = silence_frame(1600); // 100 ms
    assert_eq!(vad.process_frame(&quiet_lead).audio_level, 0.0);
    assert!(vad.process_frame(&quiet_lead).completed_segment.is_none());

    // Soft consonant onset (amplitude 0.005, below speech trigger) immediately before main vowel.
    let soft_onset = sine_frame(300.0, 0.005, 1600, 0); // 100 ms
    let onset_upd = vad.process_frame(&soft_onset);
    assert!(onset_upd.completed_segment.is_none());

    // 500 ms of clear speech (5 x 100 ms frames).
    for i in 0..5 {
        let speech = sine_frame(440.0, 0.20, 1600, i * 1600);
        let upd = vad.process_frame(&speech);
        assert!(upd.is_speech, "speech frame {i} must be detected as speech");
        assert!(
            upd.audio_level > 0.25 && upd.audio_level <= 1.0,
            "speech audio_level should reflect real-time mic amplitude: {}",
            upd.audio_level
        );
        assert!(upd.completed_segment.is_none());
    }

    // Soft trailing final syllable tail (amplitude 0.004, below speech threshold, 100 ms).
    // Even if energy drops below speech threshold, tail padding MUST retain it without clipping!
    let soft_tail = sine_frame(520.0, 0.004, 1600, 0);
    let tail_upd = vad.process_frame(&soft_tail);
    assert!(tail_upd.completed_segment.is_none());

    // 600 ms more silence (total 700 ms < 800 ms pause threshold) -> MUST NOT split yet.
    for _ in 0..6 {
        let upd = vad.process_frame(&silence_frame(1600));
        assert!(
            upd.completed_segment.is_none(),
            "must wait full 800 ms pause before emitting Segment"
        );
    }

    // Next 100 ms silence reaches 800 ms pause threshold -> emits Segment 0!
    let split = vad.process_frame(&silence_frame(1600));
    let seg = split
        .completed_segment
        .expect("800 ms pause after speech must emit Segment 0");
    assert_eq!(seg.index, 0);

    // Segment must contain pre-speech lookback (~200 ms) + 500 ms speech + tail padding (~250 ms)
    // = ~950 ms (15_200 samples), NOT clipped to just 500 ms (8_000 samples) and NOT bloated with
    // the entire 800 ms dead silence!
    assert!(
        seg.audio_pcm_16k.len() >= 14_400 && seg.audio_pcm_16k.len() <= 16_800,
        "expected lookback + speech + tail padding (~15200 samples), got {}",
        seg.audio_pcm_16k.len()
    );
    // Verify the soft onset and soft trailing syllable samples are preserved inside the slice.
    let has_soft_onset = seg
        .audio_pcm_16k
        .windows(4)
        .any(|w| (w[0] - soft_onset[0]).abs() < 1e-6 && (w[1] - soft_onset[1]).abs() < 1e-6);
    assert!(has_soft_onset, "pre-speech lookback must preserve soft onset");

    let has_soft_tail = seg
        .audio_pcm_16k
        .windows(4)
        .any(|w| (w[0] - soft_tail[0]).abs() < 1e-6 && (w[1] - soft_tail[1]).abs() < 1e-6);
    assert!(
        has_soft_tail,
        "tail padding must preserve soft final syllable without clipping"
    );
}

#[test]
fn pause_vad_splits_multiple_segments_sequentially_and_flushes_final_speech_without_clipping() {
    let config = VadConfig {
        pause_silence_ms: 400,
        pre_speech_lookback_ms: 100,
        tail_padding_ms: 150,
        ..VadConfig::default()
    };
    let mut vad = PauseSegmentDetector::new(config);

    // Segment 0: 300 ms speech + 400 ms silence.
    for i in 0..3 {
        assert!(vad
            .process_frame(&sine_frame(350.0, 0.15, 1600, i * 1600))
            .completed_segment
            .is_none());
    }
    let mut seg0 = None;
    for _ in 0..4 {
        if let Some(s) = vad.process_frame(&silence_frame(1600)).completed_segment {
            seg0 = Some(s);
        }
    }
    let seg0 = seg0.expect("Segment 0 should emit after 400 ms pause");
    assert_eq!(seg0.index, 0);

    // Segment 1: 300 ms speech followed immediately by manual stop (`flush()`).
    for i in 0..3 {
        assert!(vad
            .process_frame(&sine_frame(440.0, 0.18, 1600, i * 1600))
            .completed_segment
            .is_none());
    }
    let seg1 = vad
        .flush()
        .expect("flush() must emit active trailing speech as Segment 1");
    assert_eq!(seg1.index, 1);
    assert!(
        seg1.audio_pcm_16k.len() >= 4800,
        "flushed segment must contain all spoken audio"
    );

    // Flushing again with no new speech returns None.
    assert!(vad.flush().is_none());
}

#[test]
fn pause_vad_computes_monotonic_rms_amplitude_and_optional_long_silence_auto_stop() {
    // Disabled by default.
    let mut default_vad = PauseSegmentDetector::new(VadConfig::default());
    let low = default_vad.process_frame(&silence_frame(1600));
    let med = default_vad.process_frame(&sine_frame(440.0, 0.08, 1600, 0));
    let high = default_vad.process_frame(&sine_frame(440.0, 0.40, 1600, 0));
    assert_eq!(low.audio_level, 0.0);
    assert!(med.audio_level > low.audio_level);
    assert!(high.audio_level > med.audio_level);
    assert!(high.audio_level <= 1.0);
    assert!(!low.long_silence_auto_stop);

    // Enabled when configured.
    let mut auto_vad = PauseSegmentDetector::new(VadConfig {
        long_silence_auto_stop_secs: Some(2),
        ..VadConfig::default()
    });
    for _ in 0..19 {
        let upd = auto_vad.process_frame(&silence_frame(1600));
        assert!(!upd.long_silence_auto_stop);
    }
    let trigger = auto_vad.process_frame(&silence_frame(1600));
    assert!(
        trigger.long_silence_auto_stop,
        "2.0 s of continuous silence must raise long_silence_auto_stop"
    );
}

#[test]
fn c2_real_pause_segment_detector_with_ambient_room_noise_triggers_controller_auto_stop() {
    use flowasr_core::config::AppConfig;
    use flowasr_core::domain::{
        CapsuleState, Segment, SessionPhase, StreamingUpdate, TriggerKey, TriggerMode,
    };
    use flowasr_core::session::DictationController;
    use flowasr_core::testing::{FakeDesktopHost, FakeGpuLifecycle};
    use flowasr_core::traits::{
        GpuLifecycle, InferenceBackend, InferenceError, RevisionEngine, SecondPassAsr,
        StreamingAsr, StreamingAsrFactory,
    };
    use std::sync::Arc;

    struct VadBackedStream {
        vad: PauseSegmentDetector,
    }

    impl StreamingAsr for VadBackedStream {
        fn accept_waveform_16k(&mut self, samples: &[f32]) -> Result<StreamingUpdate, InferenceError> {
            let vad_update = self.vad.process_frame(samples);
            Ok(StreamingUpdate {
                live_stream_delta: String::new(),
                live_stream_replace: None,
                completed_segment: vad_update.completed_segment.map(|s| Segment {
                    index: s.index,
                    audio_pcm_16k: s.audio_pcm_16k,
                    live_stream_text: String::new(),
                }),
                audio_level: vad_update.audio_level,
                is_speech: Some(vad_update.is_speech),
                long_silence_auto_stop: vad_update.long_silence_auto_stop,
            })
        }

        fn flush_segment(&mut self) -> Result<Option<Segment>, InferenceError> {
            Ok(self.vad.flush().map(|s| Segment {
                index: s.index,
                audio_pcm_16k: s.audio_pcm_16k,
                live_stream_text: String::new(),
            }))
        }

        fn reset(&mut self) {
            self.vad.reset();
        }
    }

    struct VadBackedFactory {
        vad_config: VadConfig,
    }

    impl StreamingAsrFactory for VadBackedFactory {
        fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError> {
            Ok(Box::new(VadBackedStream {
                vad: PauseSegmentDetector::new(self.vad_config.clone()),
            }))
        }
    }

    struct VadBackedBackend {
        factory: VadBackedFactory,
        gpu: FakeGpuLifecycle,
    }

    impl InferenceBackend for VadBackedBackend {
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

    let config = AppConfig {
        trigger_mode: TriggerMode::Toggle,
        long_silence_auto_stop_secs: Some(2),
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let vad_config = VadConfig {
        pause_silence_ms: config.pause_silence_ms,
        long_silence_auto_stop_secs: config.long_silence_auto_stop_secs,
        ..VadConfig::default()
    };

    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(VadBackedBackend {
        factory: VadBackedFactory { vad_config },
        gpu: FakeGpuLifecycle::new(0),
    });
    let mut controller = DictationController::new(config, host.clone(), backend).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start");

    // 300 ms real speech, then 2.0 s of realistic -45 dB ambient room noise (amplitude ~0.007 -> RMS ~0.005,
    // which maps to audio_level ~0.26, far above the old broken 0.02 threshold but well below VAD's 0.015 RMS!).
    for i in 0..3 {
        host.push_audio_frame(sine_frame(440.0, 0.15, 1600, i * 1600));
    }
    controller.pump_audio().expect("pump speech");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    for i in 0..20 {
        host.push_audio_frame(sine_frame(120.0, 0.007, 1600, i * 1600));
    }
    controller.pump_audio().expect("pump 2s ambient noise");

    assert_eq!(
        controller.phase(),
        SessionPhase::Idle,
        "2.0 s of -45 dB ambient room noise below VAD threshold must auto-stop via PauseSegmentDetector"
    );
    assert!(controller.auto_stopped_by_long_silence());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
}
