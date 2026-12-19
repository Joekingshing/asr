use flowasr_vulkan::audio_mel::{
    build_whisper_mel_filters, build_whisper_hann_window, feat_extract_output_lengths,
    load_wav_pcm_16k_from_bytes, MelExtractor, WHISPER_HOP_LENGTH, WHISPER_N_FFT,
    WHISPER_N_FREQS, WHISPER_N_MELS, WHISPER_SAMPLE_RATE,
};

#[test]
fn whisper_slaney_filterbank_and_hann_window_match_golden_values() {
    let filters = build_whisper_mel_filters(WHISPER_SAMPLE_RATE, WHISPER_N_FFT, WHISPER_N_MELS);
    assert_eq!(filters.len(), WHISPER_N_FREQS * WHISPER_N_MELS);

    // Independent golden values verified from WhisperFeatureExtractor / Slaney norm:
    // Freq bin k=0 (0 Hz) has 0 weight for all mels.
    for (m, &val) in filters.iter().enumerate().take(WHISPER_N_MELS) {
        assert_eq!(val, 0.0, "DC bin must be zero for mel {m}");
    }
    // Freq bin k=1 (40 Hz): mel 0 and mel 1 triangular weights with Slaney 2/bw norm.
    let f_1_0 = filters[WHISPER_N_MELS];
    let f_1_1 = filters[WHISPER_N_MELS + 1];
    assert!(
        (f_1_0 - 0.012_373_987).abs() < 1e-6,
        "mel_filters[1, 0] expected 0.012373987, got {f_1_0}"
    );
    assert!(
        (f_1_1 - 0.030_392_565).abs() < 1e-6,
        "mel_filters[1, 1] expected 0.030392565, got {f_1_1}"
    );
    assert_eq!(filters[WHISPER_N_MELS + 2], 0.0);

    // Every mel filter must be non-negative and have non-zero total area.
    for m in 0..WHISPER_N_MELS {
        let mut col_sum = 0.0f64;
        for k in 0..WHISPER_N_FREQS {
            let v = filters[k * WHISPER_N_MELS + m];
            assert!(v >= 0.0, "negative filter weight at k={k}, m={m}");
            col_sum += f64::from(v);
        }
        assert!(col_sum > 0.0, "empty mel filter at m={m}");
    }

    // Periodic Hann window of length 400: w[n] = 0.5 - 0.5 * cos(2*pi*n/400)
    let win = build_whisper_hann_window(WHISPER_N_FFT);
    assert_eq!(win.len(), WHISPER_N_FFT);
    assert_eq!(win[0], 0.0);
    assert!((win[1] - 6.168_376e-5).abs() < 1e-9, "w[1] = {}", win[1]);
    assert!((win[200] - 1.0).abs() < 1e-6, "w[200] = {}", win[200]);
    assert!((win[399] - win[1]).abs() < 1e-7, "periodic symmetry violated");
}

#[test]
fn log_mel_extractor_places_sine_peak_in_correct_mel_bin_and_applies_whisper_norm() {
    let extractor = MelExtractor::whisper_128();

    // 1.0 s of pure 1000 Hz sine wave at 16 kHz -> 100 frames (16000 / 160).
    let n_samples = WHISPER_SAMPLE_RATE;
    let mut pcm = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let t = (i as f32) / (WHISPER_SAMPLE_RATE as f32);
        pcm.push((2.0 * std::f32::consts::PI * 1000.0 * t).sin());
    }

    let mel = extractor.extract(&pcm).expect("extract 1kHz sine mel");
    assert_eq!(mel.n_mels, WHISPER_N_MELS);
    assert_eq!(mel.n_frames, n_samples / WHISPER_HOP_LENGTH);
    assert_eq!(mel.data.len(), WHISPER_N_MELS * mel.n_frames);

    // Check center frame (t=50): 1000 Hz on Slaney mel scale sits around mel bin 40..44 (out of 128).
    let t = 50;
    let mut peak_bin = 0usize;
    let mut peak_val = f32::NEG_INFINITY;
    let mut global_max = f32::NEG_INFINITY;
    let mut global_min = f32::INFINITY;
    for &v in &mel.data {
        assert!(v.is_finite(), "non-finite mel value {v}");
        global_max = global_max.max(v);
        global_min = global_min.min(v);
    }
    for m in 0..WHISPER_N_MELS {
        let v = mel.data[m * mel.n_frames + t];
        if v > peak_val {
            peak_val = v;
            peak_bin = m;
        }
    }
    // 1000 Hz corresponds to mel = 15.0 out of mel_max(8000 Hz) = 45.2456 -> bin ~41.8 => bin 41 or 42.
    assert!(
        (41..=42).contains(&peak_bin),
        "1000 Hz sine peak expected at mel bin 41..=42, got {peak_bin} (val={peak_val})"
    );
    // Whisper dynamic range clamp: max - min <= 8.0 / 4.0 = 2.0
    assert!(
        (global_max - global_min) <= 2.0 + 1e-5,
        "dynamic range exceeded 2.0 after Whisper norm: max={global_max}, min={global_min}"
    );
    // Pure silence clamps to log10(1e-10) = -10.0 -> (-10 + 4) / 4 = -1.5 everywhere.
    let silence = vec![0.0f32; 3200];
    let silent_mel = extractor.extract(&silence).expect("extract silence");
    assert_eq!(silent_mel.n_frames, 20);
    for &v in &silent_mel.data {
        assert!((v - (-1.5)).abs() < 1e-5, "silence mel expected -1.5, got {v}");
    }
}

#[test]
fn feat_extract_output_lengths_matches_qwen3_asr_chunked_conv2d_formula() {
    // Exact outputs from Qwen3ASRProcessor._get_feat_extract_output_lengths:
    // Full 100-frame chunk -> 13 audio tokens; tail chunk undergoes 3x stride-2 conv with pad=1.
    assert_eq!(feat_extract_output_lengths(0), 0);
    assert_eq!(feat_extract_output_lengths(1), 1);
    assert_eq!(feat_extract_output_lengths(8), 1);
    assert_eq!(feat_extract_output_lengths(9), 2);
    assert_eq!(feat_extract_output_lengths(50), 7);
    assert_eq!(feat_extract_output_lengths(99), 13);
    assert_eq!(feat_extract_output_lengths(100), 13);
    assert_eq!(feat_extract_output_lengths(101), 14);
    // The 4 reference benchmark clip lengths:
    assert_eq!(feat_extract_output_lengths(559), 73); // zh.wav
    assert_eq!(feat_extract_output_lengths(715), 93); // en.wav
    assert_eq!(feat_extract_output_lengths(771), 100); // test_fix.wav
    assert_eq!(feat_extract_output_lengths(776), 101); // test_tech.wav
}

#[test]
fn parses_16khz_16bit_mono_wav_and_rejects_wrong_sample_rate() {
    let samples_i16: [i16; 4] = [0, 16384, -16384, 32767];
    let build_wav = |sample_rate: u32| -> Vec<u8> {
        let data_bytes = (samples_i16.len() * 2) as u32;
        let riff_size = 36 + data_bytes;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
        buf.extend_from_slice(&2u16.to_le_bytes()); // block align
        buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for s in samples_i16 {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    };

    let pcm = load_wav_pcm_16k_from_bytes(&build_wav(16_000)).expect("parse 16 kHz WAV");
    assert_eq!(pcm.len(), 4);
    assert!((pcm[0] - 0.0).abs() < 1e-6);
    assert!((pcm[1] - 0.5).abs() < 1e-5);
    assert!((pcm[2] - (-0.5)).abs() < 1e-5);
    assert!((pcm[3] - (32767.0 / 32768.0)).abs() < 1e-5);

    let err = load_wav_pcm_16k_from_bytes(&build_wav(44_100));
    assert!(err.is_err(), "non-16kHz WAV must return an error");
}

#[test]
fn multitone_log_mel_matches_independent_direct_dft_golden_values() {
    let extractor = MelExtractor::whisper_128();
    let n_samples = 1600usize;
    let mut pcm = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let t = (i as f64) / 16_000.0;
        let sample = 0.3
            + 0.5 * (2.0 * std::f64::consts::PI * 200.0 * t).sin()
            + 0.25 * (2.0 * std::f64::consts::PI * 1350.0 * t).cos()
            - 0.2 * (2.0 * std::f64::consts::PI * 3700.0 * t).sin();
        pcm.push(sample as f32);
    }

    let mel = extractor.extract(&pcm).expect("extract multitone mel");
    assert_eq!(mel.n_frames, 10);

    // Independent golden values computed with double-precision naive 400-pt DFT in Python:
    let expected = [
        (0usize, 0usize, 1.343_432_9_f32),
        (5, 3, 1.155_964),
        (10, 5, 1.212_135_7),
        (50, 5, 0.268_759_2),
        (90, 7, -0.556_996_8),
        (127, 9, -0.556_996_8),
    ];
    for (m, t, want) in expected {
        let got = mel.get(m, t);
        assert!(
            (got - want).abs() < 1e-4,
            "mel[{m}, {t}] expected {want}, got {got} (diff={})",
            (got - want).abs()
        );
    }
}
