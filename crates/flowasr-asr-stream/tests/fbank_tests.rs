use flowasr_asr_stream::{FbankConfig, OnlineFbank};
use std::f32::consts::PI;

fn sine_wave(freq_hz: f32, amplitude: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| amplitude * (2.0 * PI * freq_hz * i as f32 / 16_000.0).sin())
        .collect()
}

fn peak_mel_bin(frame: &[f32]) -> usize {
    frame
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

#[test]
fn fbank_streaming_packets_produce_identical_frames_to_batch_input() {
    let signal = sine_wave(800.0, 0.25, 16_000); // 1.0 s

    let mut batch = OnlineFbank::new(FbankConfig::default());
    batch.accept_waveform(&signal);
    batch.input_finished();

    let mut streamed = OnlineFbank::new(FbankConfig::default());
    for packet in signal.chunks(317) {
        streamed.accept_waveform(packet);
    }
    streamed.input_finished();

    assert_eq!(batch.num_frames_ready(), streamed.num_frames_ready());
    assert!(
        batch.num_frames_ready() >= 98 && batch.num_frames_ready() <= 101,
        "1.0 s at 10 ms shift should produce ~100 frames, got {}",
        batch.num_frames_ready()
    );

    for t in 0..batch.num_frames_ready() {
        let a = batch.get_frame(t).unwrap();
        let b = streamed.get_frame(t).unwrap();
        assert_eq!(a.len(), 80);
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-5,
                "frame {t} bin {i} mismatch: batch={x}, streamed={y}"
            );
        }
    }
}

#[test]
fn fbank_localizes_mel_frequencies_monotonically_and_removes_dc_offset() {
    let tones = [440.0f32, 1500.0, 4000.0];
    let mut peaks = Vec::new();
    for freq in tones {
        let mut fb = OnlineFbank::new(FbankConfig::default());
        fb.accept_waveform(&sine_wave(freq, 0.3, 4800));
        fb.input_finished();
        let mid = fb.get_frame(fb.num_frames_ready() / 2).expect("mid frame");
        assert!(mid.iter().all(|v| v.is_finite()));
        peaks.push(peak_mel_bin(mid));
    }
    assert!(
        peaks[0] < peaks[1] && peaks[1] < peaks[2],
        "mel peak bins must increase monotonically with frequency: {peaks:?}"
    );

    // Adding a constant DC bias must be eliminated by DC removal.
    let clean = sine_wave(1000.0, 0.2, 3200);
    let biased: Vec<f32> = clean.iter().map(|&s| s + 0.5).collect();

    let mut fb_clean = OnlineFbank::new(FbankConfig::default());
    fb_clean.accept_waveform(&clean);
    fb_clean.input_finished();

    let mut fb_biased = OnlineFbank::new(FbankConfig::default());
    fb_biased.accept_waveform(&biased);
    fb_biased.input_finished();

    let f_clean = fb_clean.get_frame(10).unwrap();
    let f_biased = fb_biased.get_frame(10).unwrap();
    let peak_idx = peak_mel_bin(f_clean);
    assert!(
        (f_clean[peak_idx] - f_biased[peak_idx]).abs() < 1e-5,
        "DC bias must not affect peak signal bin {peak_idx}"
    );
    for (i, (&a, &b)) in f_clean.iter().zip(f_biased.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-2,
            "DC bias should not affect bin {i}: clean={a}, biased={b}"
        );
    }
}
