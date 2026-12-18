//! Online Kaldi-compatible 80-bin Log-Mel Filterbank feature extractor (`kaldifeat` / `sherpa-onnx`).

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Configuration for the online Kaldi-compatible Fbank feature extractor.
#[derive(Debug, Clone, PartialEq)]
pub struct FbankConfig {
    pub sample_rate_hz: u32,
    pub num_mel_bins: usize,
    pub frame_length_ms: f32,
    pub frame_shift_ms: f32,
    pub low_freq_hz: f32,
    pub high_freq_hz: f32,
    pub preemphasis_coeff: f32,
    pub remove_dc_offset: bool,
    pub snip_edges: bool,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            num_mel_bins: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            low_freq_hz: 20.0,
            high_freq_hz: -400.0, // Nyquist - 400 Hz = 7600 Hz (matches sherpa-onnx)
            preemphasis_coeff: 0.97,
            remove_dc_offset: true,
            snip_edges: false,
        }
    }
}

struct MelBin {
    first_fft_bin: usize,
    weights: Vec<f32>,
}

/// Streaming Kaldi 80-bin log-mel filterbank extractor with `snip_edges = false` reflection
/// padding matching `kaldi-native-fbank` / `sherpa-onnx` defaults.
pub struct OnlineFbank {
    config: FbankConfig,
    frame_length: usize,
    frame_shift: usize,
    fft_size: usize,
    window: Vec<f32>,
    mel_bins: Vec<MelBin>,
    fft: Arc<dyn Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    fft_buf: Vec<Complex<f32>>,
    power_buf: Vec<f32>,
    raw_window: Vec<f32>,
    waveform: Vec<f32>,
    waveform_offset: usize,
    frames: Vec<f32>,
    frames_dropped: usize,
    finished: bool,
}

impl OnlineFbank {
    pub fn new(config: FbankConfig) -> Self {
        let sr = config.sample_rate_hz as f64;
        let frame_length = ((sr * f64::from(config.frame_length_ms) / 1000.0).round() as usize).max(2);
        let frame_shift = ((sr * f64::from(config.frame_shift_ms) / 1000.0).round() as usize).max(1);
        let fft_size = frame_length.next_power_of_two();

        let window = build_povey_window(frame_length);
        let mel_bins = build_kaldi_mel_banks(
            config.num_mel_bins,
            fft_size,
            sr,
            f64::from(config.low_freq_hz),
            f64::from(config.high_freq_hz),
        );

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(fft_size);
        let fft_scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let fft_buf = vec![Complex::new(0.0, 0.0); fft_size];
        let power_buf = vec![0.0; fft_size / 2 + 1];
        let raw_window = vec![0.0; frame_length];

        Self {
            config,
            frame_length,
            frame_shift,
            fft_size,
            window,
            mel_bins,
            fft,
            fft_scratch,
            fft_buf,
            power_buf,
            raw_window,
            waveform: Vec::with_capacity(16_000),
            waveform_offset: 0,
            frames: Vec::new(),
            frames_dropped: 0,
            finished: false,
        }
    }

    pub fn num_mel_bins(&self) -> usize {
        self.config.num_mel_bins
    }

    /// Appends 16 kHz mono PCM samples normalized to `[-1.0, 1.0]` and computes all newly ready frames.
    pub fn accept_waveform(&mut self, samples: &[f32]) {
        if samples.is_empty() || self.finished {
            return;
        }
        self.waveform.extend_from_slice(samples);
        self.compute_available_frames(false);
    }

    /// Signals end of audio input and flushes any trailing edge-reflected frames.
    pub fn input_finished(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.compute_available_frames(true);
    }

    /// Total number of frames produced since stream creation or last `reset()`.
    pub fn num_frames_ready(&self) -> usize {
        self.frames_dropped + (self.frames.len() / self.config.num_mel_bins)
    }

    /// Returns the 80-dimensional feature vector for global frame index `index`.
    pub fn get_frame(&self, index: usize) -> Option<&[f32]> {
        if index < self.frames_dropped {
            return None;
        }
        let local = index - self.frames_dropped;
        let bins = self.config.num_mel_bins;
        let start = local.checked_mul(bins)?;
        let end = start.checked_add(bins)?;
        self.frames.get(start..end)
    }

    /// Discards frames older than `keep_from_index` to keep long dictation sessions bounded in memory.
    pub fn pop_frames_before(&mut self, keep_from_index: usize) {
        if keep_from_index <= self.frames_dropped {
            return;
        }
        let to_drop = keep_from_index - self.frames_dropped;
        let elems = (to_drop * self.config.num_mel_bins).min(self.frames.len());
        let actual_dropped = elems / self.config.num_mel_bins;
        if actual_dropped > 0 {
            self.frames.drain(..actual_dropped * self.config.num_mel_bins);
            self.frames_dropped += actual_dropped;
        }
    }

    /// Resets all buffered audio and computed frames for a new Dictation Session or Segment.
    pub fn reset(&mut self) {
        self.waveform.clear();
        self.waveform_offset = 0;
        self.frames.clear();
        self.frames_dropped = 0;
        self.finished = false;
    }

    fn total_samples(&self) -> usize {
        self.waveform_offset + self.waveform.len()
    }

    fn compute_available_frames(&mut self, flush_end: bool) {
        let total = self.total_samples();
        if total == 0 {
            return;
        }

        let target_frames = if self.config.snip_edges {
            if total < self.frame_length {
                0
            } else {
                1 + (total - self.frame_length) / self.frame_shift
            }
        } else if flush_end {
            (total + self.frame_shift / 2) / self.frame_shift
        } else {
            // Frame t spans [t*shift + shift/2 - frame_len/2, t*shift + shift/2 + frame_len/2).
            let half_win = self.frame_length / 2;
            let half_shift = self.frame_shift / 2;
            let right_reach = half_shift + half_win;
            if total < right_reach {
                0
            } else {
                1 + (total - right_reach) / self.frame_shift
            }
        };

        let mut next_frame = self.num_frames_ready();
        while next_frame < target_frames {
            self.extract_and_compute_frame(next_frame, total);
            next_frame += 1;
        }

        // Compact already-consumed waveform samples once past initial reflection region.
        if !flush_end && next_frame > 4 {
            let next_start = self.frame_start_sample(next_frame);
            if next_start > self.waveform_offset as isize + 4096 {
                let drop_count = (next_start as usize).saturating_sub(self.waveform_offset + 512);
                if drop_count > 0 && drop_count < self.waveform.len() {
                    self.waveform.drain(..drop_count);
                    self.waveform_offset += drop_count;
                }
            }
        }
    }

    #[inline]
    fn frame_start_sample(&self, frame_idx: usize) -> isize {
        if self.config.snip_edges {
            (frame_idx * self.frame_shift) as isize
        } else {
            (frame_idx * self.frame_shift) as isize + (self.frame_shift / 2) as isize
                - (self.frame_length / 2) as isize
        }
    }

    fn extract_and_compute_frame(&mut self, frame_idx: usize, total_samples: usize) {
        let start = self.frame_start_sample(frame_idx);
        let total_i = total_samples as isize;
        let offset_i = self.waveform_offset as isize;

        for i in 0..self.frame_length {
            let mut idx = start + i as isize;
            // Kaldi reflection padding at stream boundaries.
            while idx < 0 || idx >= total_i {
                if idx < 0 {
                    idx = -idx - 1;
                }
                if idx >= total_i {
                    idx = 2 * total_i - 1 - idx;
                }
            }
            let local = (idx - offset_i) as usize;
            self.raw_window[i] = self.waveform.get(local).copied().unwrap_or(0.0);
        }

        // 1. Optional DC offset removal.
        if self.config.remove_dc_offset {
            let sum: f64 = self.raw_window.iter().map(|&v| f64::from(v)).sum();
            let mean = (sum / self.frame_length as f64) as f32;
            for x in &mut self.raw_window {
                *x -= mean;
            }
        }

        // 2. Kaldi pre-emphasis (in-place from back to front).
        let coeff = self.config.preemphasis_coeff;
        if coeff != 0.0 {
            for i in (1..self.frame_length).rev() {
                self.raw_window[i] -= coeff * self.raw_window[i - 1];
            }
            self.raw_window[0] -= coeff * self.raw_window[0];
        }

        // 3. Apply Povey window and zero-pad to FFT size.
        for i in 0..self.frame_length {
            self.fft_buf[i] = Complex::new(self.raw_window[i] * self.window[i], 0.0);
        }
        for c in &mut self.fft_buf[self.frame_length..self.fft_size] {
            *c = Complex::new(0.0, 0.0);
        }

        // 4. Forward FFT & power spectrum.
        self.fft
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);
        let half = self.fft_size / 2;
        for k in 0..=half {
            let c = self.fft_buf[k];
            self.power_buf[k] = c.re * c.re + c.im * c.im;
        }

        // 5. Apply 80 Kaldi mel triangular filterbanks + natural log floor.
        self.frames.reserve(self.config.num_mel_bins);
        for bin in &self.mel_bins {
            let mut energy = 0.0f32;
            let p_slice = &self.power_buf[bin.first_fft_bin..bin.first_fft_bin + bin.weights.len()];
            for (&w, &p) in bin.weights.iter().zip(p_slice.iter()) {
                energy += w * p;
            }
            self.frames.push(energy.max(f32::EPSILON).ln());
        }
    }
}

#[inline]
fn mel_scale(freq_hz: f64) -> f64 {
    1127.0 * (1.0 + freq_hz / 700.0).ln()
}

fn build_povey_window(len: usize) -> Vec<f32> {
    let a = 2.0 * PI / (len - 1) as f64;
    (0..len)
        .map(|i| (0.5 - 0.5 * (a * i as f64).cos()).powf(0.85) as f32)
        .collect()
}

fn build_kaldi_mel_banks(
    num_bins: usize,
    fft_size: usize,
    sample_rate_hz: f64,
    low_freq_hz: f64,
    high_freq_hz: f64,
) -> Vec<MelBin> {
    let nyquist = 0.5 * sample_rate_hz;
    let high_freq = if high_freq_hz <= 0.0 {
        nyquist + high_freq_hz
    } else {
        high_freq_hz
    };
    let mel_low = mel_scale(low_freq_hz);
    let mel_high = mel_scale(high_freq);
    let mel_delta = (mel_high - mel_low) / (num_bins + 1) as f64;
    let fft_bin_width = sample_rate_hz / fft_size as f64;
    let num_fft_bins = fft_size / 2;

    let mut banks = Vec::with_capacity(num_bins);
    for b in 0..num_bins {
        let left_mel = mel_low + (b as f64) * mel_delta;
        let center_mel = mel_low + ((b + 1) as f64) * mel_delta;
        let right_mel = mel_low + ((b + 2) as f64) * mel_delta;

        let mut first_bin = None;
        let mut weights = Vec::new();
        for k in 0..num_fft_bins {
            let freq = (k as f64) * fft_bin_width;
            let mel = mel_scale(freq);
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let w = up.min(down);
            if w > 0.0 {
                if first_bin.is_none() {
                    first_bin = Some(k);
                }
                weights.push(w as f32);
            } else if first_bin.is_some() {
                break;
            }
        }
        banks.push(MelBin {
            first_fft_bin: first_bin.unwrap_or(0),
            weights,
        });
    }
    banks
}
