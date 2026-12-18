use std::fs;
use std::path::Path;

use crate::{Result, VulkanEngineError};

pub const WHISPER_SAMPLE_RATE: usize = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_MELS: usize = 128;
pub const WHISPER_N_FREQS: usize = WHISPER_N_FFT / 2 + 1; // 201
pub const QWEN3_ASR_CHUNK_FRAMES: usize = 100; // 2 * n_window (n_window = 50)
pub const QWEN3_ASR_CHUNK_OUTPUT_FRAMES: usize = 13;

/// Log-mel spectrogram in Whisper / Qwen3-ASR layout: row-major `[n_mels, n_frames]`.
#[derive(Debug, Clone)]
pub struct MelSpectrogram {
    pub data: Vec<f32>,
    pub n_mels: usize,
    pub n_frames: usize,
}

impl MelSpectrogram {
    /// Returns the log-mel value at `(mel_bin, frame)`.
    #[inline]
    pub fn get(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.n_frames + frame]
    }
}

/// Computes the exact Qwen3-ASR audio encoder output frame count after the chunked
/// 3× stride-2 Conv2D subsampler (`n_window = 50`, chunk size `100` mel frames).
///
/// Matches `Qwen3ASRProcessor._get_feat_extract_output_lengths`.
pub fn feat_extract_output_lengths(mel_frames: usize) -> usize {
    let full_chunks = mel_frames / QWEN3_ASR_CHUNK_FRAMES;
    let rem = mel_frames % QWEN3_ASR_CHUNK_FRAMES;
    let tail = if rem == 0 {
        0
    } else {
        let l1 = (rem - 1) / 2 + 1;
        let l2 = (l1 - 1) / 2 + 1;
        (l2 - 1) / 2 + 1
    };
    full_chunks * QWEN3_ASR_CHUNK_OUTPUT_FRAMES + tail
}

/// Builds the periodic Hann window matching `torch.hann_window(n_fft, periodic=True)`
/// and `WhisperFeatureExtractor`.
pub fn build_whisper_hann_window(n_fft: usize) -> Vec<f32> {
    let mut win = Vec::with_capacity(n_fft);
    for n in 0..n_fft {
        let angle = 2.0 * std::f64::consts::PI * (n as f64) / (n_fft as f64);
        win.push((0.5 - 0.5 * angle.cos()) as f32);
    }
    win
}

#[inline]
fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if hz < min_log_hz {
        hz / f_sp
    } else {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    }
}

#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel < min_log_mel {
        mel * f_sp
    } else {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    }
}

/// Builds the exact Slaney-normalized mel filterbank matching `WhisperFeatureExtractor`
/// (`librosa.filters.mel(..., htk=False, norm='slaney')`).
///
/// Returned in row-major shape `[n_freqs, n_mels]` where `n_freqs = n_fft / 2 + 1`,
/// matching the layout of `audio.mel_filters` baked into Qwen3-ASR GGUF files.
pub fn build_whisper_mel_filters(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let f_min = 0.0_f64;
    let f_max = (sample_rate as f64) / 2.0;

    let mel_min = hz_to_mel_slaney(f_min);
    let mel_max = hz_to_mel_slaney(f_max);

    let mut hz_points = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = (i as f64) / ((n_mels + 1) as f64);
        hz_points.push(mel_to_hz_slaney(mel_min + frac * (mel_max - mel_min)));
    }

    let mut bin_freqs = Vec::with_capacity(n_freqs);
    for k in 0..n_freqs {
        bin_freqs.push(f_max * (k as f64) / ((n_freqs - 1) as f64));
    }

    let mut fb = vec![0.0f32; n_freqs * n_mels];
    for m in 0..n_mels {
        let f_left = hz_points[m];
        let f_center = hz_points[m + 1];
        let f_right = hz_points[m + 2];
        let bw = f_right - f_left;
        let slaney = if bw > 0.0 { 2.0 / bw } else { 0.0 };

        for (k, &freq) in bin_freqs.iter().enumerate() {
            let weight = if freq >= f_left && freq < f_center && f_center > f_left {
                (freq - f_left) / (f_center - f_left)
            } else if freq >= f_center && freq <= f_right && f_right > f_center {
                (f_right - freq) / (f_right - f_center)
            } else {
                0.0
            };
            if weight > 0.0 {
                fb[k * n_mels + m] = (weight * slaney) as f32;
            }
        }
    }
    fb
}

/// Sparse non-zero range for a single mel bin (accelerates `[201] x [201, 128]` by ~30x).
#[derive(Debug, Clone)]
struct SparseMelRow {
    k_start: usize,
    weights: Vec<f32>,
}

/// Exact 16 kHz, 128-bin Whisper / Qwen3-ASR log-mel spectrogram extractor.
///
/// Uses an exact mixed-radix 400-point Cooley-Tukey FFT (`400 = 16 x 25`) with precomputed
/// twiddle factors and sparse Slaney mel filterbank projection (~1 ms per 8 s clip).
pub struct MelExtractor {
    n_mels: usize,
    window: [f32; WHISPER_N_FFT],
    sparse_filters: Vec<SparseMelRow>,
    twiddle_400: [(f32, f32); WHISPER_N_FFT],
    twiddle_25: [(f32, f32); 25],
    twiddle_16: [(f32, f32); 8],
    twiddle_5: [(f32, f32); 5],
}

impl MelExtractor {
    /// Creates the standard 16 kHz / 128-bin / 400-FFT / 160-hop Whisper mel extractor.
    pub fn whisper_128() -> Self {
        let filters =
            build_whisper_mel_filters(WHISPER_SAMPLE_RATE, WHISPER_N_FFT, WHISPER_N_MELS);
        let window = build_whisper_hann_window(WHISPER_N_FFT);
        Self::from_filters(&filters, &window, WHISPER_N_MELS)
            .expect("built-in Whisper mel parameters are always valid")
    }

    /// Creates a mel extractor from pre-baked GGUF filterbank `[n_freqs, n_mels]` and Hann window `[400]`.
    pub fn from_filters(filters: &[f32], window: &[f32], n_mels: usize) -> Result<Self> {
        if window.len() != WHISPER_N_FFT {
            return Err(VulkanEngineError::Model(format!(
                "mel_window length {} != expected {}",
                window.len(),
                WHISPER_N_FFT
            )));
        }
        if filters.len() != WHISPER_N_FREQS * n_mels {
            return Err(VulkanEngineError::Model(format!(
                "mel_filters length {} != expected {}x{}",
                filters.len(),
                WHISPER_N_FREQS,
                n_mels
            )));
        }

        let mut win_arr = [0.0f32; WHISPER_N_FFT];
        win_arr.copy_from_slice(window);

        let mut sparse_filters = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let mut k_start = WHISPER_N_FREQS;
            let mut k_end = 0usize;
            for k in 0..WHISPER_N_FREQS {
                if filters[k * n_mels + m] != 0.0 {
                    k_start = k_start.min(k);
                    k_end = k_end.max(k + 1);
                }
            }
            if k_start >= k_end {
                sparse_filters.push(SparseMelRow {
                    k_start: 0,
                    weights: Vec::new(),
                });
            } else {
                let mut weights = Vec::with_capacity(k_end - k_start);
                for k in k_start..k_end {
                    weights.push(filters[k * n_mels + m]);
                }
                sparse_filters.push(SparseMelRow { k_start, weights });
            }
        }

        let mut twiddle_400 = [(0.0f32, 0.0f32); WHISPER_N_FFT];
        for (idx, slot) in twiddle_400.iter_mut().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (idx as f64) / (WHISPER_N_FFT as f64);
            *slot = (angle.cos() as f32, angle.sin() as f32);
        }

        let mut twiddle_25 = [(0.0f32, 0.0f32); 25];
        for (idx, slot) in twiddle_25.iter_mut().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (idx as f64) / 25.0;
            *slot = (angle.cos() as f32, angle.sin() as f32);
        }

        let mut twiddle_16 = [(0.0f32, 0.0f32); 8];
        for (idx, slot) in twiddle_16.iter_mut().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (idx as f64) / 16.0;
            *slot = (angle.cos() as f32, angle.sin() as f32);
        }

        let mut twiddle_5 = [(0.0f32, 0.0f32); 5];
        for (idx, slot) in twiddle_5.iter_mut().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * (idx as f64) / 5.0;
            *slot = (angle.cos() as f32, angle.sin() as f32);
        }

        Ok(Self {
            n_mels,
            window: win_arr,
            sparse_filters,
            twiddle_400,
            twiddle_25,
            twiddle_16,
            twiddle_5,
        })
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Computes exact Whisper-style normalized log-mel spectrogram `[n_mels, n_frames]` from
    /// 16 kHz mono PCM samples in `[-1.0, 1.0]`.
    pub fn extract(&self, pcm_16k: &[f32]) -> Result<MelSpectrogram> {
        if pcm_16k.is_empty() {
            return Err(VulkanEngineError::Model(
                "audio waveform cannot be empty".into(),
            ));
        }

        // Whisper STFT uses center=True with reflect padding of n_fft/2 = 200 on both ends
        // and drops the final frame so n_frames = n_samples / hop_length.
        let n_samples = pcm_16k.len();
        let n_frames = (n_samples / WHISPER_HOP_LENGTH).max(1);
        let pad = WHISPER_N_FFT / 2;

        // Build reflect-padded signal once for sequential frame reads without per-sample branching.
        let padded_len = (n_frames - 1) * WHISPER_HOP_LENGTH + WHISPER_N_FFT;
        let mut padded = vec![0.0f32; padded_len];
        for (i, dst) in padded.iter_mut().enumerate() {
            let src_idx = reflect_index(i as isize - pad as isize, n_samples);
            *dst = pcm_16k[src_idx];
        }

        let mut data = vec![0.0f32; self.n_mels * n_frames];
        let mut frame = [0.0f32; WHISPER_N_FFT];
        let mut power = [0.0f32; WHISPER_N_FREQS];
        let mut global_max = f32::NEG_INFINITY;

        for t in 0..n_frames {
            let start = t * WHISPER_HOP_LENGTH;
            let slice = &padded[start..start + WHISPER_N_FFT];
            for i in 0..WHISPER_N_FFT {
                frame[i] = slice[i] * self.window[i];
            }

            self.rfft_400_power(&frame, &mut power);

            for (m, row) in self.sparse_filters.iter().enumerate() {
                let mut acc = 0.0f32;
                let k0 = row.k_start;
                for (j, &w) in row.weights.iter().enumerate() {
                    acc += w * power[k0 + j];
                }
                let log_val = acc.max(1e-10).log10();
                if log_val > global_max {
                    global_max = log_val;
                }
                data[m * n_frames + t] = log_val;
            }
        }

        // Exact Whisper dynamic-range clamp & normalization:
        // log_spec = max(log_spec, global_max - 8.0)
        // log_spec = (log_spec + 4.0) / 4.0
        let floor = global_max - 8.0;
        for v in &mut data {
            *v = (v.max(floor) + 4.0) * 0.25;
        }

        Ok(MelSpectrogram {
            data,
            n_mels: self.n_mels,
            n_frames,
        })
    }

    /// Exact 400-point real-to-complex DFT power spectrum (`|X[k]|^2` for `k = 0..=200`)
    /// via Cooley-Tukey factorization `400 = 16 x 25` (`25 = 5 x 5`).
    #[inline]
    fn rfft_400_power(&self, x: &[f32; WHISPER_N_FFT], power: &mut [f32; WHISPER_N_FREQS]) {
        // Step 1: 16 independent 25-point DFTs (for n1 in 0..16, over n2 in 0..25),
        // followed by 400-point twiddle multiplication W_400^(n1 * k2).
        // Stored transposed as t_re[k2][n1], t_im[k2][n1] for contiguous 16-pt FFTs.
        let mut t_re = [[0.0f32; 16]; 25];
        let mut t_im = [[0.0f32; 16]; 25];

        for n1 in 0..16 {
            // 25-pt DFT via 5 x 5 Cooley-Tukey: n2 = 5*b + a, k2 = 5*p + q
            let mut s_re = [[0.0f32; 5]; 5];
            let mut s_im = [[0.0f32; 5]; 5];

            // 5 inner 5-pt real DFTs over b in 0..5 for each a in 0..5
            for a in 0..5 {
                let x0 = x[16 * a + n1];
                let x1 = x[16 * (5 + a) + n1];
                let x2 = x[16 * (10 + a) + n1];
                let x3 = x[16 * (15 + a) + n1];
                let x4 = x[16 * (20 + a) + n1];

                // Exact 5-pt DFT of real input [x0..x4]
                let t1 = x1 + x4;
                let t2 = x2 + x3;
                let t3 = x1 - x4;
                let t4 = x2 - x3;

                let (c1, s1) = self.twiddle_5[1]; // cos(-2pi/5), sin(-2pi/5)
                let (c2, s2) = self.twiddle_5[2]; // cos(-4pi/5), sin(-4pi/5)

                let y0_re = x0 + t1 + t2;
                let y1_re = x0 + c1 * t1 + c2 * t2;
                let y1_im = s1 * t3 + s2 * t4;
                let y2_re = x0 + c2 * t1 + c1 * t2;
                let y2_im = s2 * t3 - s1 * t4;

                // q=0..4, multiply by W_25^(a * q)
                let ys = [
                    (y0_re, 0.0),
                    (y1_re, y1_im),
                    (y2_re, y2_im),
                    (y2_re, -y2_im),
                    (y1_re, -y1_im),
                ];
                for (q, &(yr, yi)) in ys.iter().enumerate() {
                    let (wr, wi) = self.twiddle_25[(a * q) % 25];
                    s_re[q][a] = yr * wr - yi * wi;
                    s_im[q][a] = yr * wi + yi * wr;
                }
            }

            // 5 outer 5-pt complex DFTs over a in 0..5 for each q in 0..5 -> k2 = 5*p + q
            let (c1, s1) = self.twiddle_5[1];
            let (c2, s2) = self.twiddle_5[2];
            for q in 0..5 {
                let r = s_re[q];
                let im = s_im[q];

                let tr1 = r[1] + r[4];
                let tr2 = r[2] + r[3];
                let tr3 = r[1] - r[4];
                let tr4 = r[2] - r[3];

                let ti1 = im[1] + im[4];
                let ti2 = im[2] + im[3];
                let ti3 = im[1] - im[4];
                let ti4 = im[2] - im[3];

                let z0_re = r[0] + tr1 + tr2;
                let z0_im = im[0] + ti1 + ti2;

                let a1_re = r[0] + c1 * tr1 + c2 * tr2;
                let a1_im = im[0] + c1 * ti1 + c2 * ti2;
                let b1_re = -(s1 * ti3 + s2 * ti4);
                let b1_im = s1 * tr3 + s2 * tr4;

                let a2_re = r[0] + c2 * tr1 + c1 * tr2;
                let a2_im = im[0] + c2 * ti1 + c1 * ti2;
                let b2_re = -(s2 * ti3 - s1 * ti4);
                let b2_im = s2 * tr3 - s1 * tr4;

                let zs = [
                    (z0_re, z0_im),
                    (a1_re + b1_re, a1_im + b1_im),
                    (a2_re + b2_re, a2_im + b2_im),
                    (a2_re - b2_re, a2_im - b2_im),
                    (a1_re - b1_re, a1_im - b1_im),
                ];

                for (p, &(zr, zi)) in zs.iter().enumerate() {
                    let k2 = 5 * p + q;
                    let (wr, wi) = self.twiddle_400[(n1 * k2) % WHISPER_N_FFT];
                    t_re[k2][n1] = zr * wr - zi * wi;
                    t_im[k2][n1] = zr * wi + zi * wr;
                }
            }
        }

        // Step 2: 25 independent 16-point radix-2 FFTs -> k = 25*k1 + k2
        for k2 in 0..25 {
            let mut re = t_re[k2];
            let mut im = t_im[k2];
            fft_16_inplace(&mut re, &mut im, &self.twiddle_16);
            for k1 in 0..16 {
                let k = 25 * k1 + k2;
                if k < WHISPER_N_FREQS {
                    power[k] = re[k1] * re[k1] + im[k1] * im[k1];
                }
            }
        }
    }
}

#[inline]
fn fft_16_inplace(re: &mut [f32; 16], im: &mut [f32; 16], tw16: &[(f32, f32); 8]) {
    // Bit-reversal permutation for N=16
    const BITREV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let mut r = [0.0f32; 16];
    let mut i = [0.0f32; 16];
    for idx in 0..16 {
        r[idx] = re[BITREV[idx]];
        i[idx] = im[BITREV[idx]];
    }

    // Stage 1: len = 2
    for base in (0..16).step_by(2) {
        let ur = r[base];
        let ui = i[base];
        let vr = r[base + 1];
        let vi = i[base + 1];
        r[base] = ur + vr;
        i[base] = ui + vi;
        r[base + 1] = ur - vr;
        i[base + 1] = ui - vi;
    }

    // Stage 2: len = 4 (twiddles: 1, -i)
    for base in (0..16).step_by(4) {
        let ur0 = r[base];
        let ui0 = i[base];
        let vr0 = r[base + 2];
        let vi0 = i[base + 2];
        r[base] = ur0 + vr0;
        i[base] = ui0 + vi0;
        r[base + 2] = ur0 - vr0;
        i[base + 2] = ui0 - vi0;

        let ur1 = r[base + 1];
        let ui1 = i[base + 1];
        // Multiply by -i: (a + bi)*(-i) = b - ai
        let vr1 = i[base + 3];
        let vi1 = -r[base + 3];
        r[base + 1] = ur1 + vr1;
        i[base + 1] = ui1 + vi1;
        r[base + 3] = ur1 - vr1;
        i[base + 3] = ui1 - vi1;
    }

    // Stage 3: len = 8 (twiddles: tw16[0, 2, 4, 6])
    for base in (0..16).step_by(8) {
        for j in 0..4 {
            let (wr, wi) = tw16[j * 2];
            let tr = r[base + j + 4];
            let ti = i[base + j + 4];
            let vr = tr * wr - ti * wi;
            let vi = tr * wi + ti * wr;
            let ur = r[base + j];
            let ui = i[base + j];
            r[base + j] = ur + vr;
            i[base + j] = ui + vi;
            r[base + j + 4] = ur - vr;
            i[base + j + 4] = ui - vi;
        }
    }

    // Stage 4: len = 16 (twiddles: tw16[0..8])
    for j in 0..8 {
        let (wr, wi) = tw16[j];
        let tr = r[j + 8];
        let ti = i[j + 8];
        let vr = tr * wr - ti * wi;
        let vi = tr * wi + ti * wr;
        let ur = r[j];
        let ui = i[j];
        r[j] = ur + vr;
        i[j] = ui + vi;
        r[j + 8] = ur - vr;
        i[j + 8] = ui - vi;
    }

    *re = r;
    *im = i;
}

/// Reflect-padding index matching PyTorch `F.pad(..., mode="reflect")` around boundaries `0` and `len-1`.
#[inline]
fn reflect_index(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        }
        if idx > last {
            idx = 2 * last - idx;
        }
    }
    idx as usize
}

/// Loads a 16 kHz PCM WAV file from disk as mono `f32` samples normalized to `[-1.0, 1.0]`.
pub fn load_wav_pcm_16k(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    load_wav_pcm_16k_from_bytes(&bytes)
}

/// Parses a 16 kHz PCM (16-bit integer or 32-bit float) WAV byte slice into mono `f32` samples.
pub fn load_wav_pcm_16k_from_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(VulkanEngineError::Model(
            "invalid WAV header (missing RIFF/WAVE)".into(),
        ));
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_data: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            return Err(VulkanEngineError::Model(format!(
                "truncated WAV chunk {:?}",
                String::from_utf8_lossy(chunk_id)
            )));
        }
        let payload = &bytes[pos..pos + chunk_size];
        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(VulkanEngineError::Model("truncated WAV fmt chunk".into()));
            }
            audio_format = u16::from_le_bytes(payload[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(payload[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(payload[14..16].try_into().unwrap());
        } else if chunk_id == b"data" {
            pcm_data = Some(payload);
        }
        // WAV chunks are padded to even byte boundaries.
        pos += chunk_size + (chunk_size & 1);
    }

    if sample_rate != WHISPER_SAMPLE_RATE as u32 {
        return Err(VulkanEngineError::Model(format!(
            "unsupported WAV sample rate {sample_rate} Hz (expected {} Hz)",
            WHISPER_SAMPLE_RATE
        )));
    }
    if channels == 0 {
        return Err(VulkanEngineError::Model("WAV has 0 channels".into()));
    }
    let data = pcm_data.ok_or_else(|| VulkanEngineError::Model("WAV missing data chunk".into()))?;
    let ch = channels as usize;

    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            let n_frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                    sum += f32::from(s) / 32768.0;
                }
                out.push(sum / (ch as f32));
            }
            Ok(out)
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            let n_frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[c * 4..c * 4 + 4].try_into().unwrap());
                    sum += s;
                }
                out.push(sum / (ch as f32));
            }
            Ok(out)
        }
        (fmt, bits) => Err(VulkanEngineError::Model(format!(
            "unsupported WAV format={fmt}, bits_per_sample={bits} (expected 16-bit PCM or 32-bit float)"
        ))),
    }
}

/// Generates sinusoidal positional embeddings `[length, channels]` matching Qwen3-ASR's
/// `SinusoidsPositionEmbedding(length, channels, max_timescale=10000)`.
pub fn build_sinusoidal_pos_emb(length: usize, channels: usize) -> Vec<f32> {
    assert!(channels.is_multiple_of(2) && channels >= 2);
    let half = channels / 2;
    let log_timescale_increment = 10_000.0_f64.ln() / ((half - 1) as f64);
    let mut inv_timescales = Vec::with_capacity(half);
    for j in 0..half {
        inv_timescales.push((-log_timescale_increment * (j as f64)).exp());
    }

    let mut out = vec![0.0f32; length * channels];
    for pos in 0..length {
        let p = pos as f64;
        let row = &mut out[pos * channels..(pos + 1) * channels];
        for j in 0..half {
            let angle = p * inv_timescales[j];
            row[j] = angle.sin() as f32;
            row[half + j] = angle.cos() as f32;
        }
    }
    out
}
