//! Pause-based Segment boundary detector (VAD) and real-time mic amplitude meter.

use std::collections::VecDeque;

/// Configuration for the pause-based Segment boundary detector.
#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    /// Input audio sample rate in Hz (default 16,000 Hz).
    pub sample_rate_hz: u32,
    /// Continuous trailing silence required after speech before emitting a Segment (default 800 ms).
    pub pause_silence_ms: u64,
    /// RMS energy threshold above which speech onset triggers.
    pub speech_rms_threshold: f32,
    /// Hysteresis RMS threshold keeping active speech alive on softer trailing vowels.
    pub release_rms_threshold: f32,
    /// Pre-speech audio kept in a lookback ring buffer so initial consonants are never clipped.
    pub pre_speech_lookback_ms: u64,
    /// Trailing audio preserved after the last voiced frame so final syllables are never clipped.
    pub tail_padding_ms: u64,
    /// Minimum voiced speech duration required before a pause emits a Segment.
    pub min_speech_ms: u64,
    /// Optional continuous silence timeout (seconds) signaling auto-stop; disabled (`None`) by default.
    pub long_silence_auto_stop_secs: Option<u64>,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            pause_silence_ms: 800,
            speech_rms_threshold: 0.015,
            release_rms_threshold: 0.008,
            pre_speech_lookback_ms: 300,
            tail_padding_ms: 300,
            min_speech_ms: 80,
            long_silence_auto_stop_secs: None,
        }
    }
}

/// Completed pause-delimited Segment audio buffer emitted by `PauseSegmentDetector`.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentAudio {
    pub index: usize,
    pub audio_pcm_16k: Vec<f32>,
}

/// Per-frame output from `PauseSegmentDetector::process_frame`.
#[derive(Debug, Clone, PartialEq)]
pub struct VadUpdate {
    /// Real-time normalized microphone amplitude in `[0.0, 1.0]`.
    pub audio_level: f32,
    /// `true` while active speech is detected (with hysteresis).
    pub is_speech: bool,
    /// Emitted once trailing silence reaches `pause_silence_ms` after speech.
    pub completed_segment: Option<SegmentAudio>,
    /// `true` if continuous silence reached `long_silence_auto_stop_secs`.
    pub long_silence_auto_stop: bool,
}

/// Computes normalized perceptual microphone amplitude in `[0.0, 1.0]` from a PCM frame.
pub fn compute_audio_level(samples: &[f32]) -> f32 {
    let rms = compute_rms(samples);
    if rms <= 1e-6 {
        return 0.0;
    }
    // Map RMS monotonically into [0.0, 1.0] using a smooth log-like curve so typical speech
    // (RMS 0.02..0.25) has strong visual contrast while quiet noise stays near 0.0.
    let db = 20.0 * rms.log10(); // -120 dB .. 0 dB
    let normalized = (db + 60.0) / 54.0; // -60 dB -> 0.0, -6 dB (rms ~0.5) -> 1.0
    normalized.clamp(0.0, 1.0)
}

/// Computes raw root-mean-square amplitude of a PCM slice.
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Stateful pause-based Segment boundary detector with pre-speech lookback and tail padding.
pub struct PauseSegmentDetector {
    config: VadConfig,
    lookback_capacity: usize,
    pause_silence_samples: usize,
    tail_padding_samples: usize,
    min_speech_samples: usize,
    lookback: VecDeque<f32>,
    segment_pcm: Vec<f32>,
    in_speech: bool,
    speech_samples_in_segment: usize,
    trailing_silence_samples: usize,
    continuous_silence_samples: u64,
    next_segment_index: usize,
}

impl PauseSegmentDetector {
    pub fn new(config: VadConfig) -> Self {
        let sr = u64::from(config.sample_rate_hz.max(1));
        let lookback_capacity = (config.pre_speech_lookback_ms.saturating_mul(sr) / 1000) as usize;
        let pause_silence_samples = (config.pause_silence_ms.saturating_mul(sr) / 1000) as usize;
        let tail_padding_samples = (config.tail_padding_ms.saturating_mul(sr) / 1000) as usize;
        let min_speech_samples = (config.min_speech_ms.saturating_mul(sr) / 1000) as usize;

        Self {
            config,
            lookback_capacity,
            pause_silence_samples,
            tail_padding_samples,
            min_speech_samples,
            lookback: VecDeque::with_capacity(lookback_capacity.saturating_add(1600)),
            segment_pcm: Vec::new(),
            in_speech: false,
            speech_samples_in_segment: 0,
            trailing_silence_samples: 0,
            continuous_silence_samples: 0,
            next_segment_index: 0,
        }
    }

    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    /// Returns `true` when active speech is currently buffered inside the current Segment.
    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// Read-only view of the accumulated 16 kHz PCM audio for the in-progress Segment.
    pub fn current_segment_pcm(&self) -> &[f32] {
        &self.segment_pcm
    }

    /// Processes a frame of 16 kHz mono PCM samples.
    pub fn process_frame(&mut self, samples: &[f32]) -> VadUpdate {
        if samples.is_empty() {
            return VadUpdate {
                audio_level: 0.0,
                is_speech: self.in_speech,
                completed_segment: None,
                long_silence_auto_stop: false,
            };
        }

        let rms = compute_rms(samples);
        let audio_level = compute_audio_level(samples);

        // Hysteresis prevents premature drop-outs during soft trailing vowels/fricatives.
        let frame_voiced = if self.in_speech && self.trailing_silence_samples == 0 {
            rms >= self.config.release_rms_threshold
        } else {
            rms >= self.config.speech_rms_threshold
        };

        let mut completed_segment = None;

        if frame_voiced {
            self.continuous_silence_samples = 0;
            if !self.in_speech {
                self.in_speech = true;
                self.speech_samples_in_segment = 0;
                self.trailing_silence_samples = 0;
                self.segment_pcm.clear();
                // Prepend pre-speech lookback ring buffer so soft initial consonants are preserved.
                self.segment_pcm.extend(self.lookback.drain(..));
            }
            self.segment_pcm.extend_from_slice(samples);
            self.speech_samples_in_segment =
                self.speech_samples_in_segment.saturating_add(samples.len());
            self.trailing_silence_samples = 0;
        } else {
            self.continuous_silence_samples = self
                .continuous_silence_samples
                .saturating_add(samples.len() as u64);

            if self.in_speech {
                self.segment_pcm.extend_from_slice(samples);
                self.trailing_silence_samples =
                    self.trailing_silence_samples.saturating_add(samples.len());

                if self.trailing_silence_samples >= self.pause_silence_samples {
                    if self.speech_samples_in_segment >= self.min_speech_samples {
                        completed_segment = Some(self.finalize_current_segment());
                    } else {
                        // Discard sub-threshold click/pop without emitting an empty Segment.
                        self.in_speech = false;
                        self.segment_pcm.clear();
                        self.speech_samples_in_segment = 0;
                        self.trailing_silence_samples = 0;
                    }
                    self.push_lookback(samples);
                }
            } else {
                self.push_lookback(samples);
            }
        }

        let long_silence_auto_stop = self
            .config
            .long_silence_auto_stop_secs
            .filter(|&secs| secs > 0)
            .is_some_and(|secs| {
                let threshold = secs.saturating_mul(u64::from(self.config.sample_rate_hz));
                self.continuous_silence_samples >= threshold
            });

        VadUpdate {
            audio_level,
            is_speech: self.in_speech && self.trailing_silence_samples == 0,
            completed_segment,
            long_silence_auto_stop,
        }
    }

    /// Flushes any buffered active speech at the end of a Dictation Session without clipping.
    pub fn flush(&mut self) -> Option<SegmentAudio> {
        if !self.in_speech || self.speech_samples_in_segment < self.min_speech_samples {
            self.in_speech = false;
            self.segment_pcm.clear();
            self.speech_samples_in_segment = 0;
            self.trailing_silence_samples = 0;
            return None;
        }
        Some(self.finalize_current_segment())
    }

    /// Resets all buffers and segment counters for a fresh Dictation Session.
    pub fn reset(&mut self) {
        self.lookback.clear();
        self.segment_pcm.clear();
        self.in_speech = false;
        self.speech_samples_in_segment = 0;
        self.trailing_silence_samples = 0;
        self.continuous_silence_samples = 0;
        self.next_segment_index = 0;
    }

    fn finalize_current_segment(&mut self) -> SegmentAudio {
        // Trim excess dead silence beyond `tail_padding_samples` while keeping full tail padding
        // after the last voiced frame so final syllables are never clipped.
        let excess_silence = self
            .trailing_silence_samples
            .saturating_sub(self.tail_padding_samples);
        let keep_len = self.segment_pcm.len().saturating_sub(excess_silence);
        self.segment_pcm.truncate(keep_len);

        let audio_pcm_16k = std::mem::take(&mut self.segment_pcm);
        let index = self.next_segment_index;
        self.next_segment_index += 1;

        self.in_speech = false;
        self.speech_samples_in_segment = 0;
        self.trailing_silence_samples = 0;

        SegmentAudio {
            index,
            audio_pcm_16k,
        }
    }

    fn push_lookback(&mut self, samples: &[f32]) {
        if self.lookback_capacity == 0 {
            return;
        }
        if samples.len() >= self.lookback_capacity {
            self.lookback.clear();
            self.lookback
                .extend(&samples[samples.len() - self.lookback_capacity..]);
            return;
        }
        let overflow = (self.lookback.len() + samples.len()).saturating_sub(self.lookback_capacity);
        if overflow > 0 {
            self.lookback.drain(..overflow);
        }
        self.lookback.extend(samples.iter().copied());
    }
}
