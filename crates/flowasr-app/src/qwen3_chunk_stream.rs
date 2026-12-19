//! Prototype native `Qwen3-ASR-0.6B` chunk-based streaming recognizer with prefix rollback.
//!
//! Runs chunked GPU recognition asynchronously on a dedicated background worker so WASAPI audio
//! capture, VAD pause detection, bottom status capsule animation, and `Esc` cancellation stay
//! responsive while chunks evaluate on the Radeon 780M.

use flowasr_asr_stream::{PauseSegmentDetector, SegmentAudio, VadConfig};
use flowasr_core::domain::{PersonalVocabulary, Segment, StreamingUpdate};
use flowasr_core::traits::{InferenceError, StreamingAsr};
use flowasr_vulkan::{
    AsrModelVariant, Qwen3ChunkStreamConfig, Qwen3ChunkStreamState, VulkanGpuBackend,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const SAMPLE_RATE_HZ: u64 = 16_000;
/// Maximum continuous speech duration inside one Segment before forcing a clean Segment cut
/// (leaves comfortable headroom below `Qwen3AsrEngine`'s 32-second audio encoder buffer cap).
const MAX_CHUNK_SEGMENT_SAMPLES: usize = 30 * 16_000;
/// Minimum allowed chunk interval to prevent pathological tight-loop GPU thrashing.
const MIN_CHUNK_STEP_MS: u64 = 300;

/// Thin seam encapsulating a single `Qwen3-ASR-0.6B` chunk-streaming step so
/// `Qwen3ChunkStreamingAsr` can run on either the real Vulkan GPU backend or an in-memory fake.
pub trait ChunkAsrStepRunner: Send + Sync + 'static {
    fn transcribe_chunk_step(
        &self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        state: &mut Qwen3ChunkStreamState,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<String, InferenceError>;
}

impl ChunkAsrStepRunner for VulkanGpuBackend {
    fn transcribe_chunk_step(
        &self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        state: &mut Qwen3ChunkStreamState,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<String, InferenceError> {
        self.transcribe_chunk_step(pcm_16k, vocab, state, stream_cfg)
            .map(|tx| tx.text)
    }
}

/// Runs chunk-streaming steps against a specific `Qwen3-ASR` variant (`0.6B` or `1.7B`) on the
/// shared `VulkanGpuBackend`.
pub struct VulkanVariantChunkRunner {
    gpu: Arc<VulkanGpuBackend>,
    variant: AsrModelVariant,
}

impl VulkanVariantChunkRunner {
    pub fn new(gpu: Arc<VulkanGpuBackend>, variant: AsrModelVariant) -> Self {
        Self { gpu, variant }
    }
}

impl ChunkAsrStepRunner for VulkanVariantChunkRunner {
    fn transcribe_chunk_step(
        &self,
        pcm_16k: &[f32],
        vocab: &PersonalVocabulary,
        state: &mut Qwen3ChunkStreamState,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Result<String, InferenceError> {
        self.gpu
            .transcribe_chunk_step_for_variant(self.variant, pcm_16k, vocab, state, stream_cfg)
            .map(|tx| tx.text)
    }
}

struct PendingChunkJob {
    generation: u64,
    pcm_16k: Vec<f32>,
    is_final: bool,
}

struct WorkerShared {
    /// Latest intermediate chunk snapshot (coalesces automatically if the GPU is still busy).
    pending_chunk: Option<PendingChunkJob>,
    /// Final flush job for a completed Segment (takes priority over intermediate chunks).
    pending_final: Option<PendingChunkJob>,
    /// Monotonic generation identifying the active Segment; stale jobs are dropped immediately.
    generation: u64,
    /// Most recent finished intermediate decode result for `generation`.
    latest_partial: Option<(u64, Result<String, InferenceError>)>,
    /// Completed final decode result matching `generation`.
    final_result: Option<(u64, Result<String, InferenceError>)>,
    /// Signals the background worker thread to exit cleanly.
    shutdown: bool,
}

/// Prototype `StreamingAsr` implementation driven directly by `Qwen3-ASR-0.6B` chunk-based
/// streaming with official prefix rollback (`unfixed_chunk_num` + `unfixed_token_num`).
pub struct Qwen3ChunkStreamingAsr {
    vad: PauseSegmentDetector,
    chunk_step_samples: usize,
    last_dispatched_samples: usize,
    last_emitted_text: String,
    shared: Arc<(Mutex<WorkerShared>, Condvar, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Qwen3ChunkStreamingAsr {
    pub fn new<R: ChunkAsrStepRunner>(
        runner: Arc<R>,
        vad_config: VadConfig,
        vocab: PersonalVocabulary,
        chunk_size_ms: u64,
        stream_cfg: Qwen3ChunkStreamConfig,
    ) -> Self {
        let clamped_ms = chunk_size_ms.max(MIN_CHUNK_STEP_MS);
        let chunk_step_samples = ((clamped_ms.saturating_mul(SAMPLE_RATE_HZ)) / 1000) as usize;

        let shared = Arc::new((
            Mutex::new(WorkerShared {
                pending_chunk: None,
                pending_final: None,
                generation: 0,
                latest_partial: None,
                final_result: None,
                shutdown: false,
            }),
            Condvar::new(), // work_cv
            Condvar::new(), // result_cv
        ));

        let shared_for_worker = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("flowasr-qwen3-chunk-worker".to_string())
            .spawn(move || {
                run_chunk_worker(runner, vocab, stream_cfg, shared_for_worker);
            })
            .expect("spawn flowasr-qwen3-chunk-worker thread");

        Self {
            vad: PauseSegmentDetector::new(vad_config),
            chunk_step_samples,
            last_dispatched_samples: 0,
            last_emitted_text: String::new(),
            shared,
            worker: Some(worker),
        }
    }

    fn current_generation(&self) -> u64 {
        self.shared
            .0
            .lock()
            .map(|g| g.generation)
            .unwrap_or_default()
    }

    fn finish_segment(&mut self, seg_audio: SegmentAudio) -> Result<Segment, InferenceError> {
        let (lock, work_cv, result_cv) = &*self.shared;
        let final_text = {
            let mut st = lock.lock().map_err(|_| {
                InferenceError::Execution("Qwen3 chunk worker lock poisoned".to_string())
            })?;
            let gen = st.generation;
            // Supersede any stale intermediate chunk with the definitive full-Segment audio.
            st.pending_chunk = None;
            st.final_result = None;
            st.pending_final = Some(PendingChunkJob {
                generation: gen,
                pcm_16k: seg_audio.audio_pcm_16k.clone(),
                is_final: true,
            });
            work_cv.notify_one();

            while !st.shutdown {
                if let Some((res_gen, _)) = st.final_result.as_ref() {
                    if *res_gen == gen {
                        break;
                    }
                }
                st = result_cv.wait(st).map_err(|_| {
                    InferenceError::Execution("Qwen3 chunk worker lock poisoned".to_string())
                })?;
            }

            let outcome = st
                .final_result
                .take()
                .map(|(_, res)| res)
                .unwrap_or_else(|| Ok(self.last_emitted_text.clone()));

            // Advance generation cleanly for the next Segment.
            st.generation = st.generation.wrapping_add(1);
            st.latest_partial = None;
            st.pending_chunk = None;
            outcome?
        };

        self.last_dispatched_samples = 0;
        self.last_emitted_text.clear();

        Ok(Segment {
            index: seg_audio.index,
            audio_pcm_16k: seg_audio.audio_pcm_16k,
            live_stream_text: final_text,
        })
    }
}

impl StreamingAsr for Qwen3ChunkStreamingAsr {
    fn accept_waveform_16k(&mut self, samples: &[f32]) -> Result<StreamingUpdate, InferenceError> {
        let vad_update = self.vad.process_frame(samples);

        // Enforce a clean Segment boundary before reaching Qwen3-ASR's 32s audio-encoder limit.
        let completed_audio = match vad_update.completed_segment {
            Some(seg) => Some(seg),
            None if self.vad.is_in_speech()
                && self.vad.current_segment_pcm().len() >= MAX_CHUNK_SEGMENT_SAMPLES =>
            {
                self.vad.flush()
            }
            None => None,
        };

        if let Some(seg_audio) = completed_audio {
            let segment = self.finish_segment(seg_audio)?;
            return Ok(StreamingUpdate {
                live_stream_delta: String::new(),
                live_stream_replace: None,
                completed_segment: Some(segment),
                audio_level: vad_update.audio_level,
                is_speech: Some(vad_update.is_speech),
                long_silence_auto_stop: vad_update.long_silence_auto_stop,
            });
        }

        // Dispatch a new chunk snapshot once enough fresh audio has accumulated in this Segment.
        if self.vad.is_in_speech() {
            let current_len = self.vad.current_segment_pcm().len();
            if current_len >= self.chunk_step_samples
                && current_len.saturating_sub(self.last_dispatched_samples)
                    >= self.chunk_step_samples
            {
                let snapshot = self.vad.current_segment_pcm().to_vec();
                let (lock, work_cv, _) = &*self.shared;
                if let Ok(mut st) = lock.lock() {
                    let gen = st.generation;
                    st.pending_chunk = Some(PendingChunkJob {
                        generation: gen,
                        pcm_16k: snapshot,
                        is_final: false,
                    });
                    work_cv.notify_one();
                }
                self.last_dispatched_samples = current_len;
            }
        }

        // Poll any completed intermediate chunk result without blocking audio capture.
        let mut live_stream_replace = None;
        let gen = self.current_generation();
        let partial = self
            .shared
            .0
            .lock()
            .ok()
            .and_then(|mut st| st.latest_partial.take());
        if let Some((res_gen, outcome)) = partial {
            if res_gen == gen {
                let text = outcome?;
                if !text.is_empty() && text != self.last_emitted_text {
                    self.last_emitted_text = text.clone();
                    live_stream_replace = Some(text);
                }
            }
        }

        Ok(StreamingUpdate {
            live_stream_delta: String::new(),
            live_stream_replace,
            completed_segment: None,
            audio_level: vad_update.audio_level,
            is_speech: Some(vad_update.is_speech),
            long_silence_auto_stop: vad_update.long_silence_auto_stop,
        })
    }

    fn flush_segment(&mut self) -> Result<Option<Segment>, InferenceError> {
        let Some(seg_audio) = self.vad.flush() else {
            return Ok(None);
        };
        let segment = self.finish_segment(seg_audio)?;
        Ok(Some(segment))
    }

    fn reset(&mut self) {
        self.vad.reset();
        self.last_dispatched_samples = 0;
        self.last_emitted_text.clear();
        let (lock, _, result_cv) = &*self.shared;
        if let Ok(mut st) = lock.lock() {
            st.generation = st.generation.wrapping_add(1);
            st.pending_chunk = None;
            st.pending_final = None;
            st.latest_partial = None;
            st.final_result = None;
            result_cv.notify_all();
        }
    }
}

impl Drop for Qwen3ChunkStreamingAsr {
    fn drop(&mut self) {
        let (lock, work_cv, result_cv) = &*self.shared;
        if let Ok(mut st) = lock.lock() {
            st.shutdown = true;
            st.pending_chunk = None;
            st.pending_final = None;
            work_cv.notify_all();
            result_cv.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn run_chunk_worker<R: ChunkAsrStepRunner>(
    runner: Arc<R>,
    vocab: PersonalVocabulary,
    stream_cfg: Qwen3ChunkStreamConfig,
    shared: Arc<(Mutex<WorkerShared>, Condvar, Condvar)>,
) {
    let (lock, work_cv, result_cv) = &*shared;
    let mut state = Qwen3ChunkStreamState::default();
    let mut state_generation: u64 = 0;
    let mut last_decoded_samples: usize = 0;

    loop {
        let job = {
            let Ok(mut st) = lock.lock() else {
                return;
            };
            while !st.shutdown && st.pending_final.is_none() && st.pending_chunk.is_none() {
                st = match work_cv.wait(st) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
            if st.shutdown {
                return;
            }
            // Always prioritize final Segment completion over intermediate chunks.
            if let Some(final_job) = st.pending_final.take() {
                final_job
            } else if let Some(chunk_job) = st.pending_chunk.take() {
                chunk_job
            } else {
                continue;
            }
        };

        if job.generation != state_generation {
            state.reset();
            state_generation = job.generation;
            last_decoded_samples = 0;
        }

        // Skip stale jobs from an already cancelled/completed Segment.
        let is_stale = lock
            .lock()
            .map(|st| st.shutdown || job.generation != st.generation)
            .unwrap_or(true);
        if is_stale {
            continue;
        }

        let outcome = if job.is_final
            && last_decoded_samples >= job.pcm_16k.len()
            && !state.text.is_empty()
        {
            Ok(state.text.clone())
        } else {
            let res = runner.transcribe_chunk_step(&job.pcm_16k, &vocab, &mut state, stream_cfg);
            if res.is_ok() {
                last_decoded_samples = job.pcm_16k.len();
            }
            res
        };

        if let Ok(mut st) = lock.lock() {
            if job.is_final {
                if job.generation == st.generation {
                    st.final_result = Some((job.generation, outcome));
                    result_cv.notify_all();
                }
                state.reset();
                last_decoded_samples = 0;
            } else if job.generation == st.generation {
                st.latest_partial = Some((job.generation, outcome));
            }
        }
    }
}
