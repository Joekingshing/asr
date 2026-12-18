use crate::domain::{Segment, StreamingUpdate};
use crate::traits::{
    GpuLifecycle, InferenceBackend, InferenceError, RevisionEngine, SecondPassAsr, StreamingAsr,
    StreamingAsrFactory,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// Default simulated bilingual + emoji Live Stream fragments used by the walking skeleton
/// before live microphone capture and Streaming Zipformer ASR are wired in.
pub const DEFAULT_PLACEHOLDER_DELTAS: &[&str] = &[
    "你好，",
    "FlowASR ",
    "Rust ",
    "Live Stream ",
    "🚀 ",
    "测试完成。",
];

/// Walking-skeleton `InferenceBackend` emitting simulated bilingual Chinese-English and non-BMP
/// Unicode Live Stream text on each incoming audio tick, with zero model weight dependencies.
pub struct PlaceholderInferenceBackend {
    factory: PlaceholderStreamingFactory,
    gpu: NoopGpuLifecycle,
}

impl PlaceholderInferenceBackend {
    pub fn new(deltas: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let items: Vec<String> = deltas.into_iter().map(Into::into).collect();
        Self {
            factory: PlaceholderStreamingFactory { deltas: items },
            gpu: NoopGpuLifecycle {
                loaded: AtomicBool::new(false),
            },
        }
    }
}

impl Default for PlaceholderInferenceBackend {
    fn default() -> Self {
        Self::new(DEFAULT_PLACEHOLDER_DELTAS.iter().copied())
    }
}

impl InferenceBackend for PlaceholderInferenceBackend {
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

struct PlaceholderStreamingFactory {
    deltas: Vec<String>,
}

impl StreamingAsrFactory for PlaceholderStreamingFactory {
    fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        Ok(Box::new(PlaceholderStreamingAsr {
            deltas: self.deltas.clone(),
            cursor: 0,
            emitted_text: String::new(),
        }))
    }
}

struct PlaceholderStreamingAsr {
    deltas: Vec<String>,
    cursor: usize,
    emitted_text: String,
}

impl StreamingAsr for PlaceholderStreamingAsr {
    fn accept_waveform_16k(&mut self, _samples: &[f32]) -> Result<StreamingUpdate, InferenceError> {
        if self.cursor < self.deltas.len() {
            let delta = self.deltas[self.cursor].clone();
            self.cursor += 1;
            self.emitted_text.push_str(&delta);
            Ok(StreamingUpdate {
                live_stream_delta: delta,
                completed_segment: None,
                audio_level: 0.35,
            })
        } else {
            Ok(StreamingUpdate {
                live_stream_delta: String::new(),
                completed_segment: None,
                audio_level: 0.05,
            })
        }
    }

    fn flush_segment(&mut self) -> Result<Option<Segment>, InferenceError> {
        if self.emitted_text.is_empty() {
            return Ok(None);
        }
        let text = std::mem::take(&mut self.emitted_text);
        Ok(Some(Segment {
            index: 0,
            audio_pcm_16k: Vec::new(),
            live_stream_text: text,
        }))
    }

    fn reset(&mut self) {
        self.cursor = 0;
        self.emitted_text.clear();
    }
}

struct NoopGpuLifecycle {
    loaded: AtomicBool,
}

impl GpuLifecycle for NoopGpuLifecycle {
    fn load(&self) -> Result<(), InferenceError> {
        self.loaded.store(true, Ordering::Release);
        Ok(())
    }

    fn unload(&self) -> Result<(), InferenceError> {
        self.loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn estimated_vram_bytes(&self) -> u64 {
        0
    }
}
