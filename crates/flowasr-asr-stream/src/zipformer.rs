//! Statically linked pure-Rust Streaming Zipformer Bilingual (zh-en) recognizer
//! implementing `flowasr_core::traits::{StreamingAsrFactory, StreamingAsr}` with
//! ZERO dependency on `onnxruntime.dll`.

use crate::fbank::{FbankConfig, OnlineFbank};
use crate::onnx_runtime::{OnnxError, OnnxSession, OnnxTensor};
use crate::vad::{PauseSegmentDetector, VadConfig};
use flowasr_core::domain::{Segment, StreamingUpdate};
use flowasr_core::traits::{InferenceError, StreamingAsr, StreamingAsrFactory};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TAIL_PADDING_SAMPLES_16K: usize = 10_240; // 0.64 s = 2 Zipformer windows

#[derive(Debug, Clone)]
struct ZipformerMetadata {
    decode_window_frames: usize,
    input_frames: usize,
    num_encoder_layers: Vec<usize>,
    encoder_dims: Vec<usize>,
    attention_dims: Vec<usize>,
    cnn_module_kernels: Vec<usize>,
    left_context_len: Vec<usize>,
    context_size: usize,
}

impl ZipformerMetadata {
    fn from_sessions(encoder: &OnnxSession, decoder: &OnnxSession) -> Result<Self, InferenceError> {
        let meta = encoder.metadata();
        let decode_window_frames = parse_meta_usize(meta, "decode_chunk_len", 32)?;
        let input_frames = parse_meta_usize(meta, "T", 39)?;
        let num_encoder_layers =
            parse_meta_usize_list(meta, "num_encoder_layers", &[2, 4, 3, 2, 4])?;
        let encoder_dims =
            parse_meta_usize_list(meta, "encoder_dims", &[384, 384, 384, 384, 384])?;
        let attention_dims =
            parse_meta_usize_list(meta, "attention_dims", &[192, 192, 192, 192, 192])?;
        let cnn_module_kernels =
            parse_meta_usize_list(meta, "cnn_module_kernels", &[31, 31, 31, 31, 31])?;
        let left_context_len =
            parse_meta_usize_list(meta, "left_context_len", &[64, 32, 16, 8, 32])?;

        let context_size = parse_meta_usize(decoder.metadata(), "context_size", 2)?;

        let stacks = num_encoder_layers.len();
        if encoder_dims.len() != stacks
            || attention_dims.len() != stacks
            || cnn_module_kernels.len() != stacks
            || left_context_len.len() != stacks
        {
            return Err(InferenceError::Execution(
                "inconsistent Zipformer stack dimensions in ONNX metadata".to_string(),
            ));
        }

        Ok(Self {
            decode_window_frames,
            input_frames,
            num_encoder_layers,
            encoder_dims,
            attention_dims,
            cnn_module_kernels,
            left_context_len,
            context_size,
        })
    }

    fn initial_encoder_states(&self) -> Vec<OnnxTensor> {
        let stacks = self.num_encoder_layers.len();
        let mut states = Vec::with_capacity(stacks * 7);
        for &l in &self.num_encoder_layers {
            states.push(OnnxTensor::zeros_i64(vec![l, 1]));
        }
        for (&l, &d) in self.num_encoder_layers.iter().zip(&self.encoder_dims) {
            states.push(OnnxTensor::zeros_f32(vec![l, 1, d]));
        }
        for ((&l, &c), &ad) in self
            .num_encoder_layers
            .iter()
            .zip(&self.left_context_len)
            .zip(&self.attention_dims)
        {
            states.push(OnnxTensor::zeros_f32(vec![l, c, 1, ad]));
        }
        for ((&l, &c), &ad) in self
            .num_encoder_layers
            .iter()
            .zip(&self.left_context_len)
            .zip(&self.attention_dims)
        {
            states.push(OnnxTensor::zeros_f32(vec![l, c, 1, ad / 2]));
        }
        for ((&l, &c), &ad) in self
            .num_encoder_layers
            .iter()
            .zip(&self.left_context_len)
            .zip(&self.attention_dims)
        {
            states.push(OnnxTensor::zeros_f32(vec![l, c, 1, ad / 2]));
        }
        for ((&l, &d), &k) in self
            .num_encoder_layers
            .iter()
            .zip(&self.encoder_dims)
            .zip(&self.cnn_module_kernels)
        {
            states.push(OnnxTensor::zeros_f32(vec![l, 1, d, k.saturating_sub(1)]));
        }
        for ((&l, &d), &k) in self
            .num_encoder_layers
            .iter()
            .zip(&self.encoder_dims)
            .zip(&self.cnn_module_kernels)
        {
            states.push(OnnxTensor::zeros_f32(vec![l, 1, d, k.saturating_sub(1)]));
        }
        states
    }
}

struct ZipformerEngine {
    encoder: OnnxSession,
    decoder: OnnxSession,
    joiner: OnnxSession,
    meta: ZipformerMetadata,
    tokens: Vec<String>,
    initial_decoder_out: OnnxTensor,
}

impl ZipformerEngine {
    fn load(model_dir: &Path) -> Result<Self, InferenceError> {
        if !model_dir.exists() {
            return Err(InferenceError::ModelMissing(format!(
                "Streaming Zipformer model directory not found: {}",
                model_dir.display()
            )));
        }

        let encoder_path = resolve_model_asset(model_dir, "encoder", true)?;
        let decoder_path = resolve_model_asset(model_dir, "decoder", false)?;
        let joiner_path = resolve_model_asset(model_dir, "joiner", true)?;
        let tokens_path = model_dir.join("tokens.txt");
        if !tokens_path.is_file() {
            return Err(InferenceError::ModelMissing(format!(
                "missing tokens.txt in {}",
                model_dir.display()
            )));
        }

        let tokens = load_tokens(&tokens_path)?;
        // 2 threads minimize synchronization overhead on Zipformer's 384-dim GEMMs (~22-28 ms/window).
        let encoder = OnnxSession::load_file(&encoder_path, 2).map_err(map_onnx_err)?;
        let decoder = OnnxSession::load_file(&decoder_path, 1).map_err(map_onnx_err)?;
        let joiner = OnnxSession::load_file(&joiner_path, 1).map_err(map_onnx_err)?;
        let meta = ZipformerMetadata::from_sessions(&encoder, &decoder)?;

        let initial_hyp = vec![0i64; meta.context_size];
        let initial_decoder_out = run_decoder(&decoder, &initial_hyp)?;

        Ok(Self {
            encoder,
            decoder,
            joiner,
            meta,
            tokens,
            initial_decoder_out,
        })
    }
}

/// Warm-resident factory for the statically linked pure-Rust Streaming Zipformer Bilingual recognizer.
///
/// Model weights are loaded and prepacked ONCE on startup and shared across Dictation Sessions
/// via `Arc`, yielding zero cold-start delay when pressing the Trigger Hotkey.
#[derive(Clone)]
pub struct StreamingZipformerFactory {
    engine: Arc<ZipformerEngine>,
    vad_config: VadConfig,
}

impl StreamingZipformerFactory {
    /// Loads `encoder`, `decoder`, `joiner`, and `tokens.txt` from `model_dir` into warm memory.
    pub fn load(model_dir: &Path, vad_config: VadConfig) -> Result<Self, InferenceError> {
        let engine = ZipformerEngine::load(model_dir)?;
        Ok(Self {
            engine: Arc::new(engine),
            vad_config,
        })
    }

    /// Returns the active SIMD GEMM kernel names (`(f32_kernel, u8_i8_kernel)`).
    pub fn gemm_kernel_info(&self) -> (&str, &str) {
        self.engine.encoder.gemm_kernel_info()
    }

    /// Returns estimated warm-resident weight memory (encoder + decoder + joiner) in bytes.
    pub fn estimated_weight_bytes(&self) -> usize {
        self.engine.encoder.estimated_weight_bytes()
            + self.engine.decoder.estimated_weight_bytes()
            + self.engine.joiner.estimated_weight_bytes()
    }

    pub fn vad_config(&self) -> &VadConfig {
        &self.vad_config
    }
}

impl StreamingAsrFactory for StreamingZipformerFactory {
    fn create_stream(&self) -> Result<Box<dyn StreamingAsr>, InferenceError> {
        Ok(Box::new(StreamingZipformerStream::new(
            Arc::clone(&self.engine),
            self.vad_config.clone(),
        )))
    }
}

struct StreamingZipformerStream {
    engine: Arc<ZipformerEngine>,
    vad: PauseSegmentDetector,
    pause_silence_ms: u64,
    fbank: OnlineFbank,
    next_frame_cursor: usize,
    encoder_states: Vec<OnnxTensor>,
    hyp: Vec<i64>,
    decoder_out: OnnxTensor,
    segment_tokens: Vec<usize>,
    emitted_segment_text: String,
    fallback_segment_index: usize,
}

impl StreamingZipformerStream {
    fn new(engine: Arc<ZipformerEngine>, vad_config: VadConfig) -> Self {
        let pause_silence_ms = vad_config.pause_silence_ms;
        let encoder_states = engine.meta.initial_encoder_states();
        let hyp = vec![0i64; engine.meta.context_size];
        let decoder_out = engine.initial_decoder_out.clone();
        Self {
            engine,
            vad: PauseSegmentDetector::new(vad_config),
            pause_silence_ms,
            fbank: OnlineFbank::new(FbankConfig::default()),
            next_frame_cursor: 0,
            encoder_states,
            hyp,
            decoder_out,
            segment_tokens: Vec::new(),
            emitted_segment_text: String::new(),
            fallback_segment_index: 0,
        }
    }

    fn reset_recognizer_state(&mut self) {
        self.fbank.reset();
        self.next_frame_cursor = 0;
        self.encoder_states = self.engine.meta.initial_encoder_states();
        self.hyp.fill(0);
        self.decoder_out = self.engine.initial_decoder_out.clone();
        self.segment_tokens.clear();
        self.emitted_segment_text.clear();
    }

    fn decode_ready_windows(&mut self) -> Result<String, InferenceError> {
        let t_in = self.engine.meta.input_frames;
        let step = self.engine.meta.decode_window_frames;
        let bins = self.fbank.num_mel_bins();
        let mut combined_delta = String::new();

        while self.fbank.num_frames_ready() >= self.next_frame_cursor + t_in {
            let mut feat_buf = Vec::with_capacity(t_in * bins);
            for frame_idx in self.next_frame_cursor..self.next_frame_cursor + t_in {
                let frame = self.fbank.get_frame(frame_idx).ok_or_else(|| {
                    InferenceError::Execution(format!("missing Fbank frame {frame_idx}"))
                })?;
                feat_buf.extend_from_slice(frame);
            }

            let x = OnnxTensor::from_f32(vec![1, t_in, bins], feat_buf);
            let input_names = self.engine.encoder.input_names();
            let prev_states = std::mem::take(&mut self.encoder_states);
            let mut enc_inputs = Vec::with_capacity(1 + prev_states.len());
            enc_inputs.push((input_names[0].as_str(), x));
            for (i, st) in prev_states.into_iter().enumerate() {
                enc_inputs.push((input_names[1 + i].as_str(), st));
            }

            let mut enc_outputs = self.engine.encoder.run(enc_inputs).map_err(map_onnx_err)?;
            let enc_out = enc_outputs.remove(0);
            self.encoder_states = enc_outputs;

            self.next_frame_cursor += step;
            self.fbank.pop_frames_before(self.next_frame_cursor);

            self.greedy_decode_encoder_out(&enc_out)?;

            let full = decode_tokens_to_text(&self.engine.tokens, &self.segment_tokens);
            if let Some(delta) = full.strip_prefix(&self.emitted_segment_text) {
                if !delta.is_empty() {
                    combined_delta.push_str(delta);
                }
            }
            self.emitted_segment_text = full;
        }

        Ok(combined_delta)
    }

    fn greedy_decode_encoder_out(&mut self, enc_out: &OnnxTensor) -> Result<(), InferenceError> {
        let frames = enc_out.shape.get(1).copied().unwrap_or(0);
        let dim = enc_out.shape.get(2).copied().unwrap_or(512);
        let data = enc_out.as_f32().map_err(map_onnx_err)?;
        let joiner_ins = self.engine.joiner.input_names();

        for t in 0..frames {
            let start = t * dim;
            let frame_tensor = OnnxTensor::from_f32(vec![1, dim], data[start..start + dim].to_vec());
            let j_outs = self
                .engine
                .joiner
                .run(vec![
                    (joiner_ins[0].as_str(), frame_tensor),
                    (joiner_ins[1].as_str(), self.decoder_out.clone()),
                ])
                .map_err(map_onnx_err)?;

            let logits = j_outs[0].as_f32().map_err(map_onnx_err)?;
            let best_id = argmax_f32(logits);
            if best_id != 0 {
                self.segment_tokens.push(best_id);
                let ctx = self.hyp.len();
                for i in 0..ctx.saturating_sub(1) {
                    self.hyp[i] = self.hyp[i + 1];
                }
                if ctx > 0 {
                    self.hyp[ctx - 1] = best_id as i64;
                }
                self.decoder_out = run_decoder(&self.engine.decoder, &self.hyp)?;
            }
        }
        Ok(())
    }

    fn flush_tail_frames(&mut self) -> Result<String, InferenceError> {
        let pad = vec![0.0f32; TAIL_PADDING_SAMPLES_16K];
        self.fbank.accept_waveform(&pad);
        self.fbank.input_finished();
        self.decode_ready_windows()
    }
}

impl StreamingAsr for StreamingZipformerStream {
    fn accept_waveform_16k(&mut self, samples: &[f32]) -> Result<StreamingUpdate, InferenceError> {
        let vad_update = self.vad.process_frame(samples);
        self.fbank.accept_waveform(samples);
        let mut live_stream_delta = self.decode_ready_windows()?;

        let completed_segment = if let Some(seg_audio) = vad_update.completed_segment {
            // Standard pause VAD (~800 ms) already fed >= 500 ms of real silence through Fbank
            // and Zipformer right-context windows; only pad zeros when pause_silence_ms < 500 ms.
            if self.pause_silence_ms < 500 {
                let tail_delta = self.flush_tail_frames()?;
                live_stream_delta.push_str(&tail_delta);
            }

            let live_stream_text = self.emitted_segment_text.clone();
            self.fallback_segment_index = seg_audio.index + 1;
            self.reset_recognizer_state();

            Some(Segment {
                index: seg_audio.index,
                audio_pcm_16k: seg_audio.audio_pcm_16k,
                live_stream_text,
            })
        } else {
            None
        };

        Ok(StreamingUpdate {
            live_stream_delta,
            live_stream_replace: None,
            completed_segment,
            audio_level: vad_update.audio_level,
            is_speech: Some(vad_update.is_speech),
            long_silence_auto_stop: vad_update.long_silence_auto_stop,
        })
    }

    fn flush_segment(&mut self) -> Result<Option<Segment>, InferenceError> {
        let _ = self.flush_tail_frames()?;
        let live_stream_text = self.emitted_segment_text.clone();
        let vad_seg = self.vad.flush();

        let segment = match vad_seg {
            Some(seg_audio) => {
                self.fallback_segment_index = seg_audio.index + 1;
                Some(Segment {
                    index: seg_audio.index,
                    audio_pcm_16k: seg_audio.audio_pcm_16k,
                    live_stream_text,
                })
            }
            None if !live_stream_text.is_empty() => {
                let idx = self.fallback_segment_index;
                self.fallback_segment_index += 1;
                Some(Segment {
                    index: idx,
                    audio_pcm_16k: Vec::new(),
                    live_stream_text,
                })
            }
            None => None,
        };

        self.reset_recognizer_state();
        Ok(segment)
    }

    fn reset(&mut self) {
        self.vad.reset();
        self.fallback_segment_index = 0;
        self.reset_recognizer_state();
    }
}

/// Converts a sequence of Zipformer token IDs into clean bilingual Chinese-English text,
/// skipping blank/special/disambiguation symbols and turning SentencePiece `▁` into spaces.
pub fn decode_tokens_to_text(token_table: &[String], token_ids: &[usize]) -> String {
    let mut raw = String::new();
    for &id in token_ids {
        let Some(tok) = token_table.get(id) else {
            continue;
        };
        if id == 0
            || tok == "<blk>"
            || tok == "<sos/eos>"
            || tok == "<unk>"
            || tok.starts_with('#')
        {
            continue;
        }
        for ch in tok.chars() {
            if ch == '\u{2581}' {
                raw.push(' ');
            } else {
                raw.push(ch);
            }
        }
    }
    raw.trim_start().to_string()
}

fn run_decoder(decoder: &OnnxSession, hyp: &[i64]) -> Result<OnnxTensor, InferenceError> {
    let input_name = decoder
        .input_names()
        .first()
        .map(String::as_str)
        .unwrap_or("y");
    let y = OnnxTensor::from_i64(vec![1, hyp.len()], hyp.to_vec());
    let mut outs = decoder.run(vec![(input_name, y)]).map_err(map_onnx_err)?;
    Ok(outs.remove(0))
}

fn argmax_f32(slice: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn load_tokens(path: &Path) -> Result<Vec<String>, InferenceError> {
    let content = fs::read_to_string(path).map_err(|e| {
        InferenceError::ModelMissing(format!("failed to read {}: {e}", path.display()))
    })?;
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(sym) = parts.next() else { continue };
        let Some(id_str) = parts.next() else { continue };
        if let Ok(id) = id_str.parse::<usize>() {
            max_id = max_id.max(id);
            entries.push((id, sym.to_string()));
        }
    }
    let mut table = vec![String::new(); max_id + 1];
    for (id, sym) in entries {
        table[id] = sym;
    }
    Ok(table)
}

fn resolve_model_asset(
    model_dir: &Path,
    prefix: &str,
    prefer_int8: bool,
) -> Result<PathBuf, InferenceError> {
    let entries = fs::read_dir(model_dir).map_err(|e| {
        InferenceError::ModelMissing(format!(
            "failed to read model directory {}: {e}",
            model_dir.display()
        ))
    })?;

    let mut int8_candidates = Vec::new();
    let mut fp32_candidates = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with(prefix) && name.ends_with(".onnx") {
            if name.ends_with(".int8.onnx") {
                int8_candidates.push(path);
            } else {
                fp32_candidates.push(path);
            }
        }
    }
    int8_candidates.sort();
    fp32_candidates.sort();

    let chosen = if prefer_int8 {
        int8_candidates.into_iter().next().or_else(|| fp32_candidates.into_iter().next())
    } else {
        fp32_candidates.into_iter().next().or_else(|| int8_candidates.into_iter().next())
    };

    chosen.ok_or_else(|| {
        InferenceError::ModelMissing(format!(
            "no '{prefix}*.onnx' model file found in {}",
            model_dir.display()
        ))
    })
}

fn parse_meta_usize(
    meta: &std::collections::HashMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, InferenceError> {
    match meta.get(key) {
        Some(v) => v.trim().parse::<usize>().map_err(|e| {
            InferenceError::Execution(format!("invalid Zipformer metadata {key}='{v}': {e}"))
        }),
        None => Ok(default),
    }
}

fn parse_meta_usize_list(
    meta: &std::collections::HashMap<String, String>,
    key: &str,
    default: &[usize],
) -> Result<Vec<usize>, InferenceError> {
    match meta.get(key) {
        Some(v) => v
            .split(',')
            .map(|s| {
                s.trim().parse::<usize>().map_err(|e| {
                    InferenceError::Execution(format!(
                        "invalid Zipformer metadata list {key}='{v}': {e}"
                    ))
                })
            })
            .collect(),
        None => Ok(default.to_vec()),
    }
}

fn map_onnx_err(err: OnnxError) -> InferenceError {
    match err {
        OnnxError::Io { path, source } => {
            InferenceError::ModelMissing(format!("{path}: {source}"))
        }
        other => InferenceError::Execution(other.to_string()),
    }
}
