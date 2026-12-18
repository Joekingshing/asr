use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use half::f16;

use crate::{Result, VulkanEngineError};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

/// Quantization and element formats supported by GGUF tensors.
/// Extensible for Ticket #10 (Qwen3-ASR-0.6B audio encoder may use F16/Q8_0/Q5_K).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl GgmlType {
    pub fn from_u32(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            other => Err(VulkanEngineError::Gguf(format!(
                "unsupported ggml tensor type id: {other}"
            ))),
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    pub fn byte_size(self, n_elements: u64) -> Result<u64> {
        let blk_el = self.block_elements() as u64;
        if !n_elements.is_multiple_of(blk_el) {
            return Err(VulkanEngineError::Gguf(format!(
                "element count {n_elements} is not divisible by block size {blk_el} for {self:?}"
            )));
        }
        Ok((n_elements / blk_el) * (self.block_bytes() as u64))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::U16(v) => Some(u32::from(v)),
            Self::U8(v) => Some(u32::from(v)),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(u64::from(v)),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        match self {
            Self::Array(items) => items.iter().map(Self::as_str).collect(),
            _ => None,
        }
    }

    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(items) => items
                .iter()
                .map(|v| match *v {
                    Self::I32(x) => Some(x),
                    Self::U32(x) => i32::try_from(x).ok(),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub byte_size: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().copied().product::<u64>().max(1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3HyperParams {
    pub architecture: String,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub bos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub tied_lm_head: bool,
}

impl Qwen3HyperParams {
    pub fn q_dim(&self) -> usize {
        self.head_count * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.head_count_kv * self.head_dim
    }
}

/// Hyperparameters parsed from a `Qwen3-ASR` single-file GGUF (`general.architecture = "qwen3asr"`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3AsrHyperParams {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub audio_layers: usize,
    pub audio_d_model: usize,
    pub audio_heads: usize,
    pub audio_head_dim: usize,
    pub audio_ff_dim: usize,
    pub audio_conv_channels: usize,
    pub audio_proj_dim: usize,
    pub audio_max_source_pos: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
    pub audio_pad_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub llm: Qwen3HyperParams,
}

enum GgufSource {
    File(PathBuf),
    Memory(Vec<u8>),
}

pub struct GgufFile {
    source: GgufSource,
    version: u32,
    alignment: u64,
    data_offset: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let mut reader = BufReader::new(file);
        Self::parse(&mut reader, GgufSource::File(path_buf))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let mut cursor = Cursor::new(bytes.as_slice());
        let parsed = Self::parse(&mut cursor, GgufSource::Memory(Vec::new()))?;
        Ok(Self {
            source: GgufSource::Memory(bytes),
            ..parsed
        })
    }

    fn parse<R: Read + Seek>(reader: &mut R, source: GgufSource) -> Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(VulkanEngineError::Gguf(format!(
                "invalid GGUF magic: {magic:?}"
            )));
        }

        let version = read_u32(reader)?;
        if version != 2 && version != 3 {
            return Err(VulkanEngineError::Gguf(format!(
                "unsupported GGUF version: {version}"
            )));
        }

        let n_tensors = read_u64(reader)? as usize;
        let n_kv = read_u64(reader)? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = read_string(reader)?;
            let val_type = read_u32(reader)?;
            let value = read_value(reader, val_type)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut tensor_index = HashMap::with_capacity(n_tensors);
        for idx in 0..n_tensors {
            let name = read_string(reader)?;
            let n_dims = read_u32(reader)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(reader)?);
            }
            let raw_type = read_u32(reader)?;
            let ggml_type = GgmlType::from_u32(raw_type)?;
            let offset = read_u64(reader)?;
            let n_elements = dims.iter().copied().product::<u64>().max(1);
            let byte_size = ggml_type.byte_size(n_elements)?;
            tensor_index.insert(name.clone(), idx);
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                byte_size,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 {
            return Err(VulkanEngineError::Gguf("general.alignment cannot be 0".into()));
        }

        let pos = reader.stream_position()?;
        let data_offset = align_up(pos, alignment);

        Ok(Self {
            source,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn qwen3_hyperparams(&self) -> Result<Qwen3HyperParams> {
        let arch = self
            .metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| VulkanEngineError::Gguf("missing general.architecture".into()))?
            .to_string();

        let get_usize = |suffix: &str| -> Result<usize> {
            let key = format!("{arch}.{suffix}");
            self.metadata(&key)
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| VulkanEngineError::Gguf(format!("missing metadata key '{key}'")))
        };

        let block_count = get_usize("block_count")?;
        let context_length = get_usize("context_length")?;
        let embedding_length = get_usize("embedding_length")?;
        let feed_forward_length = get_usize("feed_forward_length")?;
        let head_count = get_usize("attention.head_count")?;
        let head_count_kv = get_usize("attention.head_count_kv")?;
        let head_dim = self
            .metadata(&format!("{arch}.attention.key_length"))
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(embedding_length / head_count);

        let rope_freq_base = self
            .metadata(&format!("{arch}.rope.freq_base"))
            .and_then(GgufValue::as_f32)
            .unwrap_or(1_000_000.0);
        let rms_norm_eps = self
            .metadata(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufValue::as_f32)
            .unwrap_or(1e-6);

        let vocab_size = match self.metadata("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(arr)) => arr.len(),
            _ => {
                // Fallback to token_embd.weight outer dimension if tokenizer array is absent
                self.tensor_info("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
                    .ok_or_else(|| {
                        VulkanEngineError::Gguf("cannot determine vocab_size from GGUF".into())
                    })?
            }
        };

        let eos_token_id = self
            .metadata("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u32)
            .unwrap_or(151645);
        let bos_token_id = self
            .metadata("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u32);
        let add_bos_token = self
            .metadata("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);

        let has_output_weight = self.tensor_info("output.weight").is_some();
        let has_token_embd = self.tensor_info("token_embd.weight").is_some();
        if !has_output_weight && !has_token_embd {
            return Err(VulkanEngineError::Gguf(
                "missing both output.weight and token_embd.weight".into(),
            ));
        }

        Ok(Qwen3HyperParams {
            architecture: arch,
            block_count,
            context_length,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            rope_freq_base,
            rms_norm_eps,
            vocab_size,
            eos_token_id,
            bos_token_id,
            add_bos_token,
            tied_lm_head: !has_output_weight,
        })
    }

    /// Parses hyperparameters for a `Qwen3-ASR` GGUF (`general.architecture = "qwen3asr"`).
    pub fn qwen3_asr_hyperparams(&self) -> Result<Qwen3AsrHyperParams> {
        let arch = self
            .metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| VulkanEngineError::Gguf("missing general.architecture".into()))?;
        if arch != "qwen3asr" {
            return Err(VulkanEngineError::Gguf(format!(
                "expected general.architecture = 'qwen3asr', got '{arch}'"
            )));
        }

        let get_u = |key: &str, default: usize| -> usize {
            self.metadata(key)
                .and_then(GgufValue::as_u64)
                .map_or(default, |v| v as usize)
        };
        let req_u = |key: &str| -> Result<usize> {
            self.metadata(key)
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| VulkanEngineError::Gguf(format!("missing metadata key '{key}'")))
        };

        let audio_d_model = req_u("qwen3asr.audio.d_model")?;
        let audio_heads = req_u("qwen3asr.audio.n_heads")?;
        let audio_head_dim = get_u("qwen3asr.audio.head_dim", audio_d_model / audio_heads);

        let llm_d_model = req_u("qwen3asr.llm.d_model")?;
        let llm_heads = req_u("qwen3asr.llm.n_heads")?;
        let llm_head_dim = get_u("qwen3asr.llm.head_dim", llm_d_model / llm_heads);
        let eos_token_id = self
            .metadata("qwen3asr.eos_token_id")
            .or_else(|| self.metadata("tokenizer.ggml.eos_token_id"))
            .and_then(GgufValue::as_u32)
            .unwrap_or(151_645);
        let pad_token_id = self
            .metadata("qwen3asr.pad_token_id")
            .and_then(GgufValue::as_u32)
            .unwrap_or(151_643);
        let vocab_size = match self.metadata("qwen3asr.llm.vocab_size").and_then(GgufValue::as_u64)
        {
            Some(v) => v as usize,
            None => match self.metadata("tokenizer.ggml.tokens") {
                Some(GgufValue::Array(arr)) => arr.len(),
                _ => {
                    return Err(VulkanEngineError::Gguf(
                        "cannot determine vocab_size from qwen3asr GGUF".into(),
                    ))
                }
            },
        };

        let llm = Qwen3HyperParams {
            architecture: "qwen3asr".to_string(),
            block_count: req_u("qwen3asr.llm.n_layers")?,
            context_length: get_u("qwen3asr.llm.max_pos", 65_536),
            embedding_length: llm_d_model,
            feed_forward_length: req_u("qwen3asr.llm.ff_dim")?,
            head_count: llm_heads,
            head_count_kv: req_u("qwen3asr.llm.n_kv_heads")?,
            head_dim: llm_head_dim,
            rope_freq_base: self
                .metadata("qwen3asr.llm.rope_theta")
                .and_then(GgufValue::as_f32)
                .unwrap_or(1_000_000.0),
            rms_norm_eps: self
                .metadata("qwen3asr.llm.rms_norm_eps")
                .and_then(GgufValue::as_f32)
                .unwrap_or(1e-6),
            vocab_size,
            eos_token_id,
            bos_token_id: None,
            add_bos_token: false,
            tied_lm_head: self.tensor_info("output.weight").is_none(),
        };

        Ok(Qwen3AsrHyperParams {
            sample_rate: get_u("qwen3asr.sample_rate", 16_000),
            n_mels: get_u("qwen3asr.n_mels", 128),
            n_fft: get_u("qwen3asr.n_fft", 400),
            win_length: get_u("qwen3asr.win_length", 400),
            hop_length: get_u("qwen3asr.hop_length", 160),
            audio_layers: req_u("qwen3asr.audio.n_layers")?,
            audio_d_model,
            audio_heads,
            audio_head_dim,
            audio_ff_dim: req_u("qwen3asr.audio.ff_dim")?,
            audio_conv_channels: get_u("qwen3asr.audio.conv_channels", 480),
            audio_proj_dim: get_u("qwen3asr.audio.proj_dim", llm_d_model),
            audio_max_source_pos: get_u("qwen3asr.audio.max_source_pos", 1500),
            n_window: get_u("qwen3asr.n_window", 50),
            n_window_infer: get_u("qwen3asr.n_window_infer", 800),
            audio_start_token_id: self
                .metadata("qwen3asr.audio_start_token_id")
                .and_then(GgufValue::as_u32)
                .unwrap_or(151_669),
            audio_end_token_id: self
                .metadata("qwen3asr.audio_end_token_id")
                .and_then(GgufValue::as_u32)
                .unwrap_or(151_670),
            audio_pad_token_id: self
                .metadata("qwen3asr.audio_pad_token_id")
                .and_then(GgufValue::as_u32)
                .unwrap_or(151_676),
            eos_token_id,
            pad_token_id,
            llm,
        })
    }

    /// Reads an `F32` tensor into a `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| VulkanEngineError::Gguf(format!("tensor not found: '{name}'")))?;
        if info.ggml_type != GgmlType::F32 {
            return Err(VulkanEngineError::Gguf(format!(
                "expected F32 tensor for '{name}', got {:?}",
                info.ggml_type
            )));
        }
        let bytes = self.read_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| VulkanEngineError::Gguf(format!("tensor not found: '{name}'")))?;
        let mut out = vec![0u8; info.byte_size as usize];
        let abs_offset = self.data_offset + info.offset;
        match &self.source {
            GgufSource::Memory(buf) => {
                let start = abs_offset as usize;
                let end = start + out.len();
                if end > buf.len() {
                    return Err(VulkanEngineError::Gguf(format!(
                        "tensor '{name}' exceeds buffer bounds ({end} > {})",
                        buf.len()
                    )));
                }
                out.copy_from_slice(&buf[start..end]);
            }
            GgufSource::File(path) => {
                let mut f = File::open(path)?;
                f.seek(SeekFrom::Start(abs_offset))?;
                f.read_exact(&mut out)?;
            }
        }
        Ok(out)
    }

    /// Streams raw tensor bytes in chunks up to `chunk_size` to avoid allocating large host copies
    /// when uploading weights into Vulkan `DEVICE_LOCAL` VRAM.
    pub fn stream_tensor_chunks(
        &self,
        name: &str,
        chunk_size: usize,
        mut on_chunk: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| VulkanEngineError::Gguf(format!("tensor not found: '{name}'")))?;
        let total = info.byte_size as usize;
        let abs_offset = self.data_offset + info.offset;
        let step = chunk_size.max(4096);

        match &self.source {
            GgufSource::Memory(buf) => {
                let start = abs_offset as usize;
                let end = start + total;
                if end > buf.len() {
                    return Err(VulkanEngineError::Gguf(format!(
                        "tensor '{name}' exceeds buffer bounds"
                    )));
                }
                let mut written = 0usize;
                while written < total {
                    let take = (total - written).min(step);
                    on_chunk(written as u64, &buf[start + written..start + written + take])?;
                    written += take;
                }
            }
            GgufSource::File(path) => {
                let mut f = File::open(path)?;
                f.seek(SeekFrom::Start(abs_offset))?;
                let mut scratch = vec![0u8; total.min(step)];
                let mut written = 0usize;
                while written < total {
                    let take = (total - written).min(scratch.len());
                    f.read_exact(&mut scratch[..take])?;
                    on_chunk(written as u64, &scratch[..take])?;
                    written += take;
                }
            }
        }
        Ok(())
    }
}

/// Dequantizes a single GGML `Q4_K` super-block (144 bytes -> 256 f32 elements).
pub fn dequantize_q4_k_block(block: &[u8; 144], out: &mut [f32; 256]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales = &block[4..16];
    let qs = &block[16..144];

    for chunk in 0..4 {
        let is = chunk * 2;
        let (sc1, m1) = unpack_q4k_scale_min(is, scales);
        let (sc2, m2) = unpack_q4k_scale_min(is + 1, scales);

        let d1 = d * f32::from(sc1);
        let min1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let min2 = dmin * f32::from(m2);

        let q_base = chunk * 32;
        let y_base = chunk * 64;
        for l in 0..32 {
            let byte = qs[q_base + l];
            out[y_base + l] = d1 * f32::from(byte & 0x0F) - min1;
            out[y_base + 32 + l] = d2 * f32::from(byte >> 4) - min2;
        }
    }
}

#[inline]
fn unpack_q4k_scale_min(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Dequantizes a single GGML `Q6_K` super-block (210 bytes -> 256 f32 elements).
pub fn dequantize_q6_k_block(block: &[u8; 210], out: &mut [f32; 256]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

    for half_idx in 0..2 {
        let ql_base = half_idx * 64;
        let qh_base = half_idx * 32;
        let sc_base = half_idx * 8;
        let y_base = half_idx * 128;

        for l in 0..32 {
            let is = l / 16;
            let ql_lo = ql[ql_base + l];
            let ql_hi = ql[ql_base + l + 32];
            let qh_byte = qh[qh_base + l];

            let q1 = (((ql_lo & 0x0F) | ((qh_byte & 0x03) << 4)) as i32) - 32;
            let q2 = (((ql_hi & 0x0F) | (((qh_byte >> 2) & 0x03) << 4)) as i32) - 32;
            let q3 = (((ql_lo >> 4) | (((qh_byte >> 4) & 0x03) << 4)) as i32) - 32;
            let q4 = (((ql_hi >> 4) | (((qh_byte >> 6) & 0x03) << 4)) as i32) - 32;

            let s0 = f32::from(scales[sc_base + is] as i8);
            let s2 = f32::from(scales[sc_base + is + 2] as i8);
            let s4 = f32::from(scales[sc_base + is + 4] as i8);
            let s6 = f32::from(scales[sc_base + is + 6] as i8);

            out[y_base + l] = d * s0 * (q1 as f32);
            out[y_base + l + 32] = d * s2 * (q2 as f32);
            out[y_base + l + 64] = d * s4 * (q3 as f32);
            out[y_base + l + 96] = d * s6 * (q4 as f32);
        }
    }
}

pub fn dequantize_q4_k(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !bytes.len().is_multiple_of(144) || out.len() != (bytes.len() / 144) * 256 {
        return Err(VulkanEngineError::Gguf(format!(
            "invalid Q4_K buffer lengths: bytes={}, out={}",
            bytes.len(),
            out.len()
        )));
    }
    for (block_slice, out_slice) in bytes.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let block: &[u8; 144] = block_slice.try_into().unwrap();
        let dst: &mut [f32; 256] = out_slice.try_into().unwrap();
        dequantize_q4_k_block(block, dst);
    }
    Ok(())
}

pub fn dequantize_q6_k(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !bytes.len().is_multiple_of(210) || out.len() != (bytes.len() / 210) * 256 {
        return Err(VulkanEngineError::Gguf(format!(
            "invalid Q6_K buffer lengths: bytes={}, out={}",
            bytes.len(),
            out.len()
        )));
    }
    for (block_slice, out_slice) in bytes.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let block: &[u8; 210] = block_slice.try_into().unwrap();
        let dst: &mut [f32; 256] = out_slice.try_into().unwrap();
        dequantize_q6_k_block(block, dst);
    }
    Ok(())
}

/// Dequantizes a single GGML `Q8_0` block (34 bytes: f16 scale + 32 i8 quants -> 32 f32 elements).
pub fn dequantize_q8_0_block(block: &[u8; 34], out: &mut [f32; 32]) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    for i in 0..32 {
        out[i] = d * f32::from(block[2 + i] as i8);
    }
}

pub fn dequantize_q8_0(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !bytes.len().is_multiple_of(34) || out.len() != (bytes.len() / 34) * 32 {
        return Err(VulkanEngineError::Gguf(format!(
            "invalid Q8_0 buffer lengths: bytes={}, out={}",
            bytes.len(),
            out.len()
        )));
    }
    for (block_slice, out_slice) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let block: &[u8; 34] = block_slice.try_into().unwrap();
        let dst: &mut [f32; 32] = out_slice.try_into().unwrap();
        dequantize_q8_0_block(block, dst);
    }
    Ok(())
}

/// Dequantizes packed IEEE-754 `F16` bytes into `f32` elements.
pub fn dequantize_f16(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if !bytes.len().is_multiple_of(2) || out.len() != bytes.len() / 2 {
        return Err(VulkanEngineError::Gguf(format!(
            "invalid F16 buffer lengths: bytes={}, out={}",
            bytes.len(),
            out.len()
        )));
    }
    for (pair, dst) in bytes.chunks_exact(2).zip(out.iter_mut()) {
        *dst = f16::from_le_bytes([pair[0], pair[1]]).to_f32();
    }
    Ok(())
}

fn align_up(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| VulkanEngineError::Gguf(format!("invalid UTF-8 string in GGUF: {e}")))
}

fn read_value<R: Read>(r: &mut R, val_type: u32) -> Result<GgufValue> {
    match val_type {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(read_value(r, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(VulkanEngineError::Gguf(format!(
            "unknown GGUF value type: {other}"
        ))),
    }
}
