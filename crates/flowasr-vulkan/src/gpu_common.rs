//! Shared GGUF upload helpers, weight container, push-constant byte casting, and throughput
//! metrics shared across `qwen3.rs` (Stage-3 Revision) and `qwen3_asr.rs` (Stage-2 ASR).

use std::sync::Arc;

use crate::gguf::{GgmlType, GgufFile};
use crate::vk::{GpuBuffer, VulkanContext};
use crate::{Result, VulkanEngineError};

pub(crate) struct WeightMatrix {
    pub buffer: GpuBuffer,
    pub ggml_type: GgmlType,
    pub in_dim: u32,
    pub out_dim: u32,
}

/// Converts a plain `#[repr(C)]` push-constant struct to raw bytes for `cmd_push_constants`.
#[inline]
pub(crate) fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((val as *const T) as *const u8, std::mem::size_of::<T>())
    }
}

/// Uploads a 1D `F32` tensor (norms, biases, positional embeddings) from GGUF into Heap 0 VRAM.
pub(crate) fn upload_f32_vector(
    ctx: &Arc<VulkanContext>,
    gguf: &GgufFile,
    name: &str,
    staging: &mut GpuBuffer,
) -> Result<GpuBuffer> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| VulkanEngineError::Model(format!("missing tensor '{name}'")))?;
    if info.ggml_type != GgmlType::F32 {
        return Err(VulkanEngineError::Model(format!(
            "expected F32 tensor for '{name}', got {:?}",
            info.ggml_type
        )));
    }
    let bytes = gguf.read_tensor_bytes(name)?;
    ctx.upload_bytes_to_device_local(&bytes, staging)
}

/// Streams a 2D weight matrix (`Q4_K`/`Q6_K`/`Q8_0`/`F16`/`F32`) from GGUF into Heap 0 VRAM.
pub(crate) fn upload_matrix(
    ctx: &Arc<VulkanContext>,
    gguf: &GgufFile,
    name: &str,
    staging: &mut GpuBuffer,
) -> Result<WeightMatrix> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| VulkanEngineError::Model(format!("missing tensor '{name}'")))?;
    if info.dims.len() != 2 {
        return Err(VulkanEngineError::Model(format!(
            "expected 2D matrix tensor for '{name}', got dims {:?}",
            info.dims
        )));
    }
    let in_dim = info.dims[0] as u32;
    let out_dim = info.dims[1] as u32;
    let ggml_type = info.ggml_type;
    let total_bytes = info.byte_size;

    let buffer = ctx.upload_streamed_to_device_local(total_bytes, staging, |chunk_cap, write_fn| {
        gguf.stream_tensor_chunks(name, chunk_cap, |dst_off, chunk| write_fn(dst_off, chunk))
    })?;

    Ok(WeightMatrix {
        buffer,
        ggml_type,
        in_dim,
        out_dim,
    })
}

/// Computes decode throughput in tokens/sec from generated token count and decode wall duration.
#[inline]
pub(crate) fn decode_tok_per_sec(generated_tokens: usize, decode_ms: f64) -> f64 {
    let decode_steps = generated_tokens.saturating_sub(1);
    if decode_steps > 0 && decode_ms > 0.0 {
        (decode_steps as f64) / (decode_ms / 1000.0)
    } else if generated_tokens > 0 && decode_ms > 0.0 {
        (generated_tokens as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    }
}
