use std::sync::Arc;

use crate::vk::memory::MemoryUsage;
use crate::vk::{GpuBuffer, VulkanContext};
use crate::{Result, VulkanEngineError};

/// Per-layer FP16-packed K/V cache residing in `DEVICE_LOCAL` VRAM (Heap 0 on Radeon 780M).
///
/// Designed for zero-copy prefix pinning and speculative rollback in Ticket #9:
/// entries are append-only by sequence position, so rolling back to `pinned_prefix_len`
/// or a speculative checkpoint is simply `truncate(new_len)`.
pub struct LayerKvCache {
    pub k: GpuBuffer,
    pub v: GpuBuffer,
}

pub struct KvCache {
    layers: Vec<LayerKvCache>,
    max_seq_len: usize,
    kv_dim: usize,
    seq_len: usize,
}

impl KvCache {
    /// Allocates FP16-packed K and V buffers (2 bytes per element) for every Transformer layer
    /// in `DEVICE_LOCAL` VRAM.
    pub fn new(
        ctx: &Arc<VulkanContext>,
        n_layers: usize,
        kv_dim: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        if !kv_dim.is_multiple_of(2) {
            return Err(VulkanEngineError::Model(format!(
                "kv_dim ({kv_dim}) must be even for FP16-packed KV cache"
            )));
        }
        let per_tensor_bytes = (max_seq_len as u64) * (kv_dim as u64) * 2;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let k = ctx.allocate_buffer(per_tensor_bytes, MemoryUsage::DeviceLocal)?;
            let v = ctx.allocate_buffer(per_tensor_bytes, MemoryUsage::DeviceLocal)?;
            layers.push(LayerKvCache { k, v });
        }

        Ok(Self {
            layers,
            max_seq_len,
            kv_dim,
            seq_len: 0,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn layer(&self, idx: usize) -> &LayerKvCache {
        &self.layers[idx]
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    /// Truncates the active sequence length (used for pinned-prefix reuse and speculative rollback).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.seq_len {
            return Err(VulkanEngineError::Model(format!(
                "cannot truncate KV cache from {} to larger length {}",
                self.seq_len, new_len
            )));
        }
        self.seq_len = new_len;
        Ok(())
    }

    pub fn advance(&mut self, delta: usize) -> Result<usize> {
        let start = self.seq_len;
        if start + delta > self.max_seq_len {
            return Err(VulkanEngineError::Model(format!(
                "KV cache overflow: {} + {} > max_seq_len {}",
                start, delta, self.max_seq_len
            )));
        }
        self.seq_len += delta;
        Ok(start)
    }

    pub fn estimated_vram_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.k.allocated_bytes + l.v.allocated_bytes)
            .sum()
    }
}
