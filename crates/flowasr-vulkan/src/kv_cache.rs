use std::sync::Arc;

use crate::tokenizer::PersonalVocabulary;
use crate::vk::memory::MemoryUsage;
use crate::vk::{GpuBuffer, VulkanContext};
use crate::{Result, VulkanEngineError};

/// Metadata describing a VRAM-pinned static system prompt + Personal Vocabulary KV prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedPrefix {
    pub vocab: PersonalVocabulary,
    pub shift_enter_newlines: bool,
    pub token_ids: Vec<u32>,
}

/// Pure sequence-position & prefix-pin state machine for [`KvCache`].
///
/// Tracks the active sequence length and optional pinned prefix boundary `[0..pinned_len)`.
/// Any `clear()` or `truncate(new_len < pinned_len)` automatically invalidates the pin so
/// overwritten KV positions can never be mistakenly reused.
#[derive(Debug, Clone)]
pub struct KvSequenceState {
    max_seq_len: usize,
    seq_len: usize,
    pinned: Option<PinnedPrefix>,
}

impl KvSequenceState {
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            seq_len: 0,
            pinned: None,
        }
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.pinned = None;
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.seq_len {
            return Err(VulkanEngineError::Model(format!(
                "cannot truncate KV cache from {} to larger length {}",
                self.seq_len, new_len
            )));
        }
        self.seq_len = new_len;
        if let Some(pin) = &self.pinned {
            if new_len < pin.token_ids.len() {
                self.pinned = None;
            }
        }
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

    /// Pins the currently materialized KV positions `0..token_ids.len()` for `(vocab, shift_enter_newlines)`.
    pub fn pin_current_prefix(
        &mut self,
        vocab: PersonalVocabulary,
        shift_enter_newlines: bool,
        token_ids: Vec<u32>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Err(VulkanEngineError::Model(
                "cannot pin empty KV prefix".into(),
            ));
        }
        if token_ids.len() != self.seq_len {
            return Err(VulkanEngineError::Model(format!(
                "pinned prefix length ({}) must match materialized KV seq_len ({})",
                token_ids.len(),
                self.seq_len
            )));
        }
        self.pinned = Some(PinnedPrefix {
            vocab,
            shift_enter_newlines,
            token_ids,
        });
        Ok(())
    }

    pub fn pinned_prefix(&self) -> Option<&PinnedPrefix> {
        self.pinned.as_ref()
    }

    pub fn pinned_prefix_len(&self) -> usize {
        self.pinned.as_ref().map_or(0, |p| p.token_ids.len())
    }

    pub fn pinned_vocab(&self) -> Option<&PersonalVocabulary> {
        self.pinned.as_ref().map(|p| &p.vocab)
    }

    pub fn pinned_tokens(&self) -> &[u32] {
        self.pinned.as_ref().map_or(&[], |p| p.token_ids.as_slice())
    }

    pub fn matches_pinned_prefix(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> bool {
        self.pinned.as_ref().is_some_and(|p| {
            &p.vocab == vocab
                && p.shift_enter_newlines == shift_enter_newlines
                && self.seq_len >= p.token_ids.len()
        })
    }

    /// O(1) rollback to the pinned prefix boundary without touching VRAM contents `[0..pinned_len)`.
    pub fn rollback_to_pinned(&mut self) -> Result<usize> {
        let Some(pin) = &self.pinned else {
            return Err(VulkanEngineError::Model(
                "cannot rollback to pinned KV prefix: no prefix is pinned".into(),
            ));
        };
        let pin_len = pin.token_ids.len();
        if self.seq_len < pin_len {
            self.pinned = None;
            return Err(VulkanEngineError::Model(
                "KV cache length fell below pinned prefix length".into(),
            ));
        }
        self.seq_len = pin_len;
        Ok(pin_len)
    }

    pub fn invalidate_pin(&mut self) {
        self.clear();
    }
}

/// Per-layer FP16-packed K/V cache residing in `DEVICE_LOCAL` VRAM (Heap 0 on Radeon 780M).
///
/// Entries are append-only by sequence position, so rolling back to `pinned_prefix_len`
/// or a speculative checkpoint is an O(1) metadata truncation (`rollback_to_pinned` / `truncate`)
/// with zero GPU copies and 0 ms repeated system-prompt prefill.
pub struct LayerKvCache {
    pub k: GpuBuffer,
    pub v: GpuBuffer,
}

pub struct KvCache {
    layers: Vec<LayerKvCache>,
    kv_dim: usize,
    state: KvSequenceState,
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
            kv_dim,
            state: KvSequenceState::new(max_seq_len),
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.state.max_seq_len()
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn seq_len(&self) -> usize {
        self.state.seq_len()
    }

    pub fn layer(&self, idx: usize) -> &LayerKvCache {
        &self.layers[idx]
    }

    pub fn clear(&mut self) {
        self.state.clear();
    }

    /// Truncates the active sequence length (used for speculative rollback and cache resets).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        self.state.truncate(new_len)
    }

    pub fn advance(&mut self, delta: usize) -> Result<usize> {
        self.state.advance(delta)
    }

    pub fn pin_current_prefix(
        &mut self,
        vocab: PersonalVocabulary,
        shift_enter_newlines: bool,
        token_ids: Vec<u32>,
    ) -> Result<()> {
        self.state
            .pin_current_prefix(vocab, shift_enter_newlines, token_ids)
    }

    pub fn pinned_prefix_len(&self) -> usize {
        self.state.pinned_prefix_len()
    }

    pub fn pinned_vocab(&self) -> Option<&PersonalVocabulary> {
        self.state.pinned_vocab()
    }

    pub fn pinned_tokens(&self) -> &[u32] {
        self.state.pinned_tokens()
    }

    pub fn matches_pinned_prefix(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> bool {
        self.state
            .matches_pinned_prefix(vocab, shift_enter_newlines)
    }

    pub fn rollback_to_pinned(&mut self) -> Result<usize> {
        self.state.rollback_to_pinned()
    }

    pub fn invalidate_pin(&mut self) {
        self.state.invalidate_pin();
    }

    pub fn estimated_vram_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.k.allocated_bytes + l.v.allocated_bytes)
            .sum()
    }
}
