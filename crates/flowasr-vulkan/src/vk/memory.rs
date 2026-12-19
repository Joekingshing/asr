use ash::vk;

use crate::{Result, VulkanEngineError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryUsage {
    /// Model weights, KV cache, activations: MUST prefer pure `DEVICE_LOCAL` on the largest heap
    /// (e.g. Radeon 780M Heap 0 = 3.75 GiB) and NEVER select the 256 MiB BAR heap!
    DeviceLocal,
    /// Host-visible staging buffer for uploading weights/inputs to GPU (Heap 1 on Radeon 780M).
    HostUpload,
    /// Host-visible coherent + preferably cached buffer for reading logits/tokens back on CPU.
    HostReadback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySelection {
    pub type_index: u32,
    pub heap_index: u32,
    pub heap_size: u64,
    pub property_flags: vk::MemoryPropertyFlags,
}

/// Selects the optimal Vulkan memory type matching `type_bits` and `usage`.
///
/// On AMD Radeon 780M (`gfx1103`):
/// - Heap 0 (3.75 GiB, `DEVICE_LOCAL`) is selected for `DeviceLocal`.
/// - Heap 1 (13.64 GiB, `HOST_VISIBLE | HOST_COHERENT [| HOST_CACHED]`) is selected for
///   `HostUpload` and `HostReadback`.
/// - Heap 2 (256 MiB, `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` BAR) is explicitly avoided
///   for all three usages when larger dedicated heaps exist.
pub fn select_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    usage: MemoryUsage,
) -> Result<MemorySelection> {
    let count = props.memory_type_count as usize;
    let mut best: Option<((bool, bool, u64), MemorySelection)> = None;

    for idx in 0..count {
        if (type_bits & (1u32 << idx)) == 0 {
            continue;
        }
        let mt = props.memory_types[idx];
        let flags = mt.property_flags;
        let heap_idx = mt.heap_index as usize;
        if heap_idx >= props.memory_heap_count as usize {
            continue;
        }
        let heap_size = props.memory_heaps[heap_idx].size;

        let score = match usage {
            MemoryUsage::DeviceLocal => {
                if !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    continue;
                }
                let not_host_visible = !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
                (not_host_visible, false, heap_size)
            }
            MemoryUsage::HostUpload => {
                let required = vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT;
                if !flags.contains(required) {
                    continue;
                }
                let not_device_local = !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                let not_cached = !flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                (not_device_local, not_cached, heap_size)
            }
            MemoryUsage::HostReadback => {
                let required = vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT;
                if !flags.contains(required) {
                    continue;
                }
                let not_device_local = !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                let is_cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                (not_device_local, is_cached, heap_size)
            }
        };

        let sel = MemorySelection {
            type_index: idx as u32,
            heap_index: mt.heap_index,
            heap_size,
            property_flags: flags,
        };

        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, sel));
        }
    }

    best.map(|(_, sel)| sel).ok_or_else(|| {
        VulkanEngineError::Vulkan(format!(
            "no suitable Vulkan memory type found for {usage:?} (type_bits=0x{type_bits:x})"
        ))
    })
}

/// Computes the largest pure `DEVICE_LOCAL` heap size (falling back to any `DEVICE_LOCAL` heap).
pub fn largest_device_local_heap_bytes(props: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let mut best = 0u64;
    for idx in 0..(props.memory_heap_count as usize) {
        let heap = props.memory_heaps[idx];
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && heap.size > best {
            best = heap.size;
        }
    }
    best
}
