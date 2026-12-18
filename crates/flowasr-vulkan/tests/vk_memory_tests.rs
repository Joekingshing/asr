use ash::vk;
use flowasr_vulkan::vk::memory::{select_memory_type, MemoryUsage};

/// Mirrors the exact AMD Radeon 780M (`gfx1103`) Vulkan 1.3 memory topology verified via vulkaninfo.exe:
/// - Heap 0: 3.75 GiB DEVICE_LOCAL (type 0)
/// - Heap 1: 13.64 GiB HOST_VISIBLE | HOST_COHERENT (type 1) and + HOST_CACHED (type 3)
/// - Heap 2: 256 MiB DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT BAR (type 2 — MUST NOT be chosen!)
fn radeon_780m_memory_properties() -> vk::PhysicalDeviceMemoryProperties {
    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 3,
        memory_type_count: 4,
        ..Default::default()
    };
    props.memory_heaps[0] = vk::MemoryHeap {
        size: 4_026_531_840, // 3.75 GiB
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    props.memory_heaps[1] = vk::MemoryHeap {
        size: 14_644_412_416, // 13.64 GiB
        flags: vk::MemoryHeapFlags::empty(),
    };
    props.memory_heaps[2] = vk::MemoryHeap {
        size: 268_435_456, // 256 MiB BAR
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };

    props.memory_types[0] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
        heap_index: 0,
    };
    props.memory_types[1] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 1,
    };
    props.memory_types[2] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 2,
    };
    props.memory_types[3] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED,
        heap_index: 1,
    };
    props
}

#[test]
fn device_local_allocation_selects_heap0_and_avoids_256mb_bar_even_if_bar_listed_first() {
    let mut props = radeon_780m_memory_properties();

    // Standard ordering: type 0 = heap 0 (3.75 GiB), type 2 = heap 2 (256 MiB BAR)
    let sel = select_memory_type(&props, 0b1111, MemoryUsage::DeviceLocal)
        .expect("select DeviceLocal");
    assert_eq!(sel.type_index, 0);
    assert_eq!(sel.heap_index, 0);
    assert_eq!(sel.heap_size, 4_026_531_840);

    // Adversarially swap type 0 and type 2 so the 256 MiB BAR comes FIRST in memoryTypes:
    props.memory_types.swap(0, 2);
    let sel_swapped = select_memory_type(&props, 0b1111, MemoryUsage::DeviceLocal)
        .expect("select DeviceLocal with BAR first");
    assert_eq!(sel_swapped.type_index, 2, "must still choose pure DEVICE_LOCAL type");
    assert_eq!(sel_swapped.heap_index, 0, "must still pick 3.75 GiB Heap 0, NEVER 256 MiB BAR");
}

#[test]
fn host_upload_and_readback_select_heap1_not_bar() {
    let props = radeon_780m_memory_properties();

    let upload = select_memory_type(&props, 0b1111, MemoryUsage::HostUpload)
        .expect("select HostUpload");
    assert_eq!(upload.heap_index, 1);
    assert!(upload.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE));
    assert!(upload.property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT));
    assert!(!upload.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));

    let readback = select_memory_type(&props, 0b1111, MemoryUsage::HostReadback)
        .expect("select HostReadback");
    assert_eq!(readback.heap_index, 1);
    assert_eq!(readback.type_index, 3, "readback should prefer HOST_CACHED on Heap 1");
    assert!(readback.property_flags.contains(vk::MemoryPropertyFlags::HOST_CACHED));
}
