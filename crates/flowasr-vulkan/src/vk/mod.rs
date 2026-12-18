pub mod memory;
pub mod shaders;

use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ash::vk;

use crate::vk::memory::{largest_device_local_heap_bytes, select_memory_type, MemoryUsage};
use crate::vk::shaders::spirv_bytes_to_words;
use crate::{Result, VulkanEngineError};

const AMD_VENDOR_ID: u32 = 0x1002;
const STAGING_CHUNK_BYTES: usize = 16 * 1024 * 1024; // 16 MiB reusable upload staging buffer

#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: (u32, u32, u32),
    pub device_local_heap_bytes: u64,
    pub host_visible_heap_bytes: u64,
    pub subgroup_size: u32,
    pub queue_family_index: u32,
    pub dedicated_compute_queue: bool,
    /// True when Vulkan 1.3 subgroup size control supports forcing Wave32 compute shaders.
    pub supports_wave32_control: bool,
    /// True when RDNA 3 `VK_KHR_cooperative_matrix` 16x16x16 FP16->FP32 subgroup WMMA is enabled.
    pub cooperative_matrix_wmma: bool,
}

pub struct ComputePipeline {
    ctx: Arc<VulkanContext>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub binding_count: u32,
    pub push_constant_size: u32,
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
            self.ctx.device.destroy_pipeline_layout(self.layout, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

pub struct GpuBuffer {
    ctx: Arc<VulkanContext>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    pub allocated_bytes: u64,
    pub usage: MemoryUsage,
    mapped_ptr: Option<*mut u8>,
}

// SAFETY: Vulkan buffer handles and persistently mapped host-coherent pointers are synchronized
// externally by the owning engine (`&mut self` on forward/upload calls).
unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    pub fn as_mapped_slice(&self) -> Result<&[u8]> {
        let ptr = self.mapped_ptr.ok_or_else(|| {
            VulkanEngineError::Vulkan("buffer is not host-mapped".into())
        })?;
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.size as usize) })
    }

    pub fn as_mapped_slice_mut(&mut self) -> Result<&mut [u8]> {
        let ptr = self.mapped_ptr.ok_or_else(|| {
            VulkanEngineError::Vulkan("buffer is not host-mapped".into())
        })?;
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, self.size as usize) })
    }

    pub fn write_bytes(&mut self, offset: usize, src: &[u8]) -> Result<()> {
        let dst = self.as_mapped_slice_mut()?;
        if offset + src.len() > dst.len() {
            return Err(VulkanEngineError::Vulkan(format!(
                "staging write out of bounds: {} + {} > {}",
                offset,
                src.len(),
                dst.len()
            )));
        }
        dst[offset..offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    pub fn read_u32_at(&self, index: usize) -> Result<u32> {
        let bytes = self.as_mapped_slice()?;
        let off = index * 4;
        if off + 4 > bytes.len() {
            return Err(VulkanEngineError::Vulkan("read_u32_at out of bounds".into()));
        }
        Ok(u32::from_le_bytes(
            bytes[off..off + 4].try_into().unwrap(),
        ))
    }

    pub fn read_f32_vec(&self, count: usize) -> Result<Vec<f32>> {
        let bytes = self.as_mapped_slice()?;
        let needed = count * 4;
        if needed > bytes.len() {
            return Err(VulkanEngineError::Vulkan(
                "read_f32_vec out of bounds".into(),
            ));
        }
        let mut out = Vec::with_capacity(count);
        for chunk in bytes[..needed].chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            if self.mapped_ptr.is_some() {
                self.ctx.device.unmap_memory(self.memory);
            }
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
        if self.usage == MemoryUsage::DeviceLocal {
            self.ctx
                .allocated_device_local_bytes
                .fetch_sub(self.allocated_bytes, Ordering::Relaxed);
        }
    }
}

pub struct VulkanContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pub push_descriptor: ash::khr::push_descriptor::Device,
    pub queue: vk::Queue,
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub device_info: GpuDeviceInfo,
    allocated_device_local_bytes: AtomicU64,
}

impl VulkanContext {
    /// Initializes Vulkan 1.3 dynamically via system `vulkan-1.dll` / `libvulkan.so.1`
    /// and selects the preferred AMD Radeon 780M (or best available compute GPU).
    pub fn new() -> Result<Arc<Self>> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| {
            VulkanEngineError::Vulkan(format!(
                "failed to dynamically load Vulkan loader (vulkan-1.dll): {e}"
            ))
        })?;

        let app_name = CString::new("FlowASR").unwrap();
        let engine_name = CString::new("flowasr-vulkan").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::make_api_version(0, 1, 3, 0));

        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }.map_err(|e| {
            VulkanEngineError::Vulkan(format!("vkCreateInstance failed: {e}"))
        })?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }.map_err(|e| {
            VulkanEngineError::Vulkan(format!("vkEnumeratePhysicalDevices failed: {e}"))
        })?;
        if physical_devices.is_empty() {
            unsafe { instance.destroy_instance(None) };
            return Err(VulkanEngineError::Vulkan(
                "no Vulkan physical devices found".into(),
            ));
        }

        struct DeviceChoice {
            score: (bool, bool, bool, u64),
            device: vk::PhysicalDevice,
            queue_family_index: u32,
            dedicated_compute_queue: bool,
        }

        // Select best device: prefer AMD (0x1002), Vulkan 1.3+, dedicated compute queue, largest DEVICE_LOCAL heap
        let mut best_choice: Option<DeviceChoice> = None;
        for pdev in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };

            let mut dedicated_idx = None;
            let mut fallback_idx = None;
            for (idx, qf) in qf_props.iter().enumerate() {
                if qf.queue_count == 0 || !qf.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    continue;
                }
                if !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) && dedicated_idx.is_none() {
                    dedicated_idx = Some(idx as u32);
                }
                if fallback_idx.is_none() {
                    fallback_idx = Some(idx as u32);
                }
            }
            let Some(qf_idx) = dedicated_idx.or(fallback_idx) else {
                continue;
            };

            // Verify VK_KHR_push_descriptor extension is available
            let exts = unsafe { instance.enumerate_device_extension_properties(pdev) }
                .unwrap_or_default();
            let has_push_desc = exts.iter().any(|ext| {
                let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                name == ash::khr::push_descriptor::NAME
            });
            if !has_push_desc {
                continue;
            }

            let is_amd = props.vendor_id == AMD_VENDOR_ID;
            let is_vk13 = props.api_version >= vk::make_api_version(0, 1, 3, 0);
            let not_cpu = props.device_type != vk::PhysicalDeviceType::CPU;
            let vram = largest_device_local_heap_bytes(&mem_props);
            let score = (not_cpu, is_amd, is_vk13, vram);

            if best_choice
                .as_ref()
                .is_none_or(|best| score > best.score)
            {
                best_choice = Some(DeviceChoice {
                    score,
                    device: pdev,
                    queue_family_index: qf_idx,
                    dedicated_compute_queue: dedicated_idx.is_some(),
                });
            }
        }

        let Some(DeviceChoice {
            device: physical_device,
            queue_family_index,
            dedicated_compute_queue,
            ..
        }) = best_choice
        else {
            unsafe { instance.destroy_instance(None) };
            return Err(VulkanEngineError::Vulkan(
                "no Vulkan compute GPU with VK_KHR_push_descriptor found".into(),
            ));
        };

        // Query properties, subgroup info, and supported Vulkan 1.1/1.2/1.3 + cooperative matrix features
        let dev_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .unwrap_or_default();
        let has_coop_ext = dev_exts.iter().any(|ext| {
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == ash::khr::cooperative_matrix::NAME
        });

        let base_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let is_vk13 = base_props.api_version >= vk::make_api_version(0, 1, 3, 0);

        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut vk13_props = vk::PhysicalDeviceVulkan13Properties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        if is_vk13 {
            props2 = props2.push_next(&mut vk13_props);
        }
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let props = props2.properties;

        let mut supported_vk11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut supported_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut supported_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut supported_vk11)
            .push_next(&mut supported_vk12);
        if is_vk13 {
            features2 = features2.push_next(&mut supported_vk13);
        }
        if has_coop_ext {
            features2 = features2.push_next(&mut supported_coop);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };

        if supported_vk11.storage_buffer16_bit_access == vk::FALSE {
            unsafe { instance.destroy_instance(None) };
            return Err(VulkanEngineError::Vulkan(
                "GPU does not support Vulkan 1.1 storageBuffer16BitAccess required for Q6_K".into(),
            ));
        }

        let supports_wave32_control = is_vk13
            && supported_vk13.subgroup_size_control == vk::TRUE
            && supported_vk13.compute_full_subgroups == vk::TRUE
            && vk13_props.min_subgroup_size <= 32
            && vk13_props.max_subgroup_size >= 32
            && vk13_props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);

        let has_wmma_16x16x16_f16_f32 = if has_coop_ext && supported_coop.cooperative_matrix == vk::TRUE {
            let coop_instance = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            unsafe { coop_instance.get_physical_device_cooperative_matrix_properties(physical_device) }
                .unwrap_or_default()
                .iter()
                .any(|p| {
                    p.m_size == 16
                        && p.n_size == 16
                        && p.k_size == 16
                        && p.a_type == vk::ComponentTypeKHR::FLOAT16
                        && p.b_type == vk::ComponentTypeKHR::FLOAT16
                        && p.c_type == vk::ComponentTypeKHR::FLOAT32
                        && p.result_type == vk::ComponentTypeKHR::FLOAT32
                        && p.scope == vk::ScopeKHR::SUBGROUP
                })
        } else {
            false
        };

        let cooperative_matrix_wmma = has_wmma_16x16x16_f16_f32
            && supports_wave32_control
            && supported_vk12.shader_float16 == vk::TRUE
            && supported_vk12.vulkan_memory_model == vk::TRUE;

        let mut enable_vk11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true)
            .uniform_and_storage_buffer16_bit_access(
                supported_vk11.uniform_and_storage_buffer16_bit_access == vk::TRUE,
            );
        let mut enable_vk12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(supported_vk12.storage_buffer8_bit_access == vk::TRUE)
            .shader_float16(supported_vk12.shader_float16 == vk::TRUE)
            .shader_int8(supported_vk12.shader_int8 == vk::TRUE)
            .vulkan_memory_model(supported_vk12.vulkan_memory_model == vk::TRUE)
            .vulkan_memory_model_device_scope(
                supported_vk12.vulkan_memory_model_device_scope == vk::TRUE,
            );
        let mut enable_vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(supports_wave32_control)
            .compute_full_subgroups(supports_wave32_control);
        let mut enable_coop =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);

        let queue_priorities = [1.0f32];
        let queue_create_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities)];

        let mut enabled_extensions = vec![ash::khr::push_descriptor::NAME.as_ptr()];
        if cooperative_matrix_wmma {
            enabled_extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }

        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_info)
            .enabled_extension_names(&enabled_extensions)
            .push_next(&mut enable_vk11)
            .push_next(&mut enable_vk12);
        if is_vk13 {
            device_create_info = device_create_info.push_next(&mut enable_vk13);
        }
        if cooperative_matrix_wmma {
            device_create_info = device_create_info.push_next(&mut enable_coop);
        }

        let device =
            unsafe { instance.create_device(physical_device, &device_create_info, None) }
                .map_err(|e| {
                    unsafe { instance.destroy_instance(None) };
                    VulkanEngineError::Vulkan(format!("vkCreateDevice failed: {e}"))
                })?;

        let push_descriptor = ash::khr::push_descriptor::Device::new(&instance, &device);
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }.map_err(|e| {
            VulkanEngineError::Vulkan(format!("vkCreateCommandPool failed: {e}"))
        })?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| {
                VulkanEngineError::Vulkan(format!("vkAllocateCommandBuffers failed: {e}"))
            })?[0];

        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| VulkanEngineError::Vulkan(format!("vkCreateFence failed: {e}")))?;

        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let dev_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let device_local_heap_bytes = largest_device_local_heap_bytes(&memory_properties);
        let host_visible_heap_bytes = select_memory_type(
            &memory_properties,
            u32::MAX,
            MemoryUsage::HostUpload,
        )
        .map_or(0, |s| s.heap_size);

        let device_info = GpuDeviceInfo {
            name: dev_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            api_version: (
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
            ),
            device_local_heap_bytes,
            host_visible_heap_bytes,
            subgroup_size: subgroup_props.subgroup_size,
            queue_family_index,
            dedicated_compute_queue,
            supports_wave32_control,
            cooperative_matrix_wmma,
        };

        Ok(Arc::new(Self {
            _entry: entry,
            instance,
            device,
            push_descriptor,
            queue,
            command_pool,
            command_buffer,
            fence,
            memory_properties,
            device_info,
            allocated_device_local_bytes: AtomicU64::new(0),
        }))
    }

    pub fn allocated_device_local_bytes(&self) -> u64 {
        self.allocated_device_local_bytes.load(Ordering::Relaxed)
    }

    /// Allocates a Vulkan storage/transfer buffer on the heap appropriate for `usage`:
    /// - `DeviceLocal` -> Heap 0 (3.75 GiB on Radeon 780M, NEVER 256 MiB BAR!)
    /// - `HostUpload` / `HostReadback` -> Heap 1 (13.64 GiB host-visible coherent RAM)
    pub fn allocate_buffer(
        self: &Arc<Self>,
        size: u64,
        usage: MemoryUsage,
    ) -> Result<GpuBuffer> {
        let alloc_size = size.max(16);
        let buffer_usage = match usage {
            MemoryUsage::DeviceLocal => {
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC
            }
            MemoryUsage::HostUpload => {
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER
            }
            MemoryUsage::HostReadback => {
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER
            }
        };

        let buf_info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(buffer_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }.map_err(|e| {
            VulkanEngineError::Vulkan(format!("vkCreateBuffer({alloc_size}) failed: {e}"))
        })?;

        let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let selection = select_memory_type(&self.memory_properties, mem_reqs.memory_type_bits, usage)?;

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(selection.type_index);

        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            unsafe { self.device.destroy_buffer(buffer, None) };
            VulkanEngineError::Vulkan(format!(
                "vkAllocateMemory({} bytes, heap={}, type={}) failed: {e}",
                mem_reqs.size, selection.heap_index, selection.type_index
            ))
        })?;

        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(VulkanEngineError::Vulkan(format!(
                "vkBindBufferMemory failed: {e}"
            )));
        }

        let mapped_ptr = if matches!(usage, MemoryUsage::HostUpload | MemoryUsage::HostReadback) {
            let ptr = unsafe {
                self.device
                    .map_memory(memory, 0, mem_reqs.size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                }
                VulkanEngineError::Vulkan(format!("vkMapMemory failed: {e}"))
            })?;
            Some(ptr as *mut u8)
        } else {
            self.allocated_device_local_bytes
                .fetch_add(mem_reqs.size, Ordering::Relaxed);
            None
        };

        Ok(GpuBuffer {
            ctx: Arc::clone(self),
            buffer,
            memory,
            size: alloc_size,
            allocated_bytes: mem_reqs.size,
            usage,
            mapped_ptr,
        })
    }

    /// Uploads a byte slice to a newly allocated `DEVICE_LOCAL` buffer using a reusable staging buffer.
    pub fn upload_bytes_to_device_local(
        self: &Arc<Self>,
        data: &[u8],
        staging: &mut GpuBuffer,
    ) -> Result<GpuBuffer> {
        let dst = self.allocate_buffer(data.len() as u64, MemoryUsage::DeviceLocal)?;
        let chunk_cap = staging.size as usize;
        let mut offset = 0usize;
        while offset < data.len() {
            let take = (data.len() - offset).min(chunk_cap);
            staging.write_bytes(0, &data[offset..offset + take])?;
            self.copy_buffer_sync(staging.buffer, 0, dst.buffer, offset as u64, take as u64)?;
            offset += take;
        }
        Ok(dst)
    }

    /// Allocates a `DEVICE_LOCAL` buffer and streams data into it in chunks via `streamer`,
    /// avoiding holding full multi-hundred-MB tensors in host RAM.
    pub fn upload_streamed_to_device_local(
        self: &Arc<Self>,
        total_bytes: u64,
        staging: &mut GpuBuffer,
        stream_fn: impl FnOnce(
            usize,
            &mut dyn FnMut(u64, &[u8]) -> Result<()>,
        ) -> Result<()>,
    ) -> Result<GpuBuffer> {
        let dst = self.allocate_buffer(total_bytes, MemoryUsage::DeviceLocal)?;
        let chunk_cap = staging.size as usize;
        let mut copy_chunk = |dst_offset: u64, bytes: &[u8]| -> Result<()> {
            staging.write_bytes(0, bytes)?;
            self.copy_buffer_sync(
                staging.buffer,
                0,
                dst.buffer,
                dst_offset,
                bytes.len() as u64,
            )
        };
        stream_fn(chunk_cap, &mut copy_chunk)?;
        Ok(dst)
    }

    pub fn create_staging_upload_buffer(self: &Arc<Self>) -> Result<GpuBuffer> {
        self.allocate_buffer(STAGING_CHUNK_BYTES as u64, MemoryUsage::HostUpload)
    }

    pub fn create_compute_pipeline(
        self: &Arc<Self>,
        spv_bytes: &[u8],
        binding_count: u32,
        push_constant_size: u32,
    ) -> Result<ComputePipeline> {
        self.create_compute_pipeline_with_subgroup_size(
            spv_bytes,
            binding_count,
            push_constant_size,
            None,
        )
    }

    /// Creates a compute pipeline explicitly pinned to Wave32 (`requiredSubgroupSize = 32` +
    /// `REQUIRE_FULL_SUBGROUPS`) for RDNA 3 `VK_KHR_cooperative_matrix` (WMMA) and Wave32 kernels.
    pub fn create_compute_pipeline_wave32(
        self: &Arc<Self>,
        spv_bytes: &[u8],
        binding_count: u32,
        push_constant_size: u32,
    ) -> Result<ComputePipeline> {
        if !self.device_info.supports_wave32_control {
            return Err(VulkanEngineError::Vulkan(
                "GPU does not support Wave32 subgroup size control".into(),
            ));
        }
        self.create_compute_pipeline_with_subgroup_size(
            spv_bytes,
            binding_count,
            push_constant_size,
            Some(32),
        )
    }

    fn create_compute_pipeline_with_subgroup_size(
        self: &Arc<Self>,
        spv_bytes: &[u8],
        binding_count: u32,
        push_constant_size: u32,
        required_subgroup_size: Option<u32>,
    ) -> Result<ComputePipeline> {
        let words = spirv_bytes_to_words(spv_bytes);
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let shader_module = unsafe { self.device.create_shader_module(&module_info, None) }
            .map_err(|e| {
                VulkanEngineError::Vulkan(format!("vkCreateShaderModule failed: {e}"))
            })?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..binding_count)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();

        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let set_layout = unsafe {
            self.device
                .create_descriptor_set_layout(&set_layout_info, None)
        }
        .map_err(|e| {
            unsafe { self.device.destroy_shader_module(shader_module, None) };
            VulkanEngineError::Vulkan(format!("vkCreateDescriptorSetLayout failed: {e}"))
        })?;

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_size)];
        let set_layouts = [set_layout];
        let layout_info = if push_constant_size > 0 {
            vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_ranges)
        } else {
            vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts)
        };
        let layout = unsafe { self.device.create_pipeline_layout(&layout_info, None) }.map_err(
            |e| {
                unsafe {
                    self.device.destroy_shader_module(shader_module, None);
                    self.device.destroy_descriptor_set_layout(set_layout, None);
                }
                VulkanEngineError::Vulkan(format!("vkCreatePipelineLayout failed: {e}"))
            },
        )?;

        let entry_name = CString::new("main").unwrap();
        let mut req_sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_name);
        if let Some(sg_size) = required_subgroup_size {
            req_sg_info = req_sg_info.required_subgroup_size(sg_size);
            stage_info = stage_info
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut req_sg_info);
        }
        let pipe_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout)];

        let pipeline = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipe_info, None)
        }
        .map_err(|(_, e)| {
            unsafe {
                self.device.destroy_shader_module(shader_module, None);
                self.device.destroy_pipeline_layout(layout, None);
                self.device.destroy_descriptor_set_layout(set_layout, None);
            }
            VulkanEngineError::Vulkan(format!("vkCreateComputePipelines failed: {e}"))
        })?[0];

        unsafe { self.device.destroy_shader_module(shader_module, None) };

        Ok(ComputePipeline {
            ctx: Arc::clone(self),
            pipeline,
            layout,
            set_layout,
            binding_count,
            push_constant_size,
        })
    }

    pub fn begin_commands(&self) -> Result<vk::CommandBuffer> {
        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| {
                    VulkanEngineError::Vulkan(format!("vkResetCommandBuffer failed: {e}"))
                })?;
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(self.command_buffer, &begin_info)
                .map_err(|e| {
                    VulkanEngineError::Vulkan(format!("vkBeginCommandBuffer failed: {e}"))
                })?;
        }
        Ok(self.command_buffer)
    }

    pub fn submit_and_wait(&self, cmd: vk::CommandBuffer) -> Result<()> {
        unsafe {
            self.device.end_command_buffer(cmd).map_err(|e| {
                VulkanEngineError::Vulkan(format!("vkEndCommandBuffer failed: {e}"))
            })?;
            self.device
                .reset_fences(&[self.fence])
                .map_err(|e| VulkanEngineError::Vulkan(format!("vkResetFences failed: {e}")))?;

            let cmds = [cmd];
            let submit_info = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device
                .queue_submit(self.queue, &submit_info, self.fence)
                .map_err(|e| VulkanEngineError::Vulkan(format!("vkQueueSubmit failed: {e}")))?;

            self.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| {
                    VulkanEngineError::Vulkan(format!("vkWaitForFences failed: {e}"))
                })?;
        }
        Ok(())
    }

    pub fn copy_buffer_sync(
        &self,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        let cmd = self.begin_commands()?;
        let region = [vk::BufferCopy {
            src_offset,
            dst_offset,
            size,
        }];
        unsafe {
            self.device.cmd_copy_buffer(cmd, src, dst, &region);
        }
        self.submit_and_wait(cmd)
    }

    /// Inserts a compute-to-compute memory barrier (`SHADER_WRITE -> SHADER_READ | SHADER_WRITE`).
    pub fn cmd_compute_barrier(&self, cmd: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Inserts a transfer-write to compute-shader-read barrier.
    pub fn cmd_transfer_to_compute_barrier(&self, cmd: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Inserts a compute-shader-write to transfer-read barrier (before readback copy).
    pub fn cmd_compute_to_transfer_barrier(&self, cmd: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Records a compute dispatch using `VK_KHR_push_descriptor` and push constants.
    pub fn cmd_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        pipeline: &ComputePipeline,
        buffers: &[&GpuBuffer],
        push_constants: &[u8],
        groups: (u32, u32, u32),
    ) {
        debug_assert_eq!(buffers.len(), pipeline.binding_count as usize);
        debug_assert!(buffers.len() <= 8);
        debug_assert_eq!(push_constants.len(), pipeline.push_constant_size as usize);

        let mut buf_infos = [vk::DescriptorBufferInfo::default(); 8];
        let mut writes = [vk::WriteDescriptorSet::default(); 8];
        for (i, buf) in buffers.iter().enumerate() {
            buf_infos[i] = vk::DescriptorBufferInfo {
                buffer: buf.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            };
        }
        for i in 0..buffers.len() {
            writes[i] = vk::WriteDescriptorSet {
                s_type: vk::StructureType::WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: vk::DescriptorSet::null(),
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[i],
                p_texel_buffer_view: ptr::null(),
                _marker: std::marker::PhantomData,
            };
        }

        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            self.push_descriptor.cmd_push_descriptor_set(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &writes[..buffers.len()],
            );
            if !push_constants.is_empty() {
                self.device.cmd_push_constants(
                    cmd,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            self.device
                .cmd_dispatch(cmd, groups.0, groups.1, groups.2);
        }
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
