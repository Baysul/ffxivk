//! The device, its memory and one frame's worth of command buffers.

use ash::{Device, Entry, Instance, TaggedStructure as _, ext, khr, vk};
use ffxivk_gpu::{descriptor_heap, generated_commands, gpu::HeapProperties};
use ffxivk_shaders::Result;
use std::{ffi::CStr, time::Duration};

pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    pub physical: vk::PhysicalDevice,
    pub device: Device,
    pub heaps: descriptor_heap::Device,
    pub generated: generated_commands::Device,
    pub queue: vk::Queue,
    fence: vk::Fence,
    timestamps: vk::QueryPool,
    nanoseconds_per_tick: f64,
    pub name: String,
}

pub struct Buffer {
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub address: vk::DeviceAddress,
    pub size: usize,
    /// Null when the memory is not mapped.
    pub mapped: *mut u8,
}

pub struct Image {
    pub handle: vk::Image,
    memory: vk::DeviceMemory,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    /// Written by the CPU, in the GPU's own memory when the CPU can reach all of it.
    Upload,
    /// Read by the CPU.
    Readback,
    Device,
}

/// Which timestamp a command buffer writes.
#[derive(Clone, Copy)]
pub enum Stamp {
    Start = 0,
    /// After generated commands are prepared.
    Prepared = 1,
    End = 2,
}

const STAMPS: u32 = 3;

impl Gpu {
    pub fn new() -> Result<Self> {
        // SAFETY: plain Vulkan setup; every handle is used only while its parent is alive.
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_4);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let physical = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find(|physical| {
                    instance
                        .get_physical_device_properties(*physical)
                        .device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .ok_or("no discrete GPU")?;
            let properties = instance.get_physical_device_properties(physical);

            const EXTENSIONS: [&CStr; 3] = [
                khr::maintenance5::NAME,
                ext::descriptor_heap::NAME,
                ext::device_generated_commands::NAME,
            ];
            let available = instance.enumerate_device_extension_properties(physical, None)?;
            for name in EXTENSIONS {
                if !available
                    .iter()
                    .any(|extension| extension.extension_name_as_c_str() == Ok(name))
                {
                    return Err(format!("{name:?} is not supported").into());
                }
            }
            let mut heaps =
                vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default().descriptor_heap(true);
            let mut generated = vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::default()
                .device_generated_commands(true);
            let mut maintenance5 =
                vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
            // The SPIR-V of our shaders uses it.
            let mut floats = vk::PhysicalDeviceShaderFloatControls2Features::default()
                .shader_float_controls2(true);
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push(&mut v11)
                .push(&mut v12)
                .push(&mut v13);
            instance.get_physical_device_features2(physical, &mut features);
            features.features.robust_buffer_access = vk::TRUE;

            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(0)
                .queue_priorities(&[1.0])];
            let names = EXTENSIONS.map(CStr::as_ptr);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .push(&mut heaps)
                .push(&mut generated)
                .push(&mut maintenance5)
                .push(&mut floats)
                // `push` panics when the structure has a chain of its own.
                .extend(&mut features);
            let device = instance.create_device(physical, &info, None)?;
            Ok(Self {
                heaps: descriptor_heap::Device::new(&instance, &device),
                generated: generated_commands::Device::new(&instance, &device),
                queue: device.get_device_queue(0, 0),
                fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                timestamps: device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(STAMPS),
                    None,
                )?,
                nanoseconds_per_tick: f64::from(properties.limits.timestamp_period),
                name: properties
                    .device_name_as_c_str()?
                    .to_string_lossy()
                    .into_owned(),
                _entry: entry,
                instance,
                physical,
                device,
            })
        }
    }

    fn memory_type(&self, bits: u32, memory: Memory) -> Result<u32> {
        use vk::MemoryPropertyFlags as Flags;
        const MAPPED: Flags =
            Flags::from_raw(Flags::HOST_VISIBLE.as_raw() | Flags::HOST_COHERENT.as_raw());
        let wanted: &[Flags] = match memory {
            Memory::Upload => &[
                Flags::from_raw(MAPPED.as_raw() | Flags::DEVICE_LOCAL.as_raw()),
                MAPPED,
            ],
            Memory::Readback => &[Flags::from_raw(
                MAPPED.as_raw() | Flags::HOST_CACHED.as_raw(),
            )],
            Memory::Device => &[Flags::DEVICE_LOCAL],
        };
        // SAFETY: the physical device belongs to the live instance.
        let types = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical)
        };
        wanted
            .iter()
            .find_map(|flags| {
                (0..types.memory_type_count).find(|index| {
                    bits & 1 << index != 0
                        && types.memory_types[*index as usize]
                            .property_flags
                            .contains(*flags)
                })
            })
            .ok_or_else(|| "no suitable memory type".into())
    }

    /// `allowed` narrows the memory types further, for memory with rules of its own.
    pub fn buffer(
        &self,
        size: usize,
        usage: vk::BufferUsageFlags2KHR,
        memory: Memory,
        allowed: u32,
    ) -> Result<Buffer> {
        let mut usage = vk::BufferUsageFlags2CreateInfoKHR::default()
            .usage(usage | vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
        // SAFETY: the buffer and its memory belong together, and the size is that of the buffer.
        unsafe {
            let handle = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .push(&mut usage),
                None,
            )?;
            let needs = self.device.get_buffer_memory_requirements(handle);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(self.memory_type(needs.memory_type_bits & allowed, memory)?)
                .push(&mut flags);
            let allocation = self.device.allocate_memory(&info, None)?;
            self.device.bind_buffer_memory(handle, allocation, 0)?;
            let mapped = if memory == Memory::Device {
                std::ptr::null_mut()
            } else {
                self.device
                    .map_memory(allocation, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                    .cast()
            };
            Ok(Buffer {
                handle,
                memory: allocation,
                address: self.device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(handle),
                ),
                size,
                mapped,
            })
        }
    }

    pub fn image(&self, info: &vk::ImageCreateInfo) -> Result<Image> {
        // SAFETY: the image and its memory belong together.
        unsafe {
            let handle = self.device.create_image(info, None)?;
            let needs = self.device.get_image_memory_requirements(handle);
            let memory = self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(self.memory_type(needs.memory_type_bits, Memory::Device)?),
                None,
            )?;
            self.device.bind_image_memory(handle, memory, 0)?;
            Ok(Image { handle, memory })
        }
    }

    pub fn destroy_buffer(&self, buffer: &Buffer) {
        // SAFETY: callers destroy a buffer once, after waiting for the GPU.
        unsafe {
            self.device.destroy_buffer(buffer.handle, None);
            self.device.free_memory(buffer.memory, None);
        }
    }

    pub fn destroy_image(&self, image: &Image) {
        // SAFETY: callers destroy an image once, after waiting for the GPU.
        unsafe {
            self.device.destroy_image(image.handle, None);
            self.device.free_memory(image.memory, None);
        }
    }

    pub fn heap_properties(&self) -> HeapProperties {
        let mut heaps = HeapProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut heaps);
        // SAFETY: the physical device belongs to the live instance and supports the extension.
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical, &mut properties);
        }
        heaps
    }

    pub fn stamp(&self, commands: vk::CommandBuffer, stamp: Stamp) {
        // SAFETY: the command buffer is recording outside a render pass, and each stamp is written once in a frame.
        unsafe {
            if matches!(stamp, Stamp::Start) {
                self.device
                    .cmd_reset_query_pool(commands, self.timestamps, 0, STAMPS);
            }
            self.device.cmd_write_timestamp2(
                commands,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.timestamps,
                stamp as u32,
            );
        }
    }

    /// Submits the command buffers in order and waits for them.
    pub fn submit(&self, commands: &[vk::CommandBuffer]) -> Result<()> {
        let infos: Vec<_> = commands
            .iter()
            .map(|commands| vk::CommandBufferSubmitInfo::default().command_buffer(*commands))
            .collect();
        // SAFETY: the command buffers have ended, and the fence is unsignalled between submissions.
        unsafe {
            self.device.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&infos)],
                self.fence,
            )?;
            self.device
                .wait_for_fences(&[self.fence], true, 10_000_000_000)?;
            self.device.reset_fences(&[self.fence])?;
        }
        Ok(())
    }

    /// The time from the start to [`Stamp::Prepared`], and from there to the end.
    pub fn times(&self) -> Result<[Duration; 2]> {
        let mut ticks = [0_u64; STAMPS as usize];
        // SAFETY: the frame that wrote all three stamps has finished.
        unsafe {
            self.device.get_query_pool_results(
                self.timestamps,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        let span = |from: usize, to: usize| {
            Duration::from_nanos(
                ((ticks[to] - ticks[from]) as f64 * self.nanoseconds_per_tick) as u64,
            )
        };
        Ok([span(0, 1), span(1, 2)])
    }

    pub fn command_pool(&self) -> Result<vk::CommandPool> {
        // SAFETY: the queue family exists.
        Ok(unsafe {
            self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                    .queue_family_index(0),
                None,
            )
        }?)
    }

    pub fn command_buffer(
        &self,
        pool: vk::CommandPool,
        level: vk::CommandBufferLevel,
    ) -> Result<vk::CommandBuffer> {
        // SAFETY: the pool is alive.
        Ok(unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(level)
                    .command_buffer_count(1),
            )
        }?[0])
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: everything else made from the device is destroyed first; see `Scene`.
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_query_pool(self.timestamps, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
