//! The least Vulkan that can run and time an upscaler.

use ash::{Device, Entry, Instance, TaggedStructure as _, vk};
use ffxivk_upscale::ffx::{DeviceContext, Dimensions};
use std::{error::Error, ffi::CStr};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const COLOR: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// Enabled when the device has them: what an upscaler may probe for.
const COOPERATIVE_MATRIX: &CStr = c"VK_KHR_cooperative_matrix";
const COMPUTE_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";
const OPTIONAL_EXTENSIONS: &[&CStr] = &[COOPERATIVE_MATRIX, COMPUTE_DERIVATIVES];

pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    pub physical: vk::PhysicalDevice,
    pub device: Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    timestamps: vk::QueryPool,
    nanoseconds_per_tick: f64,
    pub name: String,
    pub extensions: Vec<&'static CStr>,
}

pub struct Image {
    pub handle: vk::Image,
    memory: vk::DeviceMemory,
    pub size: Dimensions,
}

struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        // SAFETY: plain Vulkan setup; every handle is used only while its parent is alive.
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let devices = instance.enumerate_physical_devices()?;
            let kind = |physical| {
                instance
                    .get_physical_device_properties(physical)
                    .device_type
            };
            let is_discrete =
                |physical: &_| kind(*physical) == vk::PhysicalDeviceType::DISCRETE_GPU;
            // The software renderer is enough to check the image.
            let physical = devices.iter().copied().find(is_discrete);
            let physical = physical.or(devices.first().copied());
            let physical = physical.ok_or("no Vulkan device")?;
            let properties = instance.get_physical_device_properties(physical);
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .ok_or("no graphics queue")? as u32;

            let available = instance.enumerate_device_extension_properties(physical, None)?;
            let extensions: Vec<_> = OPTIONAL_EXTENSIONS
                .iter()
                .copied()
                .filter(|name| {
                    available
                        .iter()
                        .any(|e| e.extension_name_as_c_str() == Ok(*name))
                })
                .collect();
            let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();

            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            // The KHR extension kept the structure and the type value of the NV one.
            let mut derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
            let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push(&mut v11)
                .push(&mut v12)
                .push(&mut v13);
            if extensions.contains(&COMPUTE_DERIVATIVES) {
                features = features.push(&mut derivatives);
            }
            if extensions.contains(&COOPERATIVE_MATRIX) {
                features = features.push(&mut matrix);
            }
            instance.get_physical_device_features2(physical, &mut features);
            // Bounds checks would distort the timing.
            features.features.robust_buffer_access = vk::FALSE;

            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                // `push` panics when the structure has a chain of its own.
                .extend(&mut features);
            let device = instance.create_device(physical, &info, None)?;

            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let commands = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            Ok(Self {
                queue: device.get_device_queue(family, 0),
                fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                timestamps: device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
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
                pool,
                commands,
                extensions,
            })
        }
    }

    pub fn context(&self) -> DeviceContext {
        DeviceContext {
            device: self.device.handle(),
            physical_device: self.physical,
            get_device_proc_addr: self.instance.fp_v1_0().get_device_proc_addr,
        }
    }

    /// Records with `record`, runs it to completion and returns its GPU time in milliseconds.
    pub fn run(&self, record: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<f64> {
        let (device, commands) = (&self.device, self.commands);
        // SAFETY: the one command buffer is idle here, because every run waits for its fence.
        unsafe {
            device.begin_command_buffer(
                commands,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            device.cmd_reset_query_pool(commands, self.timestamps, 0, 2);
            device.cmd_write_timestamp2(
                commands,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.timestamps,
                0,
            );
            record(commands)?;
            device.cmd_write_timestamp2(
                commands,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.timestamps,
                1,
            );
            device.end_command_buffer(commands)?;
            let buffers = [commands];
            device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&buffers)],
                self.fence,
            )?;
            device.wait_for_fences(&[self.fence], true, 10_000_000_000)?;
            device.reset_fences(&[self.fence])?;
            let mut ticks = [0u64; 2];
            device.get_query_pool_results(
                self.timestamps,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64,
            )?;
            Ok(ticks[1].wrapping_sub(ticks[0]) as f64 * self.nanoseconds_per_tick / 1e6)
        }
    }

    fn allocate(
        &self,
        needs: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory> {
        // SAFETY: queries and a plain allocation on a live device.
        unsafe {
            let memory = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            let index = memory
                .memory_types_as_slice()
                .iter()
                .enumerate()
                .position(|(i, t)| {
                    needs.memory_type_bits & 1 << i != 0 && t.property_flags.contains(flags)
                })
                .ok_or("no suitable memory type")?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index as u32);
            Ok(self.device.allocate_memory(&info, None)?)
        }
    }

    pub fn image(
        &self,
        format: vk::Format,
        size: Dimensions,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: size.width,
                height: size.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlagBits::TYPE_1)
            .usage(usage);
        // SAFETY: the image is bound to memory allocated for it before anything uses it.
        unsafe {
            let handle = self.device.create_image(&info, None)?;
            let needs = self.device.get_image_memory_requirements(handle);
            let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.device.bind_image_memory(handle, memory, 0)?;
            Ok(Image {
                handle,
                memory,
                size,
            })
        }
    }

    pub fn destroy(&self, image: Image) {
        // SAFETY: called between runs, so the GPU no longer uses the image.
        unsafe {
            self.device.destroy_image(image.handle, None);
            self.device.free_memory(image.memory, None);
        }
    }

    fn buffer(&self, size: u64) -> Result<Buffer> {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        // SAFETY: as for `image`.
        unsafe {
            let handle = self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let needs = self.device.get_buffer_memory_requirements(handle);
            let flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory = self.allocate(needs, flags)?;
            self.device.bind_buffer_memory(handle, memory, 0)?;
            Ok(Buffer { handle, memory })
        }
    }

    fn free(&self, buffer: Buffer) {
        // SAFETY: as for `destroy`.
        unsafe {
            self.device.destroy_buffer(buffer.handle, None);
            self.device.free_memory(buffer.memory, None);
        }
    }

    /// Moves a whole image between layouts, with a full barrier.
    pub fn transition(
        &self,
        commands: vk::CommandBuffer,
        image: &Image,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let barriers = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(access)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(access)
            .old_layout(from)
            .new_layout(to)
            .image(image.handle)
            .subresource_range(COLOR)];
        // SAFETY: `commands` is recording and the image is alive.
        unsafe {
            self.device.cmd_pipeline_barrier2(
                commands,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
        }
    }

    fn region(size: Dimensions) -> vk::BufferImageCopy {
        vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: size.width,
                height: size.height,
                depth: 1,
            })
    }

    /// Fills a new image and leaves it readable by compute shaders.
    pub fn upload(&self, image: &Image, bytes: &[u8]) -> Result<()> {
        let staging = self.buffer(bytes.len() as u64)?;
        // SAFETY: the buffer is host-visible and exactly as long as `bytes`.
        unsafe {
            let at = self.device.map_memory(
                staging.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )?;
            at.cast::<u8>()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            self.device.unmap_memory(staging.memory);
        }
        let write = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.run(|commands| {
            self.transition(commands, image, vk::ImageLayout::UNDEFINED, write);
            // SAFETY: the image is in the layout the copy names.
            unsafe {
                let regions = [Self::region(image.size)];
                self.device.cmd_copy_buffer_to_image(
                    commands,
                    staging.handle,
                    image.handle,
                    write,
                    &regions,
                );
            }
            self.transition(
                commands,
                image,
                write,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            Ok(())
        })?;
        self.free(staging);
        Ok(())
    }

    /// Reads back an image that is in the general layout.
    pub fn download(&self, image: &Image, bytes_per_pixel: usize) -> Result<Vec<u8>> {
        let length = image.size.width as usize * image.size.height as usize * bytes_per_pixel;
        let staging = self.buffer(length as u64)?;
        let general = vk::ImageLayout::GENERAL;
        self.run(|commands| {
            self.transition(commands, image, general, general);
            // SAFETY: the image is in the layout the copy names.
            unsafe {
                let regions = [Self::region(image.size)];
                self.device.cmd_copy_image_to_buffer(
                    commands,
                    image.handle,
                    general,
                    staging.handle,
                    &regions,
                );
            }
            Ok(())
        })?;
        let mut bytes = vec![0; length];
        // SAFETY: the copy has finished, and the buffer is host-visible and `length` bytes long.
        unsafe {
            let at = self.device.map_memory(
                staging.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )?;
            at.cast::<u8>()
                .copy_to_nonoverlapping(bytes.as_mut_ptr(), length);
            self.device.unmap_memory(staging.memory);
        }
        self.free(staging);
        Ok(bytes)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: nothing is in flight, and children go before their parents.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_query_pool(self.timestamps, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
