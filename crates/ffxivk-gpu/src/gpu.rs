//! The device, with exactly the features that this project builds on. There is no fallback for a driver without them.

use crate::descriptor_heap;
use ash::{Device, Entry, Instance, TaggedStructure as _, ext, khr, vk};
use std::{error::Error, ffi::CStr};

pub type HeapProperties = vk::PhysicalDeviceDescriptorHeapPropertiesEXT<'static>;
pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const API_VERSION: u32 = vk::make_api_version(0, 1, 4, 0);
const EXTENSIONS: [&CStr; 7] = [
    khr::maintenance5::NAME,
    ext::descriptor_heap::NAME,
    ext::depth_bias_control::NAME,
    ext::depth_clip_enable::NAME,
    ext::dynamic_rendering_unused_attachments::NAME,
    ext::robustness2::NAME,
    ext::shader_stencil_export::NAME,
];

/// The one layout that images are in for as long as they exist. It allows every use, so nobody has to keep track.
pub const LAYOUT: vk::ImageLayout = vk::ImageLayout::GENERAL;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    /// In the GPU's own memory, and the CPU writes to it. Reading it back on the CPU is slow.
    Upload,
    /// Read by the CPU.
    Readback,
    Device,
}

/// RADV samples as D3D11 asks for when the name of the engine contains `DXVK` (`00-radv-defaults.conf` in Mesa). The game
/// needs that: where a copy to half the size samples exactly between four texels, other programs get another one of them.
const ENGINE: &CStr = c"ffxivk, with the D3D11 rules of DXVK";

/// The handles belong together and the sizes to the device, so others can read but not replace them.
pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    device: Device,
    heaps: descriptor_heap::Device,
    heap_properties: HeapProperties,
    depth_bias: ext::depth_bias_control::Device,
    maintenance5: khr::maintenance5::Device,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    fence: vk::Fence,
    pub name: String,
}

impl Gpu {
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn heaps(&self) -> &descriptor_heap::Device {
        &self.heaps
    }

    pub fn heap_properties(&self) -> &HeapProperties {
        &self.heap_properties
    }

    pub fn depth_bias(&self) -> &ext::depth_bias_control::Device {
        &self.depth_bias
    }

    pub fn maintenance5(&self) -> &khr::maintenance5::Device {
        &self.maintenance5
    }

    /// `DISCRETE_GPU` is the real one, which also runs the desktop: a shader that reads a bad address there can take the
    /// whole session down. `CPU` is the software renderer, where the same mistake only ends this process. There is no
    /// fallback from one to the other.
    pub fn new(kind: vk::PhysicalDeviceType) -> Result<Self> {
        // SAFETY: plain Vulkan setup; every handle is used only while its parent is alive.
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default()
                .api_version(API_VERSION)
                .engine_name(ENGINE);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let physical = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find(|physical| {
                    let properties = instance.get_physical_device_properties(*physical);
                    properties.device_type == kind
                })
                .ok_or_else(|| format!("no device of the kind {kind:?}"))?;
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
            let mut maintenance5 =
                vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
            let mut depth_bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
                .depth_bias_control(true)
                .depth_bias_exact(true)
                .least_representable_value_force_unorm_representation(true);
            let mut depth_clip =
                vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
            let mut unused =
                vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
                    .dynamic_rendering_unused_attachments(true);
            // What D3D11 promises for reads out of bounds and for empty slots.
            let mut robustness = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
                .robust_buffer_access2(true)
                .robust_image_access2(true)
                .null_descriptor(true);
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

            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(0)
                .queue_priorities(&[1.0])];
            let names = EXTENSIONS.map(CStr::as_ptr);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .push(&mut heaps)
                .push(&mut maintenance5)
                .push(&mut depth_bias)
                .push(&mut depth_clip)
                .push(&mut unused)
                .push(&mut robustness)
                .push(&mut floats)
                // `push` panics when the structure has a chain of its own.
                .extend(&mut features);
            let device = instance.create_device(physical, &info, None)?;

            let mut heap_properties = HeapProperties::default();
            let mut properties =
                vk::PhysicalDeviceProperties2::default().push(&mut heap_properties);
            instance.get_physical_device_properties2(physical, &mut properties);
            let name = properties
                .properties
                .device_name_as_c_str()?
                .to_string_lossy()
                .into_owned();
            Ok(Self {
                heaps: descriptor_heap::Device::new(&instance, &device),
                heap_properties,
                depth_bias: ext::depth_bias_control::Device::load(&instance, &device),
                maintenance5: khr::maintenance5::Device::load(&instance, &device),
                queue: device.get_device_queue(0, 0),
                memory: instance.get_physical_device_memory_properties(physical),
                pool: device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?,
                fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                name,
                _entry: entry,
                instance,
                device,
            })
        }
    }

    /// The best of the memory types in `bits` for this use.
    pub fn memory_type(&self, bits: u32, memory: Memory) -> Result<u32> {
        use vk::MemoryPropertyFlags as Flags;
        const MAPPED: u32 = Flags::HOST_VISIBLE.as_raw() | Flags::HOST_COHERENT.as_raw();
        let wanted = Flags::from_raw(match memory {
            Memory::Upload => MAPPED | Flags::DEVICE_LOCAL.as_raw(),
            Memory::Readback => MAPPED | Flags::HOST_CACHED.as_raw(),
            Memory::Device => Flags::DEVICE_LOCAL.as_raw(),
        });
        (0..self.memory.memory_type_count)
            .find(|index| {
                let flags = self.memory.memory_types[*index as usize].property_flags;
                bits >> index & 1 != 0 && flags.contains(wanted)
            })
            .ok_or_else(|| format!("no memory type for {memory:?}").into())
    }

    /// Records commands, submits them and waits until they are done.
    pub fn run(&self, record: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<()> {
        // SAFETY: the command buffer is only used here, and the GPU is done with it at the end.
        unsafe {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let commands = self.device.allocate_command_buffers(&info)?;
            self.device.begin_command_buffer(
                commands[0],
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record(commands[0])?;
            self.device.end_command_buffer(commands[0])?;
            let infos = [vk::CommandBufferSubmitInfo::default().command_buffer(commands[0])];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&infos)];
            self.device.queue_submit2(self.queue, &submit, self.fence)?;
            // Without a time limit, because the caller may free what the commands use as soon as this returns. If they
            // hang the GPU, the kernel ends them, and this fails with a lost device.
            self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.device.reset_fences(&[self.fence])?;
            self.device.free_command_buffers(self.pool, &commands);
        }
        Ok(())
    }

    /// Makes everything before it finish, and its writes visible, before anything after it starts.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering.
    pub unsafe fn full_barrier(&self, commands: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let info = vk::DependencyInfo::default().memory_barriers(&barrier);
        // SAFETY: the caller guarantees it.
        unsafe { self.device.cmd_pipeline_barrier2(commands, &info) };
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: everything else made from the device borrows it, and so is gone.
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
