//! The device, with exactly the features that this project builds on. There is no fallback for a driver without them.

use crate::descriptor_heap;
use ash::{Device, Entry, Instance, TaggedStructure as _, amd, ext, khr, vk};
use std::{
    error::Error,
    ffi::CStr,
    sync::{Mutex, MutexGuard, PoisonError},
};

pub type HeapProperties = vk::PhysicalDeviceDescriptorHeapPropertiesEXT<'static>;
pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const API_VERSION: u32 = vk::make_api_version(0, 1, 4, 0);
const EXTENSIONS: [&CStr; 10] = [
    khr::maintenance5::NAME,
    khr::pipeline_library::NAME,
    ext::graphics_pipeline_library::NAME,
    ext::descriptor_heap::NAME,
    ext::custom_border_color::NAME,
    ext::depth_bias_control::NAME,
    ext::depth_clip_enable::NAME,
    ext::dynamic_rendering_unused_attachments::NAME,
    ext::robustness2::NAME,
    ext::shader_stencil_export::NAME,
];

/// What AMD's upscalers use where the GPU has it, what says how much memory is left, and what opens textures of other processes.
const OPTIONAL: [&CStr; 5] = [
    c"VK_KHR_compute_shader_derivatives",
    khr::cooperative_matrix::NAME,
    ext::memory_budget::NAME,
    khr::external_memory_win32::NAME,
    amd::anti_lag::NAME,
];

/// What says when a frame was really on the screen, and what that needs.
const TIMING: [&CStr; 3] = [
    khr::present_id2::NAME,
    khr::calibrated_timestamps::NAME,
    ext::present_timing::NAME,
];

/// The one layout that images are in for as long as they exist. It allows every use, so nobody has to keep track.
pub const LAYOUT: vk::ImageLayout = vk::ImageLayout::GENERAL;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    /// In the GPU's own memory, and the CPU writes to it. Reading it back on the CPU is slow.
    Upload,
    /// In the CPU's memory, where it can read fast. The GPU reaches it over the bus.
    Cached,
    Device,
    /// In the CPU's memory, for the GPU to read over the bus. The CPU has nothing to do with it.
    Remote,
}

/// How much of the GPU's memory there is, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Room {
    /// What this process has.
    pub ours: vk::DeviceSize,
    /// What nobody has.
    pub free: vk::DeviceSize,
}

/// RADV samples as D3D11 asks for when the name of the engine contains `DXVK` (`00-radv-defaults.conf` in Mesa). The game
/// needs that: where a copy to half the size samples exactly between four texels, other programs get another one of them.
const ENGINE: &CStr = c"ffxivk, with the D3D11 rules of DXVK";

/// What compute shaders can have at most.
#[derive(Debug, Clone)]
pub struct ComputeLimits {
    /// Images that one can write to.
    pub written_images: u32,
    /// The threads of a group: on the first two axes, and all of them.
    pub group: [u32; 2],
    pub threads: u32,
    /// Bytes that the threads of a group share.
    pub shared: u32,
    /// Parts of a group that run together, if somebody asks for their size.
    pub subgroups: u32,
    /// What SPIR-V calls everything else that they can use, by its numbers.
    pub capabilities: Vec<u32>,
}

/// The SPIR-V capabilities of compute shaders that the GPU has and that the device is made with.
fn capabilities(
    can: &vk::PhysicalDeviceFeatures,
    v12: &vk::PhysicalDeviceVulkan12Features<'_>,
    groups: vk::SubgroupFeatureFlags,
) -> Vec<u32> {
    use vk::SubgroupFeatureFlags as Groups;
    let has = |group| groups.contains(group);
    [
        // Matrices, shaders, questions about images, and threads that run together: these are always there.
        (0, true),
        (1, true),
        (50, true),
        (61, true),
        (9, v12.shader_float16 != 0),
        (10, can.shader_float64 != 0),
        (11, can.shader_int64 != 0),
        (22, can.shader_int16 != 0),
        (25, can.shader_image_gather_extended != 0),
        (39, v12.shader_int8 != 0),
        (49, can.shader_storage_image_extended_formats != 0),
        (55, can.shader_storage_image_read_without_format != 0),
        (56, can.shader_storage_image_write_without_format != 0),
        (62, has(Groups::VOTE)),
        (63, has(Groups::ARITHMETIC)),
        (64, has(Groups::BALLOT)),
        (65, has(Groups::SHUFFLE)),
        (66, has(Groups::SHUFFLE_RELATIVE)),
        (67, has(Groups::CLUSTERED)),
        (68, has(Groups::QUAD)),
    ]
    .into_iter()
    .filter_map(|(number, is_there)| is_there.then_some(number))
    .collect()
}

/// For commands that run on their own, while the caller waits.
struct Once {
    pool: vk::CommandPool,
    fence: vk::Fence,
}

/// The handles belong together and the sizes to the device, so others can read but not replace them.
pub struct Gpu {
    entry: Entry,
    instance: Instance,
    physical: vk::PhysicalDevice,
    device: Device,
    heaps: descriptor_heap::Device,
    heap_properties: HeapProperties,
    storage_alignment: vk::DeviceSize,
    /// Nanoseconds.
    timestamp_period: f32,
    has_derivatives: bool,
    has_small_numbers: bool,
    has_small_groups: bool,
    has_free_images: bool,
    limits: ComputeLimits,
    has_group_sums: bool,
    has_budget: bool,
    has_present_timing: bool,
    can_adopt: bool,
    slot: Option<String>,
    depth_bias: ext::depth_bias_control::Device,
    maintenance5: khr::maintenance5::Device,
    anti_lag: Option<amd::anti_lag::Device>,
    /// Vulkan lets one thread at a time use it.
    queue: Mutex<vk::Queue>,
    memory: vk::PhysicalDeviceMemoryProperties,
    once: Mutex<Once>,
    pub name: String,
}

/// A device's UUID.
pub type Identity = [u8; vk::UUID_SIZE as usize];

/// Which GPU to use.
#[derive(Debug, Clone, Copy)]
pub enum Choice {
    /// `DISCRETE_GPU` is the real one, which also runs the desktop: a shader that reads a bad address there can take the
    /// whole session down. `CPU` is the software renderer, where the same mistake only ends this process.
    Kind(vk::PhysicalDeviceType),
    /// By its numbers, which DXGI has, too.
    Ids { vendor: u32, device: u32 },
    /// By what [`identity`] gives for the device of another instance.
    Identity(Identity),
}

impl Choice {
    /// # Safety
    /// The device is one of this instance.
    unsafe fn fits(self, instance: &Instance, physical: vk::PhysicalDevice) -> bool {
        // SAFETY: the caller guarantees it.
        let (properties, identity) = unsafe { describe(instance, physical) };
        match self {
            Self::Kind(kind) => properties.device_type == kind,
            Self::Ids { vendor, device } => {
                (properties.vendor_id, properties.device_id) == (vendor, device)
            }
            Self::Identity(wanted) => identity == wanted,
        }
    }
}

/// # Safety
/// The device is one of this instance.
unsafe fn describe(
    instance: &Instance,
    physical: vk::PhysicalDevice,
) -> (vk::PhysicalDeviceProperties, Identity) {
    let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut v11);
    // SAFETY: the caller guarantees it.
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    let properties = properties.properties;
    (properties, v11.device_uuid)
}

/// # Safety
/// The device is one of this instance, and has `VK_EXT_pci_bus_info`.
unsafe fn slot(instance: &Instance, physical: vk::PhysicalDevice) -> String {
    let mut place = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut place);
    // SAFETY: the caller guarantees it.
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    let vk::PhysicalDevicePCIBusInfoPropertiesEXT {
        pci_domain,
        pci_bus,
        pci_device,
        pci_function,
        ..
    } = place;
    format!("{pci_domain:04x}:{pci_bus:02x}:{pci_device:02x}.{pci_function:x}")
}

/// What a device has in common with itself in other instances, whatever it is called there.
///
/// # Safety
/// The device is one of this instance, which is alive.
pub unsafe fn identity(instance: vk::Instance, physical: vk::PhysicalDevice) -> Result<Identity> {
    let entry = load()?;
    // SAFETY: the caller guarantees it.
    Ok(unsafe {
        let instance = Instance::load(entry.static_fn(), instance);
        describe(&instance, physical).1
    })
}

fn load() -> Result<Entry> {
    // DXVK takes Wine's own library, too. Programs that change what a game does with Vulkan look for the usual one, and
    // they have to do with DXGI here.
    #[cfg(windows)]
    // SAFETY: Wine makes this library, and it is the same as the usual one there.
    if let Ok(entry) = unsafe { Entry::load_from("winevulkan.dll") } {
        return Ok(entry);
    }
    // SAFETY: the usual library is Vulkan.
    Ok(unsafe { Entry::load() }?)
}

/// What the instance needs to show images in a window.
const PRESENTING: [&CStr; 2] = [khr::surface::NAME, khr::win32_surface::NAME];

/// The family of the only queue that is used.
pub const QUEUE_FAMILY: u32 = 0;

impl Gpu {
    pub fn entry(&self) -> &Entry {
        &self.entry
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    pub fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn heaps(&self) -> &descriptor_heap::Device {
        &self.heaps
    }

    pub fn heap_properties(&self) -> &HeapProperties {
        &self.heap_properties
    }

    /// Storage buffers start at a multiple of this.
    pub fn storage_alignment(&self) -> vk::DeviceSize {
        self.storage_alignment
    }

    /// Whether compute shaders can have derivatives (`VK_KHR_compute_shader_derivatives`).
    pub fn has_derivatives(&self) -> bool {
        self.has_derivatives
    }

    /// Whether shaders can compute with floats of 16 bits and have such numbers in buffers, and can say how many of them run together.
    pub fn has_small_numbers(&self) -> bool {
        self.has_small_numbers
    }

    /// Whether shaders can write to images without saying their format, to those of the rarer formats, and to five of them at once.
    pub fn has_free_images(&self) -> bool {
        self.has_free_images
    }

    pub fn compute_limits(&self) -> &ComputeLimits {
        &self.limits
    }

    /// Whether the threads of a compute shader that run together can add up their numbers.
    pub fn has_group_sums(&self) -> bool {
        self.has_group_sums
    }

    /// Whether 32 threads of a compute shader run together if it asks for that, and otherwise maybe 64.
    pub fn has_small_groups(&self) -> bool {
        self.has_small_groups
    }

    /// Whether windows can say when a frame was on the screen (`VK_EXT_present_timing`). Not every window can.
    pub fn has_present_timing(&self) -> bool {
        self.has_present_timing
    }

    /// Whether images can have memory of another process (`VK_KHR_external_memory_win32`).
    pub fn can_adopt(&self) -> bool {
        self.can_adopt
    }

    /// The slot that the GPU is in, as Linux writes it: `0000:0b:00.0`.
    pub fn slot(&self) -> Option<&str> {
        self.slot.as_deref()
    }

    /// What the GPU's clock says, in nanoseconds.
    pub fn nanoseconds(&self, ticks: u64) -> u64 {
        (ticks as f64 * f64::from(self.timestamp_period)) as u64
    }

    pub fn depth_bias(&self) -> &ext::depth_bias_control::Device {
        &self.depth_bias
    }

    pub fn maintenance5(&self) -> &khr::maintenance5::Device {
        &self.maintenance5
    }

    /// `VK_AMD_anti_lag`, if the driver has it.
    pub fn anti_lag(&self) -> Option<&amd::anti_lag::Device> {
        self.anti_lag.as_ref()
    }

    /// There is no fallback to another device than the one that is asked for.
    pub fn new(choice: Choice, presents: bool) -> Result<Self> {
        // SAFETY: plain Vulkan setup; every handle is used only while its parent is alive.
        unsafe {
            let entry = load()?;
            let app = vk::ApplicationInfo::default()
                .api_version(API_VERSION)
                .engine_name(ENGINE);
            let mut names = Vec::new();
            let mut can_ask_surfaces = false;
            if presents {
                names.extend(PRESENTING);
                let available = entry.enumerate_instance_extension_properties(None)?;
                let mut available = available.iter().map(|one| one.extension_name_as_c_str());
                can_ask_surfaces =
                    available.any(|one| one == Ok(khr::get_surface_capabilities2::NAME));
                names.extend(can_ask_surfaces.then_some(khr::get_surface_capabilities2::NAME));
            }
            let names: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app)
                    .enabled_extension_names(&names),
                None,
            )?;
            let physical = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find(|physical| choice.fits(&instance, *physical))
                .ok_or_else(|| format!("no Vulkan device for {choice:?}"))?;
            let available = instance.enumerate_device_extension_properties(physical, None)?;
            let mut names = EXTENSIONS.to_vec();
            if presents {
                names.push(khr::swapchain::NAME);
            }
            let has = |name: &CStr| {
                let mut names = available.iter().map(|one| one.extension_name_as_c_str());
                names.any(|one| one == Ok(name))
            };
            if let Some(name) = names.iter().find(|name| !has(name)) {
                return Err(format!("{name:?} is not supported").into());
            }
            let [
                has_derivatives,
                has_matrices,
                has_budget,
                can_adopt,
                has_anti_lag,
            ] = OPTIONAL.map(has);
            names.extend(OPTIONAL.into_iter().filter(|name| has(name)));
            let mut has_present_timing = can_ask_surfaces && TIMING.iter().all(|name| has(name));
            if has_present_timing {
                names.extend(TIMING);
            }

            let mut heaps =
                vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default().descriptor_heap(true);
            let mut borders = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
                .custom_border_colors(true)
                .custom_border_color_without_format(true);
            let mut maintenance5 =
                vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
            let mut depth_bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
                .depth_bias_control(true)
                .depth_bias_exact(true)
                .least_representable_value_force_unorm_representation(true);
            let mut depth_clip =
                vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
            let mut libraries = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
                .graphics_pipeline_library(true);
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
            // The extension of all makers kept the structure of the one that was NVIDIA's.
            let mut derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
            let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut anti_lag = vk::PhysicalDeviceAntiLagFeaturesAMD::default();
            let mut ids = vk::PhysicalDevicePresentId2FeaturesKHR::default();
            let mut timing = vk::PhysicalDevicePresentTimingFeaturesEXT::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push(&mut v11)
                .push(&mut v12)
                .push(&mut v13);
            if has_derivatives {
                features = features.push(&mut derivatives);
            }
            if has_matrices {
                features = features.push(&mut matrices);
            }
            if has_anti_lag {
                features = features.push(&mut anti_lag);
            }
            if has_present_timing {
                features = features.push(&mut ids).push(&mut timing);
            }
            instance.get_physical_device_features2(physical, &mut features);

            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(QUEUE_FAMILY)
                .queue_priorities(&[1.0])];
            let names: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names)
                .push(&mut heaps)
                .push(&mut borders)
                .push(&mut maintenance5)
                .push(&mut depth_bias)
                .push(&mut depth_clip)
                .push(&mut libraries)
                .push(&mut unused)
                .push(&mut robustness)
                .push(&mut floats)
                // `push` panics when the structure has a chain of its own.
                .extend(&mut features);
            let device = instance.create_device(physical, &info, None)?;
            let can = features.features;
            let has_free_images = can.shader_storage_image_write_without_format != 0
                && can.shader_storage_image_extended_formats != 0;
            let has_small_numbers = v12.shader_float16 != 0
                && v11.storage_buffer16_bit_access != 0
                && v13.subgroup_size_control != 0;
            has_present_timing &= ids.present_id2 != 0 && timing.present_timing != 0;
            let has_derivatives =
                has_derivatives && derivatives.compute_derivative_group_quads != 0;

            let mut heap_properties = HeapProperties::default();
            let mut groups = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut sums = vk::PhysicalDeviceSubgroupProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default()
                .push(&mut heap_properties)
                .push(&mut groups)
                .push(&mut sums);
            instance.get_physical_device_properties2(physical, &mut properties);
            let limits = &properties.properties.limits;
            let storage_alignment = limits.min_storage_buffer_offset_alignment;
            let timestamp_period = limits.timestamp_period;
            let name = properties
                .properties
                .device_name_as_c_str()?
                .to_string_lossy()
                .into_owned();
            Ok(Self {
                heaps: descriptor_heap::Device::new(&instance, &device),
                heap_properties,
                storage_alignment,
                timestamp_period,
                has_derivatives,
                has_small_numbers,
                has_free_images: has_free_images
                    && limits.max_per_stage_descriptor_storage_images >= 5,
                limits: ComputeLimits {
                    written_images: limits.max_per_stage_descriptor_storage_images,
                    group: [
                        limits.max_compute_work_group_size[0],
                        limits.max_compute_work_group_size[1],
                    ],
                    threads: limits.max_compute_work_group_invocations,
                    shared: limits.max_compute_shared_memory_size,
                    subgroups: groups.max_compute_workgroup_subgroups,
                    capabilities: capabilities(&can, &v12, sums.supported_operations),
                },
                has_group_sums: sums
                    .supported_operations
                    .contains(vk::SubgroupFeatureFlags::ARITHMETIC)
                    && sums
                        .supported_stages
                        .contains(vk::ShaderStageFlags::COMPUTE),
                // Where 32 is the most, the driver knows better.
                has_small_groups: has_small_numbers
                    && groups.min_subgroup_size <= 32
                    && groups.max_subgroup_size > 32
                    && groups.max_compute_workgroup_subgroups >= 2
                    && groups
                        .required_subgroup_size_stages
                        .contains(vk::ShaderStageFlags::COMPUTE),
                has_budget,
                has_present_timing,
                can_adopt,
                slot: has(ext::pci_bus_info::NAME).then(|| slot(&instance, physical)),
                depth_bias: ext::depth_bias_control::Device::load(&instance, &device),
                maintenance5: khr::maintenance5::Device::load(&instance, &device),
                anti_lag: (has_anti_lag && anti_lag.anti_lag != 0)
                    .then(|| amd::anti_lag::Device::load(&instance, &device)),
                queue: Mutex::new(device.get_device_queue(QUEUE_FAMILY, 0)),
                memory: instance.get_physical_device_memory_properties(physical),
                once: Mutex::new(Once {
                    pool: device
                        .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)?,
                    fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                }),
                name,
                entry,
                instance,
                physical,
                device,
            })
        }
    }

    /// The best of the memory types in `bits` for this use.
    pub fn memory_type(&self, bits: u32, memory: Memory) -> Result<u32> {
        use vk::MemoryPropertyFlags as Flags;
        const MAPPED: u32 = Flags::HOST_VISIBLE.as_raw() | Flags::HOST_COHERENT.as_raw();
        const LOCAL: u32 = Flags::DEVICE_LOCAL.as_raw();
        const CACHED: u32 = Flags::HOST_CACHED.as_raw();
        let find = |wanted: u32, unwanted: u32| {
            (0..self.memory.memory_type_count).find(|index| {
                let flags = self.memory.memory_types[*index as usize].property_flags;
                bits >> index & 1 != 0
                    && flags.contains(Flags::from_raw(wanted))
                    && !flags.intersects(Flags::from_raw(unwanted))
            })
        };
        let kind = match memory {
            Memory::Upload => find(MAPPED | LOCAL, 0),
            Memory::Cached => find(MAPPED | CACHED, 0),
            Memory::Device => find(LOCAL, 0),
            // The GPU reads faster what the CPU does not cache. A software renderer has only one kind of memory.
            Memory::Remote => find(MAPPED, LOCAL | CACHED)
                .or_else(|| find(MAPPED, LOCAL))
                .or_else(|| find(0, 0)),
        };
        kind.ok_or_else(|| format!("no memory type for {memory:?}").into())
    }

    /// How much of the GPU's memory is taken, by us and by all programs. `None` if the driver does not say it. This asks the
    /// kernel, so it is not for every draw.
    pub fn room(&self) -> Option<Room> {
        if !self.has_budget {
            return None;
        }
        let kind = self.memory_type(u32::MAX, Memory::Device).ok()?;
        let heap = self.memory.memory_types[kind as usize].heap_index as usize;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push(&mut budget);
        // SAFETY: the device is one of this instance, and has the extension.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut properties);
        }
        // The budget is what we have and what is free, so it says nothing about what the kernel moved out of the way. Then
        // nothing is free either.
        let (budget, ours) = (budget.heap_budget[heap], budget.heap_usage[heap]);
        Some(Room {
            ours,
            free: budget.saturating_sub(ours),
        })
    }

    /// Whether textures of this format can do all of this.
    pub fn supports(&self, format: vk::Format, features: vk::FormatFeatureFlags2) -> bool {
        let mut can = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push(&mut can);
        // SAFETY: the device is one of this instance.
        unsafe {
            self.instance.get_physical_device_format_properties2(
                self.physical,
                format,
                &mut properties,
            );
        }
        can.optimal_tiling_features.contains(features)
    }

    /// Whether there can be textures of this format and size for all of these uses.
    pub fn can_make(&self, format: vk::Format, size: [u32; 2], usage: vk::ImageUsageFlags) -> bool {
        // SAFETY: the device is one of this instance.
        let can = unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        };
        can.is_ok_and(|can| size[0] <= can.max_extent.width && size[1] <= can.max_extent.height)
    }

    /// How large the memory is that this kind comes from, in bytes.
    pub fn memory_size(&self, memory: Memory) -> Result<vk::DeviceSize> {
        let kind = self.memory.memory_types[self.memory_type(u32::MAX, memory)? as usize];
        Ok(self.memory.memory_heaps[kind.heap_index as usize].size)
    }

    /// The queue, for as long as nobody else gets it.
    pub fn queue(&self) -> MutexGuard<'_, vk::Queue> {
        lock(&self.queue)
    }

    /// Records commands that are never submitted.
    pub fn record(&self, record: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<()> {
        let once = lock(&self.once);
        let commands = self.recorded(&once, record)?;
        // SAFETY: nobody else has the command buffer.
        unsafe { self.device.free_command_buffers(once.pool, &[commands]) };
        Ok(())
    }

    /// A new command buffer with what `record` puts into it.
    fn recorded(
        &self,
        once: &Once,
        record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
    ) -> Result<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(once.pool)
            .command_buffer_count(1);
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer is only used here.
        unsafe {
            let commands = self.device.allocate_command_buffers(&info)?[0];
            self.device.begin_command_buffer(commands, &begin)?;
            record(commands)?;
            self.device.end_command_buffer(commands)?;
            Ok(commands)
        }
    }

    /// Records commands, submits them and waits until they are done. The CPU can read what they wrote then. `record` must
    /// not run others, and the caller must not have the [`Self::queue`].
    pub fn run(&self, record: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<()> {
        let once = lock(&self.once);
        let record = |commands| {
            record(commands)?;
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let info = vk::DependencyInfo::default().memory_barriers(&barrier);
            // SAFETY: the command buffer is recording, and `record` ended all rendering that it began.
            unsafe { self.device.cmd_pipeline_barrier2(commands, &info) };
            Ok(())
        };
        let commands = [self.recorded(&once, record)?];
        // SAFETY: the command buffer is only used here, and the GPU is done with it at the end.
        unsafe {
            let infos = [vk::CommandBufferSubmitInfo::default().command_buffer(commands[0])];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&infos)];
            self.device
                .queue_submit2(*self.queue(), &submit, once.fence)?;
            // Without a time limit, because the caller may free what the commands use as soon as this returns. If they
            // hang the GPU, the kernel ends them, and this fails with a lost device.
            self.device.wait_for_fences(&[once.fence], true, u64::MAX)?;
            self.device.reset_fences(&[once.fence])?;
            self.device.free_command_buffers(once.pool, &commands);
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

/// Nothing here is left half done by a panic.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: everything else made from the device borrows it, and so is gone.
        unsafe {
            let once = lock(&self.once);
            self.device.destroy_fence(once.fence, None);
            self.device.destroy_command_pool(once.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
