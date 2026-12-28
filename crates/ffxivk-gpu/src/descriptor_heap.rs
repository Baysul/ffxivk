//! `VK_EXT_descriptor_heap`

use crate::{layout, load};
use ash::vk;
use std::{
    ffi::{CStr, c_void},
    marker::PhantomData,
    ptr::{null, null_mut},
};

pub const NAME: &CStr = c"VK_EXT_descriptor_heap";
/// For pipelines that find their descriptors through [`Mapping`]s instead of a pipeline layout.
pub const PIPELINE: vk::PipelineCreateFlags2KHR = vk::PipelineCreateFlags2KHR::from_raw(1 << 36);
pub const BUFFER_USAGE: vk::BufferUsageFlags2KHR = vk::BufferUsageFlags2KHR::from_raw(1 << 28);

const fn structure(value: i32) -> vk::StructureType {
    vk::StructureType::from_raw(value)
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub descriptor_heap: vk::Bool32,
    pub capture_replay: vk::Bool32,
}

layout!(Features, size 24, { descriptor_heap @ 16 });

impl Features {
    /// Turns on the extension and nothing optional.
    pub const fn enabled() -> Self {
        Self {
            s_type: structure(1_000_135_009),
            p_next: null_mut(),
            descriptor_heap: vk::TRUE,
            capture_replay: vk::FALSE,
        }
    }
}

// SAFETY: the structure type is the one this structure is registered with.
unsafe impl vk::TaggedStructure for Features {
    const STRUCTURE_TYPE: vk::StructureType = structure(1_000_135_009);
}
// SAFETY: the specification allows it in this chain.
unsafe impl vk::ExtendsDeviceCreateInfo for Features {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Properties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub sampler_heap_alignment: vk::DeviceSize,
    pub resource_heap_alignment: vk::DeviceSize,
    pub max_sampler_heap_size: vk::DeviceSize,
    pub max_resource_heap_size: vk::DeviceSize,
    pub min_sampler_heap_reserved: vk::DeviceSize,
    pub min_sampler_heap_reserved_with_embedded: vk::DeviceSize,
    pub min_resource_heap_reserved: vk::DeviceSize,
    pub sampler_descriptor_size: vk::DeviceSize,
    pub image_descriptor_size: vk::DeviceSize,
    pub buffer_descriptor_size: vk::DeviceSize,
    pub sampler_descriptor_alignment: vk::DeviceSize,
    pub image_descriptor_alignment: vk::DeviceSize,
    pub buffer_descriptor_alignment: vk::DeviceSize,
    pub max_push_data_size: vk::DeviceSize,
    capture_size: usize,
    counts: [u32; 4],
}

layout!(Properties, size 152, {
    min_sampler_heap_reserved @ 48, min_resource_heap_reserved @ 64, sampler_descriptor_size @ 72,
    image_descriptor_size @ 80, max_push_data_size @ 120, counts @ 136,
});

// SAFETY: its pointer is null after the query, so it is plain data.
unsafe impl Send for Properties {}
// SAFETY: as above.
unsafe impl Sync for Properties {}

impl Default for Properties {
    fn default() -> Self {
        Self {
            s_type: structure(1_000_135_008),
            // SAFETY: every field is a number or a pointer, for which zero is valid.
            ..unsafe { std::mem::zeroed() }
        }
    }
}

// SAFETY: the structure type is the one this structure is registered with.
unsafe impl vk::TaggedStructure for Properties {
    const STRUCTURE_TYPE: vk::StructureType = structure(1_000_135_008);
}
// SAFETY: the specification allows it in this chain.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for Properties {}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AddressRange {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
}

layout!(AddressRange, size 16, { size @ 8 });

#[repr(C)]
struct HostRange {
    address: *const c_void,
    size: usize,
}

layout!(HostRange, size 16, { size @ 8 });

#[repr(C)]
struct ImageDescriptorInfo<'a> {
    s_type: vk::StructureType,
    p_next: *const c_void,
    view: &'a vk::ImageViewCreateInfo<'a>,
    layout: vk::ImageLayout,
}

layout!(ImageDescriptorInfo, size 32, { view @ 16, layout @ 24 });

#[repr(C)]
struct ResourceDescriptorInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    kind: vk::DescriptorType,
    data: *const c_void,
}

layout!(ResourceDescriptorInfo, size 32, { kind @ 16, data @ 24 });

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BindInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    heap: AddressRange,
    reserved_offset: vk::DeviceSize,
    reserved_size: vk::DeviceSize,
}

layout!(BindInfo, size 48, { heap @ 16, reserved_offset @ 32, reserved_size @ 40 });

impl BindInfo {
    /// A heap in which the driver reserves nothing, which RADV allows.
    pub const fn new(heap: AddressRange) -> Self {
        Self {
            s_type: structure(1_000_135_003),
            p_next: null(),
            heap,
            reserved_offset: 0,
            reserved_size: 0,
        }
    }
}

#[repr(C)]
struct PushDataInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    offset: u32,
    data: HostRange,
}

layout!(PushDataInfo, size 40, { offset @ 16, data @ 24 });

/// Tells a secondary command buffer which heaps its primary has bound.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InheritanceInfo<'a> {
    s_type: vk::StructureType,
    p_next: *const c_void,
    samplers: *const BindInfo,
    resources: *const BindInfo,
    heaps: PhantomData<&'a BindInfo>,
}

layout!(InheritanceInfo, size 32, { samplers @ 16, resources @ 24 });

impl<'a> InheritanceInfo<'a> {
    pub fn new(samplers: &'a BindInfo, resources: &'a BindInfo) -> Self {
        Self {
            s_type: structure(1_000_135_010),
            p_next: null(),
            samplers,
            resources,
            heaps: PhantomData,
        }
    }
}

// SAFETY: the structure type is the one this structure is registered with.
unsafe impl vk::TaggedStructure for InheritanceInfo<'_> {
    const STRUCTURE_TYPE: vk::StructureType = structure(1_000_135_010);
}
// SAFETY: the specification allows it in this chain.
unsafe impl vk::ExtendsCommandBufferInheritanceInfo for InheritanceInfo<'_> {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushIndex {
    heap_offset: u32,
    push_offset: u32,
    heap_index_stride: u32,
    heap_array_stride: u32,
    embedded_sampler: *const c_void,
    combined_index: vk::Bool32,
    sampler: [u32; 4],
}

layout!(PushIndex, size 48, { embedded_sampler @ 16, combined_index @ 24, sampler @ 28 });

#[repr(C)]
#[derive(Clone, Copy)]
union Source {
    push_index: PushIndex,
    push_address: u32,
    whole: [u64; 7],
}

layout!(Source, size 56, {});

/// Where a pipeline finds the resource that a shader declares at one set and binding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mapping {
    s_type: vk::StructureType,
    p_next: *const c_void,
    set: u32,
    first_binding: u32,
    binding_count: u32,
    resources: u32,
    source: u32,
    data: Source,
}

layout!(Mapping, size 96, {
    set @ 16, first_binding @ 20, binding_count @ 24, resources @ 28, source @ 32, data @ 40,
});

// SAFETY: its pointers are always null, so it is plain data.
unsafe impl Send for Mapping {}
// SAFETY: as above.
unsafe impl Sync for Mapping {}

impl Mapping {
    const ALL_RESOURCES: u32 = 0x7FFF_FFFF;
    const HEAP_WITH_PUSH_INDEX: u32 = 1;
    const PUSH_ADDRESS: u32 = 6;

    const fn new(set: u32, binding: u32, source: u32) -> Self {
        Self {
            s_type: structure(1_000_135_005),
            p_next: null(),
            set,
            first_binding: binding,
            binding_count: 1,
            resources: Self::ALL_RESOURCES,
            source,
            data: Source { whole: [0; 7] },
        }
    }

    /// The descriptor `stride * index` bytes into the heap, with the `u32` index at `push_offset` in the push data.
    /// Samplers use the sampler heap and everything else the resource heap.
    pub const fn push_index(set: u32, binding: u32, push_offset: u32, stride: u32) -> Self {
        let mut mapping = Self::new(set, binding, Self::HEAP_WITH_PUSH_INDEX);
        mapping.data.push_index = PushIndex {
            heap_offset: 0,
            push_offset,
            heap_index_stride: stride,
            heap_array_stride: stride,
            embedded_sampler: null(),
            combined_index: vk::FALSE,
            sampler: [0; 4],
        };
        mapping
    }

    /// The buffer whose device address is at `push_offset` in the push data. Nothing checks its bounds.
    pub const fn push_address(set: u32, binding: u32, push_offset: u32) -> Self {
        let mut mapping = Self::new(set, binding, Self::PUSH_ADDRESS);
        mapping.data.push_address = push_offset;
        mapping
    }
}

#[repr(C)]
pub struct MappingInfo<'a> {
    s_type: vk::StructureType,
    p_next: *const c_void,
    count: u32,
    mappings: *const Mapping,
    lifetime: PhantomData<&'a [Mapping]>,
}

layout!(MappingInfo, size 32, { count @ 16, mappings @ 24 });

impl<'a> MappingInfo<'a> {
    pub fn new(mappings: &'a [Mapping]) -> Self {
        Self {
            s_type: structure(1_000_135_006),
            p_next: null(),
            count: mappings.len() as u32,
            mappings: mappings.as_ptr(),
            lifetime: PhantomData,
        }
    }
}

// SAFETY: the structure type is the one this structure is registered with.
unsafe impl vk::TaggedStructure for MappingInfo<'_> {
    const STRUCTURE_TYPE: vk::StructureType = structure(1_000_135_006);
}
// SAFETY: the specification allows it in this chain.
unsafe impl vk::ExtendsPipelineShaderStageCreateInfo for MappingInfo<'_> {}

type WriteSamplers = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::SamplerCreateInfo<'_>,
    *const HostRange,
) -> vk::Result;
type WriteResources = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const ResourceDescriptorInfo,
    *const HostRange,
) -> vk::Result;
type BindHeap = unsafe extern "system" fn(vk::CommandBuffer, *const BindInfo);
type PushData = unsafe extern "system" fn(vk::CommandBuffer, *const PushDataInfo);

pub struct Device {
    device: vk::Device,
    write_samplers: WriteSamplers,
    write_resources: WriteResources,
    bind_samplers: BindHeap,
    bind_resources: BindHeap,
    push_data: PushData,
}

impl Device {
    /// `device` was created with [`NAME`] enabled.
    pub fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        let handle = device.handle();
        // SAFETY: the types are those of the C header.
        unsafe {
            Self {
                device: handle,
                write_samplers: load(instance, handle, c"vkWriteSamplerDescriptorsEXT"),
                write_resources: load(instance, handle, c"vkWriteResourceDescriptorsEXT"),
                bind_samplers: load(instance, handle, c"vkCmdBindSamplerHeapEXT"),
                bind_resources: load(instance, handle, c"vkCmdBindResourceHeapEXT"),
                push_data: load(instance, handle, c"vkCmdPushDataEXT"),
            }
        }
    }

    /// Writes one sampler descriptor to `target`.
    pub fn write_sampler(
        &self,
        sampler: &vk::SamplerCreateInfo<'_>,
        target: &mut [u8],
    ) -> ash::prelude::VkResult<()> {
        let range = HostRange {
            address: target.as_mut_ptr().cast(),
            size: target.len(),
        };
        // SAFETY: both pointers are valid for the call.
        unsafe { (self.write_samplers)(self.device, 1, sampler, &range) }.result()
    }

    /// Writes the descriptor of a sampled or a storage image to `target`.
    pub fn write_image(
        &self,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
        kind: vk::DescriptorType,
        target: &mut [u8],
    ) -> ash::prelude::VkResult<()> {
        let image = ImageDescriptorInfo {
            s_type: structure(1_000_135_001),
            p_next: null(),
            view,
            layout,
        };
        // SAFETY: the data is what this kind of descriptor takes.
        unsafe { self.write_resource(kind, (&raw const image).cast(), target) }
    }

    /// Writes the descriptor of a uniform or a storage buffer to `target`.
    pub fn write_buffer(
        &self,
        range: AddressRange,
        kind: vk::DescriptorType,
        target: &mut [u8],
    ) -> ash::prelude::VkResult<()> {
        // SAFETY: the data is what this kind of descriptor takes.
        unsafe { self.write_resource(kind, (&raw const range).cast(), target) }
    }

    /// Writes a descriptor that shows nothing. The device needs the feature `nullDescriptor`.
    pub fn write_empty(
        &self,
        kind: vk::DescriptorType,
        target: &mut [u8],
    ) -> ash::prelude::VkResult<()> {
        // SAFETY: null is allowed with that feature.
        unsafe { self.write_resource(kind, null(), target) }
    }

    /// # Safety
    /// `data` is what a descriptor of this kind is made from, or null.
    unsafe fn write_resource(
        &self,
        kind: vk::DescriptorType,
        data: *const c_void,
        target: &mut [u8],
    ) -> ash::prelude::VkResult<()> {
        let info = ResourceDescriptorInfo {
            s_type: structure(1_000_135_002),
            p_next: null(),
            kind,
            data,
        };
        let range = HostRange {
            address: target.as_mut_ptr().cast(),
            size: target.len(),
        };
        // SAFETY: every pointer is valid for the call.
        unsafe { (self.write_resources)(self.device, 1, &info, &range) }.result()
    }

    /// # Safety
    /// As for `vkCmdBindSamplerHeapEXT` and `vkCmdBindResourceHeapEXT`.
    pub unsafe fn cmd_bind_heaps(
        &self,
        commands: vk::CommandBuffer,
        samplers: &BindInfo,
        resources: &BindInfo,
    ) {
        // SAFETY: the caller guarantees it.
        unsafe {
            (self.bind_samplers)(commands, samplers);
            (self.bind_resources)(commands, resources);
        }
    }

    /// Replaces the start of the push data.
    ///
    /// # Safety
    /// As for `vkCmdPushDataEXT`.
    pub unsafe fn cmd_push_data(&self, commands: vk::CommandBuffer, data: &[u32]) {
        let info = PushDataInfo {
            s_type: structure(1_000_135_004),
            p_next: null(),
            offset: 0,
            data: HostRange {
                address: data.as_ptr().cast(),
                size: size_of_val(data),
            },
        };
        // SAFETY: the caller guarantees it, and the pointers are valid for the call.
        unsafe { (self.push_data)(commands, &info) };
    }
}
