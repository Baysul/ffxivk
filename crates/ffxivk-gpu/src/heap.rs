//! The two descriptor heaps. A shader finds a descriptor by its number in one of them.

use crate::{
    gpu::{Gpu, LAYOUT, Memory, Result},
    memory::{Buffers, Slice},
};
use ash::vk;
use std::collections::HashMap;

const RESOURCES: u32 = 1 << 16;
const SAMPLERS: u32 = 2048;

struct Heap {
    slice: Slice,
    stride: u32,
    taken: u32,
    capacity: u32,
}

impl Heap {
    fn new(
        buffers: &mut Buffers<'_>,
        stride: vk::DeviceSize,
        capacity: u32,
        alignment: vk::DeviceSize,
    ) -> Result<Self> {
        Ok(Self {
            slice: buffers.take(stride * u64::from(capacity), alignment)?,
            stride: stride as u32,
            taken: 0,
            capacity,
        })
    }

    fn bind_info(&self) -> vk::BindHeapInfoEXT<'static> {
        // RADV reserves nothing in a heap; see `Heaps::new`.
        vk::BindHeapInfoEXT::default().heap_range(vk::DeviceAddressRangeEXT {
            address: self.slice.address,
            size: self.slice.size,
        })
    }

    /// The next free descriptor and its memory.
    fn next(&mut self) -> Result<(u32, &mut [u8])> {
        if self.taken == self.capacity {
            return Err("a descriptor heap is full".into());
        }
        let index = self.taken;
        self.taken += 1;
        // SAFETY: the memory is mapped, and only this call gets this descriptor.
        let memory = unsafe {
            std::slice::from_raw_parts_mut(
                self.slice.mapped.add((index * self.stride) as usize),
                self.stride as usize,
            )
        };
        Ok((index, memory))
    }
}

pub struct Heaps<'gpu> {
    gpu: &'gpu Gpu,
    resources: Heap,
    samplers: Heap,
    empty: HashMap<vk::DescriptorType, u32>,
    _memory: Buffers<'gpu>,
}

impl<'gpu> Heaps<'gpu> {
    pub fn new(gpu: &'gpu Gpu) -> Result<Self> {
        let sizes = &gpu.heap_properties();
        if sizes.min_resource_heap_reserved_range != 0 || sizes.min_sampler_heap_reserved_range != 0
        {
            return Err("the driver wants a part of the descriptor heaps for itself".into());
        }
        let mut memory = Buffers::with_usage(
            gpu,
            Memory::Upload,
            vk::BufferUsageFlags2::DESCRIPTOR_HEAP_EXT,
        );
        Ok(Self {
            gpu,
            // Images and buffers share one numbering, so a descriptor takes as much room as the larger kind.
            resources: Heap::new(
                &mut memory,
                sizes
                    .image_descriptor_size
                    .max(sizes.buffer_descriptor_size),
                RESOURCES,
                sizes.resource_heap_alignment,
            )?,
            samplers: Heap::new(
                &mut memory,
                sizes.sampler_descriptor_size,
                SAMPLERS,
                sizes.sampler_heap_alignment,
            )?,
            empty: HashMap::new(),
            _memory: memory,
        })
    }

    /// Bytes from one resource descriptor to the next, and from one sampler to the next.
    pub fn strides(&self) -> [u32; 2] {
        [self.resources.stride, self.samplers.stride]
    }

    /// The next free resource descriptor and as much of its memory as this kind takes.
    fn resource(&mut self, kind: vk::DescriptorType) -> Result<(u32, &mut [u8])> {
        use vk::DescriptorType as Kind;
        let sizes = &self.gpu.heap_properties();
        let size = match kind {
            Kind::SAMPLED_IMAGE | Kind::STORAGE_IMAGE => sizes.image_descriptor_size,
            Kind::UNIFORM_BUFFER
            | Kind::STORAGE_BUFFER
            | Kind::UNIFORM_TEXEL_BUFFER
            | Kind::STORAGE_TEXEL_BUFFER => sizes.buffer_descriptor_size,
            _ => return Err(format!("{kind:?} in the resource heap").into()),
        };
        let (index, memory) = self.resources.next()?;
        Ok((index, &mut memory[..size as usize]))
    }

    /// # Safety
    /// `kind` is a sampled or a storage image. The view's image is alive, allows that use, and has a single plane:
    /// others take more than one descriptor.
    pub unsafe fn image(
        &mut self,
        view: &vk::ImageViewCreateInfo<'_>,
        kind: vk::DescriptorType,
    ) -> Result<u32> {
        let gpu = self.gpu;
        let (index, memory) = self.resource(kind)?;
        // SAFETY: the caller guarantees the kind and the image, and the memory fits the kind.
        unsafe { gpu.heaps().write_image(view, LAYOUT, kind, memory) }?;
        Ok(index)
    }

    /// `kind` is a uniform or a storage buffer. Reads outside of the range give zero, except that RADV rounds its size up
    /// to a multiple of four bytes.
    ///
    /// # Safety
    /// The range is not empty, is inside a buffer that allows that use, starts at a multiple of the alignment for it, and
    /// stays alive for as long as shaders use the descriptor.
    pub unsafe fn buffer(
        &mut self,
        range: vk::DeviceAddressRangeEXT,
        kind: vk::DescriptorType,
    ) -> Result<u32> {
        if !matches!(
            kind,
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
        ) {
            return Err(format!("{kind:?} for a range of a buffer").into());
        }
        let gpu = self.gpu;
        let (index, memory) = self.resource(kind)?;
        // SAFETY: the kind was checked, the memory fits it, and the caller guarantees the range.
        unsafe { gpu.heaps().write_buffer(range, kind, memory) }?;
        Ok(index)
    }

    /// The descriptor for an empty slot. Reads give zero.
    pub fn empty(&mut self, kind: vk::DescriptorType) -> Result<u32> {
        if let Some(index) = self.empty.get(&kind) {
            return Ok(*index);
        }
        let gpu = self.gpu;
        let (index, memory) = self.resource(kind)?;
        // SAFETY: `Gpu` enables `nullDescriptor`, and the memory fits the kind.
        unsafe { gpu.heaps().write_empty(kind, memory) }?;
        self.empty.insert(kind, index);
        Ok(index)
    }

    /// # Safety
    /// What the info points to is alive.
    pub unsafe fn sampler(&mut self, sampler: &vk::SamplerCreateInfo<'_>) -> Result<u32> {
        let (index, memory) = self.samplers.next()?;
        // SAFETY: the caller guarantees the info, and the memory is as large as the device's sampler descriptors.
        unsafe { self.gpu.heaps().write_sampler(sampler, memory) }?;
        Ok(index)
    }

    /// # Safety
    /// The command buffer is recording.
    pub unsafe fn bind(&self, commands: vk::CommandBuffer) {
        let (samplers, resources) = (self.samplers.bind_info(), self.resources.bind_info());
        // SAFETY: the caller guarantees the command buffer, and both heaps are alive.
        unsafe {
            self.gpu
                .heaps()
                .cmd_bind_heaps(commands, &samplers, &resources);
        }
    }
}
