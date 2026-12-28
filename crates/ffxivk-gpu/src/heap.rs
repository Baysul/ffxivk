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
        let sizes = &gpu.heap_properties;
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

    /// `kind` is a sampled or a storage image.
    pub fn image(
        &mut self,
        view: &vk::ImageViewCreateInfo<'_>,
        kind: vk::DescriptorType,
    ) -> Result<u32> {
        let (index, memory) = self.resources.next()?;
        let size = self.gpu.heap_properties.image_descriptor_size as usize;
        self.gpu
            .heaps
            .write_image(view, LAYOUT, kind, &mut memory[..size])?;
        Ok(index)
    }

    /// `kind` is a uniform or a storage buffer. Reads outside of the range give zero.
    pub fn buffer(
        &mut self,
        range: vk::DeviceAddressRangeEXT,
        kind: vk::DescriptorType,
    ) -> Result<u32> {
        let (index, memory) = self.resources.next()?;
        let size = self.gpu.heap_properties.buffer_descriptor_size as usize;
        self.gpu
            .heaps
            .write_buffer(range, kind, &mut memory[..size])?;
        Ok(index)
    }

    /// The descriptor for an empty slot. Reads give zero.
    pub fn empty(&mut self, kind: vk::DescriptorType) -> Result<u32> {
        if let Some(index) = self.empty.get(&kind) {
            return Ok(*index);
        }
        let (index, memory) = self.resources.next()?;
        let size = if matches!(
            kind,
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
        ) {
            self.gpu.heap_properties.buffer_descriptor_size
        } else {
            self.gpu.heap_properties.image_descriptor_size
        };
        self.gpu
            .heaps
            .write_empty(kind, &mut memory[..size as usize])?;
        self.empty.insert(kind, index);
        Ok(index)
    }

    pub fn sampler(&mut self, sampler: &vk::SamplerCreateInfo<'_>) -> Result<u32> {
        let (index, memory) = self.samplers.next()?;
        self.gpu.heaps.write_sampler(sampler, memory)?;
        Ok(index)
    }

    /// # Safety
    /// The command buffer is recording.
    pub unsafe fn bind(&self, commands: vk::CommandBuffer) {
        let (samplers, resources) = (self.samplers.bind_info(), self.resources.bind_info());
        // SAFETY: the caller guarantees the command buffer, and both heaps are alive.
        unsafe {
            self.gpu
                .heaps
                .cmd_bind_heaps(commands, &samplers, &resources);
        }
    }
}
