//! The two descriptor heaps. A shader finds a descriptor by its number in one of them.

use crate::{
    gpu::{Gpu, LAYOUT, Memory, Result},
    memory::{Buffers, Slice},
    pipeline::PUSH_WORDS,
};
use ash::vk::{self, TaggedStructure as _};
use std::sync::{Mutex, PoisonError};

/// Descriptors that stay until they are given back.
const LASTING: u32 = 1 << 17;
/// Descriptors of one frame.
const OF_FRAME: u32 = 1 << 17;
/// D3D11 allows 4096 samplers.
const SAMPLERS: u32 = 4096;

/// What a sampler is made of.
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    pub info: vk::SamplerCreateInfo<'static>,
    /// A border colour that Vulkan has no name for.
    pub border: Option<[f32; 4]>,
    pub reduction: vk::SamplerReductionMode,
}

/// Which descriptors are free.
struct Numbers {
    next: u32,
    end: u32,
    returned: Vec<u32>,
}

struct Heap {
    slice: Slice,
    stride: u32,
    numbers: Mutex<Numbers>,
}

impl Heap {
    /// `lasting` of the `capacity` descriptors are handed out one by one.
    fn new(
        buffers: &mut Buffers<'_>,
        stride: vk::DeviceSize,
        capacity: u32,
        lasting: u32,
        alignment: vk::DeviceSize,
    ) -> Result<Self> {
        Ok(Self {
            slice: buffers.take(stride * u64::from(capacity), alignment)?,
            stride: stride as u32,
            numbers: Mutex::new(Numbers {
                next: 0,
                end: lasting,
                returned: Vec::new(),
            }),
        })
    }

    fn bind_info(&self) -> vk::BindHeapInfoEXT<'static> {
        // RADV reserves nothing in a heap; see `Heaps::new`.
        vk::BindHeapInfoEXT::default().heap_range(vk::DeviceAddressRangeEXT {
            address: self.slice.address,
            size: self.slice.size,
        })
    }

    fn take(&self) -> Result<u32> {
        let mut numbers = self.numbers.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(number) = numbers.returned.pop() {
            return Ok(number);
        }
        if numbers.next == numbers.end {
            return Err("a descriptor heap is full".into());
        }
        numbers.next += 1;
        Ok(numbers.next - 1)
    }

    fn give_back(&self, number: u32) {
        let mut numbers = self.numbers.lock().unwrap_or_else(PoisonError::into_inner);
        numbers.returned.push(number);
    }

    /// The memory of `count` descriptors from this one on.
    ///
    /// # Safety
    /// Neither the GPU nor another thread uses these descriptors now.
    #[expect(
        clippy::mut_from_ref,
        reason = "the caller promises that nobody else has it"
    )]
    unsafe fn memory(&self, first: u32, count: usize) -> &mut [u8] {
        let stride = self.stride as usize;
        let (offset, bytes) = (first as usize * stride, count * stride);
        assert!(offset + bytes <= self.slice.size as usize);
        // SAFETY: the memory is mapped and long enough, and the caller guarantees the rest.
        unsafe { std::slice::from_raw_parts_mut(self.slice.mapped.add(offset), bytes) }
    }
}

const EMPTY: [vk::DescriptorType; 4] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
];

pub struct Heaps {
    gpu: &'static Gpu,
    resources: Heap,
    samplers: Heap,
    /// The numbers of border colours that Vulkan has no name for. They stay, and there can only be some thousands.
    borders: Mutex<Vec<([u32; 4], u32)>>,
    /// The descriptors of empty slots, for the kinds in [`EMPTY`].
    empty: [u32; EMPTY.len()],
    _memory: Buffers<'static>,
}

impl Heaps {
    /// `frames` is how many of them the GPU can be working on at the same time.
    pub fn new(gpu: &'static Gpu, frames: u32) -> Result<Self> {
        let sizes = &gpu.heap_properties();
        if sizes.min_resource_heap_reserved_range != 0 || sizes.min_sampler_heap_reserved_range != 0
        {
            return Err("the driver wants a part of the descriptor heaps for itself".into());
        }
        if sizes.max_push_data_size < (PUSH_WORDS * 4) as u64 {
            return Err("the driver has little push data".into());
        }
        // Images and buffers share one numbering, so a descriptor takes as much room as the larger kind.
        let alignment = sizes
            .image_descriptor_alignment
            .max(sizes.buffer_descriptor_alignment);
        let resource = sizes
            .image_descriptor_size
            .max(sizes.buffer_descriptor_size)
            .next_multiple_of(alignment);
        let resources = LASTING + frames * OF_FRAME;
        let sampler = sizes
            .sampler_descriptor_size
            .next_multiple_of(sizes.sampler_descriptor_alignment);
        if resource * u64::from(resources) > sizes.max_resource_heap_size
            || sampler * u64::from(SAMPLERS) > sizes.max_sampler_heap_size
        {
            return Err("the driver only has small descriptor heaps".into());
        }
        let mut memory = Buffers::with_usage(
            gpu,
            Memory::Upload,
            vk::BufferUsageFlags2::DESCRIPTOR_HEAP_EXT,
        );
        let mut heaps = Self {
            gpu,
            resources: Heap::new(
                &mut memory,
                resource,
                resources,
                LASTING,
                sizes.resource_heap_alignment,
            )?,
            samplers: Heap::new(
                &mut memory,
                sampler,
                SAMPLERS,
                SAMPLERS,
                sizes.sampler_heap_alignment,
            )?,
            borders: Mutex::default(),
            empty: [0; _],
            _memory: memory,
        };
        for (at, kind) in EMPTY.into_iter().enumerate() {
            let number = heaps.resources.take()?;
            // SAFETY: the descriptor is new, `Gpu` enables `nullDescriptor`, and the memory fits every kind.
            unsafe {
                gpu.heaps()
                    .write_empty(kind, heaps.resource(number, kind)?)?;
            }
            heaps.empty[at] = number;
        }
        Ok(heaps)
    }

    /// Bytes from one resource descriptor to the next, and from one sampler to the next.
    pub fn strides(&self) -> [u32; 2] {
        [self.resources.stride, self.samplers.stride]
    }

    /// As much of a descriptor's memory as this kind takes.
    ///
    /// # Safety
    /// As for [`Heap::memory`].
    #[expect(
        clippy::mut_from_ref,
        reason = "the caller promises that nobody else has it"
    )]
    unsafe fn resource(&self, number: u32, kind: vk::DescriptorType) -> Result<&mut [u8]> {
        use vk::DescriptorType as Kind;
        let sizes = &self.gpu.heap_properties();
        let size = match kind {
            Kind::SAMPLED_IMAGE | Kind::STORAGE_IMAGE => sizes.image_descriptor_size,
            Kind::UNIFORM_BUFFER | Kind::STORAGE_BUFFER => sizes.buffer_descriptor_size,
            _ => return Err(format!("{kind:?} in the resource heap").into()),
        };
        // SAFETY: the caller guarantees it.
        Ok(unsafe { &mut self.resources.memory(number, 1)[..size as usize] })
    }

    /// A new descriptor of an image.
    ///
    /// # Safety
    /// `kind` is a sampled or a storage image. The view's image allows that use, has a single plane, since others take
    /// more than one descriptor, and stays alive for as long as shaders use the descriptor.
    pub unsafe fn image(
        &self,
        view: &vk::ImageViewCreateInfo<'_>,
        kind: vk::DescriptorType,
    ) -> Result<u32> {
        let number = self.resources.take()?;
        // SAFETY: the descriptor is new, the caller guarantees the kind and the image, and the memory fits the kind.
        let written = unsafe {
            self.resource(number, kind).and_then(|memory| {
                let heaps = self.gpu.heaps();
                Ok(heaps.write_image(view, LAYOUT, kind, memory)?)
            })
        };
        self.or_give_back(number, written)
    }

    /// A new descriptor of a buffer. `kind` is a uniform or a storage buffer. Reads outside of the range give zero, except
    /// that RADV rounds its size up to a multiple of four bytes.
    ///
    /// # Safety
    /// The range is not empty, is inside a buffer that allows that use, starts at a multiple of the alignment for it, and
    /// stays alive for as long as shaders use the descriptor.
    pub unsafe fn buffer(
        &self,
        range: vk::DeviceAddressRangeEXT,
        kind: vk::DescriptorType,
    ) -> Result<u32> {
        let number = self.resources.take()?;
        // SAFETY: the descriptor is new, and the caller guarantees the rest.
        let written = unsafe { self.write_buffer(number, range, kind) };
        self.or_give_back(number, written)
    }

    /// Hands out a new descriptor, unless it could not be written.
    fn or_give_back(&self, number: u32, written: Result<()>) -> Result<u32> {
        if written.is_err() {
            self.resources.give_back(number);
        }
        written.map(|()| number)
    }

    /// Writes a descriptor of a buffer to one that is there already.
    ///
    /// # Safety
    /// As for [`Self::buffer`], and neither the GPU nor another thread uses this descriptor now.
    pub unsafe fn write_buffer(
        &self,
        number: u32,
        range: vk::DeviceAddressRangeEXT,
        kind: vk::DescriptorType,
    ) -> Result<()> {
        if !matches!(
            kind,
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
        ) {
            return Err(format!("{kind:?} for a range of a buffer").into());
        }
        // SAFETY: the kind was checked, the memory fits it, and the caller guarantees the rest.
        unsafe {
            let memory = self.resource(number, kind)?;
            self.gpu.heaps().write_buffer(range, kind, memory)?;
        }
        Ok(())
    }

    /// Writes descriptors of constants to those from `first` on.
    ///
    /// # Safety
    /// As for [`Self::write_buffer`], for each of them.
    pub unsafe fn write_constants(
        &self,
        first: u32,
        ranges: &[vk::DeviceAddressRangeEXT],
    ) -> Result<()> {
        let kind = vk::DescriptorType::UNIFORM_BUFFER;
        let size = self.gpu.heap_properties().buffer_descriptor_size as usize;
        let sizes = (self.resources.stride as usize, size);
        // SAFETY: the memory fits every kind, and the caller guarantees the rest.
        unsafe {
            let memory = self.resources.memory(first, ranges.len());
            self.gpu
                .heaps()
                .write_buffers(ranges, kind, memory, sizes)?;
        }
        Ok(())
    }

    /// The descriptors that belong to a frame, which are not handed out here. Whoever uses them keeps track.
    pub const fn of_frame(&self, frame: u32) -> std::ops::Range<u32> {
        let start = LASTING + frame * OF_FRAME;
        start..start + OF_FRAME
    }

    /// # Safety
    /// The GPU is done with this descriptor, and it came from [`Self::image`] or [`Self::buffer`].
    pub unsafe fn give_back(&self, number: u32) {
        self.resources.give_back(number);
    }

    /// The descriptor for an empty slot. Reads give zero.
    pub fn empty(&self, kind: vk::DescriptorType) -> Result<u32> {
        let at = EMPTY.iter().position(|empty| *empty == kind);
        let at = at.ok_or_else(|| format!("an empty slot for {kind:?}"))?;
        Ok(self.empty[at])
    }

    fn border(&self, color: [f32; 4]) -> Result<u32> {
        let bits = color.map(f32::to_bits);
        let mut borders = self.borders.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, number)) = borders.iter().find(|(known, _)| *known == bits) {
            return Ok(*number);
        }
        let number = self.gpu.heaps().border(color)?;
        borders.push((bits, number));
        Ok(number)
    }

    /// A new sampler, which stays.
    pub fn sampler(&self, sampler: &Sampler) -> Result<u32> {
        let mut color = vk::SamplerCustomBorderColorCreateInfoEXT::default();
        let mut index = vk::SamplerCustomBorderColorIndexCreateInfoEXT::default();
        let mut reduction =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(sampler.reduction);
        let mut info = sampler.info;
        if let Some(border) = sampler.border {
            color.custom_border_color = vk::ClearColorValue { float32: border };
            index.index = self.border(border)?;
            info = info
                .border_color(vk::BorderColor::FLOAT_CUSTOM_EXT)
                .push(&mut color)
                .push(&mut index);
        }
        if sampler.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
            info = info.push(&mut reduction);
        }
        let number = self.samplers.take()?;
        // SAFETY: the descriptor is new, what the info points to is alive, and the memory is as large as the device's
        // sampler descriptors.
        let written = unsafe {
            let memory = self.samplers.memory(number, 1);
            self.gpu.heaps().write_sampler(&info, memory)
        };
        if written.is_err() {
            self.samplers.give_back(number);
        }
        written?;
        Ok(number)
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
