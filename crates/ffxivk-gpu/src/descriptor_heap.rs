//! What this project needs of `VK_EXT_descriptor_heap`.

use ash::{VkResult, ext, vk};
use std::ptr::null;

/// Where a pipeline finds the resource that a shader declares at one set and binding.
pub type Mapping = vk::DescriptorSetAndBindingMappingEXT<'static>;

fn mapping(
    set: u32,
    binding: u32,
    source: vk::DescriptorMappingSourceEXT,
    data: vk::DescriptorMappingSourceDataEXT<'static>,
) -> Mapping {
    Mapping::default()
        .descriptor_set(set)
        .first_binding(binding)
        .binding_count(1)
        .resource_mask(vk::SpirvResourceTypeFlagsEXT::ALL)
        .source(source)
        .source_data(data)
}

/// The descriptor `stride * index` bytes into the heap, with the `u32` index at `push_offset` in the push data. Samplers
/// use the sampler heap and everything else the resource heap.
pub fn push_index(set: u32, binding: u32, push_offset: u32, stride: u32) -> Mapping {
    let push_index = vk::DescriptorMappingSourcePushIndexEXT::default()
        .push_offset(push_offset)
        .heap_index_stride(stride)
        .heap_array_stride(stride);
    mapping(
        set,
        binding,
        vk::DescriptorMappingSourceEXT::HEAP_WITH_PUSH_INDEX,
        vk::DescriptorMappingSourceDataEXT { push_index },
    )
}

/// The buffer whose device address is at `push_offset` in the push data. Nothing checks its bounds.
pub fn push_address(set: u32, binding: u32, push_offset: u32) -> Mapping {
    mapping(
        set,
        binding,
        vk::DescriptorMappingSourceEXT::PUSH_ADDRESS,
        vk::DescriptorMappingSourceDataEXT {
            push_address_offset: push_offset,
        },
    )
}

pub struct Device(ext::descriptor_heap::Device);

impl Device {
    /// `device` was created with the extension enabled.
    pub fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        Self(ext::descriptor_heap::Device::load(instance, device))
    }

    /// Writes one sampler descriptor to `target`.
    ///
    /// # Safety
    /// `target` has room for the device's sampler descriptors, which the driver does not check. What the info points to
    /// is alive.
    pub unsafe fn write_sampler(
        &self,
        sampler: &vk::SamplerCreateInfo<'_>,
        target: &mut [u8],
    ) -> VkResult<()> {
        let target = vk::HostAddressRangeEXT::default().address(target);
        // SAFETY: the caller guarantees it.
        unsafe { self.0.write_sampler_descriptors(&[*sampler], &[target]) }
    }

    /// The number of a border colour that is not one of Vulkan's own. It stays.
    pub fn border(&self, color: [f32; 4]) -> VkResult<u32> {
        // Without a format, which needs a feature that every `Gpu` has.
        let info = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue { float32: color });
        // SAFETY: the info points to nothing.
        unsafe { self.0.register_custom_border_color(&info, false) }
    }

    /// Writes the descriptor of an image to `target`.
    ///
    /// # Safety
    /// `kind` is a sampled or a storage image. The view's image is alive, allows that use, and has a single plane.
    /// `target` has room for the device's image descriptors, which the driver does not check.
    pub unsafe fn write_image(
        &self,
        view: &vk::ImageViewCreateInfo<'_>,
        layout: vk::ImageLayout,
        kind: vk::DescriptorType,
        target: &mut [u8],
    ) -> VkResult<()> {
        let image = vk::ImageDescriptorInfoEXT::default()
            .view(view)
            .layout(layout);
        let data = vk::ResourceDescriptorDataEXT { p_image: &image };
        // SAFETY: the data is what this kind of descriptor takes, and the caller guarantees the rest.
        unsafe { self.write_resource(kind, data, target) }
    }

    /// Writes the descriptor of a buffer to `target`.
    ///
    /// # Safety
    /// `kind` is a uniform or a storage buffer. The range is not empty, is inside a buffer that allows that use, starts at
    /// a multiple of the alignment for it, and stays alive for as long as shaders use the descriptor. `target` has room
    /// for the device's buffer descriptors, which the driver does not check.
    pub unsafe fn write_buffer(
        &self,
        range: vk::DeviceAddressRangeEXT,
        kind: vk::DescriptorType,
        target: &mut [u8],
    ) -> VkResult<()> {
        let data = vk::ResourceDescriptorDataEXT {
            p_address_range: &range,
        };
        // SAFETY: the data is what this kind of descriptor takes, and the caller guarantees the rest.
        unsafe { self.write_resource(kind, data, target) }
    }

    /// Writes the descriptors of buffers one after the other, `stride` bytes apart. Each call into the driver takes time by
    /// itself, above all under Wine, so many descriptors go into one.
    ///
    /// # Safety
    /// As for [`Self::write_buffer`], for each of the ranges. `size` is that of the device's buffer descriptors.
    pub unsafe fn write_buffers(
        &self,
        ranges: &[vk::DeviceAddressRangeEXT],
        kind: vk::DescriptorType,
        target: &mut [u8],
        (stride, size): (usize, usize),
    ) -> VkResult<()> {
        const AT_ONCE: usize = 256;
        let mut infos = [vk::ResourceDescriptorInfoEXT::default(); AT_ONCE];
        let mut targets = [vk::HostAddressRangeEXT::default(); AT_ONCE];
        let parts = target.chunks_mut(stride * AT_ONCE);
        for (ranges, part) in ranges.chunks(AT_ONCE).zip(parts) {
            for (at, (range, memory)) in ranges.iter().zip(part.chunks_mut(stride)).enumerate() {
                let data = vk::ResourceDescriptorDataEXT {
                    p_address_range: range,
                };
                infos[at] = vk::ResourceDescriptorInfoEXT::default().ty(kind).data(data);
                targets[at] = vk::HostAddressRangeEXT::default().address(&mut memory[..size]);
            }
            let count = ranges.len();
            // SAFETY: the data is what this kind of descriptor takes, every pointer is valid for the call, and the caller
            // guarantees the rest.
            unsafe {
                self.0
                    .write_resource_descriptors(&infos[..count], &targets[..count])?;
            }
        }
        Ok(())
    }

    /// Writes a descriptor that shows nothing.
    ///
    /// # Safety
    /// The device has the feature `nullDescriptor`. `kind` is a sampled or a storage image, or a uniform or a storage
    /// buffer with or without texels. `target` has room for the device's descriptors of that kind, which the driver does
    /// not check.
    pub unsafe fn write_empty(&self, kind: vk::DescriptorType, target: &mut [u8]) -> VkResult<()> {
        let data = vk::ResourceDescriptorDataEXT { p_image: null() };
        // SAFETY: null is allowed with that feature, and the caller guarantees the rest.
        unsafe { self.write_resource(kind, data, target) }
    }

    /// # Safety
    /// `data` is what a descriptor of this kind is made from, or null, and `target` has room for the descriptor.
    unsafe fn write_resource(
        &self,
        kind: vk::DescriptorType,
        data: vk::ResourceDescriptorDataEXT<'_>,
        target: &mut [u8],
    ) -> VkResult<()> {
        let info = vk::ResourceDescriptorInfoEXT::default().ty(kind).data(data);
        let target = vk::HostAddressRangeEXT::default().address(target);
        // SAFETY: the caller guarantees it, and every pointer is valid for the call.
        unsafe { self.0.write_resource_descriptors(&[info], &[target]) }
    }

    /// # Safety
    /// As for `vkCmdBindSamplerHeapEXT` and `vkCmdBindResourceHeapEXT`.
    pub unsafe fn cmd_bind_heaps(
        &self,
        commands: vk::CommandBuffer,
        samplers: &vk::BindHeapInfoEXT<'_>,
        resources: &vk::BindHeapInfoEXT<'_>,
    ) {
        // SAFETY: the caller guarantees it.
        unsafe {
            self.0.cmd_bind_sampler_heap(commands, samplers);
            self.0.cmd_bind_resource_heap(commands, resources);
        }
    }

    /// Replaces the push data from word number `first` on.
    ///
    /// # Safety
    /// As for `vkCmdPushDataEXT`.
    pub unsafe fn cmd_push_data(&self, commands: vk::CommandBuffer, first: u32, words: &[u32]) {
        let data = vk::HostAddressRangeConstEXT {
            address: words.as_ptr().cast(),
            size: size_of_val(words),
            ..Default::default()
        };
        let info = vk::PushDataInfoEXT::default().offset(first * 4).data(data);
        // SAFETY: the caller guarantees it, and the pointer is valid for the call.
        unsafe { self.0.cmd_push_data(commands, &info) };
    }
}
