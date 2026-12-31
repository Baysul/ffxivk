//! Small compute shaders of our own, with descriptor sets of their own, as AMD's library has them. So whoever records them binds
//! everything of theirs anew afterwards, for all of these alike.

use crate::fsr::Result;
use ash::{Device, vk};

/// All images are in this layout.
const LAYOUT: vk::ImageLayout = vk::ImageLayout::GENERAL;
/// Of the shaders' groups, on both axes.
const GROUP: u32 = 8;

/// A shader that reads some images and writes to others. The bindings are in that order.
pub struct Shader {
    device: Device,
    reads: u32,
    writes: u32,
    sampler: vk::Sampler,
    sets: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// An image for a shader.
#[derive(Debug, Clone, Copy)]
pub struct Image {
    pub image: vk::Image,
    pub format: vk::Format,
    /// The one part that the shader sees.
    pub aspect: vk::ImageAspectFlags,
}

impl Image {
    pub const fn color(image: vk::Image, format: vk::Format) -> Self {
        Self {
            image,
            format,
            aspect: vk::ImageAspectFlags::COLOR,
        }
    }
}

/// What one dispatch uses. It has to stay until the GPU is done with that.
#[must_use]
pub struct Used {
    device: Device,
    pool: vk::DescriptorPool,
    views: Vec<vk::ImageView>,
}

impl Drop for Used {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the GPU before it lets go of this.
        unsafe {
            self.device.destroy_descriptor_pool(self.pool, None);
            for view in self.views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
        }
    }
}

pub(crate) const fn range(aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// A view of the first part of a flat image.
///
/// # Safety
/// The image is alive, and allows a view like this.
pub(crate) unsafe fn view(device: &Device, image: Image) -> Result<vk::ImageView> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(image.format)
        .subresource_range(range(image.aspect));
    // SAFETY: the caller guarantees it.
    Ok(unsafe { device.create_image_view(&info, None) }?)
}

impl Shader {
    /// `constants` is how many bytes it gets with each dispatch.
    ///
    /// # Safety
    /// The device outlives this, and the code is a shader with these bindings.
    pub unsafe fn new(
        device: &Device,
        code: &[u8],
        [reads, writes]: [u32; 2],
        constants: u32,
    ) -> Result<Self> {
        let mut made = Self {
            device: device.clone(),
            reads,
            writes,
            sampler: vk::Sampler::null(),
            sets: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings: Vec<_> = (0..reads + writes)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(made.kind(binding))
                    .descriptor_count(1)
                    .stage_flags(stage)
            })
            .collect();
        let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
        let sampler = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(edge)
            .address_mode_v(edge)
            .address_mode_w(edge);
        let (words, _) = code.as_chunks();
        let words: Vec<_> = words.iter().copied().map(u32::from_ne_bytes).collect();
        // SAFETY: the infos are complete, and the caller guarantees the code. What is made is destroyed with `made`, also after a
        // failure.
        unsafe {
            made.sampler = device.create_sampler(&sampler, None)?;
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            made.sets = device.create_descriptor_set_layout(&info, None)?;
            let sets = [made.sets];
            let ranges = [vk::PushConstantRange {
                stage_flags: stage,
                offset: 0,
                size: constants,
            }];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&sets)
                .push_constant_ranges(&ranges);
            made.layout = device.create_pipeline_layout(&info, None)?;
            let info = vk::ShaderModuleCreateInfo::default().code(&words);
            let module = device.create_shader_module(&info, None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlagBits::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(made.layout)];
            let pipelines = device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            device.destroy_shader_module(module, None);
            made.pipeline = pipelines.map_err(|(_, error)| error)?[0];
        }
        Ok(made)
    }

    const fn kind(&self, binding: u32) -> vk::DescriptorType {
        if binding < self.reads {
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER
        } else {
            vk::DescriptorType::STORAGE_IMAGE
        }
    }

    /// Runs it for each pixel of a picture of this size.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering. The images are alive until the GPU is done, in the layout
    /// `GENERAL`, allow what the shader does with them, and nothing else uses them at the same time.
    pub unsafe fn record(
        &self,
        commands: vk::CommandBuffer,
        images: &[Image],
        constants: &[u8],
        [width, height]: [u32; 2],
    ) -> Result<Used> {
        if images.len() != (self.reads + self.writes) as usize {
            return Err("another number of images than the shader has".into());
        }
        let device = &self.device;
        let sizes = [
            (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, self.reads),
            (vk::DescriptorType::STORAGE_IMAGE, self.writes),
        ]
        .map(|(ty, descriptor_count)| vk::DescriptorPoolSize {
            ty,
            descriptor_count,
        });
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        // SAFETY: the caller guarantees the command buffer and the images, and everything else belongs together.
        unsafe {
            let mut used = Used {
                device: device.clone(),
                pool: device.create_descriptor_pool(&info, None)?,
                views: Vec::new(),
            };
            let layouts = [self.sets];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(used.pool)
                .set_layouts(&layouts);
            let sets = device.allocate_descriptor_sets(&info)?;
            for image in images {
                used.views.push(view(device, *image)?);
            }
            let infos: Vec<_> = used
                .views
                .iter()
                .map(|view| {
                    [vk::DescriptorImageInfo::default()
                        .sampler(self.sampler)
                        .image_view(*view)
                        .image_layout(LAYOUT)]
                })
                .collect();
            let writes: Vec<_> = (0..)
                .zip(&infos)
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[0])
                        .dst_binding(binding)
                        .descriptor_type(self.kind(binding))
                        .image_info(info)
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);
            let point = vk::PipelineBindPoint::COMPUTE;
            device.cmd_bind_pipeline(commands, point, self.pipeline);
            device.cmd_bind_descriptor_sets(commands, point, self.layout, 0, &sets, &[]);
            let stage = vk::ShaderStageFlags::COMPUTE;
            device.cmd_push_constants(commands, self.layout, stage, 0, constants);
            let groups = [width, height].map(|length| length.div_ceil(GROUP));
            device.cmd_dispatch(commands, groups[0], groups[1], 1);
            Ok(used)
        }
    }
}

impl Drop for Shader {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the GPU before it lets go of this. Handles that are null are left alone.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.sets, None);
            self.device.destroy_sampler(self.sampler, None);
        }
    }
}

/// The bytes of constants.
pub(crate) fn bytes<T: Copy>(constants: &T) -> &[u8] {
    // SAFETY: this is only for structures of numbers without gaps, which their sizes are checked for.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(constants).cast(), size_of::<T>()) }
}
