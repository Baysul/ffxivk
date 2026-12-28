//! Pipelines that find everything they read through push data: the number of each descriptor in the heaps.
//!
//! Constant buffers could also go in by address, which saves a load. But then nothing checks what a shader reads. One
//! shader of the game reads in front of its buffer, where D3D11 promises zeros. By address, such a read can reach memory
//! that is not there, and the kernel resets the GPU.

use crate::{
    descriptor_heap::{self, Mapping},
    gpu::{Gpu, Result},
};
use ash::{TaggedStructure as _, vk};
use ffxivk_shaders::{
    binding,
    spirv::{Descriptor, Image, Interface},
};

/// 32-bit words of push data on RADV.
pub const PUSH_WORDS: usize = 64;
/// D3D11's limit.
pub const TARGETS: usize = 8;

/// A register of a shader, as D3D11 numbers them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Register {
    Constants(u32),
    Resource(u32),
    Unordered(u32),
    Sampler(u32),
}

impl Register {
    const fn of(number: u32) -> Self {
        match number {
            binding::SAMPLERS.. => Self::Sampler(number - binding::SAMPLERS),
            binding::UNORDERED_ACCESS.. => Self::Unordered(number - binding::UNORDERED_ACCESS),
            binding::RESOURCES.. => Self::Resource(number - binding::RESOURCES),
            _ => Self::Constants(number - binding::CONSTANT_BUFFERS),
        }
    }
}

/// What goes to one place in the push data.
#[derive(Debug, Clone, Copy)]
pub struct Slot {
    /// The descriptor set, which says which stage reads it; see [`Shader::set`].
    pub set: u32,
    pub register: Register,
    pub kind: vk::DescriptorType,
    /// For images: what the shader expects.
    pub image: Option<Image>,
    pub word: usize,
}

/// Where a pipeline expects what in the push data.
#[derive(Clone, Default)]
pub struct Layout {
    pub slots: Vec<Slot>,
    pub words: usize,
    mappings: Vec<Mapping>,
}

pub struct Shader {
    pub stage: vk::ShaderStageFlagBits,
    /// The descriptor set that it was compiled for. Stages of the same pipeline need different ones.
    pub set: u32,
    pub code: Vec<u32>,
    pub interface: Interface,
}

/// State that is compiled into a pipeline. All else is dynamic; see [`dynamic_state`].
pub struct Graphics<'a> {
    pub shaders: &'a [&'a Shader],
    pub bindings: &'a [vk::VertexInputBindingDescription],
    pub attributes: &'a [vk::VertexInputAttributeDescription],
    pub topology: vk::PrimitiveTopology,
    /// Zero without tessellation.
    pub patch_control_points: u32,
    pub depth_clip: bool,
    /// One for each target, with the target's format.
    pub blend: &'a [vk::PipelineColorBlendAttachmentState],
    pub colors: &'a [vk::Format],
    pub depth: vk::Format,
    pub stencil: vk::Format,
}

const DYNAMIC_STATE: [vk::DynamicState; 15] = [
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
];

/// What has to be set before a draw. A pipeline that reads no vertex buffers does not wait for their strides.
pub const fn dynamic_state(has_bindings: bool) -> &'static [vk::DynamicState] {
    if has_bindings {
        &DYNAMIC_STATE
    } else {
        DYNAMIC_STATE.split_at(1).1
    }
}

impl Layout {
    /// Gives every register that the shaders read a word of push data. `strides` are those of the heaps.
    pub fn new(shaders: &[&Shader], strides: [u32; 2]) -> Result<Self> {
        let mut layout = Self::default();
        for shader in shaders {
            for descriptor in &shader.interface.descriptors {
                layout.add(descriptor, strides);
            }
        }
        if layout.words > PUSH_WORDS {
            return Err(format!("{} words of push data", layout.words).into());
        }
        Ok(layout)
    }

    fn add(&mut self, descriptor: &Descriptor, strides: [u32; 2]) {
        let (set, number, word) = (descriptor.set, descriptor.binding, self.words);
        let register = Register::of(number);
        let stride = strides[usize::from(matches!(register, Register::Sampler(_)))];
        self.mappings.push(descriptor_heap::push_index(
            set,
            number,
            word as u32 * 4,
            stride,
        ));
        self.slots.push(Slot {
            set,
            register,
            kind: descriptor.kind,
            image: descriptor.image,
            word,
        });
        self.words += 1;
    }
}

/// Calls `create` with the shader stages, and destroys the modules after.
fn with_stages(
    gpu: &Gpu,
    shaders: &[&Shader],
    mappings: &[Mapping],
    create: impl FnOnce(&[vk::PipelineShaderStageCreateInfo<'_>]) -> Result<vk::Pipeline>,
) -> Result<vk::Pipeline> {
    let mut modules = Vec::new();
    let made = (|| {
        for shader in shaders {
            let info = vk::ShaderModuleCreateInfo::default().code(&shader.code);
            // SAFETY: the code comes from the compiler.
            modules.push(unsafe { gpu.device().create_shader_module(&info, None) }?);
        }
        let mut infos: Vec<_> = shaders
            .iter()
            .map(|_| vk::ShaderDescriptorSetAndBindingMappingInfoEXT::default().mappings(mappings))
            .collect();
        let stages: Vec<_> = shaders
            .iter()
            .zip(&modules)
            .zip(&mut infos)
            .map(|((shader, module), info)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(shader.stage)
                    .module(*module)
                    .name(c"main")
                    .push(info)
            })
            .collect();
        create(&stages)
    })();
    for module in modules {
        // SAFETY: a pipeline does not need the modules once it exists.
        unsafe { gpu.device().destroy_shader_module(module, None) };
    }
    made
}

/// `layout` was made for the same shaders.
pub fn graphics(gpu: &Gpu, layout: &Layout, state: &Graphics<'_>) -> Result<vk::Pipeline> {
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(state.bindings)
        .vertex_attribute_descriptions(state.attributes);
    let is_strip = matches!(
        state.topology,
        vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::LINE_STRIP
    );
    // D3D11 always restarts strips at the highest index.
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(state.topology)
        .primitive_restart_enable(is_strip);
    let tessellation = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(state.patch_control_points);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    // D3D11 clips and then still clamps, because a depth bias can leave the viewport's range.
    let mut clip = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
        .depth_clip_enable(state.depth_clip);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(true)
        .line_width(1.0)
        .push(&mut clip);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlagBits::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(state.blend);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(dynamic_state(!state.bindings.is_empty()));
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(state.colors)
        .depth_attachment_format(state.depth)
        .stencil_attachment_format(state.stencil);
    let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
        .flags(vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT);
    with_stages(gpu, state.shaders, &layout.mappings, |stages| {
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .push(&mut rendering)
            .push(&mut flags);
        if state.patch_control_points != 0 {
            info = info.tessellation_state(&tessellation);
        }
        // SAFETY: every structure is alive.
        let made = unsafe {
            gpu.device()
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        Ok(made.map_err(|(_, error)| error)?[0])
    })
}

/// `layout` was made for the same shader.
pub fn compute(gpu: &Gpu, layout: &Layout, shader: &Shader) -> Result<vk::Pipeline> {
    let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
        .flags(vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT);
    with_stages(gpu, &[shader], &layout.mappings, |stages| {
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stages[0])
            .push(&mut flags);
        // SAFETY: every structure is alive.
        let made = unsafe {
            gpu.device()
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        Ok(made.map_err(|(_, error)| error)?[0])
    })
}
