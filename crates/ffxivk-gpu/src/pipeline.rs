//! Pipelines that find everything they read through push data: the number of each descriptor in the heaps.
//!
//! Constant buffers could also go in by address, which saves a load. But then nothing checks what a shader reads. One
//! shader of the game reads in front of its buffer, where D3D11 promises zeros. By address, such a read can reach memory
//! that is not there, and the kernel resets the GPU.
//!
//! A graphics pipeline is linked from four libraries. The two with shaders take long to make, and can be made as soon as
//! the game loads a shader. The rest depends on how the game draws, and is made in no time.

use crate::{
    descriptor_heap::{self, Mapping},
    gpu::{Gpu, Result},
};
use ash::{TaggedStructure as _, vk};
use ffxivk_shaders::{
    binding,
    spirv::{self, Image, Interface},
};

/// 32-bit words of push data on RADV.
pub const PUSH_WORDS: usize = 64;
/// Where the words of a pixel shader start. Those before are for the stages before it. It has to be the same for every
/// pipeline, because the libraries do not know each other. In the 30,970 shaders of the game that draw or compute, the
/// most is 14 words for a vertex shader and 46 for a pixel shader.
pub const PIXEL_WORDS: usize = 16;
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

/// A descriptor that a shader reads. Its number goes to the push data: the first slot to the first word of the shader, and
/// so on.
#[derive(Debug, Clone, Copy)]
pub struct Slot {
    pub register: Register,
    pub kind: vk::DescriptorType,
    /// For images: what the shader expects.
    pub image: Option<Image>,
    set: u32,
    binding: u32,
}

pub struct Shader {
    pub stage: vk::ShaderStageFlagBits,
    pub interface: Interface,
    pub slots: Vec<Slot>,
}

impl Shader {
    /// The same as [`Self::new`], for SPIR-V as a file has it. Returns the metadata and parsed words.
    pub fn from_bytes(stage: vk::ShaderStageFlagBits, code: &[u8]) -> Result<(Self, Vec<u32>)> {
        let (words, _) = code.as_chunks();
        let code: Vec<u32> = words.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let shader = Self::new(stage, &code)?;
        Ok((shader, code))
    }

    /// `code` is SPIR-V whose descriptors have the bindings of [`binding`].
    pub fn new(stage: vk::ShaderStageFlagBits, code: &[u32]) -> Result<Self> {
        let interface = spirv::reflect(code)?;
        let slots = interface
            .descriptors
            .iter()
            .map(|descriptor| Slot {
                register: Register::of(descriptor.binding),
                kind: descriptor.kind,
                image: descriptor.image,
                set: descriptor.set,
                binding: descriptor.binding,
            })
            .collect();
        Ok(Self {
            stage,
            interface,
            slots,
        })
    }
}

/// A shader with its SPIR-V words and the place of its descriptors in the push data.
#[derive(Clone, Copy)]
pub struct Placed<'a> {
    pub shader: &'a Shader,
    pub code: &'a [u32],
    pub first_word: usize,
}

impl Placed<'_> {
    /// `strides` are those of the heaps.
    fn mappings(&self, strides: [u32; 2]) -> Result<Vec<Mapping>> {
        let end = self.first_word + self.shader.slots.len();
        let limit = if self.shader.stage == vk::ShaderStageFlagBits::FRAGMENT
            || self.shader.stage == vk::ShaderStageFlagBits::COMPUTE
        {
            PUSH_WORDS
        } else {
            PIXEL_WORDS
        };
        if end > limit {
            return Err(format!(
                "{:?} shader needs push data up to word {end}",
                self.shader.stage
            )
            .into());
        }
        let slots = self.shader.slots.iter().zip(self.first_word..);
        Ok(slots
            .map(|(slot, word)| {
                let is_sampler = matches!(slot.register, Register::Sampler(_));
                descriptor_heap::push_index(
                    slot.set,
                    slot.binding,
                    word as u32 * 4,
                    strides[usize::from(is_sampler)],
                )
            })
            .collect())
    }
}

/// Calls `create` with the shader stages, and destroys the modules after.
fn with_stages(
    gpu: &Gpu,
    shaders: &[Placed<'_>],
    strides: [u32; 2],
    create: impl FnOnce(&[vk::PipelineShaderStageCreateInfo<'_>]) -> Result<vk::Pipeline>,
) -> Result<vk::Pipeline> {
    let mappings: Vec<_> = shaders
        .iter()
        .map(|placed| placed.mappings(strides))
        .collect::<Result<_>>()?;
    let mut modules = Vec::new();
    let made = (|| {
        for placed in shaders {
            let info = vk::ShaderModuleCreateInfo::default().code(placed.code);
            // SAFETY: the code comes from the compiler.
            modules.push(unsafe { gpu.device().create_shader_module(&info, None) }?);
        }
        let mut infos: Vec<_> = mappings
            .iter()
            .map(|mappings| {
                vk::ShaderDescriptorSetAndBindingMappingInfoEXT::default().mappings(mappings)
            })
            .collect();
        let stages: Vec<_> = shaders
            .iter()
            .zip(&modules)
            .zip(&mut infos)
            .map(|((placed, module), info)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(placed.shader.stage)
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

/// Makes one of the four libraries. `info` has what belongs to it.
fn library(
    gpu: &Gpu,
    part: vk::GraphicsPipelineLibraryFlagsEXT,
    info: vk::GraphicsPipelineCreateInfo<'_>,
) -> Result<vk::Pipeline> {
    let mut part = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
    let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
        vk::PipelineCreateFlags2::LIBRARY_KHR
            | vk::PipelineCreateFlags2::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT
            | vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT,
    );
    create(gpu, info.push(&mut part).push(&mut flags))
}

fn create(gpu: &Gpu, info: vk::GraphicsPipelineCreateInfo<'_>) -> Result<vk::Pipeline> {
    // SAFETY: every structure is alive.
    let made = unsafe {
        gpu.device()
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
    };
    Ok(made.map_err(|(_, error)| error)?[0])
}

/// How a pipeline takes in vertices.
pub fn vertex_input(
    gpu: &Gpu,
    bindings: &[vk::VertexInputBindingDescription],
    attributes: &[vk::VertexInputAttributeDescription],
    topology: vk::PrimitiveTopology,
) -> Result<vk::Pipeline> {
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(bindings)
        .vertex_attribute_descriptions(attributes);
    let is_strip = matches!(
        topology,
        vk::PrimitiveTopology::TRIANGLE_STRIP
            | vk::PrimitiveTopology::LINE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
            | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
    );
    // D3D11 always restarts strips at the highest index.
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology)
        .primitive_restart_enable(is_strip);
    // A pipeline that reads no vertex buffers would wait for their strides.
    let states = [vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE];
    let states = if bindings.is_empty() {
        &[][..]
    } else {
        &states
    };
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .dynamic_state(&dynamic);
    library(
        gpu,
        vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE,
        info,
    )
}

/// How triangles are made and drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Triangles {
    /// Zero without tessellation.
    pub patch_control_points: u32,
    pub depth_clip: bool,
    /// Filled, or only their edges.
    pub mode: vk::PolygonMode,
}

/// The shaders from vertices to triangles.
pub fn geometry(
    gpu: &Gpu,
    shaders: &[Placed<'_>],
    strides: [u32; 2],
    triangles: Triangles,
) -> Result<vk::Pipeline> {
    let Triangles {
        patch_control_points,
        depth_clip,
        mode,
    } = triangles;
    let tessellation = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(patch_control_points);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    // D3D11 clips and then still clamps, because a depth bias can leave the viewport's range.
    let mut clip = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
        .depth_clip_enable(depth_clip);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(true)
        .polygon_mode(mode)
        .line_width(1.0)
        .push(&mut clip);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
        vk::DynamicState::DEPTH_BIAS_ENABLE,
        vk::DynamicState::DEPTH_BIAS,
    ]);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    with_stages(gpu, shaders, strides, |stages| {
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(stages)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .dynamic_state(&dynamic)
            .push(&mut rendering);
        if patch_control_points != 0 {
            info = info.tessellation_state(&tessellation);
        }
        library(
            gpu,
            vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS,
            info,
        )
    })
}

/// The pixel shader, if there is one.
pub fn fragment(
    gpu: &Gpu,
    shader: Option<(&Shader, &[u32])>,
    strides: [u32; 2],
) -> Result<vk::Pipeline> {
    let placed = shader.map(|(shader, code)| Placed {
        shader,
        code,
        first_word: PIXEL_WORDS,
    });
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlagBits::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::STENCIL_OP,
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::STENCIL_REFERENCE,
    ]);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    with_stages(gpu, placed.as_slice(), strides, |stages| {
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(stages)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .dynamic_state(&dynamic)
            .push(&mut rendering);
        library(
            gpu,
            vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            info,
        )
    })
}

/// What happens to the results. `blend` has one state for each target, and `colors` the formats. The blend constants are
/// dynamic.
pub fn output(
    gpu: &Gpu,
    blend: &[vk::PipelineColorBlendAttachmentState],
    colors: &[vk::Format],
    depth: vk::Format,
    stencil: vk::Format,
) -> Result<vk::Pipeline> {
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlagBits::TYPE_1);
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(blend);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(colors)
        .depth_attachment_format(depth)
        .stencil_attachment_format(stencil);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&[vk::DynamicState::BLEND_CONSTANTS]);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .multisample_state(&samples)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .push(&mut rendering);
    library(
        gpu,
        vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE,
        info,
    )
}

/// Makes a pipeline from its four libraries. With `optimizes`, the driver compiles the shaders again as a whole. That
/// takes as long as making the libraries, and the result draws faster.
pub fn link(gpu: &Gpu, libraries: &[vk::Pipeline; 4], optimizes: bool) -> Result<vk::Pipeline> {
    let mut parts = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
    let mut flags = vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT;
    if optimizes {
        flags |= vk::PipelineCreateFlags2::LINK_TIME_OPTIMIZATION_EXT;
    }
    let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(flags);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .push(&mut parts)
        .push(&mut flags);
    create(gpu, info)
}

pub fn compute(
    gpu: &Gpu,
    shader: &Shader,
    code: &[u32],
    strides: [u32; 2],
) -> Result<vk::Pipeline> {
    let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
        .flags(vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT);
    let placed = Placed {
        shader,
        code,
        first_word: 0,
    };
    with_stages(gpu, &[placed], strides, |stages| {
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
