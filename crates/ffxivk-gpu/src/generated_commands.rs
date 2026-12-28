//! What this project needs of `VK_EXT_device_generated_commands`: draws that all use the bound graphics pipeline.

use ash::{TaggedStructure as _, VkResult, ext, vk};
use std::ptr::null;

const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

/// One piece of state that each generated draw sets, at a byte offset into its record.
#[derive(Debug, Clone, Copy)]
pub enum Token {
    /// `size` bytes for the start of the push data.
    PushData { size: u32 },
    /// A [`vk::BindVertexBufferIndirectCommandEXT`] for this binding.
    VertexBuffer { binding: u32 },
    /// A [`vk::BindIndexBufferIndirectCommandEXT`].
    IndexBuffer,
    /// A [`vk::DrawIndexedIndirectCommand`]. It ends the record.
    DrawIndexed,
}

/// `draws` records at `records`, for the pipeline that is bound.
#[derive(Debug, Clone, Copy)]
pub struct Draws {
    pub layout: vk::IndirectCommandsLayoutEXT,
    pub pipeline: vk::Pipeline,
    pub draws: u32,
    pub records: vk::DeviceAddress,
    pub records_size: vk::DeviceSize,
    /// Memory for the driver, as large as [`Device::preprocess_memory`] says.
    pub preprocess: vk::DeviceAddress,
    pub preprocess_size: vk::DeviceSize,
}

impl Draws {
    fn with_info<R>(&self, call: impl FnOnce(&vk::GeneratedCommandsInfoEXT<'_>) -> R) -> R {
        let mut pipeline = vk::GeneratedCommandsPipelineInfoEXT::default().pipeline(self.pipeline);
        call(
            &vk::GeneratedCommandsInfoEXT::default()
                .shader_stages(STAGES)
                .indirect_commands_layout(self.layout)
                .indirect_address(self.records)
                .indirect_address_size(self.records_size)
                .preprocess_address(self.preprocess)
                .preprocess_size(self.preprocess_size)
                .max_sequence_count(self.draws)
                .push(&mut pipeline),
        )
    }
}

pub struct Device(ext::device_generated_commands::Device);

impl Device {
    /// `device` was created with the extension enabled.
    pub fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        Self(ext::device_generated_commands::Device::load(
            instance, device,
        ))
    }

    /// Describes records of `stride` bytes with these tokens at these offsets. `explicit` layouts need
    /// [`Self::cmd_preprocess`] first, and others cannot use it.
    ///
    /// # Safety
    /// As for `vkCreateIndirectCommandsLayoutEXT`: the driver checks neither the bindings nor the offsets.
    pub unsafe fn create_layout(
        &self,
        tokens: &[(Token, u32)],
        stride: u32,
        explicit: bool,
    ) -> VkResult<vk::IndirectCommandsLayoutEXT> {
        /// What a token points to.
        enum Data {
            Push(vk::IndirectCommandsPushConstantTokenEXT),
            Vertices(vk::IndirectCommandsVertexBufferTokenEXT),
            Indices(vk::IndirectCommandsIndexBufferTokenEXT),
            Nothing,
        }
        let data: Vec<_> = tokens
            .iter()
            .map(|(token, _)| match *token {
                Token::PushData { size } => {
                    let range = vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::ALL)
                        .size(size);
                    Data::Push(
                        vk::IndirectCommandsPushConstantTokenEXT::default().update_range(range),
                    )
                }
                Token::VertexBuffer { binding } => Data::Vertices(
                    vk::IndirectCommandsVertexBufferTokenEXT::default()
                        .vertex_binding_unit(binding),
                ),
                Token::IndexBuffer => Data::Indices(
                    vk::IndirectCommandsIndexBufferTokenEXT::default()
                        .mode(vk::IndirectCommandsInputModeFlagBitsEXT::VULKAN_INDEX_BUFFER),
                ),
                Token::DrawIndexed => Data::Nothing,
            })
            .collect();
        let tokens: Vec<_> = tokens
            .iter()
            .zip(&data)
            .map(|((_, offset), data)| {
                use vk::{IndirectCommandsTokenDataEXT as Pointer, IndirectCommandsTokenTypeEXT};
                let (kind, data) = match data {
                    Data::Push(token) => (
                        IndirectCommandsTokenTypeEXT::PUSH_DATA,
                        Pointer {
                            p_push_constant: token,
                        },
                    ),
                    Data::Vertices(token) => (
                        IndirectCommandsTokenTypeEXT::VERTEX_BUFFER,
                        Pointer {
                            p_vertex_buffer: token,
                        },
                    ),
                    Data::Indices(token) => (
                        IndirectCommandsTokenTypeEXT::INDEX_BUFFER,
                        Pointer {
                            p_index_buffer: token,
                        },
                    ),
                    Data::Nothing => (
                        IndirectCommandsTokenTypeEXT::DRAW_INDEXED,
                        Pointer {
                            p_push_constant: null(),
                        },
                    ),
                };
                vk::IndirectCommandsLayoutTokenEXT::default()
                    .ty(kind)
                    .data(data)
                    .offset(*offset)
            })
            .collect();
        let info = vk::IndirectCommandsLayoutCreateInfoEXT::default()
            .flags(if explicit {
                vk::IndirectCommandsLayoutUsageFlagsEXT::EXPLICIT_PREPROCESS
            } else {
                vk::IndirectCommandsLayoutUsageFlagsEXT::empty()
            })
            .shader_stages(STAGES)
            .indirect_stride(stride)
            .tokens(&tokens);
        // SAFETY: every pointer in the info is to a local that outlives the call, and the caller guarantees the rest.
        unsafe { self.0.create_indirect_commands_layout(&info, None) }
    }

    /// # Safety
    /// No command buffer that uses the layout is still running.
    pub unsafe fn destroy_layout(&self, layout: vk::IndirectCommandsLayoutEXT) {
        // SAFETY: the caller guarantees it.
        unsafe { self.0.destroy_indirect_commands_layout(layout, None) };
    }

    /// What `draws` draws with this pipeline need as preprocess memory.
    ///
    /// # Safety
    /// The layout and the pipeline are alive.
    pub unsafe fn preprocess_memory(
        &self,
        layout: vk::IndirectCommandsLayoutEXT,
        pipeline: vk::Pipeline,
        draws: u32,
    ) -> vk::MemoryRequirements {
        let mut pipeline = vk::GeneratedCommandsPipelineInfoEXT::default().pipeline(pipeline);
        let info = vk::GeneratedCommandsMemoryRequirementsInfoEXT::default()
            .indirect_commands_layout(layout)
            .max_sequence_count(draws)
            .push(&mut pipeline);
        let mut requirements = vk::MemoryRequirements2::default();
        // SAFETY: the caller guarantees the handles, and every pointer is valid for the call.
        unsafe {
            self.0
                .get_generated_commands_memory_requirements(&info, &mut requirements);
        }
        requirements.memory_requirements
    }

    /// # Safety
    /// As for `vkCmdPreprocessGeneratedCommandsEXT`. `state` has the state bound that the draws will run with.
    pub unsafe fn cmd_preprocess(
        &self,
        commands: vk::CommandBuffer,
        draws: &Draws,
        state: vk::CommandBuffer,
    ) {
        // SAFETY: the caller guarantees it.
        draws.with_info(|info| unsafe {
            self.0
                .cmd_preprocess_generated_commands(commands, info, state);
        });
    }

    /// # Safety
    /// As for `vkCmdExecuteGeneratedCommandsEXT`.
    pub unsafe fn cmd_execute(
        &self,
        commands: vk::CommandBuffer,
        draws: &Draws,
        preprocessed: bool,
    ) {
        // SAFETY: the caller guarantees it.
        draws.with_info(|info| unsafe {
            self.0
                .cmd_execute_generated_commands(commands, preprocessed, info);
        });
    }
}
