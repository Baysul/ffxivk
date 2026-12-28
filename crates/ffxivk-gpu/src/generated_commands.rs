//! `VK_EXT_device_generated_commands`, for draws that all use the bound graphics pipeline.

use crate::{layout, load};
use ash::vk;
use std::{
    ffi::{CStr, c_void},
    ptr::{null, null_mut},
};

pub const NAME: &CStr = c"VK_EXT_device_generated_commands";
pub const PREPROCESS_BUFFER_USAGE: vk::BufferUsageFlags2KHR =
    vk::BufferUsageFlags2KHR::from_raw(1 << 31);
pub const PREPROCESS_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(1 << 17);
pub const PREPROCESS_WRITE: vk::AccessFlags2 = vk::AccessFlags2::from_raw(1 << 18);

const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

const fn structure(value: i32) -> vk::StructureType {
    vk::StructureType::from_raw(value)
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub device_generated_commands: vk::Bool32,
    pub dynamic_generated_pipeline_layout: vk::Bool32,
}

layout!(Features, size 24, { device_generated_commands @ 16 });

impl Features {
    /// Turns on the extension and nothing optional.
    pub const fn enabled() -> Self {
        Self {
            s_type: structure(1_000_572_000),
            p_next: null_mut(),
            device_generated_commands: vk::TRUE,
            dynamic_generated_pipeline_layout: vk::FALSE,
        }
    }
}

// SAFETY: the structure type is the one this structure is registered with.
unsafe impl vk::TaggedStructure for Features {
    const STRUCTURE_TYPE: vk::StructureType = structure(1_000_572_000);
}
// SAFETY: the specification allows it in this chain.
unsafe impl vk::ExtendsDeviceCreateInfo for Features {}

#[repr(transparent)]
#[derive(Debug, Clone, Copy)]
pub struct CommandsLayout(u64);

/// One piece of state that each generated draw sets, at a byte offset into its record.
#[derive(Debug, Clone, Copy)]
pub enum Token {
    /// `size` bytes for the start of the push data.
    PushData { size: u32 },
    /// A [`VertexBuffer`] for this binding.
    VertexBuffer { binding: u32 },
    /// An [`IndexBuffer`].
    IndexBuffer,
    /// A [`vk::DrawIndexedIndirectCommand`]. It ends the record.
    DrawIndexed,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VertexBuffer {
    pub address: vk::DeviceAddress,
    pub size: u32,
    pub stride: u32,
}

layout!(VertexBuffer, size 16, { size @ 8, stride @ 12 });

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IndexBuffer {
    pub address: vk::DeviceAddress,
    pub size: u32,
    pub index_type: vk::IndexType,
}

layout!(IndexBuffer, size 16, { size @ 8, index_type @ 12 });

/// What a token points to: a push constant range, a vertex binding or an index buffer mode.
type TokenData = [u32; 3];

#[repr(C)]
struct LayoutToken {
    s_type: vk::StructureType,
    p_next: *const c_void,
    kind: u32,
    data: *const TokenData,
    offset: u32,
}

layout!(LayoutToken, size 40, { kind @ 16, data @ 24, offset @ 32 });

#[repr(C)]
struct LayoutCreateInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    flags: u32,
    stages: vk::ShaderStageFlags,
    stride: u32,
    pipeline_layout: vk::PipelineLayout,
    token_count: u32,
    tokens: *const LayoutToken,
}

layout!(LayoutCreateInfo, size 56, {
    flags @ 16, stages @ 20, stride @ 24, pipeline_layout @ 32, token_count @ 40, tokens @ 48,
});

#[repr(C)]
struct PipelineInfo {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pipeline: vk::Pipeline,
}

layout!(PipelineInfo, size 24, { pipeline @ 16 });

impl PipelineInfo {
    const fn new(pipeline: vk::Pipeline) -> Self {
        Self {
            s_type: structure(1_000_572_013),
            p_next: null_mut(),
            pipeline,
        }
    }
}

#[repr(C)]
struct MemoryRequirementsInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    execution_set: u64,
    layout: CommandsLayout,
    max_sequences: u32,
    max_draws: u32,
}

layout!(MemoryRequirementsInfo, size 40, {
    execution_set @ 16, layout @ 24, max_sequences @ 32, max_draws @ 36,
});

#[repr(C)]
struct CommandsInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    stages: vk::ShaderStageFlags,
    execution_set: u64,
    layout: CommandsLayout,
    indirect_address: vk::DeviceAddress,
    indirect_size: vk::DeviceSize,
    preprocess_address: vk::DeviceAddress,
    preprocess_size: vk::DeviceSize,
    max_sequences: u32,
    count_address: vk::DeviceAddress,
    max_draws: u32,
}

layout!(CommandsInfo, size 96, {
    stages @ 16, execution_set @ 24, layout @ 32, indirect_address @ 40, preprocess_address @ 56, max_sequences @ 72,
    count_address @ 80, max_draws @ 88,
});

/// `draws` records at `records`, for the pipeline that is bound.
#[derive(Debug, Clone, Copy)]
pub struct Draws {
    pub layout: CommandsLayout,
    pub pipeline: vk::Pipeline,
    pub draws: u32,
    pub records: vk::DeviceAddress,
    pub records_size: vk::DeviceSize,
    /// Memory for the driver, as large as [`Device::preprocess_memory`] says.
    pub preprocess: vk::DeviceAddress,
    pub preprocess_size: vk::DeviceSize,
}

impl Draws {
    fn with_info<R>(&self, call: impl FnOnce(&CommandsInfo) -> R) -> R {
        let pipeline = PipelineInfo::new(self.pipeline);
        call(&CommandsInfo {
            s_type: structure(1_000_572_004),
            p_next: (&raw const pipeline).cast(),
            stages: STAGES,
            execution_set: 0,
            layout: self.layout,
            indirect_address: self.records,
            indirect_size: self.records_size,
            preprocess_address: self.preprocess,
            preprocess_size: self.preprocess_size,
            max_sequences: self.draws,
            count_address: 0,
            max_draws: 0,
        })
    }
}

type CreateLayout = unsafe extern "system" fn(
    vk::Device,
    *const LayoutCreateInfo,
    *const c_void,
    *mut CommandsLayout,
) -> vk::Result;
type DestroyLayout = unsafe extern "system" fn(vk::Device, CommandsLayout, *const c_void);
type GetMemoryRequirements = unsafe extern "system" fn(
    vk::Device,
    *const MemoryRequirementsInfo,
    *mut vk::MemoryRequirements2<'_>,
);
type Preprocess =
    unsafe extern "system" fn(vk::CommandBuffer, *const CommandsInfo, vk::CommandBuffer);
type Execute = unsafe extern "system" fn(vk::CommandBuffer, vk::Bool32, *const CommandsInfo);

pub struct Device {
    device: vk::Device,
    create_layout: CreateLayout,
    destroy_layout: DestroyLayout,
    memory_requirements: GetMemoryRequirements,
    preprocess: Preprocess,
    execute: Execute,
}

impl Device {
    /// `device` was created with [`NAME`] enabled.
    pub fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        let handle = device.handle();
        // SAFETY: the types are those of the C header.
        unsafe {
            Self {
                device: handle,
                create_layout: load(instance, handle, c"vkCreateIndirectCommandsLayoutEXT"),
                destroy_layout: load(instance, handle, c"vkDestroyIndirectCommandsLayoutEXT"),
                memory_requirements: load(
                    instance,
                    handle,
                    c"vkGetGeneratedCommandsMemoryRequirementsEXT",
                ),
                preprocess: load(instance, handle, c"vkCmdPreprocessGeneratedCommandsEXT"),
                execute: load(instance, handle, c"vkCmdExecuteGeneratedCommandsEXT"),
            }
        }
    }

    /// Describes records of `stride` bytes with these tokens at these offsets. `explicit` layouts need
    /// [`Self::cmd_preprocess`] first, and others cannot use it.
    pub fn create_layout(
        &self,
        tokens: &[(Token, u32)],
        stride: u32,
        explicit: bool,
    ) -> ash::prelude::VkResult<CommandsLayout> {
        const EXPLICIT_PREPROCESS: u32 = 1;
        const VULKAN_INDEX_BUFFER: u32 = 1;
        let data: Vec<TokenData> = tokens
            .iter()
            .map(|(token, _)| match *token {
                Token::PushData { size } => [vk::ShaderStageFlags::ALL.as_raw(), 0, size],
                Token::VertexBuffer { binding } => [binding, 0, 0],
                Token::IndexBuffer => [VULKAN_INDEX_BUFFER, 0, 0],
                Token::DrawIndexed => [0; 3],
            })
            .collect();
        let tokens: Vec<_> = tokens
            .iter()
            .zip(&data)
            .map(|((token, offset), data)| LayoutToken {
                s_type: structure(1_000_572_007),
                p_next: null(),
                kind: match token {
                    Token::PushData { .. } => 1_000_135_000,
                    Token::VertexBuffer { .. } => 4,
                    Token::IndexBuffer => 3,
                    Token::DrawIndexed => 5,
                },
                data,
                offset: *offset,
            })
            .collect();
        let info = LayoutCreateInfo {
            s_type: structure(1_000_572_006),
            p_next: null(),
            flags: if explicit { EXPLICIT_PREPROCESS } else { 0 },
            stages: STAGES,
            stride,
            pipeline_layout: vk::PipelineLayout::null(),
            token_count: tokens.len() as u32,
            tokens: tokens.as_ptr(),
        };
        let mut layout = CommandsLayout(0);
        // SAFETY: every pointer in the info is to a local that outlives the call.
        unsafe { (self.create_layout)(self.device, &info, null(), &mut layout) }.result()?;
        Ok(layout)
    }

    /// # Safety
    /// No command buffer that uses the layout is still running.
    pub unsafe fn destroy_layout(&self, layout: CommandsLayout) {
        // SAFETY: the caller guarantees it.
        unsafe { (self.destroy_layout)(self.device, layout, null()) };
    }

    /// What `draws` draws with this pipeline need as preprocess memory.
    pub fn preprocess_memory(
        &self,
        layout: CommandsLayout,
        pipeline: vk::Pipeline,
        draws: u32,
    ) -> vk::MemoryRequirements {
        let pipeline = PipelineInfo::new(pipeline);
        let info = MemoryRequirementsInfo {
            s_type: structure(1_000_572_002),
            p_next: (&raw const pipeline).cast(),
            execution_set: 0,
            layout,
            max_sequences: draws,
            max_draws: 0,
        };
        let mut requirements = vk::MemoryRequirements2::default();
        // SAFETY: every pointer is valid for the call.
        unsafe { (self.memory_requirements)(self.device, &info, &mut requirements) };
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
        draws.with_info(|info| unsafe { (self.preprocess)(commands, info, state) });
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
            (self.execute)(commands, vk::Bool32::from(preprocessed), info);
        });
    }
}
