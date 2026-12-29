//! What a queue becomes: steps that name Vulkan objects.

use crate::{device::lock, pipelines::Pipeline, resource::Attachment, state::Fixed, sync::Barrier};
use ash::vk;
use ffxivk_cmd_ir::context::TARGETS;
use ffxivk_gpu::{depth_copy::DepthCopy, light::Conversion, memory::Slice};
use std::{ops::Range, sync::Mutex};

#[derive(Default)]
pub struct Frame {
    pub steps: Vec<Step>,
    pub draws: Vec<Draw>,
    /// Push data.
    pub(crate) words: Vec<u32>,
    pub vertex_buffers: Vec<VertexBuffer>,
    pub(crate) fixed: Vec<Fixed>,
    pub(crate) copies: Vec<vk::ImageCopy2<'static>>,
    pub(crate) transfers: Vec<vk::BufferImageCopy2<'static>>,
}

impl Frame {
    /// Empties it, and keeps the memory.
    fn clear(&mut self) {
        let Self {
            steps,
            draws,
            words,
            vertex_buffers,
            fixed,
            copies,
            transfers,
        } = self;
        steps.clear();
        draws.clear();
        words.clear();
        vertex_buffers.clear();
        fixed.clear();
        copies.clear();
        transfers.clear();
    }
}

/// Frames that were recorded. New ones would grow from nothing each time, which takes longer than to fill them.
#[derive(Default)]
pub(crate) struct Spare(Mutex<Vec<Frame>>);

impl Spare {
    pub fn take(&self) -> Frame {
        lock(&self.0).pop().unwrap_or_default()
    }

    pub fn give_back(&self, mut frame: Frame) {
        /// More than there are parts in the largest frames.
        const MOST: usize = 64;
        frame.clear();
        let mut spare = lock(&self.0);
        if spare.len() < MOST {
            spare.push(frame);
        }
    }
}

pub struct Step {
    /// What it waits for.
    pub(crate) barrier: Barrier,
    pub work: Work,
    /// Nothing can be added to it any more.
    pub(crate) is_done: bool,
}

pub enum Work {
    Render {
        targets: Targets,
        /// In [`Frame::draws`].
        draws: Range<usize>,
    },
    Dispatch {
        pipeline: &'static Pipeline,
        /// In [`Frame::words`].
        push: Range<usize>,
        groups: Groups,
    },
    /// Copies the group counts of a dispatch that comes later, if they are not too many. Both have
    /// [`SIZE`](ffxivk_gpu::group_counts::SIZE) bytes.
    CheckGroups {
        asked: Slice,
        allowed: Slice,
    },
    ClearColor(Attachment, [f32; 4]),
    /// Clears a texture that is no target.
    ClearImage(
        vk::Image,
        vk::ClearColorValue,
        Box<vk::ImageSubresourceRange>,
    ),
    /// Writes one number everywhere.
    ClearBuffer(Slice, u32),
    /// Clears depth, stencil or both.
    ClearDepth(Attachment, Option<f32>, Option<u8>),
    Copy {
        from: vk::Image,
        to: vk::Image,
        /// In [`Frame::copies`].
        regions: Range<usize>,
    },
    CopyBuffer {
        from: Slice,
        to: Slice,
    },
    /// From a buffer to a texture.
    Fill {
        from: vk::Buffer,
        to: vk::Image,
        /// In [`Frame::transfers`].
        regions: Range<usize>,
    },
    /// From a texture to a buffer.
    Read {
        from: vk::Image,
        to: vk::Buffer,
        /// In [`Frame::transfers`].
        regions: Range<usize>,
    },
    /// Scales a part of a texture to the size of another part of it.
    Scale(vk::Image, Box<vk::ImageBlit2<'static>>),
    /// Copies 24-bit depth for shaders to read, and rounds it.
    CopyDepth(DepthCopy),
    /// Makes light of the game's picture, or the other way around, for this size.
    Convert(Conversion, [u32; 2]),
    /// Counts samples until the end. Both are for the same number in a pool.
    BeginOcclusion(vk::QueryPool, u32),
    EndOcclusion(vk::QueryPool, u32),
    Timestamp(vk::QueryPool, u32),
    /// Only waits, for commands of somebody else that come next.
    Wait,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Targets {
    pub(crate) colors: [Option<Attachment>; TARGETS],
    pub(crate) color_count: usize,
    pub(crate) depth: Option<Attachment>,
}

#[derive(Debug, Clone, Copy)]
pub struct VertexBuffer {
    pub slice: Slice,
    pub stride: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct IndexBuffer {
    pub slice: Slice,
    pub kind: vk::IndexType,
}

pub struct Draw {
    pub pipeline: &'static Pipeline,
    /// In [`Frame::fixed`].
    pub(crate) fixed: usize,
    /// In [`Frame::words`]: from the first word that its shaders read.
    pub(crate) push: Range<usize>,
    pub(crate) first_word: usize,
    /// In [`Frame::vertex_buffers`]: one for each stream from the first on.
    pub vertex_buffers: Range<usize>,
    pub indices: Option<IndexBuffer>,
    pub counts: ffxivk_cmd_ir::context::Draw,
    /// `D3D_PRIMITIVE_TOPOLOGY`
    pub topology: u32,
    /// `None` if its blend state cannot use them.
    pub(crate) blend_constants: Option<[f32; 4]>,
    pub(crate) first_instance: u32,
    pub(crate) viewport: [f32; 6],
    pub(crate) scissor: Option<[i32; 4]>,
}

#[derive(Debug, Clone, Copy)]
pub enum Groups {
    Direct([u32; 3]),
    /// This slice has the three counts, which were checked.
    Indirect(Slice),
}
