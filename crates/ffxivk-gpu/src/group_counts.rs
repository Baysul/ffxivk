//! Checks the group counts that shaders write for `DispatchIndirect`.
//!
//! The CPU never sees them. If one is wrong, because the shader that writes it is, or was left out, the GPU can get work
//! for minutes, and the kernel resets it.

use crate::{
    gpu::{Gpu, Result},
    memory::Slice,
    pipeline::{self, Shader},
};
use ash::vk;

/// The most groups in one direction, in D3D11 and on every Vulkan device.
const MOST: u32 = 65535;
/// More groups than this have to be a mistake: they are twice the pixels of a 1080p screen.
const MOST_IN_ALL: u32 = 1 << 22;

/// The bytes of the three counts.
pub const SIZE: vk::DeviceSize = 12;

/// Whether the GPU can run that many groups without anybody noticing.
pub fn fits(counts: [u32; 3]) -> bool {
    let all = || {
        counts
            .iter()
            .map(|count| u64::from(*count))
            .product::<u64>()
    };
    counts.iter().all(|count| *count <= MOST) && all() <= MOST_IN_ALL.into()
}

pub struct GroupCounts {
    gpu: &'static Gpu,
    pipeline: vk::Pipeline,
}

impl GroupCounts {
    /// `strides` are those of the heaps.
    pub fn new(gpu: &'static Gpu, strides: [u32; 2]) -> Result<Self> {
        let code = include_bytes!(concat!(env!("OUT_DIR"), "/group_counts.comp.spv"));
        let (shader, words) = Shader::from_bytes(vk::ShaderStageFlagBits::COMPUTE, code)?;
        Ok(Self {
            gpu,
            pipeline: pipeline::compute(gpu, &shader, &words, strides)?,
        })
    }

    /// Copies the counts at `asked` to `allowed`, or zeros if the GPU should not run that many groups. Leaves its pipeline
    /// and push data behind.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering, and the heaps are bound. Both slices have [`SIZE`] bytes and
    /// start at a multiple of four. Nothing else writes to the first at the same time, or uses the second.
    pub unsafe fn record(&self, commands: vk::CommandBuffer, asked: &Slice, allowed: &Slice) {
        let [a, b] = [asked, allowed].map(|slice| slice.address);
        let words = [
            a as u32,
            (a >> 32) as u32,
            b as u32,
            (b >> 32) as u32,
            MOST,
            MOST_IN_ALL,
        ];
        let device = self.gpu.device();
        // SAFETY: the caller guarantees it.
        unsafe {
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.gpu.heaps().cmd_push_data(commands, 0, &words);
            device.cmd_dispatch(commands, 1, 1, 1);
        }
    }
}

impl Drop for GroupCounts {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the GPU before it lets go of this.
        unsafe { self.gpu.device().destroy_pipeline(self.pipeline, None) };
    }
}
