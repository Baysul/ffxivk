//! Turns the game's picture into light and back.
//!
//! Until tone mapping, the game keeps the root of light, times a factor for the eye. Upscaling before that needs the light
//! itself.

use crate::{
    gpu::{Gpu, Result},
    pipeline::{self, Register, Shader},
};
use ash::vk;

pub struct Converter {
    gpu: &'static Gpu,
    to_light: Pass,
    to_roots: Pass,
}

struct Pass {
    shader: Shader,
    pipeline: vk::Pipeline,
}

/// What to do with a picture. All numbers are those of descriptors.
#[derive(Debug, Clone, Copy)]
pub enum Conversion {
    ToLight {
        from: u32,
        to: u32,
    },
    /// In place.
    ToRoots(u32),
}

impl Converter {
    /// `strides` are those of the heaps that the descriptors are in.
    pub fn new(gpu: &'static Gpu, strides: [u32; 2]) -> Result<Self> {
        let pass = |code: &[u8]| -> Result<_> {
            let (shader, words) = Shader::from_bytes(vk::ShaderStageFlagBits::COMPUTE, code)?;
            let pipeline = pipeline::compute(gpu, &shader, &words, strides)?;
            Ok(Pass { shader, pipeline })
        };
        Ok(Self {
            gpu,
            to_light: pass(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/to_linear.comp.spv"
            )))?,
            to_roots: pass(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/from_linear.comp.spv"
            )))?,
        })
    }

    /// Leaves its pipeline and push data behind.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering, and the heaps with the descriptors are bound. What is written
    /// is an `R16G16B16A16_SFLOAT` image for shaders to write to, and what is read is a two-dimensional one for them to
    /// read. Nothing else uses them at the same time.
    pub unsafe fn record(&self, commands: vk::CommandBuffer, how: Conversion, size: [u32; 2]) {
        /// As in the shaders.
        const GROUP: u32 = 8;
        let (pass, from, to) = match how {
            Conversion::ToLight { from, to } => (&self.to_light, from, to),
            Conversion::ToRoots(both) => (&self.to_roots, both, both),
        };
        let words = pass.shader.slots.iter().map(|slot| match slot.register {
            Register::Resource(_) => from,
            _ => to,
        });
        let words: Vec<u32> = words.collect();
        let [width, height] = size.map(|length| length.div_ceil(GROUP));
        let device = self.gpu.device();
        // SAFETY: the caller guarantees it.
        unsafe {
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, pass.pipeline);
            self.gpu.heaps().cmd_push_data(commands, 0, &words);
            device.cmd_dispatch(commands, width, height, 1);
        }
    }
}

impl Drop for Converter {
    fn drop(&mut self) {
        for pass in [&self.to_light, &self.to_roots] {
            // SAFETY: the owner waits for the GPU before it lets go of this.
            unsafe { self.gpu.device().destroy_pipeline(pass.pipeline, None) };
        }
    }
}
