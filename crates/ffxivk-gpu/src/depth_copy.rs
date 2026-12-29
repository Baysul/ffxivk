//! Copies depth for shaders to read, rounded to the 24 bits that the game asks for.
//!
//! RADV holds `D24_UNORM_S8_UINT` in 32-bit floats. Rounding where the game draws to it would need every pixel shader to
//! write depth, which turns off the early depth test. So the targets of the depth test stay as they are, and only the
//! copies that shaders read are rounded. A copy that something is tested against later must not be: a draw of the same
//! surface would no longer find the same depth there.

use crate::{
    format::DEPTH_STENCIL,
    gpu::{Gpu, LAYOUT, Result},
    pipeline::{self, PIXEL_WORDS, PUSH_WORDS, Placed, Register, Shader, Triangles},
};
use ash::vk;

pub struct DepthCopier {
    gpu: &'static Gpu,
    fragment: Shader,
    pipeline: vk::Pipeline,
}

#[derive(Clone, Copy)]
pub struct DepthCopy {
    /// The descriptors of the depth and the stencil part.
    pub from: [u32; 2],
    /// A view of both parts.
    pub to: vk::ImageView,
    pub extent: vk::Extent2D,
}

impl DepthCopier {
    /// `strides` are those of the heaps that the descriptors are in.
    pub fn new(gpu: &'static Gpu, strides: [u32; 2]) -> Result<Self> {
        let (vertex, vertex_code) = Shader::from_bytes(
            vk::ShaderStageFlagBits::VERTEX,
            include_bytes!(concat!(env!("OUT_DIR"), "/depth_copy.vert.spv")),
        )?;
        let (fragment, fragment_code) = Shader::from_bytes(
            vk::ShaderStageFlagBits::FRAGMENT,
            include_bytes!(concat!(env!("OUT_DIR"), "/depth_copy.frag.spv")),
        )?;
        let vertex = Placed {
            shader: &vertex,
            code: &vertex_code,
            first_word: 0,
        };
        let triangles = Triangles {
            patch_control_points: 0,
            depth_clip: false,
            mode: vk::PolygonMode::FILL,
        };
        let libraries = [
            pipeline::vertex_input(gpu, &[], &[], vk::PrimitiveTopology::TRIANGLE_LIST)?,
            pipeline::geometry(gpu, &[vertex], strides, triangles)?,
            pipeline::fragment(gpu, Some((&fragment, &fragment_code)), strides)?,
            pipeline::output(gpu, &[], &[], DEPTH_STENCIL, DEPTH_STENCIL)?,
        ];
        // They stay for as long as the device. The software renderer still reads them when it draws.
        let pipeline = pipeline::link(gpu, &libraries, true)?;
        Ok(Self {
            gpu,
            fragment,
            pipeline,
        })
    }

    /// Leaves its pipeline, push data and dynamic state behind.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering, and the heaps with the descriptors are bound. They show the
    /// two parts of one image. The target is another image. Both have the format [`DEPTH_STENCIL`] and are of this extent,
    /// and nothing else uses the target at the same time.
    pub unsafe fn record(&self, commands: vk::CommandBuffer, copy: &DepthCopy) {
        let mut words = [0; PUSH_WORDS];
        for (slot, word) in self.fragment.slots.iter().zip(&mut words[PIXEL_WORDS..]) {
            if let Register::Resource(part) = slot.register {
                *word = copy.from[part as usize];
            }
        }
        let target = vk::RenderingAttachmentInfo::default()
            .image_view(copy.to)
            .image_layout(LAYOUT)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE);
        let rendering = vk::RenderingInfo::default()
            .render_area(copy.extent.into())
            .layer_count(1)
            .depth_attachment(&target)
            .stencil_attachment(&target);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: copy.extent.width as f32,
            height: copy.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let device = self.gpu.device();
        // SAFETY: the caller guarantees it.
        unsafe {
            device.cmd_begin_rendering(commands, &rendering);
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.gpu.heaps().cmd_push_data(commands, 0, &words);
            device.cmd_set_viewport(commands, 0, &[viewport]);
            device.cmd_set_scissor(commands, 0, &[copy.extent.into()]);
            device.cmd_set_cull_mode(commands, vk::CullModeFlags::NONE);
            device.cmd_set_front_face(commands, vk::FrontFace::CLOCKWISE);
            device.cmd_set_depth_test_enable(commands, true);
            device.cmd_set_depth_write_enable(commands, true);
            device.cmd_set_depth_compare_op(commands, vk::CompareOp::ALWAYS);
            device.cmd_set_depth_bias_enable(commands, false);
            let both = vk::StencilFaceFlags::FRONT_AND_BACK;
            let replace = vk::StencilOp::REPLACE;
            device.cmd_set_stencil_test_enable(commands, true);
            device.cmd_set_stencil_op(
                commands,
                both,
                replace,
                replace,
                replace,
                vk::CompareOp::ALWAYS,
            );
            device.cmd_set_stencil_compare_mask(commands, both, 0xFF);
            device.cmd_set_stencil_write_mask(commands, both, 0xFF);
            // The shader gives the value to write instead.
            device.cmd_set_stencil_reference(commands, both, 0);
            device.cmd_draw(commands, 3, 1, 0, 0);
            device.cmd_end_rendering(commands);
        }
    }
}

impl Drop for DepthCopier {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the GPU before it lets go of this.
        unsafe { self.gpu.device().destroy_pipeline(self.pipeline, None) };
    }
}
