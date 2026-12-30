//! Draws flat triangles over a finished picture, for our own display. Their colours are mixed as they are, without making
//! light of them first, as every program with a flat interface does.

use crate::{
    gpu::{Gpu, Result},
    memory::Slice,
    pipeline::{self, PIXEL_WORDS, PUSH_WORDS, Placed, Shader, Triangles},
};
use ash::vk;

/// A corner of a triangle.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Corner {
    /// From -1 to 1, from the top left.
    pub place: [f32; 2],
    /// In texels of the texture with the letters.
    pub texel: [f32; 2],
    /// Red, green, blue and alpha. The first three are multiplied with the last one already.
    pub color: [u8; 4],
}

const _: () = assert!(size_of::<Corner>() == 20);

/// What to draw.
#[derive(Debug, Clone, Copy)]
pub struct Drawing {
    /// [`Corner`]s.
    pub corners: Slice,
    /// Three `u32` for each triangle, which are numbers of corners.
    pub indices: Slice,
    pub count: u32,
    /// The descriptor of the texture with the letters.
    pub letters: u32,
}

/// Where to draw.
#[derive(Debug, Clone, Copy)]
pub struct Onto {
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    pub extent: vk::Extent2D,
}

/// For one format of pictures.
pub struct Painter {
    gpu: &'static Gpu,
    pipeline: vk::Pipeline,
    pub format: vk::Format,
}

impl Painter {
    /// `strides` are those of the heaps that the descriptors are in.
    pub fn new(gpu: &'static Gpu, strides: [u32; 2], format: vk::Format) -> Result<Self> {
        let (vertex, vertex_code) = Shader::from_bytes(
            vk::ShaderStageFlagBits::VERTEX,
            include_bytes!(concat!(env!("OUT_DIR"), "/triangles.vert.spv")),
        )?;
        let (fragment, fragment_code) = Shader::from_bytes(
            vk::ShaderStageFlagBits::FRAGMENT,
            include_bytes!(concat!(env!("OUT_DIR"), "/triangles.frag.spv")),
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
        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(size_of::<Corner>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attribute = |location, format, offset: usize| {
            vk::VertexInputAttributeDescription::default()
                .location(location)
                .binding(0)
                .format(format)
                .offset(offset as u32)
        };
        let attributes = [
            attribute(
                0,
                vk::Format::R32G32_SFLOAT,
                std::mem::offset_of!(Corner, place),
            ),
            attribute(
                1,
                vk::Format::R32G32_SFLOAT,
                std::mem::offset_of!(Corner, texel),
            ),
            attribute(
                2,
                vk::Format::R8G8B8A8_UNORM,
                std::mem::offset_of!(Corner, color),
            ),
        ];
        // The alpha of a window's picture means nothing.
        let blend = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let none = vk::Format::UNDEFINED;
        let libraries = [
            pipeline::vertex_input(
                gpu,
                &bindings,
                &attributes,
                vk::PrimitiveTopology::TRIANGLE_LIST,
            )?,
            pipeline::geometry(gpu, &[vertex], strides, triangles)?,
            pipeline::fragment(gpu, Some((&fragment, &fragment_code)), strides)?,
            pipeline::output(gpu, &blend, &[format], none, none)?,
        ];
        // They stay for as long as the device, as in `depth_copy`.
        let pipeline = pipeline::link(gpu, &libraries, true)?;
        Ok(Self {
            gpu,
            pipeline,
            format,
        })
    }

    /// Leaves its pipeline, push data and dynamic state behind.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering, and the heaps with the descriptor are bound. It shows a flat
    /// picture that shaders can read. The view is one of a flat picture in the painter's format, which is a render target of this
    /// extent in this layout, and nothing else uses it at the same time. The slices stay as they are until the GPU is done, and
    /// no index is too high.
    pub unsafe fn record(&self, commands: vk::CommandBuffer, onto: Onto, drawing: &Drawing) {
        let mut words = [0; PUSH_WORDS];
        words[PIXEL_WORDS] = drawing.letters;
        let target = [vk::RenderingAttachmentInfo::default()
            .image_view(onto.view)
            .image_layout(onto.layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let rendering = vk::RenderingInfo::default()
            .render_area(onto.extent.into())
            .layer_count(1)
            .color_attachments(&target);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: onto.extent.width as f32,
            height: onto.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let (corners, indices) = (drawing.corners, drawing.indices);
        let device = self.gpu.device();
        // SAFETY: the caller guarantees it.
        unsafe {
            device.cmd_begin_rendering(commands, &rendering);
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.gpu.heaps().cmd_push_data(commands, 0, &words);
            device.cmd_set_viewport(commands, 0, &[viewport]);
            device.cmd_set_scissor(commands, 0, &[onto.extent.into()]);
            device.cmd_set_cull_mode(commands, vk::CullModeFlags::NONE);
            device.cmd_set_front_face(commands, vk::FrontFace::CLOCKWISE);
            device.cmd_set_depth_bias_enable(commands, false);
            device.cmd_set_depth_test_enable(commands, false);
            device.cmd_set_depth_write_enable(commands, false);
            device.cmd_set_depth_compare_op(commands, vk::CompareOp::ALWAYS);
            device.cmd_set_stencil_test_enable(commands, false);
            let both = vk::StencilFaceFlags::FRONT_AND_BACK;
            let keep = vk::StencilOp::KEEP;
            device.cmd_set_stencil_op(commands, both, keep, keep, keep, vk::CompareOp::ALWAYS);
            device.cmd_set_stencil_compare_mask(commands, both, 0);
            device.cmd_set_stencil_write_mask(commands, both, 0);
            device.cmd_set_stencil_reference(commands, both, 0);
            device.cmd_set_blend_constants(commands, &[1.0; 4]);
            device.cmd_bind_vertex_buffers2(
                commands,
                0,
                &[corners.buffer],
                &[corners.offset],
                Some(&[corners.size]),
                Some(&[size_of::<Corner>() as u64]),
            );
            device.cmd_bind_index_buffer(
                commands,
                indices.buffer,
                indices.offset,
                vk::IndexType::UINT32,
            );
            device.cmd_draw_indexed(commands, drawing.count, 1, 0, 0, 0);
            device.cmd_end_rendering(commands);
        }
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the GPU before it lets go of this.
        unsafe { self.gpu.device().destroy_pipeline(self.pipeline, None) };
    }
}
