//! Turns a [`Frame`] into commands for the GPU.

use crate::{
    Device, Result,
    frame::{Draw, Frame, Groups, Targets, Work},
    pipelines::Pipeline,
    resource::Attachment,
    state::Fixed,
};
use ash::{TaggedStructure as _, vk};
use ffxivk_gpu::{format, gpu::LAYOUT};
use std::ops::Range;

pub struct Recorder<'a> {
    pub device: &'a Device,
    pub frame: &'a Frame,
    pub commands: vk::CommandBuffer,
}

/// What the last draw set, so that the next one only sets what differs.
#[derive(Default)]
struct Current {
    pipeline: Option<*const Pipeline>,
    fixed: Option<usize>,
    viewport: Option<([f32; 6], Option<[i32; 4]>)>,
    blend_constants: Option<[f32; 4]>,
    indices: Option<(vk::Buffer, vk::DeviceSize, vk::DeviceSize, vk::IndexType)>,
    /// The size of the targets.
    extent: vk::Extent2D,
}

/// What rendering starts with.
#[derive(Clone, Copy)]
enum Start {
    /// What is there already.
    Load,
    /// The two flags are for depth, or colour, and stencil. The other one stays.
    Clear(vk::ClearValue, [bool; 2]),
}

impl Recorder<'_> {
    /// Records steps by their numbers in the frame. Of all draws in them, only those whose number, counted from the first
    /// step, is in `draws`. A draw or dispatch that fails is left out, and the first error comes back at the end.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering. The steps run in the order of the frame, and all resources
    /// have what the steps before them left. The frame's room stays as it is until the GPU is done.
    pub unsafe fn steps(&self, steps: Range<usize>, draws: Range<usize>) -> Result<()> {
        let device = self.device.gpu.device();
        // SAFETY: the caller guarantees the command buffer. All handles are alive until the GPU is done with the frame, and
        // all images are in the layout that the commands name.
        unsafe {
            self.device.heaps.bind(self.commands);
            let mut done = 0;
            let times = &self.device.gpu_times;
            let started = times.start(self.device.gpu, self.commands);
            let (mut laps, mut result) = match started {
                Ok(laps) => (laps, Ok(())),
                Err(error) => (None, Err(error)),
            };
            for step in &self.frame.steps[steps] {
                if !step.barrier.is_empty() {
                    let barrier = [step.barrier.memory()];
                    let info = vk::DependencyInfo::default().memory_barriers(&barrier);
                    device.cmd_pipeline_barrier2(self.commands, &info);
                }
                match &step.work {
                    Work::Render {
                        targets,
                        draws: of_step,
                    } => {
                        let mut current = Current {
                            extent: self.begin(targets, Start::Load),
                            ..Current::default()
                        };
                        // Every pipeline takes them from here, and few use them.
                        device.cmd_set_blend_constants(self.commands, &[1.0; 4]);
                        for draw in &self.frame.draws[of_step.clone()] {
                            if draws.contains(&done) {
                                result = result.and(self.draw(draw, &mut current));
                            }
                            done += 1;
                        }
                        device.cmd_end_rendering(self.commands);
                    }
                    Work::Dispatch {
                        pipeline,
                        push,
                        groups,
                    } => {
                        let words = &self.frame.words[push.clone()];
                        result = result.and(self.dispatch(pipeline, words, *groups));
                    }
                    Work::CheckGroups { asked, allowed } => {
                        let checker = &self.device.group_counts;
                        checker.record(self.commands, asked, allowed);
                    }
                    Work::Convert(conversion, size) => {
                        self.device.light.record(self.commands, *conversion, *size);
                    }
                    Work::ClearColor(target, color) => {
                        let mut targets = Targets {
                            color_count: 1,
                            ..Targets::default()
                        };
                        targets.colors[0] = Some(*target);
                        let value = vk::ClearValue {
                            color: format::clear_value(target.format, *color),
                        };
                        self.begin(&targets, Start::Clear(value, [true, false]));
                        device.cmd_end_rendering(self.commands);
                    }
                    Work::ClearImage(image, color, range) => {
                        let ranges = [**range];
                        device.cmd_clear_color_image(self.commands, *image, LAYOUT, color, &ranges);
                    }
                    Work::ClearBuffer(slice, value) => device.cmd_fill_buffer(
                        self.commands,
                        slice.buffer,
                        slice.offset,
                        slice.size,
                        *value,
                    ),
                    Work::ClearDepth(target, depth, stencil) => {
                        let targets = Targets {
                            depth: Some(*target),
                            ..Targets::default()
                        };
                        let value = vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: format::clear_depth(depth.unwrap_or_default()),
                                stencil: stencil.unwrap_or_default().into(),
                            },
                        };
                        let clears = [depth.is_some(), stencil.is_some()];
                        self.begin(&targets, Start::Clear(value, clears));
                        device.cmd_end_rendering(self.commands);
                    }
                    Work::Copy { from, to, regions } => {
                        let info = vk::CopyImageInfo2::default()
                            .src_image(*from)
                            .src_image_layout(LAYOUT)
                            .dst_image(*to)
                            .dst_image_layout(LAYOUT)
                            .regions(&self.frame.copies[regions.clone()]);
                        device.cmd_copy_image2(self.commands, &info);
                    }
                    Work::CopyBuffer { from, to } => {
                        let region = [vk::BufferCopy::default()
                            .src_offset(from.offset)
                            .dst_offset(to.offset)
                            .size(from.size.min(to.size))];
                        device.cmd_copy_buffer(self.commands, from.buffer, to.buffer, &region);
                    }
                    Work::Fill { from, to, regions } => {
                        let info = vk::CopyBufferToImageInfo2::default()
                            .src_buffer(*from)
                            .dst_image(*to)
                            .dst_image_layout(LAYOUT)
                            .regions(&self.frame.transfers[regions.clone()]);
                        device.cmd_copy_buffer_to_image2(self.commands, &info);
                    }
                    Work::Read { from, to, regions } => {
                        let info = vk::CopyImageToBufferInfo2::default()
                            .src_image(*from)
                            .src_image_layout(LAYOUT)
                            .dst_buffer(*to)
                            .regions(&self.frame.transfers[regions.clone()]);
                        device.cmd_copy_image_to_buffer2(self.commands, &info);
                    }
                    Work::CopyDepth(copy) => self.device.depth_copier.record(self.commands, copy),
                    Work::Scale(image, region) => {
                        let regions = [**region];
                        let info = vk::BlitImageInfo2::default()
                            .src_image(*image)
                            .src_image_layout(LAYOUT)
                            .dst_image(*image)
                            .dst_image_layout(LAYOUT)
                            .regions(&regions)
                            .filter(vk::Filter::LINEAR);
                        device.cmd_blit_image2(self.commands, &info);
                    }
                    Work::BeginOcclusion(pool, number) => {
                        let flags = vk::QueryControlFlags::PRECISE;
                        device.cmd_begin_query(self.commands, *pool, *number, flags);
                    }
                    Work::EndOcclusion(pool, number) => {
                        device.cmd_end_query(self.commands, *pool, *number);
                    }
                    Work::Timestamp(pool, number) => {
                        let stages = vk::PipelineStageFlags2::ALL_COMMANDS;
                        device.cmd_write_timestamp2(self.commands, stages, *pool, *number);
                    }
                    Work::Wait => {}
                }
                if let Some(laps) = &mut laps
                    && let Some((name, draws)) = self.name(&step.work)
                {
                    laps.step(self.commands, name, draws);
                }
            }
            if let Some(laps) = laps {
                laps.finish(self.device);
            }
            result
        }
    }

    /// What kind of step this is, and how many draws it has. `None` if the GPU has nothing to do for it.
    fn name(&self, work: &Work) -> Option<(String, usize)> {
        let name = match work {
            Work::Render { targets, draws } => {
                let formats = targets.colors.iter().chain([&targets.depth]).flatten();
                let mut name = String::from("draws to");
                for target in formats {
                    let vk::Extent2D { width, height } = target.extent;
                    name += &format!(" {width}x{height} {:?}", target.format);
                }
                // The last shader of the first draw says most about a step.
                let first = self.frame.draws.get(draws.clone()).and_then(<[_]>::first);
                if let Some(placed) = first.and_then(|draw| draw.pipeline.shaders.last()) {
                    name += &format!(", {:?} shader {}", placed.stage, placed.program.name());
                }
                return Some((name, draws.len()));
            }
            Work::Dispatch { pipeline, .. } => {
                let shader = pipeline.shaders.first()?.program.name();
                return Some((format!("dispatch of {shader}"), 1));
            }
            Work::ClearColor(..) | Work::ClearDepth(..) => "clear of a target",
            Work::ClearImage(..) | Work::ClearBuffer(..) => "clear of something else",
            Work::Copy { .. } => "copy of a texture",
            Work::CopyBuffer { .. } => "copy of a buffer",
            Work::Fill { .. } | Work::Read { .. } => "copy between a texture and a buffer",
            Work::Scale(..) => "mip level",
            Work::CopyDepth(_) => "copy of depth",
            Work::Convert(..) => "light for upscaling, or back",
            Work::CheckGroups { .. } => "check of group counts",
            Work::BeginOcclusion(..)
            | Work::EndOcclusion(..)
            | Work::Timestamp(..)
            | Work::Wait => return None,
        };
        Some((name.into(), 0))
    }

    /// Returns the size that all of the targets have.
    ///
    /// # Safety
    /// As for [`Self::steps`].
    unsafe fn begin(&self, targets: &Targets, start: Start) -> vk::Extent2D {
        let info = |attachment: Attachment, part: usize| {
            let info = vk::RenderingAttachmentInfo::default()
                .image_view(attachment.view)
                .image_layout(LAYOUT)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            match start {
                Start::Clear(value, clears) if clears[part] => {
                    info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(value)
                }
                _ => info,
            }
        };
        let colors = targets.colors.map(|color| {
            color.map_or_else(vk::RenderingAttachmentInfo::default, |color| info(color, 0))
        });
        let depth = targets.depth.map(|depth| info(depth, 0));
        let stencil = targets
            .depth
            .filter(|depth| depth.format == ffxivk_gpu::format::DEPTH_STENCIL)
            .map(|depth| info(depth, 1));
        let attachments = || targets.colors.iter().flatten().chain(&targets.depth);
        let extent = attachments()
            .map(|target| target.extent)
            .reduce(|a, b| vk::Extent2D {
                width: a.width.min(b.width),
                height: a.height.min(b.height),
            })
            .unwrap_or_default();
        let layers = attachments().map(|target| target.layers).min();
        let layers = layers.unwrap_or(1);
        let mut rendering = vk::RenderingInfo::default()
            .render_area(extent.into())
            .layer_count(layers)
            .color_attachments(&colors[..targets.color_count]);
        if let Some(info) = &depth {
            rendering = rendering.depth_attachment(info);
        }
        if let Some(info) = &stencil {
            rendering = rendering.stencil_attachment(info);
        }
        let device = self.device.gpu.device();
        // SAFETY: the caller guarantees it.
        unsafe { device.cmd_begin_rendering(self.commands, &rendering) };
        extent
    }

    /// # Safety
    /// As for [`Self::steps`], but inside of rendering.
    unsafe fn draw(&self, draw: &Draw, current: &mut Current) -> Result<()> {
        let gpu = self.device.gpu;
        let (device, commands) = (gpu.device(), self.commands);
        let has_indices = draw.indices.is_none_or(|indices| indices.slice.size != 0);
        // D3D11 draws nothing then, and Vulkan does not allow it.
        if !(is_possible(draw.viewport) && has_indices) {
            return Ok(());
        }
        // SAFETY: the caller guarantees it.
        unsafe {
            let pipeline = std::ptr::from_ref(draw.pipeline);
            if current.pipeline != Some(pipeline) {
                let handle = draw.pipeline.handle()?;
                current.pipeline = Some(pipeline);
                device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, handle);
            }
            if current.fixed.replace(draw.fixed) != Some(draw.fixed) {
                self.fixed(&self.frame.fixed[draw.fixed]);
            }
            let viewport = (draw.viewport, draw.scissor);
            if current.viewport.replace(viewport) != Some(viewport) {
                self.viewport(
                    draw.viewport,
                    reach(draw.viewport, draw.scissor, current.extent),
                );
            }
            if let Some(constants) = draw.blend_constants
                && current.blend_constants.replace(constants) != Some(constants)
            {
                device.cmd_set_blend_constants(commands, &constants);
            }
            let words = &self.frame.words[draw.push.clone()];
            if !words.is_empty() {
                gpu.heaps()
                    .cmd_push_data(commands, draw.first_word as u32, words);
            }
            self.vertex_buffers(&draw.vertex_buffers);
            let counts = &draw.counts;
            if let Some(indices) = &draw.indices {
                let slice = &indices.slice;
                let bound = (slice.buffer, slice.offset, slice.size, indices.kind);
                if current.indices.replace(bound) != Some(bound) {
                    gpu.maintenance5().cmd_bind_index_buffer2(
                        commands,
                        slice.buffer,
                        slice.offset,
                        slice.size,
                        indices.kind,
                    );
                }
                device.cmd_draw_indexed(
                    commands,
                    counts.count,
                    counts.instances,
                    counts.first,
                    counts.base_vertex,
                    draw.first_instance,
                );
            } else {
                device.cmd_draw(
                    commands,
                    counts.count,
                    counts.instances,
                    counts.first,
                    draw.first_instance,
                );
            }
        }
        Ok(())
    }

    /// # Safety
    /// As for [`Self::draw`].
    unsafe fn vertex_buffers(&self, streams: &Range<usize>) {
        const MOST: usize = ffxivk_cmd_ir::context::STREAMS;
        let streams = &self.frame.vertex_buffers[streams.clone()];
        let count = streams.len();
        if count == 0 {
            return;
        }
        let mut buffers = [vk::Buffer::null(); MOST];
        let (mut offsets, mut sizes) = ([0; MOST], [vk::WHOLE_SIZE; MOST]);
        let mut strides = [0; MOST];
        for (at, stream) in streams.iter().enumerate() {
            // Without a buffer, shaders read zeros, as D3D11 has it for what lies behind the end of one, too.
            if stream.slice.size != 0 {
                buffers[at] = stream.slice.buffer;
                offsets[at] = stream.slice.offset;
                sizes[at] = stream.slice.size;
            }
            strides[at] = stream.stride;
        }
        // SAFETY: the caller guarantees it.
        unsafe {
            self.device.gpu.device().cmd_bind_vertex_buffers2(
                self.commands,
                0,
                &buffers[..count],
                &offsets[..count],
                Some(&sizes[..count]),
                Some(&strides[..count]),
            );
        }
    }

    /// # Safety
    /// As for [`Self::draw`].
    unsafe fn viewport(&self, viewport: [f32; 6], scissor: vk::Rect2D) {
        let [left, top, width, height, nearest, farthest] = viewport;
        // D3D11's vertical axis points up, so the viewport is upside down.
        let viewport = vk::Viewport {
            x: left,
            y: top + height,
            width,
            height: -height,
            min_depth: format::clear_depth(nearest),
            max_depth: format::clear_depth(farthest),
        };
        // SAFETY: the caller guarantees it.
        unsafe {
            let device = self.device.gpu.device();
            device.cmd_set_viewport(self.commands, 0, &[viewport]);
            device.cmd_set_scissor(self.commands, 0, &[scissor]);
        }
    }

    /// # Safety
    /// As for [`Self::draw`].
    unsafe fn fixed(&self, fixed: &Fixed) {
        let (device, commands) = (self.device.gpu.device(), self.commands);
        // SAFETY: the caller guarantees it.
        unsafe {
            device.cmd_set_cull_mode(commands, fixed.cull);
            device.cmd_set_front_face(commands, fixed.front);
            device.cmd_set_depth_test_enable(commands, fixed.depth_test);
            device.cmd_set_depth_write_enable(commands, fixed.depth_write);
            device.cmd_set_depth_compare_op(commands, fixed.depth_compare);
            device.cmd_set_depth_bias_enable(commands, fixed.has_bias());
            let representation = if fixed.bias_in_steps {
                vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM
            } else {
                vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT
            };
            let mut representation = vk::DepthBiasRepresentationInfoEXT::default()
                .depth_bias_representation(representation)
                .depth_bias_exact(true);
            let [constant, slope, clamp] = fixed.bias;
            let bias = vk::DepthBiasInfoEXT::default()
                .depth_bias_constant_factor(constant as i32 as f32)
                .depth_bias_slope_factor(f32::from_bits(slope))
                .depth_bias_clamp(f32::from_bits(clamp))
                .push(&mut representation);
            self.device
                .gpu
                .depth_bias()
                .cmd_set_depth_bias2(commands, &bias);

            device.cmd_set_stencil_test_enable(commands, fixed.stencil.is_some());
            let keep = [(vk::StencilOp::KEEP, vk::CompareOp::ALWAYS); 2];
            let faces = fixed.stencil.map_or(
                keep.map(|(operation, compare)| (operation, operation, operation, compare)),
                |faces| faces.map(|face| (face.fail, face.pass, face.depth_fail, face.compare)),
            );
            let sides = [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK];
            for (side, (fail, pass, depth_fail, compare)) in sides.into_iter().zip(faces) {
                device.cmd_set_stencil_op(commands, side, fail, pass, depth_fail, compare);
            }
            let both = vk::StencilFaceFlags::FRONT_AND_BACK;
            device.cmd_set_stencil_compare_mask(commands, both, fixed.stencil_read);
            device.cmd_set_stencil_write_mask(commands, both, fixed.stencil_write);
            device.cmd_set_stencil_reference(commands, both, fixed.stencil_reference);
        }
    }

    /// # Safety
    /// As for [`Self::steps`].
    unsafe fn dispatch(&self, pipeline: &Pipeline, words: &[u32], groups: Groups) -> Result<()> {
        let gpu = self.device.gpu;
        let (device, commands) = (gpu.device(), self.commands);
        let handle = pipeline.handle()?;
        // SAFETY: the caller guarantees it.
        unsafe {
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, handle);
            if !words.is_empty() {
                gpu.heaps().cmd_push_data(commands, 0, words);
            }
            match groups {
                Groups::Direct([x, y, z]) => device.cmd_dispatch(commands, x, y, z),
                Groups::Indirect(counts) => {
                    device.cmd_dispatch_indirect(commands, counts.buffer, counts.offset);
                }
            }
        }
        Ok(())
    }
}

/// Whether D3D11 and Vulkan allow such a viewport, and something fits into it.
fn is_possible(viewport: [f32; 6]) -> bool {
    /// `D3D11_VIEWPORT_BOUNDS_MIN` and `D3D11_VIEWPORT_BOUNDS_MAX`. RADV has the same.
    const LEAST: f32 = -32768.0;
    const MOST: f32 = 32767.0;
    /// What every Vulkan device allows, and RADV no more.
    const LARGEST: f32 = 16384.0;
    let [left, top, width, height, ..] = viewport;
    let fits = |start: f32, length: f32| {
        length > 0.0 && length <= LARGEST && start >= LEAST && start + length <= MOST
    };
    fits(left, width) && fits(top, height)
}

/// The pixels that a draw can reach in targets of this size. D3D11 always cuts off at the viewport, whose edges it rounds down (15.7 in the
/// specification), and at the scissor rectangle if the draw has one. Drivers round a viewport's edges in their own way,
/// so it matters for the game's shadow maps, whose viewports start and end between two pixels.
fn reach(viewport: [f32; 6], scissor: Option<[i32; 4]>, extent: vk::Extent2D) -> vk::Rect2D {
    let [left, top, width, height, ..] = viewport;
    let edges = [left, top, left + width, top + height].map(|edge| edge.floor() as i32);
    let [left, top, right, bottom] = scissor.map_or(edges, |scissor| {
        [
            edges[0].max(scissor[0]),
            edges[1].max(scissor[1]),
            edges[2].min(scissor[2]),
            edges[3].min(scissor[3]),
        ]
    });
    let [width, height] = [extent.width as i32, extent.height as i32];
    let [left, right] = [left, right].map(|edge| edge.clamp(0, width));
    let [top, bottom] = [top, bottom].map(|edge| edge.clamp(0, height));
    vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: right.saturating_sub(left).max(0) as u32,
            height: bottom.saturating_sub(top).max(0) as u32,
        },
    }
}
