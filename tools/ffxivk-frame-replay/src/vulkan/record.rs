//! Records prepared steps into a command buffer.

use super::{
    Result,
    objects::{Attachment, Objects, Texture},
    prepare::{CopyRegion, Draw, Groups, Prepared, Step},
    state::Fixed,
};
use ash::{TaggedStructure as _, vk};
use ffxivk_frame::format::{Shape, mip};
use ffxivk_gpu::gpu::{Gpu, LAYOUT};
use std::ops::Range;

pub struct Recorder<'a> {
    pub gpu: &'a Gpu,
    pub objects: &'a Objects<'a>,
    pub prepared: &'a Prepared,
    pub commands: vk::CommandBuffer,
    /// Which of the pass's draws to record.
    pub draws: Range<usize>,
}

/// What the last draw set, so that the next one only sets what differs.
#[derive(Default)]
struct Current {
    pipeline: Option<usize>,
    fixed: Option<usize>,
    viewport: Option<([f32; 6], Option<[i32; 4]>)>,
}

impl Recorder<'_> {
    /// # Safety
    /// The command buffer is recording, outside of rendering.
    pub unsafe fn steps(&self, steps: &[Step]) -> Result<()> {
        // SAFETY: the caller guarantees the command buffer. All handles are alive, and all images are in the layout that
        // the commands name.
        unsafe {
            self.objects.heaps.bind(self.commands);
            let mut done = 0;
            for step in steps {
                self.gpu.full_barrier(self.commands);
                match step {
                    Step::Render {
                        colors,
                        depth,
                        draws,
                    } => {
                        self.begin(colors, depth.as_ref(), None);
                        let mut current = Current::default();
                        for draw in &self.prepared.draws[draws.clone()] {
                            if self.draws.contains(&done) {
                                self.draw(draw, &mut current);
                            }
                            done += 1;
                        }
                        self.gpu.device().cmd_end_rendering(self.commands);
                    }
                    Step::Dispatch {
                        pipeline,
                        push,
                        groups,
                    } => {
                        self.dispatch(*pipeline, &self.prepared.words[push.clone()], *groups);
                    }
                    Step::ClearColor(target, color) => {
                        let value = vk::ClearValue {
                            color: vk::ClearColorValue { float32: *color },
                        };
                        self.begin(&[Some(*target)], None, Some((value, [true, false])));
                        self.gpu.device().cmd_end_rendering(self.commands);
                    }
                    Step::ClearDepth(target, depth, stencil) => {
                        let value = vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: depth.unwrap_or_default(),
                                stencil: stencil.unwrap_or_default(),
                            },
                        };
                        let clears = [depth.is_some(), stencil.is_some()];
                        self.begin(&[], Some(target), Some((value, clears)));
                        self.gpu.device().cmd_end_rendering(self.commands);
                    }
                    Step::Copy { from, to, region } => self.copy(*from, *to, region.as_ref())?,
                    Step::CopyDepth(copy) => self.objects.depth_copier.record(self.commands, copy),
                }
            }
        }
        Ok(())
    }

    /// Begins rendering. With `clear`, it clears the targets instead of loading them. The two flags are for depth, or
    /// colour, and stencil.
    ///
    /// # Safety
    /// As for [`Self::steps`].
    unsafe fn begin(
        &self,
        colors: &[Option<Attachment>],
        depth: Option<&Attachment>,
        clear: Option<(vk::ClearValue, [bool; 2])>,
    ) {
        let info = |view, clears: bool| {
            let info = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(LAYOUT)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            match clear {
                Some((value, _)) if clears => {
                    info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(value)
                }
                _ => info,
            }
        };
        let [first, second] = clear.map_or([false; 2], |(_, clears)| clears);
        let color_infos: Vec<_> = colors
            .iter()
            .map(|color| {
                color.map_or_else(vk::RenderingAttachmentInfo::default, |color| {
                    info(color.view, first)
                })
            })
            .collect();
        let depth_info = depth.map(|depth| info(depth.view, first));
        let stencil_info = depth
            .filter(|depth| depth.format == ffxivk_gpu::format::DEPTH_STENCIL)
            .map(|depth| info(depth.view, second));
        let extent = colors
            .iter()
            .flatten()
            .chain(depth)
            .map(|target| target.extent)
            .reduce(|a, b| vk::Extent2D {
                width: a.width.min(b.width),
                height: a.height.min(b.height),
            })
            .unwrap_or_default();
        let mut rendering = vk::RenderingInfo::default()
            .render_area(extent.into())
            .layer_count(1)
            .color_attachments(&color_infos);
        if let Some(info) = &depth_info {
            rendering = rendering.depth_attachment(info);
        }
        if let Some(info) = &stencil_info {
            rendering = rendering.stencil_attachment(info);
        }
        // SAFETY: the caller guarantees it.
        unsafe {
            self.gpu
                .device()
                .cmd_begin_rendering(self.commands, &rendering);
        }
    }

    /// # Safety
    /// As for [`Self::steps`], but inside of rendering.
    unsafe fn draw(&self, draw: &Draw, current: &mut Current) {
        let (device, commands) = (&self.gpu.device(), self.commands);
        // SAFETY: the caller guarantees it.
        unsafe {
            if current.pipeline.replace(draw.pipeline) != Some(draw.pipeline) {
                let pipeline = self.prepared.pipelines[draw.pipeline];
                device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
            }
            if current.fixed.replace(draw.fixed) != Some(draw.fixed) {
                self.fixed(&self.prepared.fixed[draw.fixed]);
            }
            let viewport = (draw.viewport, draw.scissor);
            if current.viewport.replace(viewport) != Some(viewport) {
                self.viewport(draw.viewport, draw.scissor);
            }
            let words = &self.prepared.words[draw.push.clone()];
            if !words.is_empty() {
                self.gpu.heaps().cmd_push_data(commands, words);
            }
            let streams = &self.prepared.vertex_buffers[draw.vertex_buffers.clone()];
            if !streams.is_empty() {
                let buffers: Vec<_> = streams.iter().map(|stream| stream.buffer).collect();
                let offsets: Vec<_> = streams.iter().map(|stream| stream.offset).collect();
                let sizes: Vec<_> = streams.iter().map(|stream| stream.size).collect();
                let strides: Vec<_> = streams.iter().map(|stream| stream.stride).collect();
                device.cmd_bind_vertex_buffers2(
                    commands,
                    0,
                    &buffers,
                    &offsets,
                    Some(&sizes),
                    Some(&strides),
                );
            }
            let counts = &draw.counts;
            if let Some(indices) = &draw.indices {
                self.gpu.maintenance5().cmd_bind_index_buffer2(
                    commands,
                    indices.slice.buffer,
                    indices.slice.offset + indices.offset,
                    indices.slice.size.saturating_sub(indices.offset),
                    indices.kind,
                );
                device.cmd_draw_indexed(
                    commands,
                    counts.vertices,
                    counts.instances,
                    counts.first,
                    counts.base_vertex,
                    counts.first_instance,
                );
            } else {
                device.cmd_draw(
                    commands,
                    counts.vertices,
                    counts.instances,
                    counts.first,
                    counts.first_instance,
                );
            }
        }
    }

    /// # Safety
    /// As for [`Self::draw`].
    unsafe fn viewport(&self, viewport: [f32; 6], scissor: Option<[i32; 4]>) {
        let scissor = reach(viewport, scissor);
        let [left, top, width, height, nearest, farthest] = viewport;
        // D3D11's vertical axis points up, so the viewport is upside down.
        let viewport = vk::Viewport {
            x: left,
            y: top + height,
            width,
            height: -height,
            min_depth: nearest,
            max_depth: farthest,
        };
        // SAFETY: the caller guarantees it.
        unsafe {
            self.gpu
                .device()
                .cmd_set_viewport(self.commands, 0, &[viewport]);
            self.gpu
                .device()
                .cmd_set_scissor(self.commands, 0, &[scissor]);
        }
    }

    /// # Safety
    /// As for [`Self::draw`].
    unsafe fn fixed(&self, fixed: &Fixed) {
        let (device, commands) = (&self.gpu.device(), self.commands);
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
            self.gpu.depth_bias().cmd_set_depth_bias2(commands, &bias);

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
    unsafe fn dispatch(&self, pipeline: usize, words: &[u32], groups: Groups) {
        let (device, commands) = (&self.gpu.device(), self.commands);
        // SAFETY: the caller guarantees it.
        unsafe {
            let pipeline = self.prepared.pipelines[pipeline];
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, pipeline);
            if !words.is_empty() {
                self.gpu.heaps().cmd_push_data(commands, words);
            }
            match groups {
                Groups::Direct([x, y, z]) => device.cmd_dispatch(commands, x, y, z),
                Groups::Indirect { slice, offset, .. } => {
                    device.cmd_dispatch_indirect(commands, slice.buffer, slice.offset + offset);
                }
            }
        }
    }

    /// # Safety
    /// As for [`Self::steps`].
    unsafe fn copy(&self, from: u64, to: u64, region: Option<&CopyRegion>) -> Result<()> {
        let texture = |address| -> Result<&Texture> {
            let texture = self.objects.textures.get(&address);
            Ok(texture.ok_or("only textures are copied so far")?)
        };
        let (from, to) = (texture(from)?, texture(to)?);
        let regions = match region {
            Some(region) => vec![copy_region(from, to, region)?],
            None => (0..from.shape.parts())
                .map(|part| {
                    let whole = CopyRegion {
                        from_part: part,
                        to_part: part,
                        at: [0; 3],
                        from: None,
                    };
                    copy_region(from, to, &whole)
                })
                .collect::<Result<_>>()?,
        };
        let info = vk::CopyImageInfo2::default()
            .src_image(from.image)
            .src_image_layout(LAYOUT)
            .dst_image(to.image)
            .dst_image_layout(LAYOUT)
            .regions(&regions);
        // SAFETY: the caller guarantees it.
        unsafe { self.gpu.device().cmd_copy_image2(self.commands, &info) };
        Ok(())
    }
}

fn copy_region(
    from: &Texture,
    to: &Texture,
    region: &CopyRegion,
) -> Result<vk::ImageCopy2<'static>> {
    let layers = |texture: &Texture, part: u32| -> Result<_> {
        let Shape::Texture { size, mips, .. } = texture.shape else {
            return Err("not a texture".into());
        };
        if part >= texture.shape.parts() {
            return Err("a copy of a part that does not exist".into());
        }
        let level = part % mips;
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: texture.aspects(),
            mip_level: level,
            base_array_layer: part / mips,
            layer_count: 1,
        };
        Ok((layers, mip(size, level)))
    };
    let (from_layers, size) = layers(from, region.from_part)?;
    let (to_layers, to_size) = layers(to, region.to_part)?;
    let [width, height, depth] = size;
    let [left, top, front, right, bottom, back] =
        region.from.unwrap_or([0, 0, 0, width, height, depth]);
    let extent = [
        right.checked_sub(left),
        bottom.checked_sub(top),
        back.checked_sub(front),
    ];
    let [Some(width), Some(height), Some(depth)] = extent else {
        return Err("a copy of less than nothing".into());
    };
    let fits = |start: [u32; 3], size: [u32; 3]| {
        let ends = start.iter().zip([width, height, depth]).zip(size);
        ends.fold(true, |fits, ((start, extent), size)| {
            fits && u64::from(*start) + u64::from(extent) <= u64::from(size)
        })
    };
    if !fits([left, top, front], size) || !fits(region.at, to_size) {
        return Err("a copy past the end of a texture".into());
    }
    if from.aspects() != to.aspects() {
        return Err("a copy between depth and colour".into());
    }
    let offset = |[x, y, z]: [u32; 3]| vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z: z as i32,
    };
    Ok(vk::ImageCopy2::default()
        .src_subresource(from_layers)
        .src_offset(offset([left, top, front]))
        .dst_subresource(to_layers)
        .dst_offset(offset(region.at))
        .extent(vk::Extent3D {
            width,
            height,
            depth,
        }))
}

/// The pixels that a draw can reach. D3D11 always cuts off at the viewport, whose edges it rounds down (15.7 in the
/// specification), and at the scissor rectangle if the draw has one. Drivers round a viewport's edges in their own way,
/// so it matters for the game's shadow maps, whose viewports start and end between two pixels.
fn reach(viewport: [f32; 6], scissor: Option<[i32; 4]>) -> vk::Rect2D {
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
    let [left, top] = [left.max(0), top.max(0)];
    vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: right.saturating_sub(left).max(0) as u32,
            height: bottom.saturating_sub(top).max(0) as u32,
        },
    }
}
