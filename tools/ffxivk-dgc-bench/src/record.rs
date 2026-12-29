//! Ways to get the same draws to the GPU.

use crate::{
    gpu::{Buffer, Gpu, Memory, Stamp},
    scene::{DEPTH, Draw, PUSH_WORDS, Resources, SIZE, STREAMS, STRIDES, Scene, transition},
};
use ash::{TaggedStructure as _, vk};
use ffxivk_gpu::generated_commands::{Draws, Token};
use ffxivk_shaders::Result;
use std::{
    hint::spin_loop,
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    thread::{self, Thread},
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Vulkan calls for every draw, split over this many threads. One thread records without secondary command buffers.
    Calls(usize),
    /// One record in memory for every draw, prepared by the GPU before the render pass.
    Generated,
    /// The same without a separate preparation step.
    GeneratedInline,
}

impl Method {
    pub fn name(self) -> String {
        match self {
            Self::Calls(1) => "calls, 1 thread".to_owned(),
            Self::Calls(threads) => format!("calls, {threads} threads"),
            Self::Generated => "generated".to_owned(),
            Self::GeneratedInline => "generated, not prepared".to_owned(),
        }
    }
}

/// What recording cost the CPU.
#[derive(Debug, Clone, Copy)]
pub struct CpuTime {
    /// From the first draw to finished command buffers.
    pub record: Duration,
    /// The same, added up over all threads.
    pub total: Duration,
}

/// What the GPU spent on the recorded commands.
#[derive(Debug, Clone, Copy)]
pub struct GpuTime {
    pub prepare: Duration,
    pub draw: Duration,
}

/// Everything that one scene's draws need, whichever way they are recorded.
pub struct Frame<'a> {
    pub gpu: &'a Gpu,
    pub resources: &'a Resources,
    pub scene: &'a Scene,
    pub draws: &'a [Draw],
    pub colors: &'a [(vk::Image, vk::ImageView)],
    pub depth: (vk::Image, vk::ImageView),
    /// Width and height of the part that is drawn.
    pub drawn: u32,
}

pub struct Recorder<'a> {
    frame: Frame<'a>,
    pool: vk::CommandPool,
    prepare: vk::CommandBuffer,
    main: vk::CommandBuffer,
    generated: [Generated; 2],
}

/// Draws in a row that share a pipeline.
struct Run {
    first: usize,
    count: usize,
    preprocess: u64,
    preprocess_size: u64,
}

struct Generated {
    layout: vk::IndirectCommandsLayoutEXT,
    explicit: bool,
    runs: Vec<Run>,
    records: Buffer,
    preprocess: Buffer,
}

/// The fixed part of a record. The push data goes in front of it.
#[repr(C)]
#[derive(Clone, Copy)]
struct RecordTail {
    vertices: [[u32; 4]; STREAMS],
    indices: [u32; 4],
    draw: [u32; 5],
    _pad: u32,
}

const _: () = assert!(
    size_of::<vk::BindVertexBufferIndirectCommandEXT>() == 16
        && size_of::<vk::BindIndexBufferIndirectCommandEXT>() == 16
);
const _: () = assert!(size_of::<vk::DrawIndexedIndirectCommand>() == 20);

const fn low_high(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

impl<'a> Recorder<'a> {
    pub fn new(frame: Frame<'a>) -> Result<Self> {
        let gpu = frame.gpu;
        let pool = gpu.command_pool()?;
        Ok(Self {
            pool,
            prepare: gpu.command_buffer(pool, vk::CommandBufferLevel::PRIMARY)?,
            main: gpu.command_buffer(pool, vk::CommandBufferLevel::PRIMARY)?,
            generated: [
                Generated::new(&frame, true)?,
                Generated::new(&frame, false)?,
            ],
            frame,
        })
    }

    pub fn runs(&self) -> usize {
        self.generated[0].runs.len()
    }

    pub fn record_size(&self) -> usize {
        record_size(self.frame.scene)
    }

    /// Records one frame. The last one has to be finished.
    pub fn record(&self, method: Method, workers: &Workers<'_>) -> Result<CpuTime> {
        let Self {
            frame: Frame { gpu, .. },
            pool,
            prepare,
            main,
            ..
        } = self;
        let begin = vk::CommandBufferBeginInfo::default();
        // SAFETY: the last frame has finished, so the pool can be reset, and this thread records both command buffers.
        unsafe {
            gpu.device
                .reset_command_pool(*pool, vk::CommandPoolResetFlags::empty())?;
            if let Method::Calls(threads) = method {
                workers.wake(threads);
            }
            let start = Instant::now();
            gpu.device.begin_command_buffer(*prepare, &begin)?;
            gpu.device.begin_command_buffer(*main, &begin)?;
            gpu.stamp(*prepare, Stamp::Start);
            self.frame.bind_heaps(*main);
            let mut others = Duration::ZERO;
            match method {
                Method::Calls(1) => {
                    self.begin_rendering(vk::RenderingFlags::empty());
                    self.frame.bind_state(*main);
                    self.frame.call(*main, self.frame.draws);
                }
                Method::Calls(threads) => {
                    self.begin_rendering(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS);
                    let (secondaries, time) = workers.record(&self.frame, threads)?;
                    others = time;
                    gpu.device.cmd_execute_commands(*main, &secondaries);
                }
                Method::Generated | Method::GeneratedInline => {
                    self.begin_rendering(vk::RenderingFlags::empty());
                    self.frame.bind_state(*main);
                    let generated = &self.generated[usize::from(method != Method::Generated)];
                    generated.record(&self.frame, *prepare, *main);
                }
            }
            gpu.device.cmd_end_rendering(*main);
            gpu.stamp(*main, Stamp::End);
            gpu.stamp(*prepare, Stamp::Prepared);
            gpu.device.end_command_buffer(*prepare)?;
            gpu.device.end_command_buffer(*main)?;
            let record = start.elapsed();
            Ok(CpuTime {
                record,
                total: record + others,
            })
        }
    }

    /// Runs the recorded frame and waits for it. It can run any number of times.
    pub fn run(&self) -> Result<GpuTime> {
        let gpu = self.frame.gpu;
        gpu.submit(&[self.prepare, self.main])?;
        let [prepare, draw] = gpu.times()?;
        Ok(GpuTime { prepare, draw })
    }

    /// # Safety
    /// The main command buffer is recording, and no render pass has begun.
    unsafe fn begin_rendering(&self, flags: vk::RenderingFlags) {
        let Frame {
            gpu, colors, depth, ..
        } = &self.frame;
        let mut barriers: Vec<_> = colors
            .iter()
            .map(|(image, _)| {
                transition(
                    *image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                )
            })
            .collect();
        let mut depth_barrier = transition(
            depth.0,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
        );
        depth_barrier.subresource_range.aspect_mask = vk::ImageAspectFlags::DEPTH;
        barriers.push(depth_barrier);
        let targets: Vec<_> = colors
            .iter()
            .map(|(_, view)| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(*view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
            })
            .collect();
        let depth = vk::RenderingAttachmentInfo::default()
            .image_view(depth.1)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE);
        // SAFETY: the caller guarantees the state of the command buffer.
        unsafe {
            gpu.device.cmd_pipeline_barrier2(
                self.main,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            gpu.device.cmd_begin_rendering(
                self.main,
                &vk::RenderingInfo::default()
                    .flags(flags)
                    .render_area(AREA)
                    .layer_count(1)
                    .color_attachments(&targets)
                    .depth_attachment(&depth),
            );
        }
    }

    pub fn destroy(&self) {
        let gpu = self.frame.gpu;
        for generated in &self.generated {
            gpu.destroy_buffer(&generated.records);
            gpu.destroy_buffer(&generated.preprocess);
            // SAFETY: the GPU is idle.
            unsafe { gpu.generated.destroy_layout(generated.layout) };
        }
        // SAFETY: the GPU is idle.
        unsafe { gpu.device.destroy_command_pool(self.pool, None) };
    }
}

const AREA: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 0, y: 0 },
    extent: vk::Extent2D {
        width: SIZE,
        height: SIZE,
    },
};

impl Frame<'_> {
    /// # Safety
    /// The command buffer is a primary one and recording.
    unsafe fn bind_heaps(&self, commands: vk::CommandBuffer) {
        let [samplers, resources] = &self.resources.heaps;
        // SAFETY: the caller guarantees the state of the command buffer.
        unsafe { self.gpu.heaps.cmd_bind_heaps(commands, samplers, resources) };
    }

    /// Sets what secondary command buffers do not inherit.
    ///
    /// # Safety
    /// The command buffer is recording inside the render pass.
    unsafe fn bind_state(&self, commands: vk::CommandBuffer) {
        let scissor = vk::Rect2D {
            offset: AREA.offset,
            extent: vk::Extent2D {
                width: self.drawn,
                height: self.drawn,
            },
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: SIZE as f32,
            height: SIZE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        // SAFETY: the caller guarantees the state of the command buffer.
        unsafe {
            self.gpu.device.cmd_set_viewport(commands, 0, &[viewport]);
            self.gpu.device.cmd_set_scissor(commands, 0, &[scissor]);
        }
    }

    /// Records the draws with one group of Vulkan calls each.
    ///
    /// # Safety
    /// As for [`Self::bind_state`], which has been called.
    unsafe fn call(&self, commands: vk::CommandBuffer, draws: &[Draw]) {
        let Self {
            gpu,
            resources,
            scene,
            ..
        } = self;
        let buffers = [resources.vertices.handle; STREAMS];
        let size = resources.vertices.size as u64;
        let mut data = [0; PUSH_WORDS];
        let mut bound = u32::MAX;
        for draw in draws {
            let words = resources.push_data(scene, draw, &mut data);
            let offsets = draw.vertex_offsets();
            // SAFETY: the caller guarantees the state, and the offsets are inside the buffers.
            unsafe {
                if draw.pipeline != bound {
                    bound = draw.pipeline;
                    gpu.device.cmd_bind_pipeline(
                        commands,
                        vk::PipelineBindPoint::GRAPHICS,
                        scene.pipelines[bound as usize].handle,
                    );
                }
                gpu.heaps.cmd_push_data(commands, 0, &data[..words]);
                gpu.device.cmd_bind_vertex_buffers2(
                    commands,
                    0,
                    &buffers,
                    &offsets,
                    Some(&offsets.map(|offset| size - offset)),
                    Some(&STRIDES),
                );
                gpu.device.cmd_bind_index_buffer(
                    commands,
                    resources.indices.handle,
                    draw.index_offset(),
                    vk::IndexType::UINT16,
                );
                gpu.device.cmd_draw_indexed(
                    commands,
                    draw.index_count,
                    draw.instance_count,
                    0,
                    0,
                    0,
                );
            }
        }
    }
}

fn record_size(scene: &Scene) -> usize {
    scene.push_words * 4 + size_of::<RecordTail>()
}

impl Generated {
    fn new(frame: &Frame<'_>, explicit: bool) -> Result<Self> {
        let Frame {
            gpu, scene, draws, ..
        } = frame;
        let push = scene.push_words as u32 * 4;
        let tokens = [
            (Token::PushData { size: push }, 0),
            (Token::VertexBuffer { binding: 0 }, push),
            (Token::VertexBuffer { binding: 1 }, push + 16),
            (Token::IndexBuffer, push + 32),
            (Token::DrawIndexed, push + 48),
        ];
        // SAFETY: the pipelines have both bindings, and the offsets are those of a record.
        let layout = unsafe {
            gpu.generated
                .create_layout(&tokens, record_size(scene) as u32, explicit)
        }?;

        let mut runs: Vec<Run> = Vec::new();
        let (mut size, mut allowed) = (0, !0);
        for group in draws.chunk_by(|a, b| a.pipeline == b.pipeline) {
            let pipeline = scene.pipelines[group[0].pipeline as usize].handle;
            // SAFETY: the layout is new, and the scene keeps its pipelines.
            let needs = unsafe {
                gpu.generated
                    .preprocess_memory(layout, pipeline, group.len() as u32)
            };
            let first = runs.last().map_or(0, |run| run.first + run.count);
            let preprocess = u64::next_multiple_of(size, needs.alignment);
            runs.push(Run {
                first,
                count: group.len(),
                preprocess,
                preprocess_size: needs.size,
            });
            size = preprocess + needs.size;
            allowed &= needs.memory_type_bits;
        }
        Ok(Self {
            layout,
            explicit,
            runs,
            records: gpu.buffer(
                draws.len() * record_size(scene),
                vk::BufferUsageFlags2KHR::INDIRECT_BUFFER,
                Memory::Upload,
                !0,
            )?,
            preprocess: gpu.buffer(
                size.max(4) as usize,
                vk::BufferUsageFlags2KHR::PREPROCESS_BUFFER_EXT
                    | vk::BufferUsageFlags2KHR::INDIRECT_BUFFER,
                Memory::Device,
                allowed,
            )?,
        })
    }

    /// Writes every draw's record, then one call for each run of draws with the same pipeline.
    ///
    /// # Safety
    /// `prepare` is recording outside a render pass and `main` inside one with [`Frame::bind_state`] called. The last
    /// frame has finished.
    unsafe fn record(
        &self,
        frame: &Frame<'_>,
        prepare: vk::CommandBuffer,
        main: vk::CommandBuffer,
    ) {
        let Frame {
            gpu,
            resources,
            scene,
            draws,
            ..
        } = frame;
        let push = scene.push_words * 4;
        let stride = record_size(scene);
        let mut data = [0; PUSH_WORDS];
        for (index, draw) in draws.iter().enumerate() {
            resources.push_data(scene, draw, &mut data);
            let [first, second] = draw.vertex_offsets();
            let stream = |offset: u64, stride: u64| {
                let [low, high] = low_high(resources.vertices.address + offset);
                let size = resources.vertices.size as u64 - offset;
                [low, high, size as u32, stride as u32]
            };
            let [low, high] = low_high(resources.indices.address + draw.index_offset());
            let tail = RecordTail {
                vertices: [stream(first, STRIDES[0]), stream(second, STRIDES[1])],
                indices: [
                    low,
                    high,
                    (resources.indices.size as u64 - draw.index_offset()) as u32,
                    vk::IndexType::UINT16.as_raw() as u32,
                ],
                draw: [draw.index_count, draw.instance_count, 0, 0, 0],
                _pad: 0,
            };
            // SAFETY: the buffer has a record for each draw, and the GPU is not reading it.
            unsafe {
                let record = self.records.mapped.add(index * stride);
                record.copy_from_nonoverlapping(data.as_ptr().cast(), push);
                record
                    .add(push)
                    .copy_from_nonoverlapping((&raw const tail).cast(), size_of::<RecordTail>());
            }
        }
        for run in &self.runs {
            let pipeline = scene.pipelines[draws[run.first].pipeline as usize].handle;
            let draws = Draws {
                layout: self.layout,
                pipeline,
                draws: run.count as u32,
                records: self.records.address + (run.first * stride) as u64,
                records_size: (run.count * stride) as u64,
                preprocess: self.preprocess.address + run.preprocess,
                preprocess_size: run.preprocess_size,
            };
            // SAFETY: the caller guarantees the state of both command buffers.
            unsafe {
                gpu.device
                    .cmd_bind_pipeline(main, vk::PipelineBindPoint::GRAPHICS, pipeline);
                if self.explicit {
                    gpu.generated.cmd_preprocess(prepare, &draws, main);
                }
                gpu.generated.cmd_execute(main, &draws, self.explicit);
            }
        }
        if self.explicit {
            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMMAND_PREPROCESS_EXT)
                .src_access_mask(vk::AccessFlags2::COMMAND_PREPROCESS_WRITE_EXT)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ);
            // SAFETY: as above.
            unsafe {
                gpu.device.cmd_pipeline_barrier2(
                    prepare,
                    &vk::DependencyInfo::default().memory_barriers(&[barrier]),
                );
            }
        }
    }
}

/// Threads that record a share of the draws each. They sleep until [`Self::wake`] and then spin, like the workers of a
/// game that is in the middle of a frame.
pub struct Workers<'a> {
    shared: &'a Shared,
    threads: Vec<Thread>,
}

pub struct Shared {
    /// By worker. Worker 0 is the calling thread.
    slots: Vec<WorkerSlot>,
    ready: AtomicU32,
    /// Counts frames; a change starts the workers that are awake.
    go: AtomicU32,
    left: AtomicU32,
    /// The [`Frame`] to record while `left` is not zero.
    frame: AtomicUsize,
    share_of: AtomicUsize,
    stop: AtomicBool,
}

struct WorkerSlot {
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    awake: AtomicBool,
    nanoseconds: AtomicU64,
}

impl Shared {
    pub fn new(gpu: &Gpu, threads: usize) -> Result<Self> {
        let slots = (0..threads)
            .map(|_| {
                let pool = gpu.command_pool()?;
                Ok(WorkerSlot {
                    pool,
                    commands: gpu.command_buffer(pool, vk::CommandBufferLevel::SECONDARY)?,
                    awake: AtomicBool::new(false),
                    nanoseconds: AtomicU64::new(0),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            slots,
            ready: AtomicU32::new(0),
            go: AtomicU32::new(0),
            left: AtomicU32::new(0),
            frame: AtomicUsize::new(0),
            share_of: AtomicUsize::new(1),
            stop: AtomicBool::new(false),
        })
    }

    pub fn destroy(&self, gpu: &Gpu) {
        for slot in &self.slots {
            // SAFETY: the GPU is idle and the workers have stopped.
            unsafe { gpu.device.destroy_command_pool(slot.pool, None) };
        }
    }

    fn work(&self, index: usize) {
        let slot = &self.slots[index];
        loop {
            while !slot.awake.swap(false, Ordering::Acquire) {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                thread::park();
            }
            let last = self.go.load(Ordering::Acquire);
            self.ready.fetch_add(1, Ordering::AcqRel);
            while self.go.load(Ordering::Acquire) == last {
                spin_loop();
            }
            // SAFETY: `Workers::record` keeps the frame alive until `left` is zero.
            let frame = unsafe { &*(self.frame.load(Ordering::Acquire) as *const Frame<'_>) };
            self.record_share(frame, index);
            self.left.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn record_share(&self, frame: &Frame<'_>, index: usize) {
        let start = Instant::now();
        let shares = self.share_of.load(Ordering::Acquire);
        let slot = &self.slots[index];
        let share = |index: usize| index * frame.draws.len() / shares;
        let [samplers, resources] = &frame.resources.heaps;
        let mut heaps = vk::CommandBufferInheritanceDescriptorHeapInfoEXT::default()
            .sampler_heap_bind_info(samplers)
            .resource_heap_bind_info(resources);
        let mut rendering = vk::CommandBufferInheritanceRenderingInfo::default()
            .color_attachment_formats(&frame.scene.targets)
            .depth_attachment_format(DEPTH)
            .rasterization_samples(vk::SampleCountFlagBits::TYPE_1);
        let inheritance = vk::CommandBufferInheritanceInfo::default()
            .push(&mut rendering)
            .push(&mut heaps);
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE)
            .inheritance_info(&inheritance);
        // SAFETY: each worker has a pool of its own, whose last frame has finished.
        let result: ash::VkResult<()> = unsafe {
            let device = &frame.gpu.device;
            (|| {
                device.reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())?;
                device.begin_command_buffer(slot.commands, &begin)?;
                frame.bind_state(slot.commands);
                frame.call(slot.commands, &frame.draws[share(index)..share(index + 1)]);
                device.end_command_buffer(slot.commands)
            })()
        };
        result.expect("a secondary command buffer could not be recorded");
        slot.nanoseconds
            .store(start.elapsed().as_nanos() as u64, Ordering::Release);
    }
}

impl<'a> Workers<'a> {
    pub fn start<'scope>(scope: &'scope thread::Scope<'scope, '_>, shared: &'a Shared) -> Self
    where
        'a: 'scope,
    {
        shared.stop.store(false, Ordering::Release);
        Self {
            shared,
            threads: (1..shared.slots.len())
                .map(|index| scope.spawn(move || shared.work(index)).thread().clone())
                .collect(),
        }
    }

    /// Waits until the workers for `threads` threads are awake.
    fn wake(&self, threads: usize) {
        self.shared.ready.store(0, Ordering::Release);
        for index in 1..threads {
            self.shared.slots[index]
                .awake
                .store(true, Ordering::Release);
            self.threads[index - 1].unpark();
        }
        while self.shared.ready.load(Ordering::Acquire) as usize != threads - 1 {
            spin_loop();
        }
    }

    /// Records the frame's draws in as many secondary command buffers. Also returns the time that the other threads
    /// spent.
    fn record(
        &self,
        frame: &Frame<'_>,
        threads: usize,
    ) -> Result<(Vec<vk::CommandBuffer>, Duration)> {
        let shared = self.shared;
        shared.share_of.store(threads, Ordering::Release);
        shared.frame.store(
            std::ptr::from_ref(frame).expose_provenance(),
            Ordering::Release,
        );
        shared.left.store(threads as u32 - 1, Ordering::Release);
        shared.go.fetch_add(1, Ordering::AcqRel);
        shared.record_share(frame, 0);
        while shared.left.load(Ordering::Acquire) != 0 {
            spin_loop();
        }
        let used = &shared.slots[..threads];
        let others = used[1..]
            .iter()
            .map(|slot| slot.nanoseconds.load(Ordering::Acquire))
            .sum();
        Ok((
            used.iter().map(|slot| slot.commands).collect(),
            Duration::from_nanos(others),
        ))
    }
}

impl Drop for Workers<'_> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for thread in &self.threads {
            thread.unpark();
        }
    }
}
