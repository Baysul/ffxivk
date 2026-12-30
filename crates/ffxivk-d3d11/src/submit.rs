//! Gives finished parts of frames to the GPU, and knows how far it is.
//!
//! Large frames come in several parts. Each is recorded by one of a few threads while the next one is built.

use crate::{
    log,
    overlay::numbers,
    times::{Part, Times},
};
use ash::{TaggedStructure as _, vk};
use ffxivk_backend::{Device, Frame, Result, record::Recorder};
use ffxivk_gpu::gpu::Gpu;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        mpsc::{Receiver, Sender, channel},
    },
    thread,
    time::Instant,
};

/// Threads that record. The render thread does a part of it, too.
const THREADS: usize = 3;

/// The memory of one command buffer.
struct Commands {
    pool: vk::CommandPool,
    buffer: vk::CommandBuffer,
}

impl Commands {
    /// # Safety
    /// The GPU is done with it, and `record` records valid commands.
    unsafe fn record(
        &self,
        device: &Device,
        record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
    ) -> Result<()> {
        let device = device.gpu.device();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the caller guarantees it.
        unsafe {
            device.begin_command_buffer(self.buffer, &begin)?;
            let recorded = record(self.buffer);
            // What comes after it still needs the buffer to be complete.
            device.end_command_buffer(self.buffer)?;
            recorded
        }
    }

    /// Records a part of a frame. What fails is left out.
    ///
    /// # Safety
    /// The GPU is done with it, and what the frame uses stays until the GPU is done.
    unsafe fn record_frame(&self, device: &Device, frame: &Frame) -> Result<()> {
        // SAFETY: the caller guarantees it.
        unsafe { self.record(device, |commands| record_steps(device, frame, commands)) }
    }
}

/// # Safety
/// The command buffer is recording, and what the frame uses stays until the GPU is done.
unsafe fn record_steps(device: &Device, frame: &Frame, commands: vk::CommandBuffer) -> Result<()> {
    let recorder = Recorder {
        device,
        frame,
        commands,
    };
    // SAFETY: the caller guarantees it.
    if let Err(error) = unsafe { recorder.steps(0..frame.steps.len(), 0..usize::MAX) } {
        log::once(format_args!("some draws are left out: {error}"));
    }
    Ok(())
}

/// A part of a frame that a thread records.
struct Job {
    frame: Frame,
    commands: vk::CommandBuffer,
    done: Arc<OnceLock<std::result::Result<(), String>>>,
}

/// A part of a frame that is being recorded, or was.
struct Recording {
    commands: Commands,
    done: Arc<OnceLock<std::result::Result<(), String>>>,
}

fn work(device: &'static Device, jobs: &Mutex<Receiver<Job>>) {
    loop {
        let job = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(job) = job else { return };
        let commands = Commands {
            pool: vk::CommandPool::null(),
            buffer: job.commands,
        };
        // SAFETY: the one who made the job guarantees it, and nobody else has the command buffer.
        let recorded = unsafe { commands.record_frame(device, &job.frame) };
        device.recycle(job.frame);
        // Nobody else sets it.
        _ = job.done.set(recorded.map_err(|error| error.to_string()));
    }
}

/// How long the GPU works on each submission, while somebody looks at the display. The whole measurement of
/// [`GpuTimes`](ffxivk_backend::gpu_times::GpuTimes) would be too much for that.
struct Spans {
    pool: vk::QueryPool,
    /// The first of the two queries of each span that nobody uses.
    idle: Vec<u32>,
}

impl Spans {
    /// More submissions than are ever under way.
    const MOST: u32 = 64;

    fn new(gpu: &Gpu) -> Result<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2 * Self::MOST);
        // SAFETY: the info is complete.
        let pool = unsafe { gpu.device().create_query_pool(&info, None) }?;
        Ok(Self {
            pool,
            idle: (0..Self::MOST).map(|number| 2 * number).collect(),
        })
    }

    /// Two queries that can be written.
    fn take(&mut self, gpu: &Gpu) -> Option<u32> {
        let first = self.idle.pop()?;
        // SAFETY: the GPU is done with them.
        unsafe { gpu.device().reset_query_pool(self.pool, first, 2) };
        Some(first)
    }

    /// The GPU is done with everything that wrote these.
    fn give_back(&mut self, gpu: &Gpu, first: u32) {
        let mut times = [0_u64; 2];
        // SAFETY: both queries are in the pool. Without waiting, this fails if the GPU never got there.
        let known = unsafe {
            let flags = vk::QueryResultFlags::TYPE_64;
            gpu.device()
                .get_query_pool_results(self.pool, first, &mut times, flags)
        };
        if known.is_ok() {
            numbers::gpu(gpu.nanoseconds(times[1].saturating_sub(times[0])));
        }
        self.idle.push(first);
    }
}

/// Parts of a frame that the GPU got together.
struct Submitted {
    number: u64,
    commands: Vec<Commands>,
    /// The first query of its [`Spans`].
    span: Option<u32>,
}

pub struct Submitter {
    device: &'static Device,
    /// Counts what the GPU has finished, by the number that [`Self::submit`] returns.
    timeline: vk::Semaphore,
    finished: u64,
    jobs: Sender<Job>,
    /// The parts since the last submission, in order.
    recording: Vec<Recording>,
    /// What the GPU is working on, in order.
    busy: VecDeque<Submitted>,
    idle: Vec<Commands>,
    spans: Spans,
    pub times: Times,
}

impl Submitter {
    pub fn new(device: &'static Device) -> Result<Self> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push(&mut kind);
        // SAFETY: the info is complete.
        let timeline = unsafe { device.gpu.device().create_semaphore(&info, None) }?;
        let (jobs, received) = channel();
        let received = Arc::new(Mutex::new(received));
        for number in 0..THREADS {
            let received = received.clone();
            thread::Builder::new()
                .name(format!("ffxivk-record-{number}"))
                .spawn(move || work(device, &received))?;
        }
        Ok(Self {
            device,
            timeline,
            finished: 0,
            jobs,
            recording: Vec::new(),
            busy: VecDeque::new(),
            idle: Vec::new(),
            spans: Spans::new(device.gpu)?,
            times: Times::new(device),
        })
    }

    pub const fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    fn commands(&mut self) -> Result<Commands> {
        let device = self.device.gpu.device();
        // SAFETY: the GPU is done with the idle ones, and nobody else has them.
        unsafe {
            if let Some(commands) = self.idle.pop() {
                device.reset_command_pool(commands.pool, vk::CommandPoolResetFlags::empty())?;
                return Ok(commands);
            }
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(ffxivk_gpu::gpu::QUEUE_FAMILY);
            let pool = device.create_command_pool(&info, None)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let buffers = device.allocate_command_buffers(&info);
            let buffers = buffers.inspect_err(|_| device.destroy_command_pool(pool, None))?;
            Ok(Commands {
                pool,
                buffer: buffers[0],
            })
        }
    }

    /// Lets a thread record this part of the frame, which comes after those before it.
    ///
    /// # Safety
    /// What the frame uses stays until the GPU is done with what is submitted next.
    pub unsafe fn record(&mut self, frame: Frame) -> Result<()> {
        let commands = self.commands()?;
        let done = Arc::default();
        let job = Job {
            frame,
            commands: commands.buffer,
            done: Arc::clone(&done),
        };
        if self.jobs.send(job).is_err() {
            self.idle.push(commands);
            return Err("the threads that record are gone".into());
        }
        self.recording.push(Recording { commands, done });
        Ok(())
    }

    /// Records commands that wait for everything before them, and that everything after them waits for.
    ///
    /// # Safety
    /// `record` records valid commands, and what they use stays until the GPU is done with what is submitted next.
    pub unsafe fn record_now(
        &mut self,
        record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
    ) -> Result<()> {
        let commands = self.commands()?;
        let gpu = self.device.gpu;
        // SAFETY: the caller guarantees it.
        let recorded = unsafe {
            commands.record(self.device, |commands| {
                gpu.full_barrier(commands);
                let laps = self.device.gpu_times.start(gpu, commands)?;
                let recorded = record(commands);
                gpu.full_barrier(commands);
                if let Some(mut laps) = laps {
                    laps.step(commands, "commands of somebody else".into(), 0);
                    laps.finish(self.device);
                }
                recorded
            })
        };
        if recorded.is_err() {
            // Half of the commands could be worse than none.
            self.idle.push(commands);
            return recorded;
        }
        self.recording.push(Recording {
            commands,
            done: Arc::new(OnceLock::from(Ok(()))),
        });
        Ok(())
    }

    /// Records what goes in front of the frame and what comes at its end. Returns its number, too. `span` is the first of the
    /// queries that say how long all of it takes.
    ///
    /// # Safety
    /// As for [`Self::submit`].
    unsafe fn record_ends(
        &mut self,
        frame: &Frame,
        span: Option<u32>,
        last: impl FnOnce(vk::CommandBuffer) -> Result<()>,
    ) -> Result<(u64, Commands, Commands)> {
        let (first, end) = (self.commands()?, self.commands()?);
        let device = self.device;
        let pool = self.spans.pool;
        let write = |commands, query: Option<u32>| {
            if let Some(query) = query {
                let stages = vk::PipelineStageFlags2::ALL_COMMANDS;
                // SAFETY: the query was reset, and only this writes it.
                unsafe {
                    device
                        .gpu
                        .device()
                        .cmd_write_timestamp2(commands, stages, pool, query);
                };
            }
        };
        let mut number = 0;
        // SAFETY: nobody else has the command buffers, and the caller guarantees what goes into them.
        unsafe {
            first.record(device, |commands| {
                write(commands, span);
                number = device.end_frame(commands);
                Ok(())
            })?;
            end.record(device, |commands| {
                record_steps(device, frame, commands)?;
                last(commands)?;
                // The CPU reads textures that were copied for it.
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                let info = vk::DependencyInfo::default().memory_barriers(&barrier);
                device.gpu.device().cmd_pipeline_barrier2(commands, &info);
                write(commands, span.map(|first| first + 1));
                Ok(())
            })?;
        }
        Ok((number, first, end))
    }

    /// Submits new resources, then the parts of the frame that are still missing, and then what `last` records. Returns a
    /// number to wait for.
    ///
    /// # Safety
    /// What the frame uses stays until the GPU is done. `last` records valid commands.
    pub unsafe fn submit(
        &mut self,
        frame: &Frame,
        last: impl FnOnce(vk::CommandBuffer) -> Result<()>,
        waits: &[vk::SemaphoreSubmitInfo<'_>],
        signals: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<u64> {
        let start = Instant::now();
        let span = if numbers::is_wanted() {
            self.spans.take(self.device.gpu)
        } else {
            None
        };
        // SAFETY: the caller guarantees it.
        let ends = unsafe { self.record_ends(frame, span, last) };
        // Whatever went wrong, the threads have to be done before anybody else uses what they use.
        let middle = std::mem::take(&mut self.recording);
        let done: Vec<_> = middle.iter().map(|part| part.done.wait().clone()).collect();
        let (number, first, end) = ends?;
        done.into_iter().collect::<std::result::Result<(), _>>()?;
        let mut all = vec![first];
        all.extend(middle.into_iter().map(|part| part.commands));
        all.push(end);
        self.times.add(Part::Record, start);

        let start = Instant::now();
        let info = |commands: &Commands| {
            vk::CommandBufferSubmitInfo::default().command_buffer(commands.buffer)
        };
        let buffers: Vec<_> = all.iter().map(info).collect();
        let mut signals = signals.to_vec();
        signals.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline)
                .value(number)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(waits)
            .command_buffer_infos(&buffers)
            .signal_semaphore_infos(&signals)];
        let gpu = self.device.gpu;
        let requested = Instant::now();
        let queue = gpu.queue();
        let acquired = Instant::now();
        // SAFETY: everything is recorded, and the semaphores are alive.
        unsafe {
            gpu.device()
                .queue_submit2(*queue, &submit, vk::Fence::null())
        }?;
        let done = Instant::now();
        drop(queue);
        self.times.submitted(start, requested, acquired, done);
        self.busy.push_back(Submitted {
            number,
            commands: all,
            span,
        });
        Ok(number)
    }

    /// Waits until the GPU is done with this number and all before it. Returns whether it is, which can only be `false` if
    /// `timeout` is not the longest one, in nanoseconds.
    pub fn wait(&mut self, number: u64, timeout: u64) -> Result<bool> {
        if number <= self.finished {
            return Ok(true);
        }
        let semaphores = [self.timeline];
        let values = [number];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let device = self.device.gpu.device();
        let start = Instant::now();
        // SAFETY: the semaphore is alive.
        let waited = unsafe { device.wait_semaphores(&info, timeout) };
        self.times.add(Part::Wait, start);
        match waited {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => return Ok(false),
            Err(error) => return Err(error.into()),
        }
        // SAFETY: as above.
        self.finished = unsafe { device.get_semaphore_counter_value(self.timeline) }?;
        while let Some(done) = self.busy.pop_front_if(|busy| busy.number <= self.finished) {
            self.idle.extend(done.commands);
            if let Some(span) = done.span {
                self.spans.give_back(self.device.gpu, span);
            }
        }
        // SAFETY: the GPU just said that it is done.
        unsafe { self.device.finished(self.finished) };
        Ok(true)
    }
}
