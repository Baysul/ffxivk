//! Gives finished parts of frames to the GPU, and knows how far it is.
//!
//! Large frames come in several parts. Each is recorded by one of a few threads while the next one is built.

use crate::{
    log,
    times::{Part, Times},
};
use ash::{TaggedStructure as _, vk};
use ffxivk_backend::{Device, Frame, Result, record::Recorder};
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

pub struct Submitter {
    device: &'static Device,
    /// Counts what the GPU has finished, by the number that [`Self::submit`] returns.
    timeline: vk::Semaphore,
    finished: u64,
    jobs: Sender<Job>,
    /// The parts since the last submission, in order.
    recording: Vec<Recording>,
    /// What the GPU is working on, in order.
    busy: VecDeque<(u64, Vec<Commands>)>,
    idle: Vec<Commands>,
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

    /// Records what goes in front of the frame and what comes at its end. Returns its number, too.
    ///
    /// # Safety
    /// As for [`Self::submit`].
    unsafe fn record_ends(
        &mut self,
        frame: &Frame,
        last: impl FnOnce(vk::CommandBuffer) -> Result<()>,
    ) -> Result<(u64, Commands, Commands)> {
        let (first, end) = (self.commands()?, self.commands()?);
        let device = self.device;
        let mut number = 0;
        // SAFETY: nobody else has the command buffers, and the caller guarantees what goes into them.
        unsafe {
            first.record(device, |commands| {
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
        // SAFETY: the caller guarantees it.
        let ends = unsafe { self.record_ends(frame, last) };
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
        // SAFETY: everything is recorded, and the semaphores are alive.
        unsafe {
            gpu.device()
                .queue_submit2(*gpu.queue(), &submit, vk::Fence::null())
        }?;
        self.times.add(Part::Submit, start);
        self.busy.push_back((number, all));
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
        while let Some((_, commands)) = self.busy.pop_front_if(|(busy, _)| *busy <= self.finished) {
            self.idle.extend(commands);
        }
        // SAFETY: the GPU just said that it is done.
        unsafe { self.device.finished(self.finished) };
        Ok(true)
    }
}
