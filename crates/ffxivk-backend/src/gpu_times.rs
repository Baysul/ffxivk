//! How long the GPU works on each kind of step, to find out what is worth making faster.
//!
//! After each step, the GPU writes down when it was done with everything up to there. So a step gets the time by which it
//! held up the end of the frame, and what runs next to it for free costs nothing.

use crate::{Device, Result, device::lock};
use ash::vk;
use ffxivk_gpu::gpu::Gpu;
use rustc_hash::FxHashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

/// The most steps of one command buffer that are measured. The rest counts as one.
const MOST: u32 = 4096;

/// What steps of one kind took together.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sum {
    pub nanoseconds: u64,
    pub steps: u32,
    pub draws: usize,
}

#[derive(Default)]
struct Shared {
    /// The GPU is done with these.
    idle: Mutex<Vec<vk::QueryPool>>,
    sums: Mutex<FxHashMap<String, Sum>>,
}

/// Off until somebody turns it on, which can also be while the game runs.
#[derive(Default)]
pub struct GpuTimes {
    is_on: AtomicBool,
    shared: Arc<Shared>,
}

impl GpuTimes {
    pub fn turn(&self, is_on: bool) {
        self.is_on.store(is_on, Ordering::Relaxed);
    }

    pub fn is_on(&self) -> bool {
        self.is_on.load(Ordering::Relaxed)
    }

    /// What is known since the last time, the longest first.
    pub fn take(&self) -> Vec<(String, Sum)> {
        let sums = std::mem::take(&mut *lock(&self.shared.sums));
        let mut sums: Vec<_> = sums.into_iter().collect();
        sums.sort_by_key(|(_, sum)| std::cmp::Reverse(sum.nanoseconds));
        sums
    }

    /// Starts to measure what this command buffer does from here on, if it is on.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering.
    pub unsafe fn start(
        &self,
        gpu: &'static Gpu,
        commands: vk::CommandBuffer,
    ) -> Result<Option<Laps>> {
        if !self.is_on() {
            return Ok(None);
        }
        let idle = lock(&self.shared.idle).pop();
        // SAFETY: the info is complete.
        let pool = idle.map_or_else(
            || unsafe {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(MOST);
                gpu.device().create_query_pool(&info, None)
            },
            Ok,
        )?;
        let laps = Laps {
            gpu,
            shared: self.shared.clone(),
            pool,
            steps: Vec::new(),
        };
        // SAFETY: the GPU is done with the pool, and the caller guarantees the command buffer.
        unsafe {
            gpu.device().reset_query_pool(pool, 0, MOST);
            laps.write(commands, 0);
        }
        Ok(Some(laps))
    }
}

/// The measured steps of one command buffer. It counts them when it is dropped.
pub struct Laps {
    gpu: &'static Gpu,
    shared: Arc<Shared>,
    pool: vk::QueryPool,
    /// What each step is, and how many draws it has.
    steps: Vec<(String, usize)>,
}

impl Laps {
    /// # Safety
    /// The command buffer is recording, and nothing wrote this number yet.
    unsafe fn write(&self, commands: vk::CommandBuffer, number: u32) {
        let stages = vk::PipelineStageFlags2::ALL_COMMANDS;
        let device = self.gpu.device();
        // SAFETY: the caller guarantees it.
        unsafe { device.cmd_write_timestamp2(commands, stages, self.pool, number) };
    }

    /// A step is recorded.
    ///
    /// # Safety
    /// This is the command buffer that it started with, outside of rendering.
    pub unsafe fn step(&mut self, commands: vk::CommandBuffer, name: String, draws: usize) {
        let number = self.steps.len() as u32 + 1;
        if number < MOST {
            // SAFETY: the caller guarantees it.
            unsafe { self.write(commands, number) };
            self.steps.push((name, draws));
        }
    }

    /// The command buffer is complete.
    pub fn finish(self, device: &Device) {
        device.discard_later(self);
    }
}

impl Drop for Laps {
    /// The device drops it when the GPU is done with the frame.
    fn drop(&mut self) {
        let mut times = vec![0_u64; self.steps.len() + 1];
        let flags = vk::QueryResultFlags::TYPE_64;
        // SAFETY: the pool has more numbers than that. Without waiting, this fails if the GPU never got there.
        let known = unsafe {
            let device = self.gpu.device();
            device.get_query_pool_results(self.pool, 0, &mut times, flags)
        };
        if known.is_ok() {
            let mut sums = lock(&self.shared.sums);
            for ((name, draws), pair) in self.steps.drain(..).zip(times.windows(2)) {
                let sum = sums.entry(name).or_default();
                sum.nanoseconds += self.gpu.nanoseconds(pair[1].saturating_sub(pair[0]));
                sum.steps += 1;
                sum.draws += draws;
            }
        }
        lock(&self.shared.idle).push(self.pool);
    }
}
