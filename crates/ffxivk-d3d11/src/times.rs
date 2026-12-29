//! Where the time goes. With `FFXIVK_TIMES=1`, the log gets a line about the render thread every few seconds. With
//! `FFXIVK_TIMES=gpu`, it also gets the steps that the GPU spends the most time on.

use crate::log;
use ffxivk_backend::Device;
use std::time::{Duration, Instant};

/// What the render thread does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Turns the engine's queue into steps.
    Build,
    /// Turns the steps into commands for the GPU.
    Record,
    /// Gives them to the driver.
    Submit,
    /// Waits for the GPU, or for an image of the window.
    Wait,
}

const NAMES: [&str; 4] = ["build", "record", "submit", "wait"];
const EVERY: Duration = Duration::from_secs(5);
/// How many kinds of steps the log gets.
const MOST_STEPS: usize = 60;

pub struct Times {
    device: &'static Device,
    is_on: bool,
    since: Instant,
    frames: u32,
    parts: [Duration; NAMES.len()],
}

impl Times {
    pub fn new(device: &'static Device) -> Self {
        let wanted = std::env::var_os("FFXIVK_TIMES");
        if wanted.as_ref().is_some_and(|wanted| wanted == "gpu") {
            device.gpu_times.turn_on();
        }
        Self {
            device,
            is_on: wanted.is_some(),
            since: Instant::now(),
            frames: 0,
            parts: [Duration::ZERO; _],
        }
    }

    pub fn add(&mut self, part: Part, since: Instant) {
        self.parts[part as usize] += since.elapsed();
    }

    /// A frame is over.
    pub fn frame(&mut self) {
        self.frames += 1;
        let elapsed = self.since.elapsed();
        if elapsed < EVERY {
            return;
        }
        if self.is_on {
            let frames = f64::from(self.frames);
            let per_frame = |time: Duration| time.as_secs_f64() * 1000.0 / frames;
            let parts = NAMES.iter().zip(self.parts);
            let parts = parts.map(|(name, time)| format!("{name} {:.3}", per_frame(time)));
            let [buffers, textures, cpu] = self.device.memory().map(|bytes| bytes >> 20);
            log::write(format_args!(
                "{} frames, in ms for each: {}, all {:.3}; MB of buffers {buffers}, textures {textures}, CPU {cpu}",
                self.frames,
                parts.collect::<Vec<_>>().join(", "),
                per_frame(elapsed)
            ));
            let steps = self.device.gpu_times.take();
            if !steps.is_empty() {
                let all = steps.iter().map(|(_, sum)| sum.nanoseconds).sum::<u64>();
                let per_frame = |nanoseconds: u64| nanoseconds as f64 / 1e6 / frames;
                log::write(format_args!("GPU: {:.3} ms for each", per_frame(all)));
                for (name, sum) in steps.iter().take(MOST_STEPS) {
                    log::write(format_args!(
                        "GPU: {:.3} ms, {:.1} steps, {:.1} draws: {name}",
                        per_frame(sum.nanoseconds),
                        f64::from(sum.steps) / frames,
                        sum.draws as f64 / frames,
                    ));
                }
            }
        }
        self.since = Instant::now();
        self.frames = 0;
        self.parts = [Duration::ZERO; _];
    }
}
