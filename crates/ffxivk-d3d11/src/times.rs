//! Where the time goes. The log gets a line about the render thread every few seconds, unless `FFXIVK_TIMES=0` is set. With
//! `FFXIVK_TIMES=gpu`, it gets one every second, and the steps that the GPU spends the most time on. Both can also change while
//! the game runs, see [`control`](crate::control).
//!
//! An average hides what makes a game feel rough, so there is also the 1 % low: the rate of the slowest 1 % of the frames. While
//! somebody measures, the log has the time of each frame, so that they can work it out for longer than a line.

use crate::{control, log, overlay::numbers, screen::seen};
use ffxivk_backend::{Device, device::FRAMES, pipelines::take_waits};
use std::time::{Duration, Instant};
use windows::Win32::System::Threading::GetCurrentThreadId;

/// What the render thread does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Turns the engine's queue into steps.
    Build,
    /// Turns the steps into commands for the GPU.
    Record,
    /// Gives them to the driver.
    Submit,
    /// Waits for the GPU.
    Wait,
    /// Waits for an image of the window.
    Image,
}

const NAMES: [&str; 5] = ["build", "record", "submit", "wait", "image"];
const EVERY: Duration = Duration::from_secs(5);
/// A scene can change a lot in five seconds.
const EVERY_WHEN_WATCHED: Duration = Duration::from_secs(1);
/// How many kinds of steps the log gets.
const MOST_STEPS: usize = 60;
/// Keep just the slowest individual submission per interval, even if it was in a shorter frame.
const SLOW_SUBMIT: Duration = Duration::from_millis(20);

struct SlowSubmit {
    start: Instant,
    requested: Instant,
    acquired: Instant,
    done: Instant,
    thread: u32,
}

/// How many frames after a change do not count. The GPU times of a frame are only known when the GPU is done with it, so until
/// then, those of frames from before the change arrive.
const SETTLING: u32 = FRAMES + 1;

fn has_steps_from_start() -> bool {
    std::env::var_os("FFXIVK_TIMES").is_some_and(|wanted| wanted == "gpu")
}

pub struct Times {
    device: &'static Device,
    is_on: bool,
    /// Whether somebody measures now.
    is_watched: bool,
    /// How many of the next frames do not count.
    settling: u32,
    since: Instant,
    parts: Parts,
    /// The end of the last frame, and what the one after it did so far.
    last: Instant,
    current: Parts,
    /// How long each frame took.
    frames: Vec<Duration>,
    longest: (Duration, Parts),
    slow_submit: Option<SlowSubmit>,
}

type Parts = [Duration; NAMES.len()];

impl Times {
    pub fn new(device: &'static Device) -> Self {
        device.gpu_times.turn(has_steps_from_start());
        Self {
            device,
            is_on: std::env::var_os("FFXIVK_TIMES").is_none_or(|wanted| wanted != "0"),
            is_watched: false,
            settling: 0,
            since: Instant::now(),
            parts: Parts::default(),
            last: Instant::now(),
            current: Parts::default(),
            frames: Vec::new(),
            longest: Default::default(),
            slow_submit: None,
        }
    }

    pub fn add(&mut self, part: Part, since: Instant) {
        self.current[part as usize] += since.elapsed();
    }

    /// Presentation takes the same queue. A long wait for it and a slow driver call need different fixes.
    pub fn submitted(
        &mut self,
        start: Instant,
        requested: Instant,
        acquired: Instant,
        done: Instant,
    ) {
        let took = done - start;
        self.current[Part::Submit as usize] += took;
        if took >= SLOW_SUBMIT
            && self
                .slow_submit
                .as_ref()
                .is_none_or(|s| took > s.done - s.start)
        {
            self.slow_submit = Some(SlowSubmit {
                start,
                requested,
                acquired,
                done,
                // SAFETY: the calling thread is alive.
                thread: unsafe { GetCurrentThreadId() },
            });
        }
    }

    /// A frame is over.
    pub fn frame(&mut self) {
        let took = self.last.elapsed();
        self.last = Instant::now();
        let current = std::mem::take(&mut self.current);
        let busy = [Part::Build, Part::Record, Part::Submit].map(|part| current[part as usize]);
        numbers::frame(took, busy.iter().sum());
        if let Some(wanted) = control::next() {
            wanted.choose_engine();
            wanted.choose_pacing();
            let has_steps = wanted.has_gpu_times || has_steps_from_start();
            self.device.gpu_times.turn(has_steps);
            self.is_watched = wanted.is_watched;
            self.settling = SETTLING;
            return;
        }
        if self.settling > 0 {
            self.settling -= 1;
            if self.settling == 0 {
                self.device.gpu_times.take();
                self.device.take_moved();
                take_waits();
                self.restart();
            }
            return;
        }
        for (all, part) in self.parts.iter_mut().zip(current) {
            *all += part;
        }
        self.frames.push(took);
        if took > self.longest.0 {
            self.longest = (took, current);
        }
        let elapsed = self.since.elapsed();
        let every = if self.is_watched || self.device.gpu_times.is_on() {
            EVERY_WHEN_WATCHED
        } else {
            EVERY
        };
        if elapsed < every {
            return;
        }
        if self.is_on || self.is_watched {
            let milliseconds = |time: Duration| time.as_secs_f64() * 1000.0;
            let list = |parts: Parts| {
                let parts = NAMES.iter().zip(parts);
                let parts = parts.map(|(name, time)| format!("{name} {:.3}", milliseconds(time)));
                parts.collect::<Vec<_>>().join(", ")
            };
            let count = self.frames.len() as u32;
            let frames = f64::from(count);
            let [buffers, textures, cpu] = self.device.memory().map(|bytes| bytes >> 20);
            let (remote, free) = self.device.overflow();
            let remote = remote >> 20;
            let [out, back] = self.device.take_moved().map(|bytes| bytes >> 10);
            let free = free.map_or("unknown".into(), |free| (free >> 20).to_string());
            log::write(format_args!(
                "{count} frames, in ms for each: {}, all {:.3}; MB of buffers {buffers}, textures {textures}, CPU {cpu}, textures over the bus {remote}, free {free}; KB moved out {out}, in {back}",
                list(self.parts.map(|time| time / count)),
                milliseconds(elapsed) / frames,
            ));
            if self.is_watched {
                let each = self.frames.iter();
                let each = each.map(|took| format!("{:.2}", milliseconds(*took)));
                let each = each.collect::<Vec<_>>().join(" ");
                log::write(format_args!("each took, in ms: {each}"));
            }
            self.frames.sort_unstable();
            let at =
                |share: f64| self.frames[((frames * share) as usize).min(self.frames.len() - 1)];
            let half = at(0.5);
            let slow = self.frames.iter().filter(|took| **took > half * 2).count();
            let slowest = &self.frames[self.frames.len() * 99 / 100..];
            let low = slowest.len() as f64 / slowest.iter().sum::<Duration>().as_secs_f64();
            let (waits, waited) = take_waits();
            log::write(format_args!(
                "half of them under {:.2} ms, 99 % under {:.2}, {slow} took twice as long as that half; the longest {:.2}: {}; {waits} waits for pipelines, {:.1} ms; 1 % low {low:.1} fps",
                milliseconds(half),
                milliseconds(at(0.99)),
                milliseconds(self.longest.0),
                list(self.longest.1),
                milliseconds(waited),
            ));
            if let Some(seen) = seen().take(elapsed) {
                log::write(seen);
            }
            if let Some(s) = &self.slow_submit {
                log::write(format_args!(
                    "slowest submit on Windows thread {} ended {:.1} ms ago: prepare {:.3}, queue lock {:.3}, vkQueueSubmit2 {:.3} ms",
                    s.thread,
                    milliseconds(s.done.elapsed()),
                    milliseconds(s.requested - s.start),
                    milliseconds(s.acquired - s.requested),
                    milliseconds(s.done - s.acquired),
                ));
            }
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
        self.restart();
    }

    fn restart(&mut self) {
        self.since = Instant::now();
        self.frames.clear();
        self.parts = Parts::default();
        self.longest = Default::default();
        self.slow_submit = None;
        seen().take(Duration::ZERO);
    }
}
