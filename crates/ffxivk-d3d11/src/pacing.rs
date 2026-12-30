//! Has each frame appear the same time after the game began with it.
//!
//! The game measures how long its last frame took, and moves its world by that. If the main thread needs longer for one frame,
//! that frame comes late although nothing in it moved further, and the next one shows the larger step after a short time. Both
//! look like a jerk. So this holds frames that are ready early back until almost all others would have been ready, too. Then
//! the times between frames on the screen are the ones that the game counted with. That only works as intended if the screen
//! waits for frames (a variable refresh rate). A screen with fixed times still rounds them.

use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// How many of the last frames decide. That is two to four seconds.
const REMEMBERED: usize = 200;
/// The share of frames that are ready before they are shown.
const IN_TIME: f64 = 0.95;
/// How much of the way to a new delay it goes with each frame. The delay itself must not jerk.
const STEP: f64 = 0.02;
/// Before this many frames, it does nothing.
const LEARNING: usize = 30;
/// Longer frames are for loading and the like. They say nothing about the ones after them.
const PAUSE: Duration = Duration::from_millis(250);
/// The most that a frame is held back.
const MOST: Duration = Duration::from_millis(12);
/// Sleeping takes a little longer than asked for, under Wine about 80 µs.
pub const AWAKE: Duration = Duration::from_micros(150);

static IS_ON: AtomicBool = AtomicBool::new(true);

/// Whether frames are held back at all.
pub fn turn(on: bool) {
    IS_ON.store(on, Ordering::Relaxed);
}

pub fn is_on() -> bool {
    IS_ON.load(Ordering::Relaxed)
}

/// `FFXIVK_PACING=off` turns it off.
pub fn is_wanted() -> bool {
    std::env::var_os("FFXIVK_PACING").is_none_or(|wanted| wanted != "off")
}

/// The last values, in the order in which they came, over and over.
struct Recent {
    values: Vec<Duration>,
    next: usize,
}

impl Recent {
    const fn new() -> Self {
        Self {
            values: Vec::new(),
            next: 0,
        }
    }

    fn add(&mut self, value: Duration) {
        if self.values.len() < REMEMBERED {
            self.values.push(value);
        } else {
            self.values[self.next] = value;
        }
        self.next = (self.next + 1) % REMEMBERED;
    }

    fn clear(&mut self) {
        self.values.clear();
        self.next = 0;
    }

    /// The value that this share of them is not above.
    fn at(&self, share: f64) -> Option<Duration> {
        let mut values = self.values.clone();
        let index = (values.len().checked_sub(1)? as f64 * share) as usize;
        Some(*values.select_nth_unstable(index).1)
    }
}

/// When the game began with its frames.
pub struct Beginnings {
    /// When the engine handed over the queue of the last one. That is when it began with the next one.
    handed: Option<Instant>,
    begun: Option<Instant>,
}

impl Beginnings {
    pub const fn new() -> Self {
        Self {
            handed: None,
            begun: None,
        }
    }

    /// The engine hands over the queue of a frame now.
    pub fn queue(&mut self, now: Instant) {
        self.begun = self
            .handed
            .replace(now)
            .filter(|before| now - *before <= PAUSE);
    }

    /// When the game began with the frame that is shown now. None after a pause, and if there was no queue for it.
    pub const fn take(&mut self) -> Option<Instant> {
        self.begun.take()
    }
}

pub struct Pacer {
    /// From the beginning of a frame until the GPU is done with it.
    needed: Recent,
    /// How long after its beginning a frame is shown, in seconds.
    delay: Option<f64>,
}

impl Pacer {
    pub const fn new() -> Self {
        Self {
            needed: Recent::new(),
            delay: None,
        }
    }

    /// Starts to learn again.
    pub fn forget(&mut self) {
        self.needed.clear();
        self.delay = None;
    }

    /// A frame is ready. Until when to wait before it is shown, if that makes sense.
    pub fn ready(&mut self, begun: Option<Instant>) -> Option<Instant> {
        let Some(begun) = begun else {
            self.forget();
            return None;
        };
        let now = Instant::now();
        self.needed.add(now - begun);
        if self.needed.values.len() < LEARNING {
            return None;
        }
        let wanted = self.needed.at(IN_TIME)?.as_secs_f64();
        let delay = self.delay.get_or_insert(wanted);
        *delay += (wanted - *delay) * STEP;
        let until = (begun + Duration::from_secs_f64(*delay)).min(now + MOST);
        (until > now).then_some(until)
    }
}

/// Waits more exactly than sleeping does.
pub fn wait(until: Instant) {
    loop {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        match left.checked_sub(AWAKE) {
            Some(long) if !long.is_zero() => std::thread::sleep(long),
            _ => std::hint::spin_loop(),
        }
    }
}
