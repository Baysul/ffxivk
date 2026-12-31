//! What the display shows.
//!
//! The render thread only notes how long each frame took. Everything that asks the system runs on a thread of its own, a few
//! times a second, and only while somebody looks at the display.

use crate::{choices, live::live, log};
use ffxivk_backend::Result;
use ffxivk_gpu::gpu::Memory;
use std::{
    collections::VecDeque,
    fs,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    thread::{self, Thread},
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::{CloseHandle, FILETIME, HANDLE},
    System::Threading::{
        GetCurrentThreadId, GetSystemTimes, GetThreadTimes, OpenThread,
        THREAD_QUERY_LIMITED_INFORMATION,
    },
};

/// How many frames the long curve has.
pub const FRAMES: usize = 280;
/// How many samples the short ones have.
pub const SAMPLES: usize = 114;
/// How often there is a sample.
const SAMPLE: Duration = Duration::from_millis(100);
/// How many samples there are to one question about the whole computer.
const RARELY: u32 = 5;
/// The rates are averages over this.
const SECOND: Duration = Duration::from_secs(1);
/// The slowest frames are looked for in this.
const MINUTE: Duration = Duration::from_secs(60);
/// A frame that takes longer loads something. Without this, one of them would be the slowest for a minute.
const LOADING: Duration = Duration::from_secs(1);

/// The frames of the game.
struct Frames {
    /// When each one ended, and its milliseconds.
    minute: VecDeque<(Instant, f32)>,
    /// The time that the render thread needed since the last sample, and for how many frames.
    busy: Duration,
    count: u32,
    /// How long the GPU worked since then, in nanoseconds.
    gpu: u64,
}

static KEPT: Mutex<Frames> = Mutex::new(Frames {
    minute: VecDeque::new(),
    busy: Duration::ZERO,
    count: 0,
    gpu: 0,
});

/// Images that were given to the window.
static SHOWN: AtomicU64 = AtomicU64::new(0);

fn frames() -> MutexGuard<'static, Frames> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The render thread is done with a frame. It was busy for this long of the time that the frame took.
pub fn frame(took: Duration, busy: Duration) {
    let now = Instant::now();
    let mut frames = frames();
    if took > LOADING {
        frames.minute.clear();
        return;
    }
    frames.minute.push_back((now, took.as_secs_f32() * 1000.0));
    while frames
        .minute
        .pop_front_if(|(at, _)| now - *at > MINUTE)
        .is_some()
    {}
    if is_wanted() {
        frames.busy += busy;
        frames.count += 1;
    }
}

/// The GPU worked for this many nanoseconds on a part of a frame.
pub fn gpu(nanoseconds: u64) {
    if is_wanted() {
        frames().gpu += nanoseconds;
    }
}

pub fn shown() {
    SHOWN.fetch_add(1, Ordering::Relaxed);
}

/// The average rate of these frames, in milliseconds.
fn rate(frames: &[f32]) -> f32 {
    1000.0 * frames.len() as f32 / frames.iter().sum::<f32>().max(f32::EPSILON)
}

/// The average rate of the slowest 1 % of the frames.
fn low(mut all: Vec<f32>) -> f32 {
    let count = all.len().div_ceil(100);
    if count == 0 {
        return 0.0;
    }
    let (slowest, last, _) = all.select_nth_unstable_by(count - 1, |a, b| b.total_cmp(a));
    let sum = slowest.iter().sum::<f32>() + *last;
    1000.0 * count as f32 / sum.max(f32::EPSILON)
}

/// The three that a frame can wait for, in milliseconds for each frame: the game's main thread, the render thread and the GPU.
pub const GAME: usize = 0;
pub const RENDER: usize = 1;
pub const GPU: usize = 2;

/// What the thread found out.
#[derive(Default)]
struct Samples {
    curves: [VecDeque<f32>; 3],
    /// What part of the time is used, from 0 to 1. `None` if nobody says it.
    cpu: Option<f32>,
    gpu: Option<f32>,
    /// How much of the GPU's memory is taken, and how much it has, in bytes.
    memory: Option<(u64, u64)>,
    shown: f32,
}

static SAMPLES_OF: Mutex<Option<Samples>> = Mutex::new(None);

fn samples() -> MutexGuard<'static, Option<Samples>> {
    SAMPLES_OF.lock().unwrap_or_else(PoisonError::into_inner)
}

/// All numbers, as they are now.
#[derive(Debug, Clone, Default)]
pub struct Numbers {
    pub rate: f32,
    pub low: f32,
    pub shown: f32,
    /// In milliseconds for each frame.
    pub parts: [Option<f32>; 3],
    pub cpu: Option<f32>,
    pub gpu: Option<f32>,
    pub memory: Option<(u64, u64)>,
}

pub fn numbers() -> Numbers {
    let now = Instant::now();
    let (all, last) = {
        let frames = frames();
        let of_second = |(at, _): &&(Instant, f32)| now - *at <= SECOND;
        let last = frames.minute.iter().rev().take_while(of_second);
        let last: Vec<_> = last.map(|(_, took)| *took).collect();
        let all: Vec<_> = frames.minute.iter().map(|(_, took)| *took).collect();
        (all, last)
    };
    let mut numbers = Numbers {
        rate: if last.is_empty() { 0.0 } else { rate(&last) },
        low: low(all),
        ..Numbers::default()
    };
    if let Some(samples) = &*samples() {
        /// The game's own samples are averages over a second already.
        const LAST: usize = 10;
        numbers.parts = samples.curves.each_ref().map(|curve| {
            let count = curve.len().min(LAST);
            let sum = curve.iter().rev().take(LAST).sum::<f32>();
            (count > 0).then(|| sum / count as f32)
        });
        numbers.shown = samples.shown;
        numbers.cpu = samples.cpu;
        numbers.gpu = samples.gpu;
        numbers.memory = samples.memory;
    }
    numbers
}

/// The milliseconds of the last frames, the oldest first.
pub fn curve() -> Vec<f32> {
    let frames = frames();
    let skipped = frames.minute.len().saturating_sub(FRAMES);
    let last = frames.minute.iter().skip(skipped);
    last.map(|(_, took)| *took).collect()
}

/// The last samples of [`GAME`], [`RENDER`] and [`GPU`], the oldest first.
pub fn curves() -> [Vec<f32>; 3] {
    let samples = samples();
    let curves = samples.as_ref().map(|samples| samples.curves.each_ref());
    curves.map_or_else(Default::default, |curves| {
        curves.map(|curve| curve.iter().copied().collect())
    })
}

/// Whether somebody looks at the numbers.
static IS_WANTED: AtomicBool = AtomicBool::new(false);
/// The system's number of the game's main thread, or 0.
static MAIN: AtomicU32 = AtomicU32::new(0);
static THREAD: Mutex<Option<Thread>> = Mutex::new(None);

pub fn is_wanted() -> bool {
    IS_WANTED.load(Ordering::Relaxed)
}

/// The game's window is one of this thread.
pub fn follow(main: u32) {
    MAIN.store(main, Ordering::Relaxed);
}

/// Whether this is the game's main thread. Nobody knows before there is a window.
pub fn is_main_thread() -> bool {
    // SAFETY: this only asks.
    MAIN.load(Ordering::Relaxed) == unsafe { GetCurrentThreadId() }
}

/// Whether this is surely another thread than the game's main thread.
pub fn is_side_thread() -> bool {
    MAIN.load(Ordering::Relaxed) != 0 && !is_main_thread()
}

/// Has the thread work, or wait. The first time starts it.
pub fn turn(on: bool) {
    if IS_WANTED.swap(on, Ordering::Relaxed) == on || !on {
        return;
    }
    let mut thread = THREAD.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(thread) = &*thread {
        thread.unpark();
        return;
    }
    let started = thread::Builder::new()
        .name("ffxivk-numbers".into())
        .spawn(|| Watch::new().run());
    match started {
        Ok(started) => *thread = Some(started.thread().clone()),
        Err(error) => {
            IS_WANTED.store(false, Ordering::Relaxed);
            log::once(format_args!("nobody counts for the display: {error}"));
        }
    }
}

/// Has the thread look at once whether there is something to save, also if it waits.
pub fn wake() {
    if let Some(thread) = &*THREAD.lock().unwrap_or_else(PoisonError::into_inner) {
        thread.unpark();
    }
}

/// What a counter of the system said at some time.
type Said<T> = VecDeque<(Instant, T)>;

/// What the counters said a second ago, and now. Forgets what is older.
fn over_a_second<T: Copy>(said: &mut Said<T>, value: T) -> (T, T, Duration) {
    let now = Instant::now();
    said.push_back((now, value));
    while said.len() > 2 && now - said[1].0 >= SECOND {
        said.pop_front();
    }
    let (since, first) = said[0];
    (first, value, now - since)
}

struct Watch {
    /// Frames of the game, since the start.
    counted: u64,
    main: Option<(u32, HANDLE)>,
    /// How long the main thread ran, in seconds, and how many frames there were.
    ran: Said<(f64, u64)>,
    shown: Said<u64>,
    /// For how long all processors did nothing, and for how long they were there.
    system: Said<(f64, f64)>,
    /// Where the kernel says how busy the GPU is.
    busy: Option<String>,
}

fn seconds(time: FILETIME) -> f64 {
    let ticks = u64::from(time.dwHighDateTime) << 32 | u64::from(time.dwLowDateTime);
    ticks as f64 / 1e7
}

/// Where amdgpu says how busy our GPU is. In Wine, the drive `Z:` is the whole system.
fn busy_file() -> Option<String> {
    let ours = format!("PCI_SLOT_NAME={}", live().device.gpu.slot()?);
    let folder = (0..16).find_map(|card| {
        let folder = format!(r"Z:\sys\class\drm\card{card}\device\");
        let facts = fs::read_to_string(format!("{folder}uevent")).ok()?;
        facts.lines().any(|line| line == ours).then_some(folder)
    })?;
    let file = format!("{folder}gpu_busy_percent");
    fs::read(&file).ok().map(|_| file)
}

impl Watch {
    fn new() -> Self {
        Self {
            counted: 0,
            main: None,
            ran: VecDeque::new(),
            shown: VecDeque::new(),
            system: VecDeque::new(),
            busy: busy_file(),
        }
    }

    fn run(mut self) {
        let mut turn = 0_u32;
        loop {
            choices::save();
            if !is_wanted() {
                self.forget();
                turn = 0;
                // Somebody can have woken it in the meantime. Then this comes back at once.
                thread::park();
                continue;
            }
            self.sample();
            if turn.is_multiple_of(RARELY) {
                self.ask();
            }
            turn = turn.wrapping_add(1);
            // Somebody can wake it to save something, but the next sample still comes at its time.
            let next = Instant::now() + SAMPLE;
            while let Some(left) = next.checked_duration_since(Instant::now()) {
                thread::park_timeout(left);
                choices::save();
            }
        }
    }

    /// The next numbers have nothing to do with the last ones.
    fn forget(&mut self) {
        self.ran.clear();
        self.shown.clear();
        self.system.clear();
        *samples() = None;
        let mut frames = frames();
        (frames.busy, frames.count, frames.gpu) = (Duration::ZERO, 0, 0);
    }

    fn sample(&mut self) {
        let (busy, count, gpu) = {
            let mut frames = frames();
            let taken = (frames.busy, frames.count, frames.gpu);
            (frames.busy, frames.count, frames.gpu) = (Duration::ZERO, 0, 0);
            taken
        };
        self.counted += u64::from(count);
        let game = self.game();
        let (first, last, took) = over_a_second(&mut self.shown, SHOWN.load(Ordering::Relaxed));
        let shown = (last - first) as f32 / took.as_secs_f32().max(f32::EPSILON);
        let each = |milliseconds: f32| (count > 0).then(|| milliseconds / count as f32);
        let new = [
            game,
            each(busy.as_secs_f32() * 1000.0),
            each(gpu as f32 / 1e6).filter(|time| *time > 0.0),
        ];
        let mut samples = samples();
        let samples = samples.get_or_insert_default();
        samples.shown = shown;
        for (curve, new) in samples.curves.iter_mut().zip(new) {
            // Without a frame in that time, the last one still counts.
            let Some(new) = new.or(curve.back().copied()) else {
                continue;
            };
            curve.push_back(new);
            if curve.len() > SAMPLES {
                curve.pop_front();
            }
        }
    }

    /// How long the main thread ran for each frame of the last second. The system counts that in steps of 10 ms.
    fn game(&mut self) -> Option<f32> {
        let main = MAIN.load(Ordering::Relaxed);
        if self.main.is_none_or(|(known, _)| known != main) {
            self.ran.clear();
            if let Some((_, old)) = self.main.take() {
                // SAFETY: it is ours, and nobody uses it any more.
                _ = unsafe { CloseHandle(old) };
            }
            if main == 0 {
                return None;
            }
            // SAFETY: this only asks. A thread that is gone has no handle.
            let handle = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, false, main) };
            self.main = Some((main, handle.ok()?));
        }
        let (_, thread) = self.main?;
        let (mut made, mut ended, mut kernel, mut user) = Default::default();
        // SAFETY: the pointers lead to variables here.
        unsafe { GetThreadTimes(thread, &mut made, &mut ended, &mut kernel, &mut user) }.ok()?;
        let now = (seconds(kernel) + seconds(user), self.counted);
        let ((ran, count), (runs, counts), _) = over_a_second(&mut self.ran, now);
        (counts > count).then(|| ((runs - ran) * 1000.0 / (counts - count) as f64) as f32)
    }

    /// Asks about the whole computer.
    fn ask(&mut self) {
        let (mut idle, mut kernel, mut user) = Default::default();
        // SAFETY: the pointers lead to variables here.
        let times = unsafe { GetSystemTimes(Some(&mut idle), Some(&mut kernel), Some(&mut user)) };
        let cpu = times.ok().and_then(|()| {
            // The kernel's time has the time without work in it.
            let now = (seconds(idle), seconds(kernel) + seconds(user));
            let ((idle, all), (idles, alls), _) = over_a_second(&mut self.system, now);
            (alls > all).then(|| (1.0 - (idles - idle) / (alls - all)) as f32)
        });
        let busy = self.busy.as_ref().and_then(|file| {
            let percent = fs::read_to_string(file).ok()?;
            Some(percent.trim().parse::<f32>().ok()? / 100.0)
        });
        let memory = memory().ok();
        if let Some(samples) = &mut *samples() {
            samples.cpu = cpu.map(|part| part.clamp(0.0, 1.0));
            samples.gpu = busy;
            samples.memory = memory;
        }
    }
}

/// How much of the GPU's memory all programs have taken, and how much there is.
fn memory() -> Result<(u64, u64)> {
    let gpu = live().device.gpu;
    let all = gpu.memory_size(Memory::Device)?;
    let room = gpu.room().ok_or("the driver does not say it")?;
    Ok((all.saturating_sub(room.free), all))
}
