//! Gives finished frames to a window, each at its time. That happens on a thread of its own, so the render thread goes on with
//! the next frame while one is held back.

use crate::{
    live::live,
    pacing::{self, Pacer},
    screen::{Watch, seen},
};
use ash::{TaggedStructure as _, khr, vk};
use std::{
    collections::VecDeque,
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// How many frames there are from one question about when they were shown to the next.
const ASK_EVERY: u32 = 4;
/// How long to wait for an image, in nanoseconds, before looking whether anybody still wants it.
const IMPATIENT: u64 = 50_000_000;
/// How long the render thread waits for an image. A window that nobody can see can keep all it has.
const PATIENCE: Duration = Duration::from_millis(200);
/// After as many nanoseconds, a frame is given to the window even if the GPU is not done with it.
const LONG: u64 = 1_000_000_000;

/// An image that can be drawn to.
pub struct Image {
    pub index: usize,
    /// Signalled when the window does not use it any more.
    pub acquired: vk::Semaphore,
    /// Whether images like this one still fit the window.
    pub fits: bool,
}

/// An image that the GPU draws to, and that has to be shown.
pub struct Frame {
    pub index: usize,
    /// Signalled when it can be shown.
    pub drawn: vk::Semaphore,
    /// What the submitter's timeline says by then.
    pub number: u64,
    /// When the game began with it, if that is known.
    pub begun: Option<Instant>,
}

/// The thread that has a swap chain. It says which image is drawn to next, and shows it afterwards.
pub struct Display {
    /// None when it should end.
    frames: Option<Sender<Frame>>,
    images: Receiver<Result<Image, vk::Result>>,
    is_over: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// The most images that the render thread has, or can have at once.
const AHEAD: usize = 2;
/// How many [`Shown::acquired`] there have to be: one for each frame that the GPU can be working on, and those.
pub const SEMAPHORES: usize = ffxivk_backend::device::FRAMES as usize + AHEAD;

/// What the thread needs.
pub struct Shown {
    pub swap_chains: khr::swapchain::Device,
    pub chain: vk::SwapchainKHR,
    /// For [`Image::acquired`], as many as [`SEMAPHORES`].
    pub acquired: VecDeque<vk::Semaphore>,
    /// The submitter's.
    pub timeline: vk::Semaphore,
    /// None if frames are shown as soon as they are ready.
    pub pacer: Option<Pacer>,
    /// None if the window does not say when it shows frames, or if nobody wants to know.
    pub watch: Option<Watch>,
    /// Images that the render thread has, or can have at once.
    pub ahead: usize,
    /// Whether the images still fit the window.
    pub fits: bool,
}

impl Display {
    /// # Safety
    /// The swap chain and the semaphores are alive until this is over, and nobody else uses them. Only the GPU waits for the
    /// ones of the images.
    pub unsafe fn start(shown: Shown) -> io::Result<Self> {
        let (frames, coming) = channel();
        let (free, images) = channel();
        let is_over = Arc::new(AtomicBool::new(false));
        let over = is_over.clone();
        let thread = thread::Builder::new()
            .name("ffxivk-display".into())
            // SAFETY: the caller guarantees it.
            .spawn(move || unsafe { shown.run(&coming, &free, &over) })?;
        Ok(Self {
            frames: Some(frames),
            images,
            is_over,
            thread: Some(thread),
        })
    }

    /// Waits for the next image. `None` if the window keeps them all for too long. After an error there are no more, also if it
    /// is about showing a frame before.
    pub fn image(&self) -> Result<Option<Image>, vk::Result> {
        match self.images.recv_timeout(PATIENCE) {
            Ok(next) => next.map(Some),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            // It always says why it ends.
            Err(RecvTimeoutError::Disconnected) => Err(vk::Result::ERROR_UNKNOWN),
        }
    }

    /// Shows a frame in the last image, at its time.
    pub fn show(&self, frame: Frame) {
        if let Some(frames) = &self.frames {
            // If the thread is not there any more, the next image is an error.
            _ = frames.send(frame);
        }
    }
}

impl Display {
    /// Ends once the frame that is held back now was shown. Later ones are lost. Returns the semaphores of images that nobody
    /// drew to. The GPU has to wait for them before anybody can destroy them.
    pub fn end(mut self) -> Vec<vk::Semaphore> {
        self.stop();
        let images = self.images.try_iter().filter_map(Result::ok);
        images.map(|image| image.acquired).collect()
    }

    fn stop(&mut self) {
        self.is_over.store(true, Ordering::Relaxed);
        self.frames = None;
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Shown {
    /// # Safety
    /// As for [`Display::start`].
    unsafe fn run(
        mut self,
        frames: &Receiver<Frame>,
        images: &Sender<Result<Image, vk::Result>>,
        is_over: &AtomicBool,
    ) {
        let mut turn = 0_u32;
        while !is_over.load(Ordering::Relaxed) {
            // SAFETY: the caller guarantees it.
            let done = unsafe { self.turn(frames, images, turn.is_multiple_of(ASK_EVERY)) };
            match done {
                Ok(true) => {}
                Ok(false) => return,
                Err(error) => {
                    _ = images.send(Err(error));
                    return;
                }
            }
            turn = turn.wrapping_add(1);
        }
    }

    /// Shows a frame if there is an image for it. Returns whether there can be more.
    ///
    /// # Safety
    /// As for [`Display::start`].
    unsafe fn turn(
        &mut self,
        frames: &Receiver<Frame>,
        images: &Sender<Result<Image, vk::Result>>,
        asks: bool,
    ) -> Result<bool, vk::Result> {
        // SAFETY: the caller guarantees it, here and below.
        unsafe {
            if self.ahead == 0 {
                self.offer(images, IMPATIENT)?;
                if self.ahead == 0 {
                    return Ok(true);
                }
            }
            let Ok(frame) = frames.recv() else {
                return Ok(false);
            };
            self.ahead -= 1;
            self.offer(images, 0)?;
            let mut held = Duration::ZERO;
            if let Some(until) = self.until(&frame) {
                let start = Instant::now();
                // The render thread must not have to wait for an image while this frame is held back.
                let left = until.saturating_duration_since(start + pacing::AWAKE);
                self.offer(images, left.as_nanos() as u64)?;
                pacing::wait(until);
                held = start.elapsed();
            }
            self.fits &= !self.show(&frame, held, asks)?;
        }
        Ok(true)
    }

    /// Lets the render thread have as many images as it may, if the window is done with them after as many nanoseconds.
    ///
    /// # Safety
    /// As for [`Display::start`].
    unsafe fn offer(
        &mut self,
        images: &Sender<Result<Image, vk::Result>>,
        timeout: u64,
    ) -> Result<(), vk::Result> {
        let until = Instant::now() + Duration::from_nanos(timeout);
        while self.ahead < AHEAD {
            let left = until.saturating_duration_since(Instant::now()).as_nanos() as u64;
            // SAFETY: the caller guarantees it.
            let Some(image) = unsafe { self.acquire(left) }? else {
                break;
            };
            self.ahead += 1;
            // Nobody listens any more if this is over.
            _ = images.send(Ok(image));
            if timeout == IMPATIENT {
                break;
            }
        }
        Ok(())
    }

    /// None if there is none after as many nanoseconds.
    ///
    /// # Safety
    /// As for [`Display::start`].
    unsafe fn acquire(&mut self, timeout: u64) -> Result<Option<Image>, vk::Result> {
        let acquired = self.acquired[0];
        // SAFETY: the GPU is done with the frame that had this semaphore, because fewer can be under way. The caller guarantees
        // the rest.
        let next = unsafe {
            self.swap_chains
                .acquire_next_image(self.chain, timeout, acquired, vk::Fence::null())
        };
        match next {
            Ok((index, is_loose)) => {
                self.acquired.rotate_left(1);
                Ok(Some(Image {
                    index: index as usize,
                    acquired,
                    fits: self.fits && !is_loose,
                }))
            }
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Waits until the GPU is done with a frame. Returns until when to hold it back.
    ///
    /// # Safety
    /// The semaphore is alive.
    unsafe fn until(&mut self, frame: &Frame) -> Option<Instant> {
        let pacer = self.pacer.as_mut()?;
        if !pacing::is_on() {
            pacer.forget();
            return None;
        }
        let (semaphores, values) = ([self.timeline], [frame.number]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the caller guarantees it.
        let waited = unsafe { live().device.gpu.device().wait_semaphores(&info, LONG) };
        // The GPU can be done while the frame before is held back, and then this comes later. That does not make the delay
        // grow: the frame before was shown after exactly the delay, and this one began later.
        waited.ok().and_then(|()| pacer.ready(frame.begun))
    }

    /// Gives a frame to the window, after it was held back for this long. Returns whether other images would fit better.
    ///
    /// # Safety
    /// As for [`Display::start`]. What draws to the image is submitted.
    unsafe fn show(
        &mut self,
        frame: &Frame,
        held: Duration,
        asks: bool,
    ) -> Result<bool, vk::Result> {
        let watched = self.watch.as_mut().map(|watch| watch.present(frame.begun));
        let (chains, indices, waits) = ([self.chain], [frame.index as u32], [frame.drawn]);
        let ids = [watched.map_or(0, |(number, _)| number)];
        let mut ids = vk::PresentId2KHR::default().present_ids(&ids);
        let timing = watched.and_then(|(_, timing)| timing);
        let timings = [timing.unwrap_or_default()];
        let mut timings = vk::PresentTimingsInfoEXT::default().timing_infos(&timings);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&chains)
            .image_indices(&indices);
        if watched.is_some() {
            info = info.push(&mut ids);
        }
        if timing.is_some() {
            info = info.push(&mut timings);
        }
        let queue = live().device.gpu.queue();
        let given = Instant::now();
        // SAFETY: the caller guarantees it, and the swap chain allows what the info has.
        let shown = unsafe { self.swap_chains.queue_present(*queue, &info) };
        drop(queue);
        if let (Some(watch), Some((number, _))) = (&mut self.watch, watched) {
            if shown.is_err() {
                watch.failed(number);
                return shown;
            }
            let mut seen = seen();
            seen.frame(frame.begun, given, held);
            if asks {
                // SAFETY: the swap chain is alive, and the watch is from it.
                unsafe { watch.ask(self.chain, &mut seen) };
            }
        }
        shown
    }
}
