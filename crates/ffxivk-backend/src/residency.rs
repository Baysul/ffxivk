//! Which textures are in the GPU's memory when that is not enough for all of them.
//!
//! If a process has more than there is, the kernel moves memory in and out while it takes work for the GPU, for each frame
//! anew, and frames take seconds. So this never asks for that much. Textures that do not fit are in the CPU's memory, where
//! the GPU reads them over the bus: slower, but the same picture. In the background, those that were not used for a while trade
//! places with those that are.
//!
//! Only textures that shaders read and nothing draws to can move. That is nearly all of what other players bring along.

use crate::{
    Result,
    builder::{Building, Objects},
    device::{Device, Garbage, Lodging, lock},
    frame::Work,
    resource::{Place, Texture},
    sync::{Barrier, Use, Uses},
};
use ash::vk;
use ffxivk_cmd_ir::{
    Memory,
    shape::{Shape, mip},
};
use ffxivk_gpu::{
    gpu::{self, Gpu},
    pool::{Closed, Image},
};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// How much of the GPU's memory is left, by what the driver said last and what we took since.
pub(crate) struct Budget {
    free: AtomicU64,
    /// Less than this has to stay free for nobody: other programs, the window's images and the kernel need some at any time.
    least: u64,
    /// So much is ours, even if others have to make room. The kernel takes it from those that did not use theirs for the
    /// longest time, so a program in the background does not slow the game down for as long as it runs.
    share: u64,
    /// The most that we may have, if somebody set a limit.
    most: Option<u64>,
}

impl Budget {
    pub fn new(gpu: &Gpu, most: Option<u64>) -> Result<Self> {
        let all = gpu.memory_size(gpu::Memory::Device)?;
        let budget = Self {
            free: AtomicU64::new(u64::MAX),
            // 512 MB of 12 GB.
            least: (all / 24).min(most.unwrap_or(u64::MAX) / 8),
            share: all / 4 * 3,
            most,
        };
        budget.ask(gpu);
        Ok(budget)
    }

    /// Asks the driver. If it does not know, there is always enough.
    pub fn ask(&self, gpu: &Gpu) {
        let Some(room) = gpu.room() else { return };
        let allowed = self.most.map_or(u64::MAX, |most| {
            most.saturating_add(self.least).saturating_sub(room.ours)
        });
        let free = room.free.max(self.share.saturating_sub(room.ours));
        self.free.store(free.min(allowed), Ordering::Relaxed);
    }

    pub fn free(&self) -> u64 {
        self.free.load(Ordering::Relaxed)
    }

    /// Whether there is room for this many bytes more. It takes more than what has to stay free, so that a texture that just
    /// came in does not have to go again.
    pub fn has_room(&self, bytes: u64) -> bool {
        self.free() >= (self.least + self.least / 2).saturating_add(bytes)
    }

    /// How many bytes we have to give back.
    pub fn missing(&self) -> u64 {
        self.least.saturating_sub(self.free())
    }

    /// Whether there could soon be no room.
    pub fn is_tight(&self) -> bool {
        self.free() < self.least * 3
    }

    /// Counts memory that went until the driver is asked again.
    pub fn gave_back(&self, bytes: u64) {
        let more = |free: u64| free.saturating_add(bytes);
        self.free.update(Ordering::Relaxed, Ordering::Relaxed, more);
    }

    /// The same for new memory.
    pub fn took(&self, bytes: u64) {
        // If the driver does not know, there is always enough.
        let less = |free: u64| match free {
            u64::MAX => free,
            _ => free.saturating_sub(bytes),
        };
        self.free.update(Ordering::Relaxed, Ordering::Relaxed, less);
    }
}

struct Known {
    texture: Weak<Texture>,
    /// The number of the step before which it was made, so that new textures do not look like old ones.
    born: u64,
    /// The step that moved it, which is no use of it, and the last use before.
    moved: u64,
    used: u64,
}

impl Known {
    /// The last step that used the texture. Zero if none did.
    const fn last_use(&self, latest: u64) -> u64 {
        if latest == self.moved {
            self.used
        } else {
            latest
        }
    }
}

/// Goes around all textures that can move, a few in each frame.
pub(crate) struct Residency {
    known: Vec<Known>,
    /// The next one to look at.
    hand: usize,
    /// When which step was, a few times a second. The oldest is first.
    marks: VecDeque<(Instant, u64)>,
    /// Bytes of textures that are in use and not in the GPU's memory: in this round so far, and what is left to make room for
    /// from the last one.
    wanted: u64,
    owed: u64,
    /// Bytes that made room, and bytes that moved to it, in this round so far.
    evicted: u64,
    settled: u64,
    /// Rounds without making room, after one that did not help: the gaps can be too small. How many are left, and how many it
    /// was the last time.
    pause: [u32; 2],
    /// How long nobody used a texture that can make room for others. It gets shorter while that is not enough.
    cold: Duration,
}

/// Unused for this long, a texture makes room for one that is in use.
const COLD: Duration = Duration::from_secs(10);
/// Used in this time, a texture belongs into the GPU's memory.
const HOT: Duration = Duration::from_millis(500);
/// Textures that nobody used for this long do not stay when their block of memory goes.
const IDLE: Duration = Duration::from_secs(1);
const MARK_EVERY: Duration = Duration::from_millis(250);
/// Enough for more than [`COLD`].
const MARKS: usize = 64;
/// How many textures to look at in a frame: when there is too little memory, when some are over the bus, and otherwise.
const LOOKS: [usize; 3] = [8192, 256, 32];
/// The most bytes of blocks that are on their way out together. With fewer, each is empty earlier.
const MOST_CLOSED: u64 = 512 << 20;
/// The most bytes that move in a frame, unless a single texture is larger. The bus needs 1 to 2 ms for it, and longer when
/// there is too little memory, which is worse.
const MOST_MOVED: u64 = 24 << 20;
const MOST_MOVED_IF_SHORT: u64 = 64 << 20;
/// A texture counts for at least this much of it, because each takes some time, too.
const LEAST_MOVED: u64 = 128 << 10;

impl Default for Residency {
    fn default() -> Self {
        Self {
            known: Vec::new(),
            hand: 0,
            marks: VecDeque::new(),
            wanted: 0,
            owed: 0,
            evicted: 0,
            settled: 0,
            pause: [0; 2],
            cold: COLD,
        }
    }
}

impl Residency {
    fn mark(&mut self, now: Instant, step: u64) {
        let is_due = |(last, _): &(Instant, u64)| now - *last >= MARK_EVERY;
        if self.marks.back().is_none_or(is_due) {
            if self.marks.len() == MARKS {
                self.marks.pop_front();
            }
            self.marks.push_back((now, step));
        }
    }

    /// The first step that is not as long ago as this. Zero if it is not known.
    fn step_before(&self, now: Instant, age: Duration) -> u64 {
        let old = |(at, _): &&(Instant, u64)| now - *at >= age;
        self.marks
            .iter()
            .rev()
            .find(old)
            .map_or(0, |(_, step)| *step)
    }

    /// Once around all of them.
    fn finish_round(&mut self, is_short: bool) {
        self.hand = 0;
        /// Some minutes, with as many textures as in a crowd.
        const LONGEST: u32 = 128;
        let wanted = std::mem::take(&mut self.wanted);
        let evicted = std::mem::take(&mut self.evicted);
        let settled = std::mem::take(&mut self.settled);
        let [left, last] = &mut self.pause;
        if settled > 0 {
            (*left, *last) = (0, 0);
        } else if evicted > 0 {
            *last = (*last * 2).clamp(1, LONGEST);
            *left = *last;
        }
        self.owed = if *left == 0 { wanted } else { 0 };
        *left = left.saturating_sub(1);
        self.cold = if is_short {
            self.cold / 2
        } else {
            COLD.min(self.cold * 2 + MARK_EVERY)
        };
    }
}

impl<M: Memory, O: Objects> Building<'_, M, O> {
    /// Makes room in the GPU's memory if there is too little, and lets textures trade places. This is for the start of a
    /// frame. What fails stays as it is.
    pub fn settle(&mut self) {
        let mut residency = std::mem::take(&mut self.builder.residency);
        self.settle_with(&mut residency);
        self.builder.residency = residency;
    }

    fn settle_with(&mut self, residency: &mut Residency) {
        let device = self.builder.device;
        let step = self.builder.tracker.step();
        let now = Instant::now();
        residency.mark(now, step);
        let arrivals = std::mem::take(&mut *lock(&device.arrivals));
        let arrivals = arrivals.into_iter().map(|texture| Known {
            texture,
            born: step,
            moved: 0,
            used: 0,
        });
        residency.known.extend(arrivals);

        let local = device.images(Lodging::Local);
        let mut missing = device.budget.missing();
        let is_short = missing > 0;
        // Whether there are no more blocks to close.
        let mut is_stuck = false;
        if is_short {
            missing = missing.saturating_sub(device.leaving.load(Ordering::Relaxed));
            let portion = missing.min(MOST_CLOSED);
            // Once what is in them has moved, these blocks go back to the driver as a whole.
            let Closed { closing, gone } = local.close(portion);
            device.budget.gave_back(gone);
            missing = missing.saturating_sub(closing + gone);
            is_stuck = closing + gone < portion;
        } else {
            local.reopen();
        }
        let has_work = is_short || device.images(Lodging::Remote).has_images();
        let [all, some, few] = LOOKS;
        let (looks, mut left) = match (is_short, has_work) {
            (true, _) => (all, MOST_MOVED_IF_SHORT),
            (false, true) => (some, MOST_MOVED),
            (false, false) => (few, 0),
        };
        // What did not fit in this frame, and so nothing that is as large will.
        let mut full = [u64::MAX; 2];
        // Even what is in use has to go, if there is nothing else.
        let is_desperate = is_stuck && residency.cold < MARK_EVERY;

        let [cold, hot, idle] =
            [residency.cold, HOT, IDLE].map(|age| residency.step_before(now, age));
        for _ in 0..looks {
            let index = residency.hand;
            let Some(known) = residency.known.get(index) else {
                residency.finish_round(is_stuck);
                break;
            };
            let Some(texture) = known.texture.upgrade() else {
                residency.known.swap_remove(index);
                continue;
            };
            residency.hand += 1;
            if !has_work {
                continue;
            }
            let last = known.last_use(texture.uses.get(self.turn).latest());
            // A new texture is not an old one that nobody used, but only one that something used is worth the way back.
            let is_cold = last.max(known.born) < cold;
            let is_hot = last != 0 && last >= hot;
            let Some(place) = texture.place(is_short) else {
                continue;
            };
            let moved = match place.lodging {
                Lodging::Local if place.is_closing => {
                    // What is in use goes to another block, if there is room in one.
                    let is_used = last != 0 && last >= idle;
                    let stays =
                        is_used.then(|| self.moves(&texture, &place, Lodging::Local, &mut full));
                    let stays = stays.flatten();
                    stays.or_else(|| self.moves(&texture, &place, Lodging::Remote, &mut full))
                }
                // It has its memory for itself, so that goes back to the driver right away.
                Lodging::Local if missing > 0 && place.is_alone && (is_cold || is_desperate) => {
                    let moved = self.moves(&texture, &place, Lodging::Remote, &mut full);
                    if moved.is_some() {
                        missing = missing.saturating_sub(place.size);
                    }
                    moved
                }
                // It makes room for others that are in use.
                Lodging::Local if is_cold && residency.owed > 0 && !is_short => {
                    let moved = self.moves(&texture, &place, Lodging::Remote, &mut full);
                    if moved.is_some() {
                        residency.owed = residency.owed.saturating_sub(place.size);
                        residency.evicted += place.size;
                    }
                    moved
                }
                Lodging::Remote if is_hot && !is_short => {
                    let grows = device.budget.has_room(place.size.max(NEW_BLOCK));
                    let moved = self.moves(&texture, &place, Lodging::Local, &mut full);
                    let moved = moved.or_else(|| {
                        let new = grows.then(|| self.moves_to_new(&texture, &place));
                        new.flatten()
                    });
                    if moved.is_some() {
                        residency.settled += place.size;
                    } else if local.shares(place.size) {
                        residency.wanted += place.size;
                    }
                    moved
                }
                Lodging::Fixed | Lodging::Local | Lodging::Remote => None,
            };
            if let Some(step) = moved {
                let known = &mut residency.known[index];
                (known.moved, known.used) = (step, last);
                left = left.saturating_sub(place.size.max(LEAST_MOVED));
                if left == 0 {
                    break;
                }
            }
        }
    }

    /// Returns the step that does it if the texture is somewhere else now. `full` has the smallest sizes that did not fit, in the
    /// GPU's memory and in the CPU's.
    fn moves(
        &mut self,
        texture: &Arc<Texture>,
        from: &Place,
        to: Lodging,
        full: &mut [u64; 2],
    ) -> Option<u64> {
        let full = &mut full[usize::from(to == Lodging::Remote)];
        let asks = from.needs.size.saturating_add(from.needs.alignment);
        if asks >= *full {
            return None;
        }
        let device = self.builder.device;
        let pool = device.images(to);
        let new = texture
            .spec
            .with_info(|info| pool.create_like(info, from.needs));
        let Ok(Some(new)) = new else {
            *full = asks;
            if to == Lodging::Remote {
                // Another thread finds memory for it. That takes too long to wait for it here.
                device.unlodged.fetch_max(from.size, Ordering::Relaxed);
            }
            return None;
        };
        self.move_texture(texture, to, new).ok()
    }

    /// The same to new memory of the GPU.
    fn moves_to_new(&mut self, texture: &Arc<Texture>, from: &Place) -> Option<u64> {
        let device = self.builder.device;
        let pool = device.images(Lodging::Local);
        let new = texture.spec.with_info(|info| pool.create(info)).ok()?;
        device.budget.took(from.size.max(NEW_BLOCK));
        self.move_texture(texture, Lodging::Local, new).ok()
    }

    /// Copies a texture to a new image like the one that it has. What is recorded from now on uses that one, and the old one goes
    /// once the GPU is done with the frame. Returns the step that copies.
    fn move_texture(&mut self, texture: &Arc<Texture>, to: Lodging, new: Image) -> Result<u64> {
        let device: &'static Device = self.builder.device;
        let Shape::Texture {
            size, mips, layers, ..
        } = texture.shape
        else {
            // SAFETY: nobody has seen the new image.
            unsafe { device.images(to).destroy(new) };
            return Err("not a texture".into());
        };
        self.builder.end_step();
        let (mut uses, mut barrier) = (Uses::default(), Barrier::default());
        let tracker = &self.builder.tracker;
        let step = tracker.step();
        let old_uses = texture.uses.get_mut(self.turn);
        let noted = tracker
            .note(old_uses, Use::CopySource, &mut barrier)
            .and_then(|()| tracker.note(&mut uses, Use::CopyTarget, &mut barrier));
        if noted.is_err() {
            self.builder.tracker.skip();
            // SAFETY: nobody has seen the new image.
            unsafe { device.images(to).destroy(new) };
            return Err("a texture that moves in the middle of a step".into());
        }
        let first = self.builder.frame.copies.len();
        let regions = (0..mips).map(|level| {
            let [width, height, depth] = mip(size, level);
            let part = vk::ImageSubresourceLayers {
                aspect_mask: texture.aspects(),
                mip_level: level,
                base_array_layer: 0,
                layer_count: layers,
            };
            vk::ImageCopy2::default()
                .src_subresource(part)
                .dst_subresource(part)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth,
                })
        });
        self.builder.frame.copies.extend(regions);
        let work = Work::Copy {
            from: texture.image(),
            to: new.image,
            regions: first..self.builder.frame.copies.len(),
        };
        // It gets its layout in front of the frame.
        device.expect(new.image, texture.aspects());
        self.builder.step(barrier, work);
        *texture.uses.get_mut(self.turn) = uses;
        let bytes = new.size();
        let old = texture.replace_image(to, new);
        // From one block to another is neither.
        if old.as_ref().is_some_and(|(from, _)| *from != to) {
            let moved = &device.moved[usize::from(to == Lodging::Local)];
            moved.fetch_add(bytes, Ordering::Relaxed);
        }
        device.discard(old.map(|(from, image)| {
            if from == Lodging::Local && image.is_alone() {
                device.leaving.fetch_add(image.size(), Ordering::Relaxed);
                Garbage::Leaving(image)
            } else {
                Garbage::Image(from, image)
            }
        }));
        Ok(step)
    }
}

/// The size of a block with room for many textures.
pub(crate) const NEW_BLOCK: u64 = 64 << 20;
