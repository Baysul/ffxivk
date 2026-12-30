//! When frames were really on the screen. The window system says that a few frames later (`VK_EXT_present_timing`).

use crate::{live::live, log};
use ash::{TaggedStructure as _, ext, khr, vk};
use std::{
    collections::VecDeque,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// How many frames the driver remembers for us.
const ROOM: usize = 32;
/// How many times are asked for at once.
const AT_ONCE: usize = 8;
/// A frame that is off by more is a visible jerk.
const VISIBLE: f64 = 3.0;

/// What is asked for: the moment when the screen begins to show the frame.
const STAGE: vk::PresentStageFlagsEXT = vk::PresentStageFlagsEXT::IMAGE_FIRST_PIXEL_OUT;

/// What happened to the frames of the game's window.
pub fn seen() -> MutexGuard<'static, Seen> {
    static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
    SEEN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The least time between two refreshes of the screen with the game's window, in nanoseconds. 0 if nobody knows.
static SHORTEST: AtomicU64 = AtomicU64::new(0);

/// The least time between two refreshes of the screen with the game's window, or nothing if nobody knows.
pub fn shortest() -> Duration {
    Duration::from_nanos(SHORTEST.load(Ordering::Relaxed))
}

/// The window gets another swap chain, and can be on another screen.
pub fn forget() {
    SHORTEST.store(0, Ordering::Relaxed);
}

/// Knows whether windows can say when a frame was shown.
pub struct Clock {
    timing: ext::present_timing::Device,
    surfaces: khr::get_surface_capabilities2::Instance,
}

impl Clock {
    pub fn new() -> Option<Self> {
        let gpu = live().device.gpu;
        gpu.has_present_timing().then(|| Self {
            timing: ext::present_timing::Device::load(gpu.instance(), gpu.device()),
            surfaces: khr::get_surface_capabilities2::Instance::load(gpu.entry(), gpu.instance()),
        })
    }

    /// Whether this window can.
    ///
    /// # Safety
    /// The surface is alive.
    pub unsafe fn can(&self, surface: vk::SurfaceKHR) -> bool {
        let mut ids = vk::SurfaceCapabilitiesPresentId2KHR::default();
        let mut timing = vk::PresentTimingSurfaceCapabilitiesEXT::default();
        let mut limits = vk::SurfaceCapabilities2KHR::default()
            .push(&mut ids)
            .push(&mut timing);
        let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(surface);
        let physical = live().device.gpu.physical();
        // SAFETY: the caller guarantees the surface, and the extensions are there.
        let asked = unsafe {
            self.surfaces
                .get_physical_device_surface_capabilities2(physical, &info, &mut limits)
        };
        asked.is_ok()
            && ids.present_id2_supported != 0
            && timing.present_timing_supported != 0
            && timing.present_stage_queries.contains(STAGE)
    }

    /// What a swap chain has to be made with for this.
    pub const FLAGS: vk::SwapchainCreateFlagsKHR = vk::SwapchainCreateFlagsKHR::from_raw(
        vk::SwapchainCreateFlagsKHR::PRESENT_TIMING_EXT.as_raw()
            | vk::SwapchainCreateFlagsKHR::PRESENT_ID_2.as_raw(),
    );

    /// # Safety
    /// The swap chain is alive, and was made with [`Self::FLAGS`].
    pub unsafe fn watch(self, chain: vk::SwapchainKHR) -> Option<Watch> {
        // The first one is enough. There are only a few kinds of clocks.
        let (mut kinds, mut domains) = ([vk::TimeDomainKHR::default(); 8], [0; 8]);
        let mut list = vk::SwapchainTimeDomainPropertiesEXT {
            time_domain_count: domains.len() as u32,
            p_time_domains: kinds.as_mut_ptr(),
            p_time_domain_ids: domains.as_mut_ptr(),
            ..Default::default()
        };
        // SAFETY: the caller guarantees the swap chain, and there is room for as many as the list says.
        let asked = unsafe {
            self.timing
                .set_swapchain_present_timing_queue_size(chain, ROOM as u32)
                .and_then(|()| {
                    let ask = self.timing.fp().get_swapchain_time_domain_properties;
                    let device = self.timing.device();
                    ask(device, chain, &mut list, std::ptr::null_mut()).result()
                })
        };
        match asked {
            Ok(()) | Err(vk::Result::INCOMPLETE) => {
                let known = &domains[..domains.len().min(list.time_domain_count as usize)];
                known.first().map(|domain| Watch {
                    timing: self.timing,
                    domain: *domain,
                    measured: *domain,
                    next: 1,
                    waiting: VecDeque::new(),
                    last: None,
                })
            }
            Err(error) => {
                log::once(format_args!(
                    "the window does not say when it shows frames: {error}"
                ));
                None
            }
        }
    }
}

/// The frames of one swap chain.
pub struct Watch {
    timing: ext::present_timing::Device,
    /// The clock that is asked for, and the one of the last answer.
    domain: u64,
    measured: u64,
    next: u64,
    /// The numbers of the frames whose times are not known yet, and when the game began with them.
    waiting: VecDeque<(u64, Option<Instant>)>,
    /// The last one that was shown: when, in nanoseconds of its own clock, and when the game began with it.
    last: Option<(u64, Option<Instant>)>,
}

impl Watch {
    /// The number of the next frame, and the clock for its time. `None` if the driver cannot remember more.
    pub fn present(
        &mut self,
        begun: Option<Instant>,
    ) -> (u64, Option<vk::PresentTimingInfoEXT<'static>>) {
        let number = self.next;
        self.next += 1;
        if self.waiting.len() + 2 > ROOM {
            return (number, None);
        }
        self.waiting.push_back((number, begun));
        let info = vk::PresentTimingInfoEXT::default()
            .time_domain_id(self.domain)
            .present_stage_queries(STAGE);
        (number, Some(info))
    }

    /// This frame was not given to the window after all.
    pub fn failed(&mut self, number: u64) {
        self.waiting.retain(|(waiting, _)| *waiting != number);
    }

    /// Learns when the last frames were shown.
    ///
    /// # Safety
    /// The swap chain is alive, and this is from it.
    pub unsafe fn ask(&mut self, chain: vk::SwapchainKHR, seen: &mut Seen) {
        let mut stages = [vk::PresentStageTimeEXT::default(); AT_ONCE];
        let mut times = stages
            .each_mut()
            .map(|stage| vk::PastPresentationTimingEXT {
                present_stage_count: 1,
                p_present_stages: stage,
                ..Default::default()
            });
        let info = vk::PastPresentationTimingInfoEXT::default().swapchain(chain);
        let mut properties = vk::PastPresentationTimingPropertiesEXT {
            presentation_timing_count: AT_ONCE as u32,
            p_presentation_timings: times.as_mut_ptr(),
            ..Default::default()
        };
        // SAFETY: the caller guarantees the swap chain, and there is room for as many as are asked for.
        let asked = unsafe {
            self.timing
                .get_past_presentation_timing(&info, &mut properties)
        };
        // There can be more than fit.
        if !matches!(asked, Ok(()) | Err(vk::Result::INCOMPLETE)) {
            return;
        }
        let count = properties.presentation_timing_count as usize;
        for index in 0..count.min(AT_ONCE) {
            let time = &times[index];
            // The window system can take another clock, for example on another screen.
            if std::mem::replace(&mut self.measured, time.time_domain_id) != time.time_domain_id {
                self.last = None;
            }
            let shown = (time.present_stage_count > 0).then_some(stages[index].time);
            self.shown(time.present_id, shown.filter(|&shown| shown != 0), seen);
        }
        let mut refresh = vk::SwapchainTimingPropertiesEXT::default();
        // SAFETY: the caller guarantees the swap chain.
        let asked = unsafe {
            self.timing
                .get_swapchain_timing_properties(chain, &mut refresh, None)
        };
        if asked.is_ok() {
            seen.refresh = Some((refresh.refresh_duration, refresh.refresh_interval));
            SHORTEST.store(refresh.refresh_duration, Ordering::Relaxed);
        }
    }

    fn shown(&mut self, number: u64, time: Option<u64>, seen: &mut Seen) {
        let Some(index) = self
            .waiting
            .iter()
            .position(|(waiting, _)| *waiting == number)
        else {
            return;
        };
        let (_, begun) = self.waiting[index];
        // The driver forgets those before it in order.
        self.waiting.drain(..=index);
        let Some(time) = time else {
            seen.never += 1;
            return;
        };
        if let Some((last, last_begun)) = self.last.replace((time, begun)) {
            let apart = time.saturating_sub(last) as f64 / 1e6;
            seen.apart.push(apart);
            if let (Some(begun), Some(last_begun)) = (begun, last_begun) {
                let counted = begun.saturating_duration_since(last_begun).as_secs_f64() * 1e3;
                seen.off.push((apart - counted).abs());
            }
        }
    }
}

/// What was seen since the last line in the log.
pub struct Seen {
    /// Milliseconds between one frame on the screen and the next.
    apart: Vec<f64>,
    /// By how many milliseconds that was another time than the game counted with.
    off: Vec<f64>,
    /// Frames without a time. Nearly all of them were replaced by a newer one before the screen had time for them.
    never: u32,
    /// The least time between two refreshes, and what the window system says about the real one.
    refresh: Option<(u64, u64)>,
    held: Duration,
    frames: u32,
    /// When the last frame was given to the window, and when the game began with it.
    last: Option<(Instant, Instant)>,
    /// As `off`, for the times when frames were given to the window.
    given: Vec<f64>,
}

impl Seen {
    const fn new() -> Self {
        Self {
            apart: Vec::new(),
            off: Vec::new(),
            never: 0,
            refresh: None,
            held: Duration::ZERO,
            frames: 0,
            last: None,
            given: Vec::new(),
        }
    }

    /// A frame is given to the window, after it was held back for this long.
    pub fn frame(&mut self, begun: Option<Instant>, given: Instant, held: Duration) {
        self.held += held;
        self.frames += 1;
        let last = std::mem::replace(&mut self.last, begun.map(|begun| (given, begun)));
        if let (Some(begun), Some((last, last_begun))) = (begun, last) {
            let apart = given.saturating_duration_since(last).as_secs_f64();
            let counted = begun.saturating_duration_since(last_begun).as_secs_f64();
            self.given.push((apart - counted).abs() * 1e3);
        }
    }

    /// The line for the log, and everything starts again.
    pub fn take(&mut self, over: Duration) -> Option<String> {
        let seen = std::mem::replace(self, Self::new());
        self.refresh = seen.refresh;
        self.last = seen.last;
        if seen.frames == 0 {
            return None;
        }
        let held = seen.held.as_secs_f64() * 1e3 / f64::from(seen.frames);
        let [apart, off, given] =
            [seen.apart, seen.off, seen.given].map(|values| Spread::of(values, over));
        let given = format!("given to the window off by {given}, held back for {held:.2}");
        if apart.half == 0.0 {
            return Some(format!("{given}; it does not say when it shows frames"));
        }
        let screen = match seen.refresh {
            Some((least, u64::MAX)) => {
                format!("waits for frames, at least {:.2} ms", least as f64 / 1e6)
            }
            Some((least, 0)) => format!("takes {:.2} ms, or waits for frames", least as f64 / 1e6),
            Some((_, always)) => format!("takes {:.2} ms", always as f64 / 1e6),
            None => "is unknown".into(),
        };
        Some(format!(
            "{given}; on the screen off by {off}, {apart} apart, {} without a time, most likely never shown; the screen {screen}",
            seen.never,
        ))
    }
}

/// How long something took: half, 90 % and 99 % of the times are under these, in milliseconds.
struct Spread {
    half: f64,
    most: f64,
    nearly_all: f64,
    /// How many are longer than what can be seen, each second.
    visible: f64,
}

impl Spread {
    fn of(mut values: Vec<f64>, over: Duration) -> Self {
        values.sort_unstable_by(f64::total_cmp);
        let last = values.len().saturating_sub(1) as f64;
        let at = |share: f64| values.get((last * share) as usize).copied();
        let [half, most, nearly_all] = [0.5, 0.9, 0.99].map(|share| at(share).unwrap_or(0.0));
        let visible = values.iter().filter(|value| **value > VISIBLE).count();
        Self {
            half,
            most,
            nearly_all,
            visible: visible as f64 / over.as_secs_f64(),
        }
    }
}

impl std::fmt::Display for Spread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            half,
            most,
            nearly_all,
            visible,
        } = self;
        write!(
            f,
            "{half:.2}/{most:.2}/{nearly_all:.2} ({visible:.1} a second over {VISIBLE})"
        )
    }
}
