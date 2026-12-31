//! AMD's Anti-Lag 2: the driver holds the game back before it begins with a frame, if that frame would only wait for the GPU later.
//! So what the player does is in the picture sooner. The game shows no fewer frames for it.
//!
//! The driver has to be asked right before the game reads its input. In each frame, the game's main thread first looks whether
//! there is a message. If there is, it takes that one and looks again, up to ten times. So the first look of a frame is the only one
//! that comes right after another look.

use crate::{choices, live::live, log, overlay::numbers};
use ash::vk;
use ffxivk_core::program::replace_import;
use std::{
    collections::VecDeque,
    mem::transmute,
    ptr,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicPtr, Ordering},
    },
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::HWND,
        System::LibraryLoader::GetModuleHandleW,
        UI::WindowsAndMessaging::{MSG, PM_REMOVE},
    },
    core::BOOL,
};

type Peek = unsafe extern "system" fn(*mut MSG, HWND, u32, u32, u32) -> BOOL;

static ORIGINAL: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static IS_THERE: AtomicBool = AtomicBool::new(false);
/// The game only looked for a message the last time.
static HAS_LOOKED: AtomicBool = AtomicBool::new(false);
/// The driver knows that it should do it.
static IS_ON: AtomicBool = AtomicBool::new(false);
/// When the driver let the game begin with the last frames, the oldest first.
static BEGUN: Mutex<VecDeque<Instant>> = Mutex::new(VecDeque::new());

/// How many frames the main thread can be ahead, and some more.
const REMEMBERED: usize = 8;

fn begun() -> MutexGuard<'static, VecDeque<Instant>> {
    BEGUN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether the driver can do it, and the game asks.
pub fn is_there() -> bool {
    IS_THERE.load(Ordering::Relaxed)
}

/// When the game began with a frame, if it was held back before. Without that, it was at `handed`: then the engine handed over the
/// frame before it.
pub fn begun_after(handed: Instant, now: Instant) -> Instant {
    /// The two threads go on at the same time after that.
    const LEEWAY: Duration = Duration::from_micros(500);
    if !IS_ON.load(Ordering::Relaxed) {
        return handed;
    }
    let mut begun = begun();
    while begun.front().is_some_and(|mark| *mark + LEEWAY < handed) {
        begun.pop_front();
    }
    begun
        .front()
        .copied()
        .filter(|mark| *mark < now)
        .map_or(handed, |mark| mark.max(handed))
}

/// Has the game ask, if the driver can do it. `FFXIVK_ANTI_LAG=off` says that nobody may have it.
pub fn install() {
    let is_forbidden = std::env::var_os("FFXIVK_ANTI_LAG").is_some_and(|wanted| wanted == "off");
    if is_forbidden || live().device.gpu.anti_lag().is_none() {
        return;
    }
    // SAFETY: the game's program stays, and ours takes what `PeekMessageW` does.
    let replaced = unsafe {
        GetModuleHandleW(None)
            .map_err(Into::into)
            .and_then(|program| {
                let ours = peek as *const ();
                replace_import(program.0.cast(), c"PeekMessageW", ours, &ORIGINAL)
            })
    };
    match replaced {
        Ok(()) => IS_THERE.store(true, Ordering::Relaxed),
        Err(error) => log::write(format_args!("no Anti-Lag: {error}")),
    }
}

/// # Safety
/// As for `PeekMessageW`.
unsafe extern "system" fn peek(
    message: *mut MSG,
    window: HWND,
    first: u32,
    last: u32,
    remove: u32,
) -> BOOL {
    // Others could ask for messages of their own threads.
    if numbers::is_main_thread() {
        let looks = remove & PM_REMOVE.0 == 0;
        if HAS_LOOKED.swap(looks, Ordering::Relaxed) && looks {
            begin();
        }
    }
    let original = ORIGINAL.load(Ordering::Acquire);
    // SAFETY: it was set before this could be called, and the caller guarantees the rest.
    unsafe { transmute::<*mut (), Peek>(original)(message, window, first, last, remove) }
}

/// The game begins with a frame.
fn begin() {
    let is_wanted = choices::get().anti_lag && live().problem().is_none();
    let was_on = IS_ON.swap(is_wanted, Ordering::Relaxed);
    if !is_wanted && !was_on {
        return;
    }
    let Some(anti_lag) = live().device.gpu.anti_lag() else {
        return;
    };
    let mode = if is_wanted {
        vk::AntiLagModeAMD::ON
    } else {
        vk::AntiLagModeAMD::OFF
    };
    // SAFETY: the device stays until the process ends, and has the extension. This waits until the game should go on.
    unsafe { anti_lag.anti_lag_update(&vk::AntiLagDataAMD::default().mode(mode)) };
    if is_wanted != was_on {
        let state = if is_wanted { "on" } else { "off" };
        log::write(format_args!("Anti-Lag is {state}"));
    }
    let mut begun = begun();
    if !is_wanted {
        begun.clear();
        return;
    }
    if begun.len() >= REMEMBERED {
        begun.pop_front();
    }
    begun.push_back(Instant::now());
}
