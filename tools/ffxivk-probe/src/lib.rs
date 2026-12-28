//! Gate 0a: a census of the render command queue, called from a hook on `ProcessCommands`, and an audit of the D3D11
//! calls made around it.
//!
//! The census only reads. The audit writes the vtable pointers of the objects it is given; see [`audit`].

#[cfg(windows)]
mod audit;
mod census;
#[cfg(windows)]
mod methods;

use census::Census;
use ffxivk_cmd_ir::{Address, CommandEntry};
use std::{
    ffi::c_void,
    sync::{Mutex, MutexGuard, PoisonError},
    time::Instant,
};

const VERSION: u32 = 2;

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

fn census() -> MutexGuard<'static, Option<Census>> {
    CENSUS.lock().unwrap_or_else(PoisonError::into_inner)
}

#[unsafe(no_mangle)]
pub extern "C" fn ffxivk_probe_version() -> u32 {
    VERSION
}

/// Counts one frame. Call it before the original `ProcessCommands`, on the same thread, and
/// [`ffxivk_probe_frame_end`] after.
///
/// # Safety
/// `game_device` is the engine's device and `entries` the `count` records passed to `ProcessCommands`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffxivk_probe_frame(
    game_device: *const c_void,
    entries: *const CommandEntry,
    count: u32,
) {
    if game_device.is_null() {
        return;
    }
    let start = Instant::now();
    let mut guard = census();
    let census = guard.get_or_insert_default();
    // SAFETY: the caller passes the engine's own pointers, valid while its render thread is in the hook.
    unsafe { census.frame(Address(game_device as u64), Address(entries as u64), count) };
    census.add_time(start.elapsed());
    #[cfg(windows)]
    audit::enter_queue();
}

#[unsafe(no_mangle)]
pub extern "C" fn ffxivk_probe_frame_end() {
    #[cfg(windows)]
    audit::leave_queue();
}

/// Starts auditing one of the objects listed in [`audit`]. Returns whether it is audited now.
///
/// # Safety
/// `object` implements the interface listed for `index`, and the caller holds a reference to it until
/// [`ffxivk_probe_detach`].
#[cfg(windows)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffxivk_probe_attach(index: u32, object: *mut c_void) -> bool {
    // SAFETY: the caller guarantees it.
    unsafe { audit::attach(index as usize, object) }
}

/// Stops the audit. Returns how many objects someone else had changed meanwhile.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "C" fn ffxivk_probe_detach() -> u32 {
    audit::detach() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn ffxivk_probe_reset() {
    *census() = None;
    #[cfg(windows)]
    audit::start();
}

/// Writes the report as UTF-8 JSON when it fits, and returns its length either way.
///
/// # Safety
/// `buffer` is null or has room for `capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffxivk_probe_report(buffer: *mut u8, capacity: usize) -> usize {
    #[cfg(windows)]
    let (calls, calls_dropped) = audit::to_json();
    #[cfg(not(windows))]
    let (calls, calls_dropped) = (String::from("[]"), 0);
    let report = census()
        .get_or_insert_default()
        .to_json(&calls, calls_dropped);
    if !buffer.is_null() && report.len() <= capacity {
        // SAFETY: the caller guarantees `capacity` writable bytes, and the report fits.
        unsafe { buffer.copy_from_nonoverlapping(report.as_ptr(), report.len()) };
    }
    report.len()
}
