//! Looks at the render command queue from a hook on `ProcessCommands`.
//!
//! - Gate 0a: a census of the commands, and an audit of the D3D11 calls made around them.
//! - Gate 1: a recording of one whole frame, to replay without the game; see [`capture`].
//!
//! The census only reads. The other two write the vtable pointers of the objects they are given; see [`thunks`].

#[cfg(windows)]
mod audit;
#[cfg(windows)]
mod capture;
mod census;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod methods;
#[cfg(windows)]
mod queue;
#[cfg(windows)]
mod resources;
#[cfg(windows)]
mod state;
#[cfg(windows)]
mod thunks;

use census::Census;
use ffxivk_cmd_ir::{Address, CommandEntry};
use std::{
    ffi::c_void,
    sync::{Mutex, MutexGuard, PoisonError},
    time::Instant,
};

const VERSION: u32 = 3;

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
    audit::stop() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn ffxivk_probe_reset() {
    *census() = None;
    #[cfg(windows)]
    audit::start();
}

/// What [`ffxivk_probe_capture_begin`] needs to know. Texts are UTF-8.
#[cfg(windows)]
#[repr(C)]
pub struct CaptureRequest {
    /// The directory to write to, which exists.
    directory: *const u8,
    directory_length: usize,
    game_version: *const u8,
    game_version_length: usize,
    /// File names, one per line.
    modules: *const u8,
    modules_length: usize,
    module_base: u64,
    game_device: u64,
    immediate_context: u64,
    entries: u64,
    entry_count: u64,
    d3d_context: *mut c_void,
}

/// Starts to record the frame whose queue is about to run, on the same thread. Returns whether it does. If so,
/// [`ffxivk_probe_capture_end`] has to follow the original `ProcessCommands`.
///
/// # Safety
/// Every text is valid for its length, and the rest are the engine's own pointers.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffxivk_probe_capture_begin(request: *const CaptureRequest) -> bool {
    // SAFETY: the caller guarantees it.
    unsafe {
        let Some(request) = request.as_ref() else {
            return false;
        };
        let text = |start: *const u8, length| {
            String::from_utf8_lossy(std::slice::from_raw_parts(start, length)).into_owned()
        };
        let info = ffxivk_frame::Info {
            game_version: text(request.game_version, request.game_version_length),
            module_base: request.module_base,
            device: request.game_device,
            immediate_context: request.immediate_context,
            entries: request.entries,
            entry_count: request.entry_count as u32,
            modules: text(request.modules, request.modules_length)
                .lines()
                .map(str::to_owned)
                .collect(),
        };
        let directory = text(request.directory, request.directory_length);
        capture::begin(directory.as_ref(), info, request.d3d_context)
    }
}

/// Finishes the recording. The report says how it went.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "C" fn ffxivk_probe_capture_end() {
    capture::end();
}

/// The report of the last recorded frame, as [`ffxivk_probe_report`] gives the census.
///
/// # Safety
/// As for [`ffxivk_probe_report`].
#[cfg(windows)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffxivk_probe_capture_report(buffer: *mut u8, capacity: usize) -> usize {
    // SAFETY: the caller guarantees it.
    unsafe { copy_out(&capture::report(), buffer, capacity) }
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
    // SAFETY: the caller guarantees it.
    unsafe { copy_out(&report, buffer, capacity) }
}

/// Copies a text when it fits, and returns its length either way.
///
/// # Safety
/// `buffer` is null or has room for `capacity` bytes.
unsafe fn copy_out(report: &str, buffer: *mut u8, capacity: usize) -> usize {
    if !buffer.is_null() && report.len() <= capacity {
        // SAFETY: the caller guarantees `capacity` writable bytes, and the report fits.
        unsafe { buffer.copy_from_nonoverlapping(report.as_ptr(), report.len()) };
    }
    report.len()
}
