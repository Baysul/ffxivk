//! What is left to do when the game ends its process.

use crate::{choices, log};
use ffxivk_core::program::replace_import;
use std::{
    ptr,
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicPtr, Ordering},
    },
};
use windows::Win32::System::{
    LibraryLoader::GetModuleHandleW,
    Threading::{GetCurrentProcess, TerminateProcess},
};

/// `ExitProcess`, which does not return.
type Exit = unsafe extern "system" fn(u32);

/// What the game had in place of [`end`].
static ORIGINAL: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
/// Whether the libraries get no chance to clean up.
static IS_SUDDEN: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn end(code: u32) {
    // Otherwise a thread does that a moment later, which can be too late.
    choices::save_at_the_end();
    let original = ORIGINAL.load(Ordering::Acquire);
    if IS_SUDDEN.load(Ordering::Relaxed) {
        // SAFETY: this ends our own process, which is what the caller wants.
        unsafe { _ = TerminateProcess(GetCurrentProcess(), code) };
    } else if !original.is_null() {
        // SAFETY: this is what the game would have called, with the same argument.
        unsafe { std::mem::transmute::<*mut (), Exit>(original)(code) };
    }
    // Only if the system refuses that. Whoever calls this does not count on it to return.
    std::process::exit(code.cast_signed());
}

/// Has the player's last choices saved before the game ends its process. Returns whether that works.
pub fn watch() -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    *WORKS.get_or_init(|| {
        // SAFETY: the program of the process stays, and ours takes what `ExitProcess` does.
        let replaced = unsafe {
            GetModuleHandleW(None)
                .map_err(Into::into)
                .and_then(|program| {
                    let ours = end as *const ();
                    replace_import(program.0.cast(), c"ExitProcess", ours, &ORIGINAL)
                })
        };
        if let Err(error) = &replaced {
            log::write(format_args!("nobody hears when the game ends: {error}"));
        }
        replaced.is_ok()
    })
}

/// Has the process end without cleaning up the libraries. After Apex was used, that would end with an error, and the launcher would
/// say that the game crashed. The game has done everything of its own by then.
///
/// Dalamud and the plugins lose nothing by it: they are done when the game lets go of its framework, and Dalamud does nothing either
/// when its library hears that the process ends.
///
/// Returns whether that works.
pub fn without_cleaning() -> bool {
    IS_SUDDEN.store(true, Ordering::Relaxed);
    watch()
}
