//! Dalamud lists the DLLs of the process for almost every hook that a plugin makes, and no other hook can be made meanwhile.
//! .NET opens a handle to its own process for that, and asks for the name and the size of each DLL. To find it, Wine reads
//! its way through the DLLs before it, and asks its server for each read through such a handle, although it could read the
//! memory itself, as it does with the handle from `GetCurrentProcess`. With 500 DLLs, a list takes 1.9 seconds instead of 40
//! milliseconds. This gives Wine the other handle.

use ffxivk_core::program::{Result, replace_import};
use std::{
    ffi::{CStr, c_void},
    mem::transmute,
    ptr,
    sync::atomic::{AtomicPtr, Ordering},
};
use windows::{
    Win32::{
        Foundation::HANDLE,
        System::{
            LibraryLoader::GetModuleHandleW,
            Threading::{GetCurrentProcess, GetCurrentProcessId, GetProcessId},
        },
    },
    core::w,
};

struct Function {
    name: &'static CStr,
    ours: *const (),
    original: AtomicPtr<()>,
}

// SAFETY: the pointer is a function.
unsafe impl Sync for Function {}

/// The handle that Wine is fast with, if this one is for our own process.
fn faster(process: HANDLE) -> HANDLE {
    // SAFETY: both can be asked about any handle.
    let (own, is_own) = unsafe {
        let is_own = GetProcessId(process) == GetCurrentProcessId();
        (GetCurrentProcess(), is_own)
    };
    if is_own { own } else { process }
}

macro_rules! functions {
    ($($index:literal $name:ident($($argument:ident: $kind:ty),*);)*) => {
        $(
            /// # Safety
            /// As for the function of the same name in Windows.
            #[allow(non_snake_case)]
            unsafe extern "system" fn $name(process: HANDLE, $($argument: $kind),*) -> u32 {
                type Original = unsafe extern "system" fn(HANDLE, $($kind),*) -> u32;
                let original = FUNCTIONS[$index].original.load(Ordering::Acquire);
                // SAFETY: it takes these arguments, and was set before this could be called.
                unsafe { transmute::<*mut (), Original>(original)(faster(process), $($argument),*) }
            }
        )*

        static FUNCTIONS: [Function; [$($index),*].len()] = [$(Function {
            // They all exist, so there is no zero in them.
            name: match CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!(),
            },
            ours: $name as *const (),
            original: AtomicPtr::new(ptr::null_mut()),
        }),*];
    };
}

// What .NET asks about each DLL. All three return a number, or whether it worked. Not `K32EnumProcessModules`, although .NET
// gets the list itself from there: with the other handle, Wine follows the DLLs without reading them carefully, and could
// crash if one of them is unloaded at that moment. It also reads each of them only once.
functions! {
    0 K32GetModuleInformation(module: *mut c_void, information: *mut c_void, size: u32);
    1 K32GetModuleBaseNameW(module: *mut c_void, name: *mut u16, length: u32);
    2 K32GetModuleFileNameExW(module: *mut c_void, name: *mut u16, length: u32);
}

/// Only if the launcher wants it. The game then reaches its title sooner, and has to wait there for some plugins, unless
/// Dalamud was told to load them before the game.
pub fn is_wanted() -> bool {
    std::env::var_os("FFXIVK_FAST_MODULES").is_some_and(|wanted| wanted == "on")
}

/// # Safety
/// Nobody has called this before.
pub unsafe fn install() -> Result<()> {
    // SAFETY: every process has this DLL, and never unloads it.
    let kernel = unsafe { GetModuleHandleW(w!("kernel32.dll")) }?;
    for function in &FUNCTIONS {
        // SAFETY: ours take the same arguments. Each is right without the others.
        unsafe {
            replace_import(
                kernel.0.cast(),
                function.name,
                function.ours,
                &function.original,
            )
        }?;
    }
    Ok(())
}
