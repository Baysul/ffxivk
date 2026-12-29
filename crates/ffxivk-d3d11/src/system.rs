//! The D3D11 that is installed in the system, which is DXVK.

use std::{ffi::c_void, sync::OnceLock};
use windows::{
    Win32::{
        Foundation::{E_FAIL, HMODULE},
        System::{
            LibraryLoader::{GetProcAddress, LoadLibraryW},
            SystemInformation::GetSystemDirectoryW,
        },
    },
    core::{Error, HSTRING, PCSTR, Result, s},
};

/// This library has the same name, so the other one needs its whole path.
fn library() -> Result<HMODULE> {
    static LIBRARY: OnceLock<usize> = OnceLock::new();
    let module = *LIBRARY.get_or_init(|| {
        let mut path = [0; 260];
        // SAFETY: the buffer is as long as the function is told.
        let length = unsafe { GetSystemDirectoryW(Some(&mut path)) } as usize;
        let path = String::from_utf16_lossy(path.get(..length).unwrap_or_default());
        // SAFETY: this is the library that the game would have loaded without this one.
        let module = unsafe { LoadLibraryW(&HSTRING::from(format!("{path}\\d3d11.dll"))) };
        module.map_or(0, |module| module.0.addr())
    });
    if module == 0 {
        return Err(Error::new(E_FAIL, "the system has no D3D11"));
    }
    Ok(HMODULE(std::ptr::with_exposed_provenance_mut(module)))
}

/// A function of that library.
pub fn function(name: PCSTR) -> Result<*const c_void> {
    // SAFETY: the library stays loaded, and the name is a string.
    let function = unsafe { GetProcAddress(library()?, name) };
    function
        .map(|function| function as *const c_void)
        .ok_or_else(|| Error::new(E_FAIL, "the system's D3D11 lacks a function"))
}

pub const CREATE_DEVICE: PCSTR = s!("D3D11CreateDevice");
pub const CREATE_DEVICE_AND_SWAP_CHAIN: PCSTR = s!("D3D11CreateDeviceAndSwapChain");
pub const CORE_CREATE_DEVICE: PCSTR = s!("D3D11CoreCreateDevice");
pub const ON_12_CREATE_DEVICE: PCSTR = s!("D3D11On12CreateDevice");
