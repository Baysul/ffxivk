//! dxbc-spirv, through the C interface in `shim/dxbc_spirv.cpp`.

use crate::{Compiler, Result, binding};
use bytemuck::allocation::pod_collect_to_vec;
use libloading::{Library, Symbol};
use std::{
    ffi::c_void,
    path::{Path, PathBuf},
};

type DxbcCompile = unsafe extern "C" fn(*const c_void, usize, u32, *mut usize) -> *mut c_void;
type DxbcFree = unsafe extern "C" fn(*mut c_void);

pub struct DxbcSpirv {
    library: Library,
    fingerprint: Option<[u8; 32]>,
}

/// For a bare library name, checks next to the executable first (matching Windows DLL search order), then falls back to the
/// OS loader's standard search paths.
fn resolve(path: &Path) -> PathBuf {
    if path.is_relative()
        && path.parent().is_none_or(|dir| dir.as_os_str().is_empty())
        && let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let next = dir.join(path);
        if next.is_file() {
            return next;
        }
    }
    path.to_path_buf()
}

#[cfg(windows)]
fn module_path(address: *const c_void) -> Option<PathBuf> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt, ptr};
    const FROM_ADDRESS: u32 = 0x0000_0004;
    const UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(flags: u32, name: *const c_void, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, filename: *mut u16, size: u32) -> u32;
    }
    let mut module = ptr::null_mut();
    // SAFETY: `address` is a symbol inside the loaded library, which stays loaded for the duration of this call.
    let ok =
        unsafe { GetModuleHandleExW(FROM_ADDRESS | UNCHANGED_REFCOUNT, address, &raw mut module) };
    if ok == 0 || module.is_null() {
        return None;
    }
    let mut size = 512usize;
    loop {
        let mut buffer = vec![0u16; size];
        // SAFETY: `module` is valid and `buffer` has `size` UTF-16 elements.
        let written =
            unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), size as u32) } as usize;
        if written == 0 {
            return None;
        }
        if written < size {
            return Some(PathBuf::from(OsString::from_wide(&buffer[..written])));
        }
        if size >= 32_768 {
            return None;
        }
        size *= 2;
    }
}

#[cfg(unix)]
fn module_path(address: *const c_void) -> Option<PathBuf> {
    use std::{
        ffi::{CStr, OsStr},
        os::unix::ffi::OsStrExt,
        ptr,
    };
    let mut info = libc::Dl_info {
        dli_fname: ptr::null(),
        dli_fbase: ptr::null_mut(),
        dli_sname: ptr::null(),
        dli_saddr: ptr::null_mut(),
    };
    // SAFETY: `address` is a symbol inside the loaded library and `info` is a valid out-parameter.
    let ok = unsafe { libc::dladdr(address, &raw mut info) };
    if ok == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: `dladdr` succeeded and populated a NUL-terminated path.
    let name = unsafe { CStr::from_ptr(info.dli_fname) };
    Some(PathBuf::from(OsStr::from_bytes(name.to_bytes())))
}

#[cfg(not(any(windows, unix)))]
fn module_path(_address: *const c_void) -> Option<PathBuf> {
    None
}

fn fingerprint_of(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"ffxivk-dxbc-spirv-v1");
    for offset in [
        binding::CONSTANT_BUFFERS,
        binding::RESOURCES,
        binding::UNORDERED_ACCESS,
        binding::SAMPLERS,
    ] {
        hasher.update(&offset.to_le_bytes());
    }
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

impl DxbcSpirv {
    pub fn load(path: &Path) -> Result<Self> {
        let resolved = resolve(path);
        // SAFETY: the library is the shim, which has no initialisation with preconditions.
        let library = unsafe { Library::new(&resolved) }?;
        // SAFETY: verifying the entry point symbol inside the loaded library so we can query its actual loaded path.
        let compile_addr = unsafe {
            let compile: Symbol<DxbcCompile> = library.get(b"ffxivk_dxbc_compile")?;
            *compile as *const c_void
        };
        let actual = module_path(compile_addr).or_else(|| resolved.is_file().then_some(resolved));
        let fingerprint = actual
            .and_then(|file| std::fs::read(file).ok())
            .map(|bytes| fingerprint_of(&bytes));
        Ok(Self {
            library,
            fingerprint,
        })
    }

    /// Identifies this exact loaded compiler binary and binding layout, for invalidating cached SPIR-V when either changes.
    pub const fn fingerprint(&self) -> Option<[u8; 32]> {
        self.fingerprint
    }
}

impl Compiler for DxbcSpirv {
    fn name(&self) -> &'static str {
        "dxbc-spirv"
    }

    fn compile(&self, dxbc: &[u8], set: u32) -> Result<Vec<u32>> {
        // SAFETY: the types are those of the shim, and the result is freed after it is copied.
        unsafe {
            let compile: Symbol<DxbcCompile> = self.library.get(b"ffxivk_dxbc_compile")?;
            let free: Symbol<DxbcFree> = self.library.get(b"ffxivk_dxbc_free")?;
            let mut size = 0;
            let code = compile(dxbc.as_ptr().cast(), dxbc.len(), set, &mut size);
            if code.is_null() {
                return Err("rejected".into());
            }
            let spirv = pod_collect_to_vec(std::slice::from_raw_parts(code.cast::<u8>(), size));
            free(code);
            Ok(spirv)
        }
    }
}
