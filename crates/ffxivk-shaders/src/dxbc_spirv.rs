//! dxbc-spirv, through the C interface in `shim/dxbc_spirv.cpp`.

use crate::{Compiler, Result};
use bytemuck::allocation::pod_collect_to_vec;
use libloading::{Library, Symbol};
use std::{ffi::c_void, path::Path};

type DxbcCompile = unsafe extern "C" fn(*const c_void, usize, u32, *mut usize) -> *mut c_void;
type DxbcFree = unsafe extern "C" fn(*mut c_void);

pub struct DxbcSpirv {
    library: Library,
}

impl DxbcSpirv {
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: the library is the shim, which has no initialisation with preconditions.
        let library = unsafe { Library::new(path) }?;
        Ok(Self { library })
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
