//! vkd3d-shader behind the interface of the shader crate.

use bytemuck::allocation::pod_collect_to_vec;
use ffxivk_shaders::{Compiler, Result, binding};
use libloading::{Library, Symbol};
use std::{
    ffi::{CStr, c_char, c_void},
    path::Path,
    ptr::{null, null_mut},
};

const COMPILE_INFO: u32 = 0;
const INTERFACE_INFO: u32 = 1;
const SCAN_DESCRIPTOR_INFO: u32 = 2;
const SPIRV_TARGET_INFO: u32 = 4;
const SOURCE_DXBC_TPF: u32 = 1;
const TARGET_SPIRV_BINARY: u32 = 1;
const LOG_ERROR: u32 = 1;
const SRV: u32 = 0;
const UAV: u32 = 1;
const CBV: u32 = 2;
const RESOURCE_BUFFER: u32 = 1;
const FLAG_BUFFER: u32 = 1;
const FLAG_IMAGE: u32 = 2;
const VULKAN_1_1: u32 = 3;
const DEMOTE_TO_HELPER_INVOCATION: u32 = 1;
const VIEWPORT_INDEX_LAYER: u32 = 4;
const FLOAT_CONTROLS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct Code {
    code: *const c_void,
    size: usize,
}

#[repr(C)]
struct CompileOption {
    name: u32,
    value: u32,
}

const OPTIONS: &[CompileOption] = &[
    // Strip debug information.
    CompileOption { name: 1, value: 1 },
    // Raw and structured UAVs as storage buffers.
    CompileOption { name: 2, value: 1 },
    // API version 2.1, the library's own.
    CompileOption { name: 4, value: 21 },
];

#[repr(C)]
struct CompileInfo {
    kind: u32,
    next: *const c_void,
    source: Code,
    source_type: u32,
    target_type: u32,
    options: *const CompileOption,
    option_count: u32,
    log_level: u32,
    source_name: *const c_char,
}

#[repr(C)]
struct DescriptorInfo {
    kind: u32,
    space: u32,
    index: u32,
    resource_type: u32,
    data_type: u32,
    flags: u32,
    count: u32,
}

#[repr(C)]
struct ScanDescriptorInfo {
    kind: u32,
    next: *const c_void,
    descriptors: *mut DescriptorInfo,
    count: u32,
}

#[repr(C)]
struct ResourceBinding {
    kind: u32,
    space: u32,
    index: u32,
    visibility: u32,
    flags: u32,
    set: u32,
    binding: u32,
    count: u32,
}

#[repr(C)]
struct InterfaceInfo {
    kind: u32,
    next: *const c_void,
    bindings: *const ResourceBinding,
    binding_count: u32,
    push_constants: *const c_void,
    push_constant_count: u32,
    combined_samplers: *const c_void,
    combined_sampler_count: u32,
    uav_counters: *const c_void,
    uav_counter_count: u32,
}

#[repr(C)]
struct SpirvTargetInfo {
    kind: u32,
    next: *const c_void,
    entry_point: *const c_char,
    environment: u32,
    extensions: *const u32,
    extension_count: u32,
    parameters: *const c_void,
    parameter_count: u32,
    dual_source_blending: bool,
    output_swizzles: *const u32,
    output_swizzle_count: u32,
}

type VkdCompile = unsafe extern "C" fn(*const CompileInfo, *mut Code, *mut *mut c_char) -> i32;
type VkdScan = unsafe extern "C" fn(*const CompileInfo, *mut *mut c_char) -> i32;

pub struct Vkd3d {
    library: Library,
}

impl Vkd3d {
    pub fn load(path: &Path) -> Result<Self> {
        // SAFETY: vkd3d-shader has no initialisation with preconditions.
        let library = unsafe { Library::new(path) }?;
        Ok(Self { library })
    }

    fn info(dxbc: &[u8], next: *const c_void) -> CompileInfo {
        CompileInfo {
            kind: COMPILE_INFO,
            next,
            source: Code {
                code: dxbc.as_ptr().cast(),
                size: dxbc.len(),
            },
            source_type: SOURCE_DXBC_TPF,
            target_type: TARGET_SPIRV_BINARY,
            options: OPTIONS.as_ptr(),
            option_count: OPTIONS.len() as u32,
            log_level: LOG_ERROR,
            source_name: null(),
        }
    }

    /// Fails with the library's message when `result` is an error.
    ///
    /// # Safety
    /// `messages` is null or came from the library, and is not used again.
    unsafe fn check(&self, result: i32, messages: *mut c_char) -> Result<()> {
        // SAFETY: the caller guarantees it, and the type is that of vkd3d_shader.h.
        unsafe {
            let free: Symbol<unsafe extern "C" fn(*mut c_char)> =
                self.library.get(b"vkd3d_shader_free_messages")?;
            let text = if messages.is_null() {
                String::new()
            } else {
                CStr::from_ptr(messages).to_string_lossy().into_owned()
            };
            free(messages);
            if result < 0 {
                return Err(
                    format!("{result}: {}", text.lines().next().unwrap_or_default()).into(),
                );
            }
            Ok(())
        }
    }

    fn bindings(&self, dxbc: &[u8], set: u32) -> Result<Vec<ResourceBinding>> {
        let mut scan = ScanDescriptorInfo {
            kind: SCAN_DESCRIPTOR_INFO,
            next: null(),
            descriptors: null_mut(),
            count: 0,
        };
        let info = Self::info(dxbc, (&raw mut scan).cast_const().cast());
        // SAFETY: the types are those of vkd3d_shader.h, and the list is freed after it is read.
        unsafe {
            let run: Symbol<VkdScan> = self.library.get(b"vkd3d_shader_scan")?;
            let free: Symbol<unsafe extern "C" fn(*mut ScanDescriptorInfo)> = self
                .library
                .get(b"vkd3d_shader_free_scan_descriptor_info")?;
            let mut messages = null_mut();
            let result = run(&info, &mut messages);
            self.check(result, messages)?;
            let found = if scan.count == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(scan.descriptors, scan.count as usize)
            };
            let bindings = found
                .iter()
                .map(|found| ResourceBinding {
                    kind: found.kind,
                    space: found.space,
                    index: found.index,
                    visibility: 0,
                    flags: if found.kind == CBV || found.resource_type == RESOURCE_BUFFER {
                        FLAG_BUFFER
                    } else {
                        FLAG_IMAGE
                    },
                    set,
                    binding: found.index
                        + match found.kind {
                            CBV => binding::CONSTANT_BUFFERS,
                            SRV => binding::RESOURCES,
                            UAV => binding::UNORDERED_ACCESS,
                            _ => binding::SAMPLERS,
                        },
                    count: 1,
                })
                .collect();
            free(&mut scan);
            Ok(bindings)
        }
    }
}

impl Compiler for Vkd3d {
    fn name(&self) -> &'static str {
        "vkd3d-shader"
    }

    fn compile(&self, dxbc: &[u8], set: u32) -> Result<Vec<u32>> {
        let bindings = self.bindings(dxbc, set)?;
        let extensions = [
            DEMOTE_TO_HELPER_INVOCATION,
            VIEWPORT_INDEX_LAYER,
            FLOAT_CONTROLS,
        ];
        let target = SpirvTargetInfo {
            kind: SPIRV_TARGET_INFO,
            next: null(),
            entry_point: null(),
            environment: VULKAN_1_1,
            extensions: extensions.as_ptr(),
            extension_count: extensions.len() as u32,
            parameters: null(),
            parameter_count: 0,
            dual_source_blending: false,
            output_swizzles: null(),
            output_swizzle_count: 0,
        };
        let interface = InterfaceInfo {
            kind: INTERFACE_INFO,
            next: (&raw const target).cast(),
            bindings: bindings.as_ptr(),
            binding_count: bindings.len() as u32,
            push_constants: null(),
            push_constant_count: 0,
            combined_samplers: null(),
            combined_sampler_count: 0,
            uav_counters: null(),
            uav_counter_count: 0,
        };
        let info = Self::info(dxbc, (&raw const interface).cast());
        // SAFETY: the types are those of vkd3d_shader.h, and the result is freed after it is copied.
        unsafe {
            let compile: Symbol<VkdCompile> = self.library.get(b"vkd3d_shader_compile")?;
            let free: Symbol<unsafe extern "C" fn(*mut Code)> =
                self.library.get(b"vkd3d_shader_free_shader_code")?;
            let mut code = Code {
                code: null(),
                size: 0,
            };
            let mut messages = null_mut();
            let result = compile(&info, &mut code, &mut messages);
            self.check(result, messages)?;
            let spirv = pod_collect_to_vec(std::slice::from_raw_parts(
                code.code.cast::<u8>(),
                code.size,
            ));
            free(&mut code);
            Ok(spirv)
        }
    }
}
