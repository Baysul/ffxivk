//! Takes the place of `d3d11.dll` next to the game.
//!
//! The game gets a D3D11 device whose objects are our Vulkan resources, and the engine's render command queue goes to
//! `ffxivk-backend` instead of D3D11. If anything about the game is not as expected, or if `FFXIVK=dxvk` is set, everything
//! goes to the system's D3D11 instead, as if this library were not there.

#![cfg(windows)]

mod anti_lag;
mod antialiasing;
mod apex;
mod between;
mod choices;
mod context;
mod control;
mod deferred;
mod device;
mod display;
mod dlss;
mod ending;
mod engine;
mod exit;
mod immediate;
mod interfaces;
mod listener;
mod listing;
mod live;
mod log;
mod objects;
mod overlay;
mod pacing;
mod pictures;
mod present;
mod reshade;
mod screen;
mod sharing;
mod stretch;
mod submit;
mod system;
mod techniques;
mod times;
mod tones;
mod upscale;

use engine::{ENGINE, Engine};
use ffxivk_cmd_ir::object::ShaderBuffer;
use ffxivk_core::program::Searched;
use ffxivk_gpu::gpu::{self, Choice};
use interfaces::IDXGIVkInteropAdapter;
use libmimalloc_sys::{mi_option_destroy_on_exit, mi_option_set};
use mimalloc::MiMalloc;
use std::{
    ffi::c_void,
    mem::transmute,
    sync::atomic::{AtomicBool, Ordering},
};
use windows::{
    Win32::{
        Foundation::E_INVALIDARG,
        Graphics::{
            Direct3D::{D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0},
            Dxgi::IDXGIAdapter,
        },
    },
    core::{HRESULT, Interface},
};

/// Wine's heap has a lock, and takes a good part of the time in which the render thread builds a frame.
#[global_allocator]
static ALLOCATOR: MiMalloc = MiMalloc;

type CreateDevice = unsafe extern "system" fn(
    *mut c_void,
    i32,
    *mut c_void,
    u32,
    *const D3D_FEATURE_LEVEL,
    u32,
    u32,
    *mut *mut c_void,
    *mut D3D_FEATURE_LEVEL,
    *mut *mut c_void,
) -> HRESULT;

/// Whether to draw with our own renderer. The game asks for a device once, before anybody else can.
fn is_wanted() -> bool {
    static ASKED: AtomicBool = AtomicBool::new(false);
    !ASKED.swap(true, Ordering::Relaxed)
        && std::env::var_os("FFXIVK").is_none_or(|wanted| wanted != "dxvk")
}

/// Whether the program does not have to be the game. That is for programs that replay a frame.
fn is_for_all() -> bool {
    std::env::var_os("FFXIVK").is_some_and(|wanted| wanted == "always")
}

/// Whether the engine gets our version of a part that has nothing to do with drawing. `FFXIVK_ENGINE` has the names of those
/// that it does not get, with commas between them, or `off` for all.
fn is_wanted_in_engine(name: &str) -> bool {
    !std::env::var("FFXIVK_ENGINE").is_ok_and(|unwanted| is_named(&unwanted, name))
}

fn is_named(names: &str, name: &str) -> bool {
    names.split(',').any(|part| part == name || part == "off")
}

/// The Vulkan device behind an adapter. Its description would be enough if OptiScaler did not tell the game that it is
/// another GPU.
fn choose(adapter: &IDXGIAdapter) -> ffxivk_backend::Result<Choice> {
    if let Ok(adapter) = adapter.cast::<IDXGIVkInteropAdapter>() {
        let (mut instance, mut physical) = Default::default();
        // SAFETY: both are valid to write to, and the adapter keeps its instance alive.
        return unsafe {
            adapter.GetVulkanHandles(&raw mut instance, &raw mut physical);
            Ok(Choice::Identity(gpu::identity(instance, physical)?))
        };
    }
    // SAFETY: this only asks for a description.
    let description = unsafe { adapter.GetDesc() }?;
    Ok(Choice::Ids {
        vendor: description.VendorId,
        device: description.DeviceId,
    })
}

fn start(adapter: &IDXGIAdapter) -> ffxivk_backend::Result<()> {
    /// For [`mi_option_destroy_on_exit`]: clean up nothing. The engine can still need its memory after us.
    const NEVER: std::ffi::c_long = 2;
    // SAFETY: this only changes a number.
    unsafe { mi_option_set(mi_option_destroy_on_exit, NEVER) };
    let choice = choose(adapter)?;
    let start = |shader_buffer| live::start(choice, shader_buffer);
    if is_for_all() {
        return start(ShaderBuffer::RECORDED);
    }
    let program = Searched::current()?;
    let engine = Engine::find(&program)?;
    start(engine.shader_buffer)?;
    choices::load();
    let engine = ENGINE.get_or_init(|| engine);
    // SAFETY: the game makes its device before it starts its render thread, and before it asks for DLSS.
    unsafe {
        engine.redirect()?;
        if let Err(error) = dlss::offer(&program) {
            log::write(format_args!("no DLSS for the game: {error}"));
        }
        for (name, installed) in ffxivk_engine_opt::install(&program, is_wanted_in_engine) {
            match installed {
                Ok(()) => log::write(format_args!("engine: {name} are ours")),
                Err(error) => log::write(format_args!("engine: {name} stay as they are: {error}")),
            }
        }
    }
    if listing::is_wanted() {
        // SAFETY: the game makes one device.
        match unsafe { listing::install() } {
            Ok(()) => log::write(format_args!("lists of DLLs are faster")),
            Err(error) => log::write(format_args!("lists of DLLs are not all faster: {error}")),
        }
    }
    anti_lag::install();
    overlay::upscaling::find(&program);
    // Before the first frame, everything becomes what the player chose.
    live::live().state().choose_between();
    control::choose_again();
    reshade::load();
    if let Err(error) = control::start() {
        log::write(format_args!("nothing can be changed from outside: {error}"));
    }
    Ok(())
}

/// # Safety
/// As for the function of the same name in D3D11.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D11CreateDevice(
    adapter: *mut c_void,
    driver: i32,
    software: *mut c_void,
    flags: u32,
    levels: *const D3D_FEATURE_LEVEL,
    level_count: u32,
    version: u32,
    device: *mut *mut c_void,
    level: *mut D3D_FEATURE_LEVEL,
    context: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the caller has to give an adapter or null.
    if let Some(adapter) = unsafe { IDXGIAdapter::from_raw_borrowed(&adapter) }
        && is_wanted()
    {
        match start(adapter) {
            Ok(()) => {
                let made = device::create(adapter.clone(), flags);
                // SAFETY: the caller has to give pointers that are null or valid.
                unsafe {
                    if !level.is_null() {
                        level.write(D3D_FEATURE_LEVEL_11_0);
                    }
                    if !context.is_null() {
                        let made = device::context();
                        context.write(made.map_or(std::ptr::null_mut(), Interface::into_raw));
                    }
                    if !device.is_null() {
                        device.write(made.into_raw());
                    }
                }
                return HRESULT(0);
            }
            Err(error) => log::write(format_args!("DXVK draws the game: {error}")),
        }
    }
    match system::function(system::CREATE_DEVICE) {
        // SAFETY: this is the function with these arguments.
        Ok(function) => unsafe {
            transmute::<*const c_void, CreateDevice>(function)(
                adapter,
                driver,
                software,
                flags,
                levels,
                level_count,
                version,
                device,
                level,
                context,
            )
        },
        Err(error) => error.code(),
    }
}

type CreateDeviceAndSwapChain = unsafe extern "system" fn(
    *mut c_void,
    i32,
    *mut c_void,
    u32,
    *const D3D_FEATURE_LEVEL,
    u32,
    u32,
    *const c_void,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut D3D_FEATURE_LEVEL,
    *mut *mut c_void,
) -> HRESULT;

/// The game does not use it, but others in its process can.
///
/// # Safety
/// As for the function of the same name in D3D11.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D11CreateDeviceAndSwapChain(
    adapter: *mut c_void,
    driver: i32,
    software: *mut c_void,
    flags: u32,
    levels: *const D3D_FEATURE_LEVEL,
    level_count: u32,
    version: u32,
    description: *const c_void,
    swap_chain: *mut *mut c_void,
    device: *mut *mut c_void,
    level: *mut D3D_FEATURE_LEVEL,
    context: *mut *mut c_void,
) -> HRESULT {
    match system::function(system::CREATE_DEVICE_AND_SWAP_CHAIN) {
        // SAFETY: this is the function with these arguments.
        Ok(function) => unsafe {
            transmute::<*const c_void, CreateDeviceAndSwapChain>(function)(
                adapter,
                driver,
                software,
                flags,
                levels,
                level_count,
                version,
                description,
                swap_chain,
                device,
                level,
                context,
            )
        },
        Err(error) => error.code(),
    }
}

type CoreCreateDevice = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    i32,
    *mut c_void,
    u32,
    *const D3D_FEATURE_LEVEL,
    u32,
    u32,
    *mut *mut c_void,
    *mut D3D_FEATURE_LEVEL,
) -> HRESULT;

/// As above. The system's D3D10, which Direct2D uses, takes it from whatever library has this name.
///
/// # Safety
/// As for the function of the same name in D3D11.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D11CoreCreateDevice(
    factory: *mut c_void,
    adapter: *mut c_void,
    driver: i32,
    software: *mut c_void,
    flags: u32,
    levels: *const D3D_FEATURE_LEVEL,
    level_count: u32,
    version: u32,
    device: *mut *mut c_void,
    level: *mut D3D_FEATURE_LEVEL,
) -> HRESULT {
    match system::function(system::CORE_CREATE_DEVICE) {
        // SAFETY: this is the function with these arguments.
        Ok(function) => unsafe {
            transmute::<*const c_void, CoreCreateDevice>(function)(
                factory,
                adapter,
                driver,
                software,
                flags,
                levels,
                level_count,
                version,
                device,
                level,
            )
        },
        Err(error) => error.code(),
    }
}

type On12CreateDevice = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *const D3D_FEATURE_LEVEL,
    u32,
    *const *mut c_void,
    u32,
    u32,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut D3D_FEATURE_LEVEL,
) -> HRESULT;

/// As above.
///
/// # Safety
/// As for the function of the same name in D3D11.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D11On12CreateDevice(
    device_12: *mut c_void,
    flags: u32,
    levels: *const D3D_FEATURE_LEVEL,
    level_count: u32,
    queues: *const *mut c_void,
    queue_count: u32,
    nodes: u32,
    device: *mut *mut c_void,
    context: *mut *mut c_void,
    level: *mut D3D_FEATURE_LEVEL,
) -> HRESULT {
    if device_12.is_null() {
        return E_INVALIDARG;
    }
    match system::function(system::ON_12_CREATE_DEVICE) {
        // SAFETY: this is the function with these arguments.
        Ok(function) => unsafe {
            transmute::<*const c_void, On12CreateDevice>(function)(
                device_12,
                flags,
                levels,
                level_count,
                queues,
                queue_count,
                nodes,
                device,
                context,
                level,
            )
        },
        Err(error) => error.code(),
    }
}
