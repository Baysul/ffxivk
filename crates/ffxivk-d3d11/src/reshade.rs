//! ReShade's effects, over the finished scene and under the UI.
//!
//! ReShade usually changes the system's functions for graphics, watches what a game does with them, and draws when a frame is
//! shown. Here it does none of that: it gets our device, and is told when the scene is finished and where its depth is. So the UI
//! stays as it is, and no add-on has to find it. Its own window still comes last, on top of everything.
//!
//! The user has to put ReShade next to the game's program. Its settings, presets and effects are the ones that are there.

use crate::{
    device,
    engine::ENGINE,
    live::{MEMORY, POINTERS},
    log,
    objects::address,
};
use ffxivk_backend::{Result, builder::Objects as _};
use ffxivk_cmd_ir::{
    Address, Memory as _,
    context::{Bound, Data},
    object::SwapChain,
    state::Stage,
};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};
use windows::{
    Win32::{
        Foundation::{FreeLibrary, HMODULE},
        Graphics::{
            Direct3D::D3D11_SRV_DIMENSION_TEXTURE2D,
            Direct3D11::*,
            Dxgi::{Common::*, IDXGISwapChain},
        },
        System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW},
    },
    core::{Interface, PCSTR, s, w},
};

/// `reshade::api::device_api::d3d11`
const D3D11: u32 = 0xB000;
/// Relative to the game's program, where ReShade looks for it, too.
const SETTINGS: &CStr = c"ReShade.ini";

/// A C++ object of ReShade's. Its first field leads to its functions.
#[repr(C)]
struct Object(*const *const c_void);

/// Where the functions are, in bytes. A compiler for Microsoft's C++ said so, from the headers of ReShade 6.9.1.
mod functions {
    /// Of `effect_runtime`.
    pub const QUEUE: usize = 64;
    pub const RENDER_EFFECTS: usize = 72;
    pub const ENUMERATE_UNIFORM_VARIABLES: usize = 152;
    pub const GET_ANNOTATION_STRING: usize = 216;
    pub const SET_UNIFORM_VALUE_FLOAT: usize = 264;
    pub const UPDATE_TEXTURE_BINDINGS: usize = 368;
    pub const ENUMERATE_TECHNIQUES: usize = 376;
    /// Of `command_queue`.
    pub const IMMEDIATE_COMMANDS: usize = 56;
}
/// The version of the interface that those are from. ReShade refuses add-ons that want a newer one than its own, and older
/// interfaces stay as they are.
const INTERFACE: u32 = 21;

/// What `GetProcAddress` returns, whatever it is really.
type Found = unsafe extern "system" fn() -> isize;
type Create = unsafe extern "system" fn(
    api: u32,
    device: *mut c_void,
    context: *mut c_void,
    swap_chain: *mut c_void,
    settings: *const c_char,
    to: *mut *mut Object,
) -> bool;
type UseRuntime = unsafe extern "system" fn(runtime: *mut Object);
type Register = unsafe extern "system" fn(module: HMODULE, version: u32) -> bool;
type Unregister = unsafe extern "system" fn(module: HMODULE);
type Get = unsafe extern "system" fn(object: *mut Object) -> *mut Object;
type RenderEffects =
    unsafe extern "system" fn(runtime: *mut Object, commands: *mut Object, target: u64, srgb: u64);
type UpdateBindings =
    unsafe extern "system" fn(runtime: *mut Object, meaning: *const c_char, view: u64, srgb: u64);

type Visit = unsafe extern "system" fn(runtime: *mut Object, thing: u64, to: *mut c_void);
type Enumerate = unsafe extern "system" fn(
    runtime: *mut Object,
    effect: *const c_char,
    visit: Visit,
    to: *mut c_void,
);
type GetAnnotation = unsafe extern "system" fn(
    runtime: *mut Object,
    variable: u64,
    name: *const c_char,
    to: *mut c_char,
    size: *mut usize,
) -> bool;
type SetUniform = unsafe extern "system" fn(
    runtime: *mut Object,
    variable: u64,
    values: *const f32,
    count: usize,
    first: usize,
);

struct Effects {
    create: Create,
    destroy: UseRuntime,
    present: UseRuntime,
    /// Null until there is a window, and after it changed.
    runtime: *mut Object,
    commands: *mut Object,
    /// It does not work with this window.
    has_failed: bool,
    /// What it has of [`Scene`] under each of [`MEANINGS`]: the texture, and the view that it got of it.
    shown: [Option<(Address, ID3D11ShaderResourceView)>; MEANINGS.len()],
    /// The texture that the scene was in, and views to draw to it as it is and in sRGB, for effects that want to.
    target: Option<(ID3D11Texture2D, [Option<ID3D11RenderTargetView>; 2])>,
}

/// The names that effects know textures of the game by.
const MEANINGS: [&CStr; 4] = [c"DEPTH", c"NORMALS", c"DECALS", c"MOTIONVECTORS"];

// SAFETY: the lock lets one thread at a time have it, and ReShade does not care which one.
unsafe impl Send for Effects {}

static IS_THERE: AtomicBool = AtomicBool::new(false);
static EFFECTS: Mutex<Option<Effects>> = Mutex::new(None);

fn effects() -> MutexGuard<'static, Option<Effects>> {
    EFFECTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether there are effects at all. Quick.
pub fn is_there() -> bool {
    IS_THERE.load(Ordering::Relaxed)
}

/// Whether `FFXIVK_RESHADE` is `on`.
pub fn is_wanted() -> bool {
    std::env::var_os("FFXIVK_RESHADE").is_some_and(|wanted| wanted == "on")
}

/// Loads ReShade if somebody wants it.
pub fn load() {
    if !is_wanted() {
        return;
    }
    // SAFETY: the user put this file there, and it is ReShade.
    match unsafe { Effects::load() } {
        Ok(loaded) => {
            *effects() = Some(loaded);
            IS_THERE.store(true, Ordering::Relaxed);
            log::write("ReShade is there");
        }
        Err(error) => log::write(format_args!("no ReShade: {error}")),
    }
}

/// The scene is finished in this texture, and nothing of the UI is there yet.
///
/// # Safety
/// The caller does not have the renderer's state: ReShade draws with our device.
pub unsafe fn render(target: &ID3D11Texture2D, scene: &Scene) {
    if let Some(effects) = &mut *effects() {
        // SAFETY: the caller guarantees it.
        unsafe { effects.render(target, scene) };
    }
}

/// The frame is finished, with the UI and everything of the plugins.
///
/// # Safety
/// As for [`render`].
pub unsafe fn present() {
    if let Some(effects) = &mut *effects() {
        // SAFETY: the caller guarantees it.
        unsafe { effects.present() };
    }
}

/// The window's back buffer goes away.
pub fn forget_window() {
    if let Some(effects) = &mut *effects() {
        effects.forget_window();
    }
}

impl Effects {
    /// # Safety
    /// `ReShade64.dll` is ReShade.
    unsafe fn load() -> Result<Self> {
        // SAFETY: the names end with a zero, and the caller guarantees the library. Its functions have these types.
        unsafe {
            // It reads these when it is loaded. We tell it what it would find out by changing the system's functions, and it has
            // no add-ons that need the network. The last one lets it start without a file with settings.
            for name in [
                "RESHADE_DISABLE_GRAPHICS_HOOK",
                "RESHADE_DISABLE_NETWORK_HOOK",
                "RESHADE_DISABLE_LOADING_CHECK",
            ] {
                std::env::set_var(name, "1");
            }
            // It counts on this one, and Wine does not always have it. The library stays, so ReShade gets the same.
            let compiler = LoadLibraryW(w!("d3dcompiler_47.dll"))
                .map_err(|error| format!("it needs d3dcompiler_47.dll: {error}"))?;
            if is_from_wine(compiler) {
                // Others may still find the right one.
                _ = FreeLibrary(compiler);
                return Err(
                    "it needs Microsoft's d3dcompiler_47.dll, and this one is Wine's".into(),
                );
            }
            let module = LoadLibraryW(w!("ReShade64.dll"))?;
            let find = |name: PCSTR| {
                GetProcAddress(module, name).ok_or("it has no functions for effects of others")
            };
            let register = find(s!("ReShadeRegisterAddon"))?;
            let register = std::mem::transmute::<Found, Register>(register);
            let unregister = find(s!("ReShadeUnregisterAddon"))?;
            let unregister = std::mem::transmute::<Found, Unregister>(unregister);
            let own = GetModuleHandleW(w!("d3d11.dll"))?;
            // This is only to ask for the version of the interface.
            if !register(own, INTERFACE) {
                return Err("it is older than 6.9, or has no support for add-ons".into());
            }
            unregister(own);
            Ok(Self {
                create: std::mem::transmute::<Found, Create>(find(s!(
                    "ReShadeCreateEffectRuntime"
                ))?),
                destroy: std::mem::transmute::<Found, UseRuntime>(find(s!(
                    "ReShadeDestroyEffectRuntime"
                ))?),
                present: std::mem::transmute::<Found, UseRuntime>(find(s!(
                    "ReShadeUpdateAndPresentEffectRuntime"
                ))?),
                runtime: ptr::null_mut(),
                commands: ptr::null_mut(),
                has_failed: false,
                shown: Default::default(),
                target: None,
            })
        }
    }

    /// # Safety
    /// As for [`render`].
    unsafe fn start(&mut self) -> Result<()> {
        let engine = ENGINE.get().ok_or("the engine is unknown")?;
        // SAFETY: the engine keeps its device and its swap chain for as long as it draws.
        unsafe {
            let place = Address(engine.device.read()).offset(ffxivk_cmd_ir::device::SWAP_CHAIN);
            let swap_chain: Option<Address> = MEMORY.value(place);
            let place = swap_chain.ok_or("no swap chain")?.offset(SwapChain::DXGI);
            let raw: Option<Address> = MEMORY.value(place);
            let raw = raw.ok_or("no swap chain")?.0 as *mut c_void;
            let swap_chain = IDXGISwapChain::from_raw_borrowed(&raw).ok_or("no swap chain")?;
            let device: ID3D11Device = swap_chain.GetDevice()?;
            let context = device.GetImmediateContext()?;
            let mut runtime = ptr::null_mut();
            let made = (self.create)(
                D3D11,
                device.as_raw(),
                context.as_raw(),
                swap_chain.as_raw(),
                SETTINGS.as_ptr(),
                &raw mut runtime,
            );
            if !made || runtime.is_null() {
                return Err("it does not work with this window".into());
            }
            let queue = function::<Get>(runtime, functions::QUEUE)(runtime);
            self.commands = function::<Get>(queue, functions::IMMEDIATE_COMMANDS)(queue);
            self.runtime = runtime;
        }
        log::write("ReShade draws its effects before the UI");
        Ok(())
    }

    /// # Safety
    /// As for [`render`].
    unsafe fn render(&mut self, target: &ID3D11Texture2D, scene: &Scene) {
        if self.runtime.is_null() {
            return;
        }
        if self
            .target
            .as_ref()
            .is_none_or(|(known, _)| known != target)
        {
            let views = [false, true].map(|is_srgb| {
                let view = drawable(target, is_srgb);
                view.inspect_err(|error| log::once(format_args!("ReShade: {error}")))
                    .ok()
            });
            self.target = Some((target.clone(), views));
        }
        let views = self.target.as_ref().map(|(_, views)| views);
        let [view, srgb] = [0, 1].map(|index| {
            let view = views.and_then(|views| views[index].as_ref());
            address(view).0
        });
        if view == 0 {
            return;
        }
        // SAFETY: the runtime is alive, and the caller guarantees the rest. ReShade's handles are the addresses of D3D11's
        // objects.
        unsafe {
            // Its own threads load effects, and may not notice any change until they are done. That only begins when a frame is
            // shown, so it does not begin now.
            if self.has_loaded() {
                self.show(scene);
            }
            let render = function::<RenderEffects>(self.runtime, functions::RENDER_EFFECTS);
            render(self.runtime, self.commands, view, srgb);
        }
    }

    /// Whether there are effects, and none is being loaded.
    ///
    /// # Safety
    /// The runtime is alive.
    unsafe fn has_loaded(&self) -> bool {
        unsafe extern "system" fn visit(_: *mut Object, _: u64, has_any: *mut c_void) {
            // SAFETY: this is the variable below.
            unsafe { has_any.cast::<bool>().write(true) };
        }
        let mut has_any = false;
        // SAFETY: the caller guarantees the runtime, which calls this before it returns.
        unsafe {
            let all = function::<Enumerate>(self.runtime, functions::ENUMERATE_TECHNIQUES);
            all(self.runtime, ptr::null(), visit, (&raw mut has_any).cast());
        }
        has_any
    }

    /// Tells ReShade where everything is that effects can want.
    ///
    /// # Safety
    /// As for [`render`].
    unsafe fn show(&mut self, scene: &Scene) {
        let views = [
            scene.depth(),
            scene.normals.as_ref(),
            scene.decals.as_ref(),
            scene.motion.as_ref(),
        ];
        for (place, view) in views.into_iter().enumerate() {
            // SAFETY: the caller guarantees it.
            unsafe { self.show_texture(place, view) };
        }
        if let Some(camera) = &scene.camera {
            log::once("ReShade gets the camera");
            // SAFETY: as above.
            unsafe { self.show_camera(camera) };
        }
    }

    /// # Safety
    /// As for [`render`].
    unsafe fn show_texture(&mut self, place: usize, view: Option<&ID3D11View>) {
        let meaning = MEANINGS[place];
        let texture = view.and_then(shown_by);
        let now = address(texture.as_ref());
        let shown = &mut self.shown[place];
        if shown.as_ref().map_or(Address(0), |(texture, _)| *texture) == now {
            return;
        }
        let view = texture.and_then(|texture| {
            let view = readable(&texture);
            view.inspect_err(|error| log::once(format_args!("ReShade: {error}")))
                .ok()
        });
        let handle = address(view.as_ref()).0;
        // SAFETY: the runtime is alive, and keeps the view until it gets another one.
        unsafe {
            let update =
                function::<UpdateBindings>(self.runtime, functions::UPDATE_TEXTURE_BINDINGS);
            update(self.runtime, meaning.as_ptr(), handle, handle);
        }
        let has_it = if handle == 0 { "has no" } else { "gets" };
        log::once(format_args!(
            "ReShade {has_it} {}",
            meaning.to_string_lossy()
        ));
        *shown = view.map(|view| (now, view));
    }

    /// Gives the matrices of the camera to all effects that ask for them. ReShade can load effects anew at any time between two
    /// frames, so nothing is remembered.
    ///
    /// # Safety
    /// As for [`render`].
    unsafe fn show_camera(&mut self, camera: &Camera) {
        unsafe extern "system" fn visit(runtime: *mut Object, variable: u64, camera: *mut c_void) {
            let mut name = [0_u8; 32];
            let mut size = name.len();
            // SAFETY: ReShade gives a runtime and a variable that are there, and what is below.
            unsafe {
                let camera = &*camera.cast::<Camera>().cast_const();
                let ask = function::<GetAnnotation>(runtime, functions::GET_ANNOTATION_STRING);
                let to = name.as_mut_ptr().cast();
                if !ask(runtime, variable, c"source".as_ptr(), to, &raw mut size) {
                    return;
                }
                let name = CStr::from_bytes_until_nul(&name).unwrap_or_default();
                let known = MATRICES.iter().find(|(known, _)| *known == name);
                if let Some((_, start)) = known {
                    let values = camera[*start..][..MATRIX].as_ptr();
                    let set = function::<SetUniform>(runtime, functions::SET_UNIFORM_VALUE_FLOAT);
                    set(runtime, variable, values, MATRIX, 0);
                }
            }
        }
        // SAFETY: the runtime is alive, and calls this before it returns.
        unsafe {
            let all = function::<Enumerate>(self.runtime, functions::ENUMERATE_UNIFORM_VARIABLES);
            all(
                self.runtime,
                ptr::null(),
                visit,
                ptr::from_ref(camera).cast_mut().cast(),
            );
        }
    }

    /// # Safety
    /// As for [`render`].
    unsafe fn present(&mut self) {
        if self.runtime.is_null() && !self.has_failed {
            // SAFETY: the caller guarantees it.
            if let Err(error) = unsafe { self.start() } {
                log::write(format_args!("no effects of ReShade: {error}"));
                self.has_failed = true;
            }
        }
        if self.runtime.is_null() {
            return;
        }
        // SAFETY: as above. Without a target, this only says that the effects had their turn. If they did not, the game did not
        // draw a frame, and the last one with its UI is still there.
        unsafe {
            let render = function::<RenderEffects>(self.runtime, functions::RENDER_EFFECTS);
            render(self.runtime, self.commands, 0, 0);
            (self.present)(self.runtime);
        }
    }

    fn forget_window(&mut self) {
        self.has_failed = false;
        self.commands = ptr::null_mut();
        let runtime = std::mem::replace(&mut self.runtime, ptr::null_mut());
        if !runtime.is_null() {
            // SAFETY: nobody uses it any more.
            unsafe { (self.destroy)(runtime) };
        }
        // It had these until now.
        self.shown = Default::default();
        self.target = None;
    }
}

/// Whether a library is one of Wine's own, which says so right behind its first header.
///
/// # Safety
/// The library is loaded.
unsafe fn is_from_wine(library: HMODULE) -> bool {
    const PLACE: usize = 0x40;
    const NAME: &[u8] = b"Wine builtin DLL";
    // SAFETY: the caller guarantees it, and every library starts with more than this.
    let start =
        unsafe { std::slice::from_raw_parts(library.0.cast::<u8>().byte_add(PLACE), NAME.len()) };
    start == NAME
}

/// One of the functions of an object of ReShade's.
///
/// # Safety
/// The object is alive, and has a function of this type there.
unsafe fn function<F: Copy>(object: *mut Object, offset: usize) -> F {
    const { assert!(size_of::<F>() == size_of::<*const c_void>()) };
    // SAFETY: the caller guarantees it.
    unsafe { (*object).0.byte_add(offset).cast::<F>().read() }
}

/// Takes hold of a view of the game's.
///
/// # Safety
/// It is alive, or null.
unsafe fn hold(view: Address) -> Option<ID3D11View> {
    let raw = view.0 as *mut c_void;
    // SAFETY: the caller guarantees it.
    unsafe { ID3D11View::from_raw_borrowed(&raw) }.cloned()
}

fn shown_by(view: &ID3D11View) -> Option<ID3D11Texture2D> {
    // SAFETY: the view is alive.
    unsafe { view.GetResource() }.ok()?.cast().ok()
}

/// The texture of a view.
///
/// # Safety
/// It is alive, or null.
pub unsafe fn texture_of(view: Address) -> Option<ID3D11Texture2D> {
    // SAFETY: the caller guarantees it.
    unsafe { hold(view) }.as_ref().and_then(shown_by)
}

fn description(texture: &ID3D11Texture2D) -> D3D11_TEXTURE2D_DESC {
    let mut description = D3D11_TEXTURE2D_DESC::default();
    // SAFETY: the pointer leads to a variable here.
    unsafe { texture.GetDesc(&mut description) };
    description
}

/// A view to draw to a texture, as it is or in sRGB.
fn drawable(texture: &ID3D11Texture2D, is_srgb: bool) -> Result<ID3D11RenderTargetView> {
    let device = device::device().ok_or("no device")?;
    let format = match (description(texture).Format, is_srgb) {
        (format, false) => format,
        (DXGI_FORMAT_R8G8B8A8_UNORM, true) => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        (DXGI_FORMAT_B8G8R8A8_UNORM, true) => DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        (other, true) => return Err(format!("a scene in the format {}", other.0).into()),
    };
    let wanted = D3D11_RENDER_TARGET_VIEW_DESC {
        Format: format,
        ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    let mut view = None;
    // SAFETY: the pointers lead to variables here.
    unsafe { device.CreateRenderTargetView(texture, Some(&wanted), Some(&mut view)) }?;
    // The game always gets an object, also if there is nothing in it.
    let is_there = POINTERS.target(address(view.as_ref())).is_some();
    let view = view.filter(|_| is_there);
    Ok(view.ok_or_else(|| format!("no view to draw to a scene in the format {}", format.0))?)
}

/// A view of a texture for shaders to read.
fn readable(texture: &ID3D11Texture2D) -> Result<ID3D11ShaderResourceView> {
    let device = device::device().ok_or("no device")?;
    let format = match description(texture).Format {
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => {
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        }
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        }
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => DXGI_FORMAT_R16_UNORM,
        other => other,
    };
    let wanted = D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D11_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
            },
        },
    };
    let mut view = None;
    // SAFETY: the pointers lead to variables here.
    unsafe { device.CreateShaderResourceView(texture, Some(&wanted), Some(&mut view)) }?;
    let is_there = POINTERS.view(address(view.as_ref())).is_some();
    let view = view.filter(|_| is_there);
    Ok(view.ok_or_else(|| format!("no view to read the format {}", format.0))?)
}

/// What effects can want to know about the scene. The game can throw away its views at any time, so this holds on to them.
///
/// The names are those that the effects for this game know, from an add-on that finds the same data by its shaders.
#[derive(Default)]
pub struct Scene {
    /// Views for depth, and how many draws there were with each. The one of the scene has the most.
    depths: Vec<(ID3D11View, u32)>,
    /// `NORMALS`: where the solid surfaces look, and `DECALS`: the same of everything over them that one can see through.
    normals: Option<ID3D11View>,
    decals: Option<ID3D11View>,
    /// `MOTIONVECTORS`
    motion: Option<ID3D11View>,
    camera: Option<Camera>,
    /// The next draw can say where the camera is.
    is_first_draw: bool,
    /// The next draw can be one to the targets for solid surfaces, or to those for others.
    next: Option<Surfaces>,
}

// SAFETY: D3D11's objects can be used from every thread, and ours are.
unsafe impl Send for Scene {}

/// The game keeps what it knows about each pixel in as many textures. Where a surface looks is in the first one.
#[derive(Clone, Copy)]
enum Surfaces {
    /// One more, for motion.
    Solid = 5,
    Clear = 4,
}

/// `g_CameraParameter`, or as much of it as anybody wants to know.
type Camera = [f32; 104];

/// Where the matrices are that effects can ask for, in numbers from the start. Each gets as many as there are in a whole matrix,
/// also if the game only has three rows of it, because the add-on does the same.
const MATRICES: [(&CStr, usize); 6] = [
    (c"mat_View", 0),
    (c"mat_ViewInv", 12),
    (c"mat_ViewProj", 24),
    (c"mat_ViewProjInv", 40),
    (c"mat_ProjInv", 56),
    (c"mat_Proj", 88),
];
const MATRIX: usize = 16;

impl Scene {
    /// The game draws to other targets now, in a window of this size.
    pub fn follow(&mut self, bound: &Bound, size: [u32; 2]) {
        let all = [Surfaces::Solid, Surfaces::Clear];
        let surfaces = all
            .into_iter()
            .find(|surfaces| *surfaces as usize == bound.target_count);
        let first = POINTERS.target(bound.targets[0]);
        let is_whole = first.is_some_and(|first| first.texture().flat_size() == Some(size));
        self.next = surfaces.filter(|_| is_whole && !bound.depth.is_null());
        self.is_first_draw |= matches!(self.next, Some(Surfaces::Solid));
    }

    /// Something was drawn, in a window of this size.
    pub fn draw(&mut self, bound: &Bound, size: [u32; 2]) {
        if std::mem::take(&mut self.is_first_draw) {
            self.camera = camera(bound);
            // Not every shader needs it.
            self.is_first_draw = self.camera.is_none();
        }
        let [_, _, width, height, ..] = bound.viewports[0];
        // The rest are shadows and reflections. If only a part of the texture is drawn to, the effects could not use it.
        if bound.depth.is_null() || [width, height] != size.map(|side| side as f32) {
            return;
        }
        if let Some(surfaces) = self.next.take() {
            // SAFETY: the engine keeps the targets of its queue alive until the queue is done.
            let first = unsafe { hold(bound.targets[0]) };
            match surfaces {
                Surfaces::Solid => self.normals = first,
                Surfaces::Clear => self.decals = first,
            }
        }
        // Nearly always, it is the same as before.
        let mut depths = self.depths.iter_mut().rev();
        match depths.find(|(view, _)| address(Some(view)) == bound.depth) {
            Some((_, draws)) => *draws += 1,
            // SAFETY: as above.
            None => self
                .depths
                .extend(unsafe { hold(bound.depth) }.map(|view| (view, 1))),
        }
    }

    pub fn dispatch(&mut self, bound: &Bound) {
        /// The start of the checksum of `ScreenSpaceVelocity`.
        const MOTION: [u8; 4] = [0x99, 0x89, 0xD0, 0x85];
        // It comes after the solid surfaces, and has the same size as those.
        if self.normals.is_none() {
            return;
        }
        let shader = POINTERS.shader(bound.stages[Stage::Compute as usize].shader);
        let to = bound.unordered[0];
        if shader.is_some_and(|shader| shader.is(MOTION)) && POINTERS.view(to).is_some() {
            // SAFETY: as in `draw`.
            self.motion = unsafe { hold(to) };
        }
    }

    fn depth(&self) -> Option<&ID3D11View> {
        let most = self.depths.iter().max_by_key(|(_, draws)| *draws);
        most.map(|(view, _)| view)
    }
}

/// Where the camera is, if the shaders of this draw get that.
fn camera(bound: &Bound) -> Option<Camera> {
    let stages = [Stage::Vertex, Stage::Pixel].map(|stage| &bound.stages[stage as usize]);
    let constants = stages.iter().flat_map(|stage| &stage.constants);
    let mut places = constants.filter_map(|constants| match constants.data {
        Data::Memory(place) if constants.size as usize >= size_of::<Camera>() => Some(place),
        _ => None,
    });
    places.find_map(|place| {
        let bytes = MEMORY.bytes(place, size_of::<Camera>())?;
        let mut camera = [0.0; _];
        for (number, bytes) in camera.iter_mut().zip(bytes.as_chunks().0) {
            *number = f32::from_le_bytes(*bytes);
        }
        is_camera(&camera).then_some(camera)
    })
}

/// Nothing says what constants mean, but no others are full of matrices that undo each other.
fn is_camera(numbers: &Camera) -> bool {
    let [view, view_back, whole, whole_back] =
        [(0, 3), (12, 3), (24, 4), (40, 4)].map(|(start, rows): (usize, usize)| {
            let mut matrix = [
                [0.0, 0.0, 0.0, 0.0],
                [0.0; 4],
                [0.0; 4],
                [0.0, 0.0, 0.0, 1.0],
            ];
            for (row, numbers) in matrix
                .iter_mut()
                .zip(numbers[start..].as_chunks::<4>().0)
                .take(rows)
            {
                row.copy_from_slice(numbers);
            }
            matrix
        });
    undo_each_other(&view, &view_back) && undo_each_other(&whole, &whole_back)
}

fn undo_each_other(one: &[[f32; 4]; 4], other: &[[f32; 4]; 4]) -> bool {
    /// Of the largest number that comes up on the way.
    const CLOSE: f32 = 1e-3;
    (0..4).all(|row| {
        (0..4).all(|column| {
            let parts = [0, 1, 2, 3].map(|k| one[row][k] * other[k][column]);
            let wanted = if row == column { 1.0 } else { 0.0 };
            let largest = parts
                .iter()
                .fold(1.0_f32, |most, part| most.max(part.abs()));
            (parts.iter().sum::<f32>() - wanted).abs() <= CLOSE * largest
        })
    })
}
