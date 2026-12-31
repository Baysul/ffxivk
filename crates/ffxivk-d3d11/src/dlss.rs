//! Answers the game's calls to NVIDIA's library for DLSS (NGX) with FSR.
//!
//! The game already does what a temporal upscaler needs when DLSS is on: it draws the scene smaller and with jitter, has
//! motion vectors, and draws its UI at full size. It knows DLSS only through a few functions of NVIDIA's library that are
//! part of its program. We put ours in their place.

use crate::{
    between::Between,
    live::{MEMORY, live},
    log,
    objects::Pointers,
    overlay::numbers,
    upscale::{Upscalers, Upscaling, divided},
};
use ffxivk_backend::{Result, builder::Objects as _, resource::Texture};
use ffxivk_cmd_ir::{Address, Memory as _};
use ffxivk_core::{program::Searched, targets::dlss as targets};
use ffxivk_upscale::ngx::{FAILED, Parameters, SUCCESS, Status};
use std::{
    ffi::c_void,
    ptr,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError},
};
use windows::Win32::System::Threading::GetCurrentThreadId;

/// The number of DLSS among NVIDIA's features.
const SUPER_SAMPLING: u32 = 1;

static UPSCALERS: OnceLock<Upscalers> = OnceLock::new();

/// What there is for the game to use, if anything.
pub fn upscalers() -> Option<&'static Upscalers> {
    UPSCALERS.get()
}

/// Whether there is something for the game to use.
pub fn is_there() -> bool {
    upscalers().is_some()
}

/// Where the game keeps the address of what decides about the size of the scene, and in that, its four heights.
struct Sizes {
    manager: Address,
    heights: usize,
}

static SIZES: OnceLock<Sizes> = OnceLock::new();

/// Whether the game can be told to always draw at one size.
pub fn has_sizes() -> bool {
    SIZES.get().is_some()
}

fn find_sizes(program: &Searched) -> Result<Sizes> {
    let manager = program.at::<u8>(program.find(&targets::SIZES)?);
    let code = program.find(&targets::APPLIED_HEIGHT)?;
    let offset = |at: u32| -> Result<usize> {
        let bytes = program.read(code + at, size_of::<u32>());
        let bytes = bytes.ok_or("no offset")?;
        Ok(u32::from_le_bytes(bytes.as_slice().try_into()?) as usize)
    };
    let applied = offset(targets::APPLIED_HEIGHT_OFFSET)?;
    let height = offset(targets::HEIGHT_OFFSET)?;
    if !targets::HEIGHTS.contains(&applied) || applied % 8 != 0 || height != applied + 2 {
        return Err(format!("heights at {applied:#x} and {height:#x}").into());
    }
    Ok(Sizes {
        manager: Address(manager.addr() as u64),
        heights: applied,
    })
}

impl Sizes {
    /// Where the heights are, if what is there makes sense for a window of this height.
    fn place(&self, window: u32) -> Option<Address> {
        let manager = MEMORY.value::<Address>(self.manager)?;
        if manager.0 == 0 || manager.0 % 8 != 0 {
            return None;
        }
        let place = manager.offset(self.heights);
        let [applied, height, most, least] = MEMORY.value::<[u16; 4]>(place)?;
        let is_sensible = least > 0
            && least <= height
            && height <= most
            // It can have resolutions above that of the window.
            && u32::from(most) <= window.max(1) * 2
            && applied <= most.max(NEVER);
        is_sensible.then_some(place)
    }
}

/// A height that is never drawn.
const NEVER: u16 = 1;

/// What the game has of ours for its DLSS, and what it asked for last.
struct Asked {
    /// The object with the parameters, by its address, and the place that this was put in, in the game's own object for DLSS. 0 if
    /// there is none.
    given: usize,
    place: usize,
    /// The size of the window. 0 if it did not ask yet.
    size: [u32; 2],
    /// The thread that asks.
    thread: u32,
    /// The size of the scene that we told it. `None` if it decides.
    fixed: Option<[u32; 2]>,
}

static ASKED: Mutex<Asked> = Mutex::new(Asked {
    given: 0,
    place: 0,
    size: [0; 2],
    thread: 0,
    fixed: None,
});

fn asked() -> MutexGuard<'static, Asked> {
    ASKED.lock().unwrap_or_else(PoisonError::into_inner)
}

fn thread() -> u32 {
    // SAFETY: this only asks.
    unsafe { GetCurrentThreadId() }
}

impl Asked {
    /// Has the game use this size of the scene. After it asked, it only takes over the least one by itself. It takes over the
    /// largest one, too, when it applies a height, and it does that when the height is another one than it applied last. So that
    /// becomes one that never is.
    ///
    /// This is for the thread that asks.
    fn apply(&mut self, fixed: Option<[u32; 2]>) {
        let before = std::mem::replace(&mut self.fixed, fixed);
        if before.is_none() && fixed.is_none() {
            return;
        }
        let place = SIZES.get().and_then(|sizes| sizes.place(self.size[1]));
        let Some(place) = place else {
            log::once(
                "the game's heights are not what they should be, so the preset can come later",
            );
            return;
        };
        // SAFETY: the game's code has this offset for a number of this size in this object, which lives as long as the game, and what
        // is around it makes sense. Only this thread uses it.
        unsafe { (place.0 as *mut u16).write(NEVER) };
    }
}

/// Has the game ask for the size to draw at once more, because we would say something else now. It does that when the size of its
/// window is another one than the last time, which it remembers right before the address of the parameters. So it forgets that.
///
/// Only does something on the thread that asks, which is the game's main thread.
pub fn ask_again() {
    // Nobody can throw away the parameters meanwhile.
    let asked = asked();
    if asked.size == [0; 2] || asked.given == 0 {
        // It will still ask.
        return;
    }
    // Any other thread could look at the game's object while the game changes it.
    if asked.thread != thread() {
        log::once("somebody else than the game's main thread wants another size to draw at");
        return;
    }
    let place = Address(asked.place as u64);
    let remembered = Address(place.0.saturating_sub(size_of::<[u32; 2]>() as u64));
    let size = MEMORY.value::<[u32; 2]>(remembered);
    let is_it = MEMORY.value::<usize>(place) == Some(asked.given);
    if is_it && size == Some([0; 2]) {
        // It has not asked since the last time.
        return;
    }
    if !is_it || size != Some(asked.size) {
        log::once("the game only draws at another size after its next start");
        return;
    }
    // SAFETY: the game's object is still there, because it has the parameters, and this is what it is thought to be. Nobody else
    // than this thread uses it.
    unsafe { (remembered.0 as *mut [u32; 2]).write_unaligned([0; 2]) };
}

/// The game tells the upscaler the whole jitter of the camera, but moves the camera by 0.6 of it, and by less when it draws
/// smaller. No upscaler can make up for that, because it does not know. So with DLSS on, the camera moves by all of it:
///
/// ```text
/// addss xmm2, xmm2          ; what was there: twice the amplitude, because the screen goes from -1 to 1
/// cmp byte [rax + upscaler], 2
/// jne +8
/// movss xmm2, [rip + 4]
/// movaps xmm1, xmm2         ; what was there
/// ret
/// 2.0
/// ```
const fn whole_jitter(upscaler: u8) -> [u8; 26] {
    [
        0xF3, 0x0F, 0x58, 0xD2, //
        0x80, 0x78, upscaler, 0x02, //
        0x75, 0x08, //
        0xF3, 0x0F, 0x10, 0x15, 0x04, 0x00, 0x00, 0x00, //
        0x0F, 0x28, 0xCA, //
        0xC3, //
        0x00, 0x00, 0x00, 0x40,
    ]
}

/// Tells the game that it has DLSS, and answers for it from then on. Otherwise the game does not offer it, as on every other GPU
/// that is not NVIDIA's.
///
/// # Safety
/// The game is creating its device: it has not asked for DLSS yet.
pub unsafe fn offer(program: &Searched) -> Result<()> {
    let upscalers = Upscalers::load()?;
    let functions: [(&_, *const ()); 7] = [
        (&targets::INIT, init as *const ()),
        (&targets::PARAMETERS, parameters as *const ()),
        (
            &targets::DESTROY_PARAMETERS,
            destroy_parameters as *const (),
        ),
        (&targets::SHUTDOWN, shutdown as *const ()),
        (&targets::CREATE, create as *const ()),
        (&targets::RELEASE, release as *const ()),
        (&targets::EVALUATE, evaluate as *const ()),
    ];
    let mut places = Vec::new();
    for (signature, ours) in functions {
        places.push((program.find(signature)?, ours));
    }
    let vendor = program.find(&targets::VENDOR)?;
    let available = program.find(&targets::AVAILABLE)?;
    let upscaler = program.offset(&targets::UPSCALER)?;
    // The code above has the offset as one signed byte.
    let upscaler = i8::try_from(upscaler)?.cast_unsigned();
    let amplitude = program.find(&targets::AMPLITUDE)? + targets::AMPLITUDE_DOUBLED;
    log::write(format_args!(
        "DLSS is {}",
        upscalers.name(upscalers.chosen())
    ));
    match find_sizes(program) {
        Ok(sizes) => _ = SIZES.set(sizes),
        Err(error) => log::write(format_args!("presets do nothing: {error}")),
    }
    match Between::load() {
        Ok(between) => live().state().between = Some(between),
        Err(error) => log::write(format_args!("no frames in between: {error}")),
    }
    if UPSCALERS.set(upscalers).is_err() {
        return Err("it is there already".into());
    }
    // SAFETY: these are whole functions with the arguments of ours, and nothing runs them yet. The jump goes to code of the
    // same function that expects the same registers. No camera moves yet either, and its two instructions are done by ours.
    unsafe {
        // This can fail, and does nothing by itself.
        program
            .call_instead::<{ targets::AMPLITUDE_LENGTH }>(amplitude, &whole_jitter(upscaler))?;
        for (place, ours) in places {
            program.replace(place, ours)?;
        }
        // Until this last one, the game does not believe that it has DLSS, and calls none of them.
        let by = available.wrapping_sub(vendor + targets::VENDOR_NEXT);
        program.write(vendor + targets::VENDOR_JUMP, by.to_le_bytes())
    }
}

/// What the library says before anybody asks.
fn usual(parameters: &Parameters) {
    parameters.put("SuperSampling.Available", 1);
    parameters.put("SuperSampling.FeatureInitResult", SUCCESS);
    parameters.put("SuperSampling.NeedsUpdatedDriver", 0);
    parameters.put("SuperSampling.MinDriverVersionMajor", 0);
    parameters.put("SuperSampling.MinDriverVersionMinor", 0);
    parameters.put(
        "DLSSOptimalSettingsCallback",
        (optimal_settings as *const ()).expose_provenance(),
    );
}

/// One of our textures.
///
/// # Safety
/// The parameter is null, or a texture that stays alive for as long as the result is in use.
unsafe fn texture(parameters: &Parameters, name: &str) -> Result<Arc<Texture>> {
    let address: usize = parameters.number(name);
    // SAFETY: the caller guarantees it.
    let pointers = unsafe { Pointers::new() };
    let texture = pointers.texture(Address(address as u64));
    let texture = texture.ok_or_else(|| format!("no texture for {name}"))?;
    Ok(texture.clone())
}

unsafe extern "system" fn init(
    _app: u64,
    _folder: *const u16,
    _device: *const c_void,
    _info: *const c_void,
    _version: u32,
) -> Status {
    SUCCESS
}

unsafe extern "system" fn shutdown(_device: *const c_void) -> Status {
    SUCCESS
}

/// # Safety
/// `to` is valid to write to.
unsafe extern "system" fn parameters(to: *mut *mut Parameters) -> Status {
    let given = Box::into_raw(Box::new(Parameters::new(usual)));
    // SAFETY: the caller guarantees it.
    unsafe { to.write(given) };
    let mut asked = asked();
    (asked.given, asked.place) = (given.addr(), to.addr());
    SUCCESS
}

/// # Safety
/// These come from [`parameters`], and nobody uses them any more.
unsafe extern "system" fn destroy_parameters(parameters: *mut Parameters) -> Status {
    let mut asked = asked();
    if asked.given == parameters.addr() {
        (asked.given, asked.place) = (0, 0);
    }
    drop(asked);
    if !parameters.is_null() {
        // SAFETY: the caller guarantees it.
        drop(unsafe { Box::from_raw(parameters) });
    }
    SUCCESS
}

/// By how much each of NVIDIA's modes scales an axis, in the order of `NVSDK_NGX_PerfQuality_Value`: performance, balanced,
/// quality, ultra performance, ultra quality, and no scaling at all.
const RATIOS: [f32; 6] = [2.0, 1.7, 1.5, 3.0, 1.3, 1.0];
const ULTRA_PERFORMANCE: i32 = 3;
const NO_SCALING: i32 = 5;
/// The smallest size of the modes that can change it is half of what is shown, as with NVIDIA's library.
const LARGEST_RATIO: f32 = 2.0;

/// The size to draw at, for a size to show and a mode.
unsafe extern "system" fn optimal_settings(parameters: &Parameters) -> Status {
    let output = parameters.size("Width", "Height");
    if output.contains(&0) {
        return FAILED;
    }
    let mode: i32 = parameters.number("PerfQualityValue");
    let Some(ratio) = usize::try_from(mode).ok().and_then(|mode| RATIOS.get(mode)) else {
        return FAILED;
    };
    let setting = upscalers().map(Upscalers::setting);
    let fixed = setting.and_then(|setting| setting.size(output));
    if mode != NO_SCALING && !numbers::is_side_thread() {
        let mut asked = asked();
        (asked.size, asked.thread) = (output, thread());
        asked.apply(fixed);
    }
    // In a scene that the game never draws smaller, it takes this mode, and does not care for the size.
    let fixed = fixed.filter(|_| mode != NO_SCALING);
    let best = fixed.unwrap_or_else(|| divided(output, *ratio));
    // The game always asks for the balanced mode and stays between these two, by how long the GPU needs for a frame.
    let [least, most] = match mode {
        _ if fixed.is_some() => [best; 2],
        ULTRA_PERFORMANCE | NO_SCALING => [best; 2],
        _ => [divided(output, LARGEST_RATIO), output],
    };
    for (width, height, [x, y]) in [
        ("OutWidth", "OutHeight", best),
        (
            "DLSS.Get.Dynamic.Max.Render.Width",
            "DLSS.Get.Dynamic.Max.Render.Height",
            most,
        ),
        (
            "DLSS.Get.Dynamic.Min.Render.Width",
            "DLSS.Get.Dynamic.Min.Render.Height",
            least,
        ),
    ] {
        parameters.put(width, x);
        parameters.put(height, y);
    }
    parameters.put("Sharpness", 0.0_f32);
    SUCCESS
}

/// `NVSDK_NGX_Handle`, whose first field is a number.
///
/// The game lets go of it on one thread, while another one can still have a frame to upscale with it. So it stays for as long as the
/// process runs, and only what is in it goes away.
#[repr(C)]
struct Handle {
    id: u32,
    upscaling: Mutex<Option<Upscaling>>,
}

impl Handle {
    fn lock(&self) -> MutexGuard<'_, Option<Upscaling>> {
        self.upscaling
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Empties a handle when the GPU is done with the frame in which the game let go of it.
struct Released(&'static Handle);

impl Drop for Released {
    fn drop(&mut self) {
        let later = &live().device;
        // Nobody may wait here: whoever upscales now can wait for the renderer, which can be what drops this.
        match self.0.upscaling.try_lock() {
            // It can have been changed after that, for the player's last choice. So the GPU can still be working with it.
            Ok(mut upscaling) => later.discard_later(upscaling.take()),
            Err(TryLockError::Poisoned(error)) => later.discard_later(error.into_inner().take()),
            Err(TryLockError::WouldBlock) => later.discard_later(Self(self.0)),
        }
    }
}

/// # Safety
/// The parameters come from [`parameters`], and `to` is valid to write to.
unsafe extern "system" fn create(
    _context: *const c_void,
    feature: u32,
    parameters: &Parameters,
    to: *mut *mut Handle,
) -> Status {
    let made = match upscalers() {
        Some(upscalers) if feature == SUPER_SAMPLING => upscalers.start(
            parameters.size("OutWidth", "OutHeight"),
            parameters.number("DLSS.Feature.Create.Flags"),
            parameters.number::<i32>("PerfQualityValue") == NO_SCALING,
        ),
        _ => Err("there is no such feature".into()),
    };
    match made {
        Ok(upscaling) => {
            let handle = Handle {
                id: 1,
                upscaling: Mutex::new(Some(upscaling)),
            };
            // SAFETY: the caller guarantees it.
            unsafe { to.write(Box::into_raw(Box::new(handle))) };
            SUCCESS
        }
        Err(error) => {
            log::write(format_args!("no upscaling: {error}"));
            // SAFETY: as above.
            unsafe { to.write(ptr::null_mut()) };
            FAILED
        }
    }
}

/// # Safety
/// The handle comes from [`create`].
unsafe extern "system" fn release(handle: *const Handle) -> Status {
    // SAFETY: the caller guarantees it, and handles stay.
    if let Some(handle) = unsafe { handle.as_ref() } {
        live().device.discard_later(Released(handle));
    }
    SUCCESS
}

/// Upscales a frame.
///
/// # Safety
/// The parameters come from [`parameters`], and their textures are alive. The handle comes from [`create`].
unsafe extern "system" fn evaluate(
    _context: *const c_void,
    handle: *const Handle,
    parameters: &Parameters,
    _progress: *const c_void,
) -> Status {
    // SAFETY: the caller guarantees it.
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return FAILED;
    };
    if live().problem().is_some() {
        return FAILED;
    }
    let mut upscaling = handle.lock();
    let Some(upscaling) = &mut *upscaling else {
        log::once("a frame is not upscaled: the game let go of the upscaler");
        return FAILED;
    };
    // SAFETY: as above.
    let done = unsafe { upscale(upscaling, parameters) };
    match done {
        Ok(()) => SUCCESS,
        Err(error) => {
            log::once(format_args!("a frame is not upscaled: {error}"));
            upscaling.forget();
            FAILED
        }
    }
}

/// # Safety
/// As for [`evaluate`].
unsafe fn upscale(upscaling: &mut Upscaling, parameters: &Parameters) -> Result<()> {
    let pair = |x: &str, y: &str| [parameters.number(x), parameters.number(y)];
    // SAFETY: the caller guarantees the textures.
    let frame = unsafe {
        crate::upscale::Frame {
            color: texture(parameters, "Color")?,
            depth: texture(parameters, "Depth")?,
            motion: texture(parameters, "MotionVectors")?,
            output: texture(parameters, "Output")?,
            output_object: Address(parameters.number::<usize>("Output") as u64),
            jitter: pair("Jitter.Offset.X", "Jitter.Offset.Y"),
            motion_scale: pair("MV.Scale.X", "MV.Scale.Y"),
            size: parameters.size(
                "DLSS.Render.Subrect.Dimensions.Width",
                "DLSS.Render.Subrect.Dimensions.Height",
            ),
            is_new_scene: parameters.number::<i32>("Reset") != 0,
        }
    };
    let corners = [
        (
            "DLSS.Input.Color.Subrect.Base.X",
            "DLSS.Input.Color.Subrect.Base.Y",
        ),
        (
            "DLSS.Input.Depth.Subrect.Base.X",
            "DLSS.Input.Depth.Subrect.Base.Y",
        ),
        (
            "DLSS.Input.MV.Subrect.Base.X",
            "DLSS.Input.MV.Subrect.Base.Y",
        ),
        ("DLSS.Output.Subrect.Base.X", "DLSS.Output.Subrect.Base.Y"),
    ];
    if corners.iter().any(|(x, y)| parameters.size(x, y) != [0; 2]) {
        return Err("only a part of a texture, from its middle".into());
    }
    upscaling.run(&frame)
}
