//! Answers the game's calls to NVIDIA's library for DLSS (NGX) with FSR.
//!
//! The game already does what a temporal upscaler needs when DLSS is on: it draws the scene smaller and with jitter, has
//! motion vectors, and draws its UI at full size. It knows DLSS only through a few functions of NVIDIA's library that are
//! part of its program. We put ours in their place.

use crate::{
    between::Between,
    live::live,
    log,
    objects::Pointers,
    upscale::{Fsr, Upscaling},
};
use ffxivk_backend::{Result, builder::Objects as _, resource::Texture};
use ffxivk_cmd_ir::Address;
use ffxivk_core::{program::Searched, targets::dlss as targets};
use std::{
    collections::HashMap,
    ffi::{CStr, c_char, c_void},
    ptr,
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

/// `NVSDK_NGX_Result`. Everything that starts with `0xBAD` is a failure.
type Status = u32;
const SUCCESS: Status = 1;
const FAILED: Status = 0xBAD0_0000;
const UNKNOWN_PARAMETER: Status = FAILED | 16;

/// The number of DLSS among NVIDIA's features.
const SUPER_SAMPLING: u32 = 1;

static FSR: OnceLock<Fsr> = OnceLock::new();

/// Whether FSR is there for the game to use.
pub fn is_there() -> bool {
    FSR.get().is_some()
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

/// Tells the game that it has DLSS, and answers for it from then on. Without AMD's library, the game does not offer it, as
/// on every other GPU that is not NVIDIA's.
///
/// # Safety
/// The game is creating its device: it has not asked for DLSS yet.
pub unsafe fn offer(program: &Searched) -> Result<()> {
    let fsr = Fsr::load()?;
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
    log::write(format_args!("DLSS is FSR {}", fsr.version.name));
    match Between::load() {
        Ok(between) => live().state().between = Some(between),
        Err(error) => log::write(format_args!("no frames in between: {error}")),
    }
    if FSR.set(fsr).is_err() {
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

/// What the game and the library tell each other, by name.
#[derive(Debug, Clone, Copy)]
enum Value {
    Whole(i64),
    Fraction(f64),
    Pointer(usize),
}

impl Value {
    const fn whole(self) -> i64 {
        match self {
            Self::Whole(value) => value,
            Self::Fraction(value) => value as i64,
            Self::Pointer(value) => value as i64,
        }
    }

    const fn fraction(self) -> f64 {
        match self {
            Self::Whole(value) => value as f64,
            Self::Fraction(value) => value,
            Self::Pointer(_) => 0.0,
        }
    }

    const fn pointer(self) -> usize {
        match self {
            Self::Pointer(value) => value,
            Self::Whole(value) => value as usize,
            Self::Fraction(_) => 0,
        }
    }
}

/// `NVSDK_NGX_Parameter`, a C++ object with nothing but virtual functions.
#[repr(C)]
struct Parameters {
    vtable: &'static Vtable,
    values: Mutex<HashMap<String, Value>>,
}

type Set<T> = unsafe extern "system" fn(&Parameters, *const c_char, T);
type Get<T> = unsafe extern "system" fn(&Parameters, *const c_char, *mut T) -> Status;

/// Microsoft's compiler puts functions of the same name together, in the opposite order of their declaration.
#[repr(C)]
struct Vtable {
    set_pointer: Set<usize>,
    set_resource_12: Set<usize>,
    set_resource_11: Set<usize>,
    set_i32: Set<i32>,
    set_u32: Set<u32>,
    set_f64: Set<f64>,
    set_f32: Set<f32>,
    set_u64: Set<u64>,
    get_pointer: Get<usize>,
    get_resource_12: Get<usize>,
    get_resource_11: Get<usize>,
    get_i32: Get<i32>,
    get_u32: Get<u32>,
    get_f64: Get<f64>,
    get_f32: Get<f32>,
    get_u64: Get<u64>,
    reset: unsafe extern "system" fn(&Parameters),
}

/// The game reads some of these through their places in the table.
const _: () = {
    assert!(std::mem::offset_of!(Vtable, get_i32) == 0x58);
    assert!(std::mem::offset_of!(Vtable, get_u32) == 0x60);
};

static VTABLE: Vtable = Vtable {
    set_pointer: set::<usize>,
    set_resource_12: set::<usize>,
    set_resource_11: set::<usize>,
    set_i32: set::<i32>,
    set_u32: set::<u32>,
    set_f64: set::<f64>,
    set_f32: set::<f32>,
    set_u64: set::<u64>,
    get_pointer: get::<usize>,
    get_resource_12: get::<usize>,
    get_resource_11: get::<usize>,
    get_i32: get::<i32>,
    get_u32: get::<u32>,
    get_f64: get::<f64>,
    get_f32: get::<f32>,
    get_u64: get::<u64>,
    reset,
};

/// A type that a parameter can have.
trait Parameter: Copy {
    fn into_value(self) -> Value;
    fn from_value(value: Value) -> Self;
}

macro_rules! parameters {
    ($($kind:ty: $variant:ident($wide:ty) $read:ident;)*) => {$(
        impl Parameter for $kind {
            fn into_value(self) -> Value {
                Value::$variant(self as $wide)
            }

            fn from_value(value: Value) -> Self {
                value.$read() as Self
            }
        }
    )*};
}

parameters! {
    i32: Whole(i64) whole;
    u32: Whole(i64) whole;
    u64: Whole(i64) whole;
    f32: Fraction(f64) fraction;
    f64: Fraction(f64) fraction;
    usize: Pointer(usize) pointer;
}

/// # Safety
/// The name is a string, as for all of these functions.
unsafe extern "system" fn set<T: Parameter>(this: &Parameters, name: *const c_char, value: T) {
    // SAFETY: the caller guarantees it.
    let name = unsafe { CStr::from_ptr(name) };
    this.put(&name.to_string_lossy(), value);
}

/// # Safety
/// As above, and `to` is valid to write to.
unsafe extern "system" fn get<T: Parameter>(
    this: &Parameters,
    name: *const c_char,
    to: *mut T,
) -> Status {
    // SAFETY: the caller guarantees it.
    let name = unsafe { CStr::from_ptr(name) };
    let Some(value) = this.take(&name.to_string_lossy()) else {
        return UNKNOWN_PARAMETER;
    };
    // SAFETY: as above.
    unsafe { to.write(value) };
    SUCCESS
}

unsafe extern "system" fn reset(this: &Parameters) {
    this.start();
}

impl Parameters {
    fn new() -> Self {
        let new = Self {
            vtable: &VTABLE,
            values: Mutex::default(),
        };
        new.start();
        new
    }

    /// What the library says before anybody asks.
    fn start(&self) {
        self.lock().clear();
        self.put("SuperSampling.Available", 1);
        self.put("SuperSampling.FeatureInitResult", SUCCESS);
        self.put("SuperSampling.NeedsUpdatedDriver", 0);
        self.put("SuperSampling.MinDriverVersionMajor", 0);
        self.put("SuperSampling.MinDriverVersionMinor", 0);
        self.put(
            "DLSSOptimalSettingsCallback",
            (optimal_settings as *const ()).expose_provenance(),
        );
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Value>> {
        self.values.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn put(&self, name: &str, value: impl Parameter) {
        let mut values = self.lock();
        match values.get_mut(name) {
            Some(place) => *place = value.into_value(),
            None => {
                values.insert(name.into(), value.into_value());
            }
        }
    }

    fn take<T: Parameter>(&self, name: &str) -> Option<T> {
        self.lock().get(name).copied().map(T::from_value)
    }

    fn number<T: Parameter + Default>(&self, name: &str) -> T {
        self.take(name).unwrap_or_default()
    }

    fn size(&self, width: &str, height: &str) -> [u32; 2] {
        [self.number(width), self.number(height)]
    }

    /// One of our textures.
    ///
    /// # Safety
    /// The parameter is null, or a texture that stays alive for as long as the result is in use.
    unsafe fn texture(&self, name: &str) -> Result<Arc<Texture>> {
        let address: usize = self.number(name);
        // SAFETY: the caller guarantees it.
        let pointers = unsafe { Pointers::new() };
        let texture = pointers.texture(Address(address as u64));
        let texture = texture.ok_or_else(|| format!("no texture for {name}"))?;
        Ok(texture.clone())
    }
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
    // SAFETY: the caller guarantees it.
    unsafe { to.write(Box::into_raw(Box::new(Parameters::new()))) };
    SUCCESS
}

/// # Safety
/// These come from [`parameters`], and nobody uses them any more.
unsafe extern "system" fn destroy_parameters(parameters: *mut Parameters) -> Status {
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
    let divided = |by: f32| output.map(|length| (length as f32 / by).round().max(1.0) as u32);
    let best = divided(*ratio);
    // The game always asks for the balanced mode and stays between these two, by how long the GPU needs for a frame.
    let [least, most] = match mode {
        ULTRA_PERFORMANCE | NO_SCALING => [best; 2],
        _ => [divided(LARGEST_RATIO), output],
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
#[repr(C)]
struct Handle {
    id: u32,
    upscaling: Mutex<Upscaling>,
}

/// # Safety
/// The parameters come from [`parameters`], and `to` is valid to write to.
unsafe extern "system" fn create(
    _context: *const c_void,
    feature: u32,
    parameters: &Parameters,
    to: *mut *mut Handle,
) -> Status {
    let made = match FSR.get() {
        Some(fsr) if feature == SUPER_SAMPLING => fsr.start(
            parameters.size("OutWidth", "OutHeight"),
            parameters.number("DLSS.Feature.Create.Flags"),
        ),
        _ => Err("there is no such feature".into()),
    };
    match made {
        Ok(upscaling) => {
            let handle = Handle {
                id: 1,
                upscaling: Mutex::new(upscaling),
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
/// The handle comes from [`create`], and nobody uses it any more.
unsafe extern "system" fn release(handle: *mut Handle) -> Status {
    if !handle.is_null() {
        // SAFETY: the caller guarantees it.
        let handle = unsafe { Box::from_raw(handle) };
        // The GPU can still be working on the last frames.
        live().device.discard_later(handle.upscaling);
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
    let mut upscaling = handle
        .upscaling
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    // SAFETY: as above.
    let done = unsafe { upscale(&mut upscaling, parameters) };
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
            color: parameters.texture("Color")?,
            depth: parameters.texture("Depth")?,
            motion: parameters.texture("MotionVectors")?,
            output: parameters.texture("Output")?,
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
