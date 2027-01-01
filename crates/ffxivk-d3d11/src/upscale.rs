//! FSR in the running game, and our own antialiasing in its place.
//!
//! The player can choose another one while the game runs. The game only knows that there is DLSS. If the scene has to be drawn at
//! another size for that, it has to hear of it first, see [`crate::dlss::ask_again`], and frames of the old size still come for a
//! while.

use crate::{
    antialiasing::Resolve,
    between::Kind,
    choices::{self, Preset, Upscaler as Choice},
    dlss,
    live::{State, live},
    log,
    stretch::stretch_frame,
    techniques,
    tones::{Picture, Tones, Wanted},
};
use ash::vk;
use ffxivk_backend::{Result, resource::Texture};
use ffxivk_cmd_ir::{Address, context::Renderer as _, shape::Shape};
use ffxivk_upscale::{
    ffx::{self, Coords, Dimensions, Header, Resource, create_flags, dispatch_flags},
    fsr::{Library, Options, Upscaler, Version},
};
use std::{
    ffi::{CStr, OsStr, c_char},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::Instant,
};

/// Radians. The game does not say it, so this is its default.
pub const FOV_VERTICAL: f32 = 0.78;

/// The nearest and the farthest distance. There is no farthest. When depth is the other way around, the planes swap.
pub const fn planes(is_inverted: bool) -> (f32, f32) {
    /// The game's near plane.
    const NEAR: f32 = 0.1;
    if is_inverted {
        (f32::MAX, NEAR)
    } else {
        (NEAR, f32::MAX)
    }
}

/// AMD's library, which the user has to put next to the game's program.
const LIBRARY: &str = "amd_fidelityfx_upscaler_vk.dll";

/// AMD's library with all of its versions of FSR for this GPU, the newest first.
struct Fsr {
    library: Library,
    versions: Vec<Version>,
    /// The only one to use, if somebody wants to know what it does.
    exact: Option<Version>,
}

/// What there is to upscale with.
pub struct Upscalers {
    /// The player can choose. Otherwise there is only FSR 4, as the game wants it.
    is_free: bool,
    /// Neither has to be there, but one of them is.
    fsr: Option<Fsr>,
    has_techniques: bool,
}

/// What the player chose, as far as it is there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setting {
    pub upscaler: Choice,
    pub preset: Preset,
    /// Of the technique. It can change while the game runs.
    version: u64,
}

impl Setting {
    /// The size to draw at for this output, if it is always the same. The game only takes the height, and makes the width of it as
    /// here.
    pub fn size(self, output: [u32; 2]) -> Option<[u32; 2]> {
        let ratio = self.preset.ratio()?;
        let [_, height] = divided(output, ratio);
        Some([(output[0] * height / output[1].max(1)).max(1), height])
    }
}

pub fn divided(size: [u32; 2], by: f32) -> [u32; 2] {
    size.map(|length| (length as f32 / by).round().max(1.0) as u32)
}

pub fn device() -> ffx::DeviceContext {
    let gpu = live().device.gpu;
    ffx::DeviceContext {
        device: gpu.device().handle(),
        physical_device: gpu.physical(),
        get_device_proc_addr: function_for_library,
    }
}

/// Finds a function of the driver for AMD's library. Two of them are ours.
///
/// The library throws away its views of a texture after three more of its dispatches. For the upscaler that are three frames,
/// but frames in between take two dispatches each, and then the GPU can still be at it. So views go away later than it says.
///
/// It also wants room for four million descriptors of each kind, several times over, which is up to 0.8 GB of the GPU's memory
/// each time. See [`make_small_pool`].
///
/// # Safety
/// The device is ours, and the name ends with a zero.
unsafe extern "system" fn function_for_library(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    type Any = unsafe extern "system" fn();
    // SAFETY: the caller guarantees the name.
    match unsafe { CStr::from_ptr(name) } {
        name if name == c"vkDestroyImageView" => {
            // SAFETY: every function of Vulkan is asked for like this, and called with its own type.
            Some(unsafe {
                std::mem::transmute::<vk::PFN_vkDestroyImageView, Any>(destroy_view_later)
            })
        }
        name if name == c"vkCreateDescriptorPool" => {
            // SAFETY: as above.
            Some(unsafe {
                std::mem::transmute::<vk::PFN_vkCreateDescriptorPool, Any>(make_small_pool)
            })
        }
        _ => {
            let find = live().device.gpu.instance().fp_v1_0().get_device_proc_addr;
            // SAFETY: the caller guarantees the rest, too.
            unsafe { find(device, name) }
        }
    }
}

/// Makes a pool with room for fewer descriptors than the library asks for. It takes all of its sets when it makes its pipelines,
/// 40 for each. So if this were too few, it could not start, and nothing would go wrong later.
///
/// # Safety
/// As for `vkCreateDescriptorPool`.
unsafe extern "system" fn make_small_pool(
    device: vk::Device,
    info: *const vk::DescriptorPoolCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pool: *mut vk::DescriptorPool,
) -> vk::Result {
    /// Of each kind. That is enough for 80 pipelines with 20 of a kind.
    const MOST: u32 = 1 << 16;
    let make = live().device.gpu.device().fp_v1_0().create_descriptor_pool;
    // SAFETY: the caller guarantees the pointers, and this only gives the driver smaller numbers.
    unsafe {
        let mut info = *info;
        let mut sizes = Vec::new();
        if info.pool_size_count > 0 {
            let wanted =
                std::slice::from_raw_parts(info.p_pool_sizes, info.pool_size_count as usize);
            sizes.extend_from_slice(wanted);
        }
        for size in &mut sizes {
            size.descriptor_count = size.descriptor_count.min(MOST);
        }
        info.p_pool_sizes = sizes.as_ptr();
        make(device, &raw const info, allocator, pool)
    }
}

struct ImageView(vk::ImageView);

impl Drop for ImageView {
    fn drop(&mut self) {
        // SAFETY: the library does not use it any more, and the GPU is done with it.
        unsafe { live().device.gpu.device().destroy_image_view(self.0, None) };
    }
}

/// # Safety
/// As for `vkDestroyImageView`, but the GPU can still be using the view.
unsafe extern "system" fn destroy_view_later(
    _: vk::Device,
    view: vk::ImageView,
    _: *const vk::AllocationCallbacks<'_>,
) {
    if view != vk::ImageView::null() {
        live().device.discard_later(ImageView(view));
    }
}

/// Whether somebody wants the game to have an upscaler of ours.
pub fn is_wanted() -> bool {
    std::env::var("FFXIVK_FSR").is_ok_and(|wanted| !["", "0", "off"].contains(&&*wanted))
}

impl Fsr {
    /// `wanted` is `on`, or the name of the only version to use.
    fn load(wanted: &str) -> Result<Self> {
        if !live().device.gpu.has_derivatives() {
            return Err("the GPU has no derivatives in compute shaders".into());
        }
        // SAFETY: this is the name of AMD's library, and the device stays until the process ends.
        let (library, versions) = unsafe {
            let library = Library::load(OsStr::new(LIBRARY));
            let library = library.map_err(|error| format!("{LIBRARY}: {error}"))?;
            let versions = library.versions(&device(), ffx::CREATE_UPSCALE)?;
            (library, versions)
        };
        let names: Vec<_> = versions.iter().map(|version| &*version.name).collect();
        let names = names.join(", ");
        log::write(format_args!("{LIBRARY} has FSR {names}"));
        let exact = versions.iter().find(|version| version.name == wanted);
        let exact = exact.cloned();
        if wanted != "on" && exact.is_none() {
            return Err(format!("{LIBRARY} only has {names:?}").into());
        }
        Ok(Self {
            library,
            versions,
            exact,
        })
    }

    fn version(&self, upscaler: Choice) -> Option<&Version> {
        // The best known one, or else the newest of its kind.
        let (best, start) = match upscaler {
            Choice::Fsr4 => ("4.1.2", "4."),
            Choice::Fsr3 => ("3.1.6", "3."),
            Choice::Own(_) => return None,
        };
        let find = |is_it: &dyn Fn(&str) -> bool| self.versions.iter().find(|one| is_it(&one.name));
        self.exact
            .as_ref()
            .or_else(|| find(&|name| name == best))
            .or_else(|| find(&|name| name.starts_with(start)))
    }
}

impl Upscalers {
    /// Loads what there is if `FFXIVK_FSR` is there. It is `on`, or the name of the only version of FSR to use.
    pub fn load() -> Result<Self> {
        if !is_wanted() {
            return Err("FFXIVK_FSR is not on".into());
        }
        let wanted = std::env::var("FFXIVK_FSR")?;
        let is_free = std::env::var_os("FFXIVK_UPSCALERS").is_none_or(|wanted| wanted != "off");
        let fsr = Fsr::load(&wanted);
        // Whoever names a version gets that one or nothing.
        let (fsr, has_techniques) = if wanted == "on" && is_free {
            let fsr = fsr.inspect_err(|error| log::write(format_args!("no FSR: {error}")));
            let techniques = techniques::start().inspect_err(|error| {
                log::write(format_args!("no antialiasing of our own: {error}"));
            });
            (fsr.ok(), techniques.is_ok())
        } else {
            (Some(fsr?), false)
        };
        let all = Self {
            is_free,
            fsr,
            has_techniques,
        };
        if !Choice::all().any(|upscaler| all.has(upscaler)) {
            return Err("nothing to upscale with".into());
        }
        Ok(all)
    }

    fn version(&self, upscaler: Choice) -> Option<&Version> {
        self.fsr.as_ref()?.version(upscaler)
    }

    pub fn has(&self, upscaler: Choice) -> bool {
        match upscaler {
            Choice::Own(name) => self.has_techniques && techniques::find(name).is_some(),
            _ if !self.is_free && upscaler != Choice::Fsr4 => false,
            _ => self.version(upscaler).is_some(),
        }
    }

    /// The one that the player chose, or the first one that is there.
    pub fn chosen(&self) -> Choice {
        let wanted = choices::get().upscaler;
        if self.has(wanted) {
            return wanted;
        }
        let mut all = Choice::all();
        all.find(|upscaler| self.has(*upscaler)).unwrap_or(wanted)
    }

    /// Whether the player can choose the size of the scene.
    pub fn has_presets(&self) -> bool {
        self.is_free && dlss::has_sizes()
    }

    /// What the player chose now.
    pub fn setting(&self) -> Setting {
        self.setting_with(self.chosen())
    }

    /// The same with FSR, if there is any.
    fn setting_with_fsr(&self) -> Option<Setting> {
        let fsr = [Choice::Fsr4, Choice::Fsr3];
        let upscaler = fsr.into_iter().find(|upscaler| self.has(*upscaler))?;
        Some(self.setting_with(upscaler))
    }

    fn setting_with(&self, upscaler: Choice) -> Setting {
        Setting {
            upscaler,
            preset: match upscaler {
                // It makes nothing larger.
                Choice::Own(_) => Preset::Native,
                _ if !self.has_presets() => Preset::Auto,
                _ => choices::get().preset,
            },
            version: match upscaler {
                Choice::Own(name) => techniques::find(name).map_or(0, |known| known.version),
                _ => 0,
            },
        }
    }

    pub fn name(&self, upscaler: Choice) -> String {
        self.version(upscaler).map_or_else(
            || format!("antialiasing \"{}\"", upscaler.label()),
            |version| format!("FSR {}", version.name),
        )
    }

    /// `flags` are those of DLSS. If the scene `is_whole`, the game never draws it smaller, whatever the player chose.
    pub fn start(&'static self, output: [u32; 2], flags: u32, is_whole: bool) -> Result<Upscaling> {
        if output.contains(&0) {
            return Err(format!("the output is {output:?}").into());
        }
        let view = View {
            output,
            flags,
            is_whole,
        };
        let setting = self.setting();
        let made = self.make(view, setting, view.size(setting));
        let other = self.setting_with_fsr();
        let (Err(error), Choice::Own(_), Some(other)) = (&made, setting.upscaler, other) else {
            return made;
        };
        log::write(format_args!("FSR takes over: {error}"));
        // The game was told to draw at the whole size.
        self.make(view, other, None)
    }

    /// `render` is the size to draw at. Without one, the game can draw at every size up to that of the output.
    fn make(
        &'static self,
        view: View,
        setting: Setting,
        render: Option<[u32; 2]>,
    ) -> Result<Upscaling> {
        /// `NVSDK_NGX_DLSS_Feature_Flags`
        const IS_HDR: u32 = 1 << 0;
        const LOW_RESOLUTION_MOTION: u32 = 1 << 1;
        const JITTERED_MOTION: u32 = 1 << 2;
        const INVERTED_DEPTH: u32 = 1 << 3;
        let View { output, flags, .. } = view;
        let has = |flag: u32| flags & flag != 0;
        // The game has no exposure for it, and FSR 4 does not work without one.
        let mut ours = create_flags::AUTO_EXPOSURE | create_flags::DEPTH_INFINITE;
        for (is_set, flag) in [
            (render.is_none(), create_flags::DYNAMIC_RESOLUTION),
            (
                std::env::var_os("FFXIVK_FSR_CHECKS").is_some(),
                create_flags::DEBUG_CHECKING,
            ),
            (
                !has(LOW_RESOLUTION_MOTION),
                create_flags::DISPLAY_RESOLUTION_MOTION,
            ),
            (has(JITTERED_MOTION), create_flags::JITTERED_MOTION),
            (has(INVERTED_DEPTH), create_flags::DEPTH_INVERTED),
        ] {
            if is_set {
                ours |= flag;
            }
        }
        // It can have changed since the player's choice was looked up. If it is gone by now, there is still our own.
        let known = match setting.upscaler {
            Choice::Own(name) => {
                techniques::find(name).or_else(|| techniques::find(techniques::OURS))
            }
            _ => None,
        };
        let setting = known.as_ref().map_or(setting, |known| Setting {
            upscaler: Choice::Own(known.name),
            version: known.version,
            ..setting
        });
        let largest = render.unwrap_or(output);
        let name = known.as_ref().map_or_else(
            || self.name(setting.upscaler),
            |known| format!("antialiasing \"{}\"", known.label),
        );
        log::write(format_args!(
            "{name} for {output:?}, drawn at {}{largest:?}, with DLSS's flags {flags:#x}",
            if render.is_none() { "up to " } else { "" },
        ));
        let method = |is_linear: bool| -> Result<Method> {
            let (Some(fsr), Some(version)) = (&self.fsr, self.version(setting.upscaler)) else {
                let known = known.clone().ok_or("it is not there")?;
                if !has(INVERTED_DEPTH) || has(IS_HDR) || has(JITTERED_MOTION) {
                    return Err(format!("not made for DLSS's flags {flags:#x}").into());
                }
                return Ok(Method::Own(Box::new(Resolve::new(known, output)?)));
            };
            let kind = if is_linear {
                create_flags::HIGH_DYNAMIC_RANGE
            } else {
                create_flags::NON_LINEAR_COLOR
            };
            let options = Options {
                version: version.id,
                flags: ours | kind,
                render: dimensions(largest),
                display: dimensions(output),
                message: Some(message),
            };
            // SAFETY: the device stays until the process ends, and has what the library needs if the GPU does.
            let upscaler = unsafe { fsr.library.upscaler(device(), &options) }?;
            Ok(Method::Fsr(upscaler))
        };
        let history = |is_linear: bool| -> Result<History> {
            Ok(History {
                method: method(is_linear)?,
                whole: dimensions(output),
                is_linear,
                is_inverted: has(INVERTED_DEPTH),
                has_whole_motion: !has(LOW_RESOLUTION_MOTION),
                has_jittered_motion: has(JITTERED_MOTION),
                last: None,
            })
        };
        let early = || -> Result<Early> {
            Ok(Early {
                history: history(true)?,
                pair: [Picture::new(output)?, Picture::new(output)?],
                wanted: Wanted::new(),
            })
        };
        // The game wants to know now whether it works. So this one is there even if every frame should go the other way.
        let late = history(has(IS_HDR))?;
        let wants_early = wants_light() && matches!(late.method, Method::Fsr(_));
        let early = wants_early.then(early).and_then(|early| {
            early
                .inspect_err(|error| {
                    log::write(format_args!("no upscaling before tone mapping: {error}"));
                })
                .ok()
        });
        Ok(Upscaling {
            upscalers: self,
            view,
            setting,
            largest,
            failed: None,
            waited: 0,
            late,
            early,
        })
    }
}

/// Whether to upscale before tone mapping where that is possible.
fn wants_light() -> bool {
    std::env::var_os("FFXIVK_FSR_HDR").is_some_and(|wanted| wanted == "1")
}

unsafe extern "C" fn message(_kind: u32, text: *const u16) {
    /// Longer ones are cut off.
    const MOST: usize = 1024;
    /// With a number in each of them, they could fill the log.
    const MOST_MESSAGES: u32 = 100;
    static COUNT: AtomicU32 = AtomicU32::new(0);
    if text.is_null() || COUNT.fetch_add(1, Ordering::Relaxed) >= MOST_MESSAGES {
        return;
    }
    // SAFETY: the library gives a string that ends with a zero.
    let text = unsafe {
        let length = (0..MOST).take_while(|at| *text.add(*at) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, length))
    };
    log::once(format_args!("FSR says: {}", text.trim_end()));
}

/// What the game says about a view when it wants it to be upscaled.
#[derive(Clone, Copy)]
struct View {
    output: [u32; 2],
    /// Those of DLSS.
    flags: u32,
    /// It is never drawn smaller.
    is_whole: bool,
}

impl View {
    /// The size that the game draws at, if it is always the same.
    fn size(self, setting: Setting) -> Option<[u32; 2]> {
        let size = setting.size(self.output);
        size.map(|size| if self.is_whole { self.output } else { size })
    }
}

/// One view that is upscaled.
pub struct Upscaling {
    upscalers: &'static Upscalers,
    view: View,
    /// What this was made for, and the largest size that it can upscale.
    setting: Setting,
    largest: [u32; 2],
    /// What could not be made in place of this. It is not tried again.
    failed: Option<Setting>,
    /// How many frames came since the player chose something else that do not have the size for that.
    waited: u32,
    /// For the picture that the game wants to be upscaled.
    late: History,
    /// For the one from before tone mapping, if that is wanted.
    early: Option<Early>,
}

enum Method {
    Fsr(Upscaler<'static>),
    Own(Box<Resolve>),
}

/// An upscaler at one place in the frame, with what it knows from the frames before.
struct History {
    method: Method,
    /// Of what it makes.
    whole: Dimensions,
    /// Whether it gets light, and not what a screen shows.
    is_linear: bool,
    is_inverted: bool,
    /// Whether motion vectors have the size of the output, and not of what is drawn.
    has_whole_motion: bool,
    /// Whether they have the jitter in them.
    has_jittered_motion: bool,
    /// When the last frame was. `None` if there is no history that fits to the next one.
    last: Option<Instant>,
}

struct Early {
    history: History,
    pair: [Picture; 2],
    wanted: Wanted,
}

/// What a frame is made from.
pub struct Frame {
    pub color: Arc<Texture>,
    pub depth: Arc<Texture>,
    pub motion: Arc<Texture>,
    pub output: Arc<Texture>,
    /// The game's object for it.
    pub output_object: Address,
    /// In pixels of the size that is drawn at.
    pub jitter: [f32; 2],
    /// Makes such pixels of the motion vectors.
    pub motion_scale: [f32; 2],
    /// The part of the textures that is drawn to, from their corner.
    pub size: [u32; 2],
    /// What came before has nothing to do with it.
    pub is_new_scene: bool,
}

/// `least` is the part of it that has to be there.
pub fn resource(texture: &Texture, usage: u32, least: Dimensions) -> Result<Resource> {
    let format = texture.format();
    let Shape::Texture { size, .. } = texture.shape else {
        return Err("not a texture".into());
    };
    if !texture.is_for_compute(usage & ffx::usage::UNORDERED_ACCESS != 0) {
        return Err("a texture that compute shaders cannot use like that".into());
    }
    if size[0] < least.width || size[1] < least.height {
        return Err(format!("{least:?} of a texture of {size:?}").into());
    }
    let known = ffx::format::of(format);
    let known = known.ok_or_else(|| format!("FSR has no name for {format:?}"))?;
    let size = Dimensions {
        width: size[0],
        height: size[1],
    };
    let has = |aspect| texture.aspects().contains(aspect);
    let mut usage = usage;
    if has(vk::ImageAspectFlags::DEPTH) {
        usage |= ffx::usage::DEPTH_TARGET;
    }
    if has(vk::ImageAspectFlags::STENCIL) {
        usage |= ffx::usage::STENCIL_TARGET;
    }
    // Our images are always in the layout that Vulkan wants for writing.
    let state = ffx::state::UNORDERED_ACCESS;
    Ok(Resource::image(texture.image(), known, size, usage, state))
}

impl Upscaling {
    /// Says that a frame is missing. The next one starts without a history.
    pub const fn forget(&mut self) {
        self.late.last = None;
        if let Some(early) = &mut self.early {
            early.history.last = None;
        }
    }

    /// Changes to what the player chose, once the frames have the size for it. For another size, the game usually lets go of this
    /// one and wants a new one before that happens here.
    fn follow_choice(&mut self, size: [u32; 2]) {
        /// The game does not draw at the size that it was told. Then the upscaler has to take what comes.
        const PATIENCE: u32 = 30;
        let is_own = |setting: Setting| setting.upscaler.is_own();
        let chosen = self.upscalers.setting();
        // Our own antialiasing makes nothing larger. As long as the game draws smaller, FSR stays, or takes over.
        let is_small = size != self.view.output;
        let wanted = if !is_own(chosen) || !is_small {
            chosen
        } else if is_own(self.setting) {
            self.upscalers.setting_with_fsr().unwrap_or(chosen)
        } else {
            log::once("our own antialiasing waits until the game draws at the whole size");
            self.setting
        };
        // Whoever chooses something else in between can try it again.
        self.failed = self.failed.filter(|failed| *failed == wanted);
        let is_too_large = !self.has_room(size);
        if self.failed == Some(wanted) {
            return;
        }
        if wanted == self.setting && !is_too_large {
            self.waited = 0;
            return;
        }
        let render = self.view.size(wanted);
        // If it is too small for the frames, it has to take every size.
        let fits = render.is_none_or(|render| render == size);
        let is_same_size = self.view.size(self.setting) == render;
        let is_same =
            (wanted.upscaler, wanted.version) == (self.setting.upscaler, self.setting.version);
        if is_same_size && is_same && !is_too_large {
            self.setting = wanted;
            return;
        }
        // Until then, it would only stretch these frames.
        let is_urgent = is_own(self.setting) && is_small && !is_own(chosen);
        let is_ready = fits && is_same_size || is_too_large || is_urgent;
        if !is_ready && self.waited < PATIENCE {
            self.waited += 1;
            return;
        }
        if !fits {
            log::write(format_args!(
                "the game draws at {size:?} and not at {render:?}"
            ));
        }
        let render = render.filter(|_| fits);
        match self.upscalers.make(self.view, wanted, render) {
            // The GPU can still be working on the last frames.
            Ok(new) => live().device.discard_later(std::mem::replace(self, new)),
            Err(error) => {
                log::write(format_args!("the upscaler stays as it is: {error}"));
                self.failed = Some(wanted);
                if is_too_large {
                    self.make_room();
                }
            }
        }
    }

    /// Makes the same upscaler for frames of every size, because it is too small for those that come and there is no other one.
    fn make_room(&mut self) {
        match self.upscalers.make(self.view, self.setting, None) {
            Ok(mut new) => {
                new.failed = self.failed;
                live().device.discard_later(std::mem::replace(self, new));
            }
            Err(error) => log::write(format_args!("it stays too small, too: {error}")),
        }
    }

    /// Whether a frame of this size can be upscaled with what is there.
    fn has_room(&self, size: [u32; 2]) -> bool {
        (0..2).all(|axis| size[axis] <= self.largest[axis])
    }

    pub fn run(&mut self, frame: &Frame) -> Result<()> {
        let size = frame.size;
        let fits = (0..2).all(|axis| (1..=self.view.output[axis]).contains(&size[axis]));
        if !fits {
            return Err(format!("{size:?} is drawn for {:?}", self.view.output).into());
        }
        self.follow_choice(size);
        let mut state = live().state();
        self.upscale(&mut state, frame)?;
        state.prepare_between(
            frame,
            Kind {
                output: self.view.output,
                is_inverted: self.late.is_inverted,
                has_whole_motion: self.late.has_whole_motion,
                has_jittered_motion: self.late.has_jittered_motion,
            },
        );
        Ok(())
    }

    fn upscale(&mut self, state: &mut State, frame: &Frame) -> Result<()> {
        if frame.output.flat_size() != Some(self.view.output) {
            return Err(format!(
                "the output is {:?}, expected {:?}",
                frame.output.shape, self.view.output
            )
            .into());
        }
        let tones = std::mem::take(&mut state.tones);
        if std::mem::take(&mut state.failed_tones) {
            self.forget();
            if !tones.is_empty() {
                _ = tones.draw(state);
            }
            return Err("tone mapping is left out".into());
        }
        if self.has_room(frame.size)
            && let Some(early) = self.early.take()
        {
            let mut has_original = true;
            match self.run_early(early, state, &tones, frame, &mut has_original) {
                Ok(()) => return Ok(()),
                Err(error) if !has_original => return Err(error),
                Err(error) => log::once(format_args!(
                    "a frame is upscaled after tone mapping: {error}"
                )),
            }
            live().check()?;
        } else if !tones.draw(state) {
            self.forget();
            return Err("tone mapping is left out".into());
        }
        if !self.has_room(frame.size) {
            log::once("the upscaler is too small for a frame, which is only made larger");
            self.forget();
            return stretch_frame(state, frame, self.view.output);
        }
        self.late.run(state, frame, &frame.color, &frame.output)
    }

    /// Draws tone mapping as the game wants it in any case, so that the picture from after it can still be upscaled if this
    /// fails.
    fn run_early(
        &mut self,
        mut early: Early,
        state: &mut State,
        tones: &Tones,
        frame: &Frame,
        has_original: &mut bool,
    ) -> Result<()> {
        let fits = self.check_early(state, tones, frame);
        // The game's own draws overwrite what this reads.
        let light = fits.and_then(|()| early.read(state, tones, frame.size));
        let light = if tones.draw(state) {
            light
        } else {
            *has_original = false;
            self.late.last = None;
            Err("tone mapping is left out".into())
        };
        if let Err(error) = light {
            early.history.last = None;
            self.early = Some(early);
            return Err(error);
        }
        if let Err(error) = early.finish(state, tones, frame) {
            // It does not work here, so this is not tried again. The GPU can still use the textures.
            let Early {
                history,
                pair,
                wanted,
            } = early;
            live().device.discard_later((history, pair));
            drop(wanted);
            return Err(error);
        }
        self.early = Some(early);
        // The other one has no history, should it have its turn.
        self.late.last = None;
        log::once("frames are upscaled before tone mapping");
        Ok(())
    }

    /// Whether the picture from before tone mapping can be upscaled instead of the one from after it.
    fn check_early(&self, state: &State, tones: &Tones, frame: &Frame) -> Result<()> {
        if state.builder.is_counting() {
            return Err("a query counts pixels".into());
        }
        tones.check(&frame.color, frame.size)?;
        if frame.output.format() != vk::Format::R16G16B16A16_SFLOAT {
            return Err(format!("the output is {:?}", frame.output.format()).into());
        }
        // What does not fit for the upscaler can fit again in the next frame.
        let size = dimensions(frame.size);
        let motion = self.late.size_of_motion(size);
        resource(&frame.depth, ffx::usage::READ_ONLY, size)?;
        resource(&frame.motion, ffx::usage::READ_ONLY, motion)?;
        Ok(())
    }
}

impl Early {
    /// Makes light of what the first draw reads.
    fn read(&self, state: &mut State, tones: &Tones, size: [u32; 2]) -> Result<()> {
        let from = tones.light().ok_or("nothing maps tones")?;
        let [_, light] = &self.pair;
        state.attempt("light for the upscaler", |building| {
            building.to_light(from, light.written(), size)
        })
    }

    /// Upscales that, and does on top of it what the game did.
    fn finish(&mut self, state: &mut State, tones: &Tones, frame: &Frame) -> Result<()> {
        let [upscaled, light] = &self.pair;
        let (color, output) = (light.texture()?, upscaled.texture()?);
        self.history.run(state, frame, &color, &output)?;
        let Dimensions { width, height } = self.history.whole;
        state.attempt("light from the upscaler", |building| {
            building.to_roots(upscaled.written(), [width, height])
        })?;
        let last = tones.draw_again(state, [upscaled, light])?;
        state.attempt("the upscaled picture", |building| {
            building.copy_all(frame.output_object, last.address())
        })
    }
}

pub const fn dimensions([width, height]: [u32; 2]) -> Dimensions {
    Dimensions { width, height }
}

impl History {
    /// The part of the motion vectors that has to be there if this much is drawn.
    const fn size_of_motion(&self, drawn: Dimensions) -> Dimensions {
        if self.has_whole_motion {
            self.whole
        } else {
            drawn
        }
    }

    fn run(
        &mut self,
        state: &mut State,
        frame: &Frame,
        color: &Arc<Texture>,
        output: &Arc<Texture>,
    ) -> Result<()> {
        /// In milliseconds. The library wants no less, and longer ones are breaks.
        const SHORTEST: f32 = 1.0;
        const LONGEST: f32 = 1000.0;
        let (camera_near, camera_far) = planes(self.is_inverted);
        // If this frame fails, the next one has no history.
        let since = self.last.take();
        let now = Instant::now();
        let elapsed = since.map_or(1.0 / 60.0, |since| (now - since).as_secs_f32());
        let size = dimensions(frame.size);
        let motion = self.size_of_motion(size);
        let input = |texture| resource(texture, ffx::usage::READ_ONLY, size);
        let pair = |[x, y]: [f32; 2]| Coords { x, y };
        let upscaler = match &mut self.method {
            Method::Fsr(upscaler) => upscaler,
            Method::Own(resolve) => {
                resolve.run(state, frame, color, output, motion, since.is_none())?;
                self.last = Some(now);
                return Ok(());
            }
        };
        let dispatch = ffx::DispatchUpscale {
            header: Header::new(ffx::DISPATCH_UPSCALE),
            command_buffer: vk::CommandBuffer::null(),
            color: input(color)?,
            depth: input(&frame.depth)?,
            motion_vectors: resource(&frame.motion, ffx::usage::READ_ONLY, motion)?,
            exposure: Resource::NONE,
            reactive: Resource::NONE,
            transparency_and_composition: Resource::NONE,
            output: resource(output, ffx::usage::UNORDERED_ACCESS, self.whole)?,
            jitter: pair(frame.jitter),
            motion_vector_scale: pair(frame.motion_scale),
            render_size: size,
            upscale_size: self.whole,
            enable_sharpening: false,
            sharpness: 0.0,
            frame_time_delta: (elapsed * 1000.0).clamp(SHORTEST, LONGEST),
            pre_exposure: 1.0,
            reset: frame.is_new_scene || since.is_none(),
            camera_near,
            camera_far,
            camera_fov_vertical: FOV_VERTICAL,
            view_space_to_meters: 1.0,
            flags: if self.is_linear {
                0
            } else {
                dispatch_flags::SRGB
            },
        };
        let textures = [color, &frame.depth, &frame.motion, output];
        // SAFETY: the textures stay until the GPU is done, and the state sees to it that nothing else uses them then.
        unsafe {
            state.insert(textures, |commands| {
                upscaler.record(&ffx::DispatchUpscale {
                    command_buffer: commands,
                    ..dispatch
                })
            })?;
        }
        self.last = Some(now);
        Ok(())
    }
}
