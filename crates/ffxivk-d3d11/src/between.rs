//! Frames in between. A library of AMD's or Apex's makes one from the last frame and this one, so the screen shows twice as many as
//! the game draws.
//!
//! It needs the depth and the motion of a frame, which are there when it is upscaled, and the finished picture with and without
//! the UI. So the scene is copied before the UI comes. If there is one last draw for all of it (see [`crate::ending`]), that is
//! done a second time, from this copy. Whatever plugins draw comes later, and counts as UI, too.

use crate::{
    apex::{self, Apex},
    choices, ending,
    live::{POINTERS, State, live},
    log,
    objects::address,
    screen,
    stretch::stretch,
    tones::Picture,
    upscale::{self, Frame, resource},
};
use ash::vk;
use ffxivk_backend::{Result, builder::Objects as _, resource::Texture};
use ffxivk_cmd_ir::{
    Address,
    context::{Bound, Draw},
    state::Stage,
};
use ffxivk_upscale::{
    ffx::{self, Coords, generation_flags},
    fsr::Library,
    generation::{Generator, Options, Scene},
};
use std::{
    ffi::OsStr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

/// AMD's library, which the user has to put next to the game's program.
const LIBRARY: &str = "amd_fidelityfx_framegeneration_vk.dll";
/// If frames take longer than this, the game loads something, and there is nothing sensible in between.
pub const LONGEST: Duration = Duration::from_millis(100);

static IS_ON: AtomicBool = AtomicBool::new(true);

/// Whether frames are made, if that is possible at all.
pub fn turn(on: bool) {
    IS_ON.store(on, Ordering::Relaxed);
}

/// AMD's library, and which of its versions to use.
struct Amd {
    library: &'static Library,
    version: u64,
}

pub struct Between {
    amd: Option<Amd>,
    apex: Option<Apex>,
    maker: Option<Maker>,
    /// What the last one was to be made by.
    tried: choices::Generator,
    /// Those of Apex's that nobody needs now. They must not go away.
    kept: Vec<Maker>,
    step: Step,
    /// Whether the window can show two images for each frame.
    pub has_window: bool,
    /// When the last frame was, and how long they usually take, in seconds.
    last: Option<Instant>,
    usual: f64,
    /// Whether they are wanted even if the screen has no time for them.
    is_always: bool,
    is_worth_it: bool,
}

/// How far this frame is.
enum Step {
    Nothing,
    /// The library has the depth and the motion.
    Prepared,
    /// The scene is there. The UI is drawn over it in this texture of the game's.
    Scene(Arc<Texture>),
    /// The picture without the UI is there. The one with it is in this texture.
    Picture(Arc<Texture>),
}

enum By {
    Amd(Generator<'static>),
    Apex(Box<apex::Maker>),
}

impl By {
    const fn name(&self) -> choices::Generator {
        match self {
            Self::Amd(_) => choices::Generator::Amd,
            Self::Apex(_) => choices::Generator::Apex,
        }
    }

    const fn forget(&mut self) {
        match self {
            Self::Amd(generator) => generator.forget(),
            Self::Apex(maker) => maker.forget(),
        }
    }
}

struct Maker {
    by: By,
    size: [u32; 2],
    flags: u32,
    scene: Picture,
    without_ui: Picture,
    between: Picture,
}

impl Amd {
    fn load() -> Result<Self> {
        // Its shaders are of the same kind as those of the upscaler.
        if !live().device.gpu.has_derivatives() {
            return Err("the GPU has no derivatives in compute shaders".into());
        }
        // SAFETY: this is the name of AMD's library, and the device stays until the process ends.
        let (library, versions) = unsafe {
            let library = Library::load(OsStr::new(LIBRARY));
            let library = library.map_err(|error| format!("{LIBRARY}: {error}"))?;
            let versions = library.versions(&upscale::device(), ffx::CREATE_FRAME_GENERATION)?;
            (library, versions)
        };
        // Newer ones need a newer GPU, and want to know more.
        let version = versions
            .iter()
            .find(|version| version.name.starts_with("3."));
        let version = version.ok_or_else(|| format!("{LIBRARY} only has {versions:?}"))?;
        log::write(format_args!("frames in between: {}", version.name));
        Ok(Self {
            version: version.id,
            // It stays until the process ends, too.
            library: Box::leak(Box::new(library)),
        })
    }

    fn generator(&self, size: [u32; 2], flags: u32) -> Result<Generator<'static>> {
        let whole = upscale::dimensions(size);
        let options = Options {
            version: self.version,
            flags,
            render: whole,
            display: whole,
            format: ffx::format::R8G8B8A8_UNORM,
        };
        // SAFETY: the device stays until the process ends, and has what the library needs if FSR runs.
        let generator = unsafe { self.library.generator(upscale::device(), &options) }?;
        log::write(format_args!("frames in between for {size:?}: AMD"));
        Ok(generator)
    }
}

impl Between {
    /// Whether somebody wants the library to be loaded, and wants frames even if the screen has no time for them.
    pub fn is_wanted() -> (bool, bool) {
        let wanted = std::env::var_os("FFXIVK_FRAME_GENERATION").unwrap_or_default();
        let is_always = wanted == "always";
        (wanted == "on" || is_always, is_always)
    }

    /// Loads the libraries if `FFXIVK_FRAME_GENERATION` is `on`, or `always`, for frames that the screen has no time for.
    pub fn load() -> Result<Self> {
        let (is_wanted, is_always) = Self::is_wanted();
        if !is_wanted {
            return Err("FFXIVK_FRAME_GENERATION is not on".into());
        }
        let amd = Amd::load();
        let amd = amd.inspect_err(|error| log::write(format_args!("no frames from AMD: {error}")));
        let (amd, apex) = (amd.ok(), Apex::find());
        if amd.is_none() && apex.is_none() {
            return Err("there is no library for them".into());
        }
        Ok(Self {
            amd,
            apex,
            maker: None,
            tried: choices::Generator::Amd,
            kept: Vec::new(),
            step: Step::Nothing,
            has_window: false,
            last: None,
            usual: 0.0,
            is_always,
            is_worth_it: false,
        })
    }

    /// Whether these can be made.
    pub fn has(&self, generator: choices::Generator) -> bool {
        match generator {
            choices::Generator::Amd => self.amd.is_some(),
            choices::Generator::Apex => self.apex.as_ref().is_some_and(Apex::works),
        }
    }

    /// The one that the player chose, or the other one if that does not work.
    fn chosen(&self) -> choices::Generator {
        let wanted = choices::get().generator;
        let other = match wanted {
            choices::Generator::Amd => choices::Generator::Apex,
            choices::Generator::Apex => choices::Generator::Amd,
        };
        if self.has(wanted) { wanted } else { other }
    }

    /// Whether the screen has time for twice as many frames.
    fn has_time(&mut self) -> bool {
        /// How much a frame counts for how long they usually take.
        const WEIGHT: f64 = 0.05;
        /// Once it is on, it stays on for a bit longer. Each change is a change of the delay.
        const LEEWAY: f64 = 0.9;
        let now = Instant::now();
        let Some(took) = self.last.replace(now).map(|last| now - last) else {
            return false;
        };
        if took > LONGEST {
            return false;
        }
        let took = took.as_secs_f64();
        self.usual = if self.usual == 0.0 {
            took
        } else {
            self.usual + (took - self.usual) * WEIGHT
        };
        let least = screen::shortest().as_secs_f64();
        let least = if self.is_worth_it {
            least * LEEWAY
        } else {
            least
        };
        self.is_worth_it = self.is_always || self.usual / 2.0 >= least;
        self.is_worth_it
    }

    fn prepare(&mut self, state: &mut State, frame: &Frame, kind: Kind) -> Result<()> {
        self.leave_out();
        if !self.has_window || !IS_ON.load(Ordering::Relaxed) {
            self.last = None;
            return Ok(());
        }
        if !self.has_time() {
            // Later ones do not go with the last one that had this.
            if let Some(maker) = &mut self.maker {
                maker.by.forget();
            }
            return Ok(());
        }
        let size = kind.output;
        let mut flags = generation_flags::DEPTH_INFINITE;
        if kind.is_inverted {
            flags |= generation_flags::DEPTH_INVERTED;
        }
        if kind.has_whole_motion {
            flags |= generation_flags::DISPLAY_RESOLUTION_MOTION;
        }
        if kind.has_jittered_motion {
            flags |= generation_flags::JITTERED_MOTION;
        }
        if std::env::var_os("FFXIVK_FSR_CHECKS").is_some() {
            flags |= generation_flags::DEBUG_CHECKING;
        }
        let chosen = self.chosen();
        // Also if there is one already: whoever fails from here on is this one.
        self.tried = chosen;
        let is_it =
            |maker: &Maker| (maker.by.name(), maker.size, maker.flags) == (chosen, size, flags);
        if !self.maker.as_ref().is_some_and(is_it) {
            self.stop();
            let mut kept = self.kept.iter();
            let kept = kept.position(is_it).map(|at| self.kept.swap_remove(at));
            self.maker = Some(match kept {
                Some(mut maker) => {
                    maker.by.forget();
                    maker
                }
                None => self.start(state, chosen, size, flags)?,
            });
        }
        let Some(maker) = &mut self.maker else {
            return Ok(());
        };
        let generator = match &mut maker.by {
            By::Amd(generator) => generator,
            By::Apex(maker) => {
                maker.prepare(state, frame, kind)?;
                self.step = Step::Prepared;
                return Ok(());
            }
        };
        let whole = upscale::dimensions(size);
        let drawn = upscale::dimensions(frame.size);
        let motion = if kind.has_whole_motion { whole } else { drawn };
        let (near, far) = upscale::planes(kind.is_inverted);
        let pair = |[x, y]: [f32; 2]| Coords { x, y };
        let scene = Scene {
            depth: resource(&frame.depth, ffx::usage::READ_ONLY, drawn)?,
            motion: resource(&frame.motion, ffx::usage::READ_ONLY, motion)?,
            size: drawn,
            jitter: pair(frame.jitter),
            motion_scale: pair(frame.motion_scale),
            milliseconds: (self.usual * 1000.0).clamp(1.0, 1000.0) as f32,
            near,
            far,
            fov_vertical: upscale::FOV_VERTICAL,
            is_new: frame.is_new_scene,
        };
        let without_ui = maker.without_ui.texture()?;
        let picture = resource(&without_ui, ffx::usage::READ_ONLY, whole)?;
        // SAFETY: the textures stay until the GPU is done, and the state sees to it that nothing else uses them then.
        unsafe {
            state.insert([&frame.depth, &frame.motion, &without_ui], |commands| {
                generator.prepare(commands, &scene, picture)
            })?;
        }
        self.step = Step::Prepared;
        Ok(())
    }

    fn start(
        &mut self,
        state: &mut State,
        chosen: choices::Generator,
        size: [u32; 2],
        flags: u32,
    ) -> Result<Maker> {
        let picture = || Picture::of(size, DXGI_FORMAT_R8G8B8A8_UNORM);
        let (scene, without_ui, between) = (picture()?, picture()?, picture()?);
        let by = match (chosen, &self.amd, &mut self.apex) {
            (choices::Generator::Amd, Some(amd), _) => By::Amd(amd.generator(size, flags)?),
            (choices::Generator::Apex, _, Some(apex)) => By::Apex(Box::new(apex.maker(
                state,
                size,
                [&without_ui, &between],
            )?)),
            _ => return Err("this library is not there".into()),
        };
        Ok(Maker {
            by,
            size,
            flags,
            scene,
            without_ui,
            between,
        })
    }

    /// The GPU can still be working on the last frames.
    fn stop(&mut self) {
        match self.maker.take() {
            Some(maker) if matches!(maker.by, By::Apex(_)) => self.kept.push(maker),
            Some(maker) => live().device.discard_later(maker),
            None => {}
        }
    }

    /// Nothing more comes for the frame that is under way, so the next one has none before it.
    fn leave_out(&mut self) {
        if !matches!(
            std::mem::replace(&mut self.step, Step::Nothing),
            Step::Nothing
        ) && let Some(maker) = &mut self.maker
        {
            maker.by.forget();
        }
    }

    /// The scene is in this texture, and the UI comes next.
    fn keep(&mut self, state: &mut State, scene: &Arc<Texture>) -> Result<()> {
        let Some(maker) = &self.maker else {
            return Ok(());
        };
        if scene.flat_size() != Some(maker.size) {
            return Ok(());
        }
        // Without a last draw, this is all.
        let window = state.window.as_ref();
        let window = window.and_then(|window| POINTERS.texture(address(Some(&window.object))));
        let is_last = window.is_some_and(|window| Arc::ptr_eq(window, scene));
        let copy = if is_last {
            &maker.without_ui
        } else {
            &maker.scene
        };
        let copy = copy.texture()?;
        // SAFETY: both have this size, and the textures of the game and ours can be copied from and to. The state sees to it that
        // nothing else uses them then.
        unsafe {
            state.insert([scene, &copy], |commands| {
                let images = [scene.image(), copy.image()];
                stretch(commands, images, [maker.size; 2], vk::Filter::NEAREST);
                Ok(())
            })?;
        }
        self.step = if is_last {
            Step::Picture(scene.clone())
        } else {
            Step::Scene(scene.clone())
        };
        Ok(())
    }

    /// Looks at a draw that the game just did over the scene.
    fn follow(&mut self, state: &mut State, bound: &Bound, draw: Draw) -> Result<()> {
        let (Some(maker), Step::Scene(ui)) = (&self.maker, &self.step) else {
            return Ok(());
        };
        let Some([from, to]) = ending::last_draw(bound, maker.size) else {
            return Ok(());
        };
        // The query would count the pixels twice.
        if Arc::ptr_eq(&from, ui) && !state.builder.is_counting() {
            again(state, bound, draw, &maker.scene, &maker.without_ui)?;
            self.step = Step::Picture(to);
        }
        Ok(())
    }

    fn make(&mut self, state: &mut State, finished: &Arc<Texture>) -> Result<Option<Arc<Texture>>> {
        let step = std::mem::replace(&mut self.step, Step::Nothing);
        let Some(maker) = &mut self.maker else {
            return Ok(None);
        };
        if !matches!(&step, Step::Picture(to) if Arc::ptr_eq(to, finished)) {
            if !matches!(step, Step::Nothing) {
                log::once("a frame has no picture without its UI, so there is none in between");
            }
            // The next one would go with the one before this one.
            maker.by.forget();
            return Ok(None);
        }
        let whole = upscale::dimensions(maker.size);
        let (without_ui, between) = (maker.without_ui.texture()?, maker.between.texture()?);
        let is_there = match &mut maker.by {
            By::Amd(generator) => {
                let input = resource(finished, ffx::usage::READ_ONLY, whole)?;
                let output = resource(&between, ffx::usage::UNORDERED_ACCESS, whole)?;
                let mut is_there = false;
                // SAFETY: as in `prepare`.
                unsafe {
                    state.insert([finished, &without_ui, &between], |commands| {
                        is_there = generator.generate(commands, input, output)?;
                        Ok(())
                    })?;
                }
                is_there
            }
            By::Apex(by) => by.generate(state, maker.size, finished, [&without_ui, &between])?,
        };
        if is_there {
            log::once("there are frames in between");
        }
        Ok(is_there.then_some(between))
    }
}

/// Draws the same from a picture of ours to another one.
fn again(state: &mut State, bound: &Bound, draw: Draw, from: &Picture, to: &Picture) -> Result<()> {
    let mut bound = bound.clone();
    bound.stages[Stage::Pixel as usize].views[0] = from.shown();
    bound.targets[0] = to.target();
    bound.depth = Address(0);
    let drawn = state.attempt("a picture without the UI", |building| {
        building.draw_checked(&bound, draw)
    });
    // The engine must not take our targets for its own.
    state.builder.forget();
    drawn
}

/// What the game said about its frames when it started the upscaler.
#[derive(Clone, Copy)]
pub struct Kind {
    pub output: [u32; 2],
    pub is_inverted: bool,
    /// Whether motion vectors have the size of the output, and not of what is drawn.
    pub has_whole_motion: bool,
    /// Whether they have the jitter in them.
    pub has_jittered_motion: bool,
}

impl State {
    /// Does something for the frame in between. If that fails, there are none any more.
    fn with_between<T: Default>(
        &mut self,
        work: impl FnOnce(&mut Between, &mut Self) -> Result<T>,
    ) -> T {
        let Some(mut between) = self.between.take() else {
            return T::default();
        };
        match work(&mut between, self) {
            Ok(done) => {
                self.between = Some(between);
                done
            }
            Err(error) => {
                // The player can have chosen the other one since then.
                let is_apex = between.tried == choices::Generator::Apex;
                between.stop();
                between.step = Step::Nothing;
                if let Some(apex) = between.apex.as_mut().filter(|_| is_apex) {
                    apex.fail();
                }
                if is_apex && between.amd.is_some() {
                    log::write(format_args!("AMD makes the frames in between: {error}"));
                    self.between = Some(between);
                } else {
                    log::write(format_args!("no more frames in between: {error}"));
                    // Apex's library can still know its pictures.
                    std::mem::forget(between.kept);
                }
                T::default()
            }
        }
    }

    /// Puts away what makes frames in between while the player wants none, and gets it back after that. Then everything is as if
    /// there were none at all.
    pub fn choose_between(&mut self) {
        if choices::get().generation {
            if self.between.is_none() {
                self.between = self.parked.take();
            }
        } else if let Some(mut between) = self.between.take() {
            between.stop();
            between.step = Step::Nothing;
            between.last = None;
            self.parked = Some(between);
        }
    }

    /// What can make frames in between, AMD's library and then Apex's.
    pub fn generators(&self) -> [bool; 2] {
        let between = self.between.as_ref().or(self.parked.as_ref());
        let all = [choices::Generator::Amd, choices::Generator::Apex];
        all.map(|generator| between.is_some_and(|between| between.has(generator)))
    }

    /// This frame was just upscaled.
    pub fn prepare_between(&mut self, frame: &Frame, kind: Kind) {
        self.with_between(|between, state| between.prepare(state, frame, kind));
    }

    /// The scene is finished in this texture, and the UI comes next.
    pub fn keep_scene(&mut self, scene: &Arc<Texture>) {
        let is_wanted = |between: &Between| !matches!(between.step, Step::Nothing);
        if self.between.as_ref().is_some_and(is_wanted) {
            self.with_between(|between, state| between.keep(state, scene));
        }
    }

    /// The game just drew this square.
    pub fn follow_between(&mut self, bound: &Bound, draw: Draw) {
        let is_followed = |between: &Between| matches!(between.step, Step::Scene(_));
        if self.between.as_ref().is_some_and(is_followed) {
            self.with_between(|between, state| between.follow(state, bound, draw));
        }
    }

    /// The game begins with a frame. It can be that nobody showed the last one.
    pub fn leave_out_between(&mut self) {
        if let Some(between) = &mut self.between {
            between.leave_out();
        }
    }

    /// The frame is finished. Returns the one before it, if there is one.
    pub fn make_between(&mut self, finished: &Arc<Texture>) -> Option<Arc<Texture>> {
        self.with_between(|between, state| between.make(state, finished))
    }
}
