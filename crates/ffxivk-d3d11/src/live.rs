//! The renderer in the running game: what the engine's queue and the calls on the device context become.

use crate::{
    between::Between,
    choices, ending,
    engine::ENGINE,
    immediate::Immediate,
    listener, log,
    objects::{Pointers, QueryObject, address},
    pacing::Beginnings,
    reshade::{self, Scene},
    submit::Submitter,
    times::Part,
    tones::{self, Tones},
};
use ash::vk;
use ffxivk_backend::{
    Device, Result,
    builder::{Builder, Building, Objects as _},
    device::{FRAMES, Linking, Options},
    own::{self, BlendState},
    resource::Texture,
    turn::Turn,
};
use ffxivk_cmd_ir::{
    Address, CommandEntry,
    command::Callback,
    context::{Bound, Context, CopyPart, Draw, Groups, Renderer},
    memory::Live as LiveMemory,
    object::ShaderBuffer,
    queue::{Command, Queue},
};
use ffxivk_gpu::gpu::{Choice, Gpu};
use ffxivk_shaders::{Compiler, cache::DiskCache, dxbc_spirv::DxbcSpirv};
use std::{
    ffi::c_void,
    path::PathBuf,
    ptr,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};
use windows::{
    Win32::{
        Foundation::{E_INVALIDARG, S_FALSE},
        Graphics::{
            Direct3D11::*,
            Dxgi::{DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_INVALID_CALL},
        },
    },
    core::HRESULT,
};

/// The objects and the memory of this process. Both are only used for what the engine's commands and the callers of D3D11
/// name, which has to be alive.
pub static MEMORY: LiveMemory = {
    // SAFETY: see above.
    unsafe { LiveMemory::new() }
};
pub static POINTERS: Pointers = {
    // SAFETY: see above.
    unsafe { Pointers::new() }
};

pub struct Live {
    pub device: &'static Device,
    state: Mutex<State>,
    /// The engine's immediate context, as we follow it. Only the engine's queue uses it, and takes it before the state.
    context: Mutex<Context>,
    /// What D3D11 has without a blend state.
    pub default_blend: BlendState,
    /// How many frames the GPU can be behind when the next one starts (`SetMaximumFrameLatency`).
    pub latency: AtomicUsize,
    /// The GPU is gone.
    is_lost: AtomicBool,
}

static LIVE: OnceLock<Live> = OnceLock::new();

/// Only for what comes after [`start`].
pub fn live() -> &'static Live {
    LIVE.get().expect("there are no objects before the device")
}

/// The name of the shader compiler, which is next to the game's program.
const COMPILER: &str = "ffxivk_dxbc.dll";

/// Where the translated SPIR-V cache lives. `FFXIVK_CACHE=off` (or `0`/empty) disables it.
fn cache_path() -> Option<PathBuf> {
    if let Some(wanted) = std::env::var_os("FFXIVK_CACHE") {
        if wanted.is_empty() || wanted == "0" || wanted == "off" {
            return None;
        }
        return Some(PathBuf::from(wanted));
    }
    let base = std::env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(base).join("ffxivk").join("shaders.cache"))
}

/// How much of the GPU's memory to use at most, if somebody set a limit in MB.
fn most_memory() -> Option<u64> {
    let wanted = std::env::var("FFXIVK_VRAM").ok()?;
    let megabytes = wanted.trim().parse::<u64>().ok().filter(|most| *most > 0);
    if megabytes.is_none() {
        log::write(format_args!("FFXIVK_VRAM is no number of MB: {wanted}"));
    }
    megabytes?.checked_mul(1 << 20)
}

/// Starts the renderer on this GPU, for a version of the engine that has shader buffers like this.
pub fn start(choice: Choice, shader_buffer: ShaderBuffer) -> Result<()> {
    if LIVE.get().is_some() {
        return Err("there can be only one device".into());
    }
    let compiler = DxbcSpirv::load(COMPILER.as_ref())
        .map_err(|error| format!("the shader compiler {COMPILER}: {error}"))?;
    let fingerprint = compiler.fingerprint();
    let compiler: Box<dyn Compiler + Send> = match (fingerprint, cache_path()) {
        (Some(fingerprint), Some(path)) => match DiskCache::open(compiler, fingerprint, &path) {
            Ok(cache) => {
                log::write(format_args!(
                    "shader cache: {} shaders in {}",
                    cache.cached_count(),
                    path.display()
                ));
                Box::new(cache)
            }
            Err((compiler, error)) => {
                log::write(format_args!(
                    "no shader cache at {}: {error}",
                    path.display()
                ));
                Box::new(compiler)
            }
        },
        (None, Some(_)) => {
            log::write("no shader cache: could not read the loaded shader compiler");
            Box::new(compiler)
        }
        (_, None) => Box::new(compiler),
    };
    let gpu: &'static Gpu = Box::leak(Box::new(Gpu::new(choice, true)?));
    log::write(format_args!("drawing on {}", gpu.name));
    let options = Options {
        linking: Linking::FastFirst,
        most_memory: most_memory(),
        has_srgb_targets: reshade::is_wanted(),
        ..Options::default()
    };
    let device = Device::new(gpu, compiler, options)?;
    let default_blend = device.blend_state(&own::BLEND);
    let state = State {
        // SAFETY: `LIVE` is set only once, so this is the only one.
        turn: unsafe { Turn::new() },
        builder: Builder::new(device),
        submitter: Submitter::new(device)?,
        frames: [0; FRAMES as usize],
        frame: 0,
        has_queue: false,
        immediate: Immediate::new(default_blend),
        tones: Tones::default(),
        failed_tones: false,
        has_ended_query: false,
        beginnings: Beginnings::new(),
        between: None,
        parked: None,
        scene: Scene::default(),
        window: None,
        has_seen_ui: false,
    };
    let live = Live {
        device,
        default_blend,
        state: Mutex::new(state),
        context: Mutex::new(Context::new(shader_buffer)),
        latency: AtomicUsize::new(FRAMES as usize),
        is_lost: AtomicBool::new(false),
    };
    LIVE.set(live)
        .map_err(|_| "there can be only one device".into())
}

impl Live {
    /// Whoever has this uses the immediate context.
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What D3D11 tells a program whose GPU is gone.
    pub fn problem(&self) -> Option<HRESULT> {
        self.is_lost
            .load(Ordering::Relaxed)
            .then_some(DXGI_ERROR_DEVICE_REMOVED)
    }

    /// Fails if the GPU is gone. Then nothing takes back the room that a frame needs, so nothing may be added to it.
    pub fn check(&self) -> windows::core::Result<()> {
        self.problem().map_or(Ok(()), |problem| Err(problem.into()))
    }

    pub fn lose(&self, error: &dyn std::error::Error) {
        if !self.is_lost.swap(true, Ordering::Relaxed) {
            log::write(format_args!("the GPU is lost: {error}"));
        }
    }

    /// Whether this error says that the GPU is gone. Everybody hears of it from then on.
    pub fn is_loss(&self, error: &(dyn std::error::Error + 'static)) -> bool {
        let is_loss = error.downcast_ref() == Some(&vk::Result::ERROR_DEVICE_LOST);
        if is_loss {
            self.lose(error);
        }
        is_loss
    }
}

/// Whether to wait for the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wait {
    Forever,
    Never,
}

pub struct State {
    pub turn: Turn,
    pub builder: Builder,
    pub submitter: Submitter,
    /// The last number that was submitted for each of the last frames.
    frames: [u64; FRAMES as usize],
    /// Which of them is being made.
    frame: usize,
    /// Whether the engine's queue is in it already.
    has_queue: bool,
    /// For what does not come from the engine's queue.
    pub immediate: Immediate,
    /// Draws that wait for what comes after them.
    pub tones: Tones,
    /// Whether deferred tone draws or their trailing copy failed earlier in this frame when flushed by another command.
    pub failed_tones: bool,
    /// Whether a query ended that is not submitted yet.
    has_ended_query: bool,
    pub beginnings: Beginnings,
    /// `None` if nobody wants frames in between, or if they do not work.
    pub between: Option<Between>,
    /// The same, while the player wants none.
    pub parked: Option<Between>,
    /// What ReShade's effects want to know.
    pub scene: Scene,
    /// The back buffer of the game's window, if anybody wants to know.
    pub window: Option<BackBuffer>,
    /// The UI was there before. If its shaders are unknown, nobody can tell whether it is hidden.
    has_seen_ui: bool,
}

/// Where the game's finished frames are.
pub struct BackBuffer {
    pub object: ID3D11Texture2D,
    pub size: [u32; 2],
}

// SAFETY: D3D11's objects can be used from every thread, and ours are.
unsafe impl Send for BackBuffer {}

impl State {
    /// 0 if there is no window yet.
    fn window_size(&self) -> [u32; 2] {
        self.window.as_ref().map_or([0; 2], |window| window.size)
    }

    /// Whether anybody has to know how the game ends its frames.
    pub fn is_looking(&self) -> bool {
        self.between.is_some() || reshade::is_there()
    }

    /// Goes on with the frame. What fails is left out. Returns whether nothing did.
    pub fn on(
        &mut self,
        what: &str,
        work: impl FnOnce(&mut Building<'_, LiveMemory, Pointers>) -> Result<()>,
    ) -> bool {
        let done = self.attempt(what, work);
        if let Err(error) = &done {
            log::once(format_args!("{what} is left out: {error}"));
        }
        done.is_ok()
    }

    /// Goes on with the frame without drawing what waited, for work proven disjoint from [`Self::tones`].
    pub fn on_disjoint(
        &mut self,
        what: &str,
        work: impl FnOnce(&mut Building<'_, LiveMemory, Pointers>) -> Result<()>,
    ) -> bool {
        let done = (|| -> Result<()> {
            live().check()?;
            let done = work(&mut self.builder.with(&mut self.turn, &MEMORY, &POINTERS));
            self.share();
            done?;
            live().check()?;
            Ok(())
        })();
        if let Err(error) = &done {
            log::once(format_args!("{what} is left out: {error}"));
        }
        done.is_ok()
    }

    /// Goes on with the frame, for a caller that has to know what fails.
    pub fn attempt(
        &mut self,
        what: &str,
        work: impl FnOnce(&mut Building<'_, LiveMemory, Pointers>) -> Result<()>,
    ) -> Result<()> {
        let mut building = self.building(what)?;
        let done = work(&mut building);
        self.share();
        done?;
        live().check()?;
        Ok(())
    }

    /// Draws what waited, because `what` comes now.
    pub fn finish_tones(&mut self, what: &str) {
        if self.tones.is_empty() {
            return;
        }
        log::once(format_args!(
            "between tone mapping and the upscaler comes {what}"
        ));
        if !std::mem::take(&mut self.tones).draw(self) {
            self.failed_tones = true;
        }
    }

    /// Has to run before a buffer gets new contents, for draws that still need the old ones.
    pub fn before_change(&mut self, buffer: Address) {
        if self.tones.uses(buffer) {
            self.finish_tones("a change of a buffer that it reads");
        }
    }

    fn prepare(&mut self, what: &str) -> Result<()> {
        live().check()?;
        self.finish_tones(what);
        live().check()?;
        Ok(())
    }

    /// Goes on with the frame, for `what`.
    fn building(&mut self, what: &str) -> Result<Building<'_, LiveMemory, Pointers>> {
        self.prepare(what)?;
        Ok(self.builder.with(&mut self.turn, &MEMORY, &POINTERS))
    }

    /// Lets another thread record what there is, once that is enough for it.
    fn share(&mut self) {
        /// How many draws are worth it, and how many are too many to wait for the end of a step.
        const ENOUGH: usize = 400;
        const TOO_MANY: usize = 800;
        let (draws, is_open) = self.builder.draws();
        if draws < ENOUGH || is_open && draws < TOO_MANY {
            return;
        }
        let frame = self.builder.take();
        // SAFETY: what is thrown away stays until the GPU is done, and the room of this frame does, too.
        let recorded = frame.and_then(|frame| unsafe { self.submitter.record(frame) });
        if let Err(error) = recorded {
            live().lose(&*error);
        }
    }

    /// Lets somebody else record commands: after everything so far, and before everything that comes later. They can use
    /// these textures in compute shaders.
    ///
    /// # Safety
    /// `record` records valid commands. They leave the textures in the layout that they are in, and use nothing else of
    /// ours.
    pub unsafe fn insert<'t>(
        &mut self,
        textures: impl IntoIterator<Item = &'t Arc<Texture>>,
        record: impl FnOnce(vk::CommandBuffer) -> Result<()>,
    ) -> Result<()> {
        let mut building = self.building("somebody else")?;
        building.hand_over(textures.into_iter().map(|texture| &**texture))?;
        let frame = self.builder.take();
        // SAFETY: as in `share`, and the caller guarantees the rest.
        unsafe {
            let recorded = frame.and_then(|frame| self.submitter.record(frame));
            // What comes later counts on what is gone.
            recorded.inspect_err(|error| live().lose(&**error))?;
            self.submitter
                .record_now(record)
                .inspect_err(|error| _ = live().is_loss(&**error))
        }
    }

    /// Submits what there is so far, and what `last` records.
    ///
    /// # Safety
    /// `last` records valid commands.
    pub unsafe fn submit(
        &mut self,
        last: impl FnOnce(vk::CommandBuffer) -> Result<()>,
        waits: &[vk::SemaphoreSubmitInfo<'_>],
        signals: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<()> {
        live().check()?;
        self.finish_tones("the end of the frame");
        live().check()?;
        self.has_ended_query = false;
        let frame = self.builder.take();
        let number = frame.and_then(|frame| {
            // SAFETY: what is thrown away stays until the GPU is done, and the room of this frame does, too.
            let number = unsafe { self.submitter.submit(&frame, last, waits, signals) };
            live().device.recycle(frame);
            number
        });
        self.frames[self.frame] = number.inspect_err(|error| live().lose(&**error))?;
        Ok(())
    }

    /// The number that the GPU's timeline has once it is done with what was submitted last.
    pub fn submitted(&self) -> u64 {
        self.frames[self.frame]
    }

    /// Submits what there is if somebody can be waiting for a query in it.
    pub fn flush(&mut self) {
        if self.has_ended_query && live().problem().is_none() {
            // SAFETY: this adds no commands. If it fails, the GPU is lost, and everybody hears of it from then on.
            _ = unsafe { self.submit(|_| Ok(()), &[], &[]) };
        }
    }

    /// Waits until the GPU is done with this number, or finds out whether it is. Fails if the GPU is lost: then nobody knows
    /// what it still does, and it can be that a number never comes.
    pub fn wait(&mut self, number: u64, wait: Wait) -> windows::core::Result<bool> {
        live().check()?;
        if number == 0 {
            return Ok(true);
        }
        if number == live().device.current() {
            // SAFETY: this adds no commands.
            let submitted = unsafe { self.submit(|_| Ok(()), &[], &[]) };
            submitted.map_err(|_| DXGI_ERROR_DEVICE_REMOVED)?;
        }
        let timeout = match wait {
            Wait::Forever => u64::MAX,
            Wait::Never => 0,
        };
        self.submitter.wait(number, timeout).map_err(|error| {
            live().lose(&*error);
            DXGI_ERROR_DEVICE_REMOVED.into()
        })
    }

    /// Submits what there is, and goes on with the next frame without showing this one.
    pub fn end_frame(&mut self) -> Result<()> {
        // SAFETY: this adds no commands.
        unsafe { self.submit(|_| Ok(()), &[], &[]) }?;
        self.next_frame()
    }

    /// Starts the next frame, once the GPU is done with the one whose room it gets. If the GPU is lost, everything stays as it
    /// is.
    pub fn next_frame(&mut self) -> Result<()> {
        self.submitter.times.frame();
        self.choose_between();
        self.has_queue = false;
        self.failed_tones = false;
        let count = self.frames.len();
        let latency = live().latency.load(Ordering::Relaxed).clamp(1, count);
        // For the longest one, the wait for the room is enough.
        if latency < count {
            let shown = self.frames[(self.frame + count - latency) % count];
            self.wait(shown, Wait::Forever)?;
        }
        let next = (self.frame + 1) % count;
        self.wait(self.frames[next], Wait::Forever)?;
        self.frame = next;
        // SAFETY: the GPU is done with it.
        unsafe { self.builder.next_frame() };
        self.builder
            .with(&mut self.turn, &MEMORY, &POINTERS)
            .settle();
        Ok(())
    }

    /// Draws with what is bound on the immediate context.
    pub fn draw(&mut self, draw: Draw, first_instance: u32) {
        if self.prepare("a draw outside of the queue").is_ok() {
            let building = self.builder.with(&mut self.turn, &MEMORY, &POINTERS);
            draw_bound(building, &self.immediate, draw, first_instance);
        }
    }

    /// Draws with what was bound on another context.
    pub fn draw_with(&mut self, bound: &Immediate, draw: Draw, first_instance: u32) {
        if let Ok(building) = self.building("a draw outside of the queue") {
            draw_bound(building, bound, draw, first_instance);
        }
    }

    pub fn dispatch(&mut self, groups: Groups) {
        if self.prepare("a dispatch outside of the queue").is_ok() {
            let building = self.builder.with(&mut self.turn, &MEMORY, &POINTERS);
            dispatch_bound(building, &self.immediate, groups);
        }
    }

    pub fn dispatch_with(&mut self, bound: &Immediate, groups: Groups) {
        if let Ok(building) = self.building("a dispatch outside of the queue") {
            dispatch_bound(building, bound, groups);
        }
    }

    pub fn begin(&mut self, object: &QueryObject) {
        object.frame.store(0, Ordering::Relaxed);
        if let Some(query) = &object.query {
            self.on("the start of a query", |building| building.begin(query));
        }
    }

    pub fn end(&mut self, query: &QueryObject) {
        if let Some(query) = &query.query {
            self.on("the end of a query", |building| building.end(query));
        }
        let frame = live().device.current();
        query.frame.store(frame, Ordering::Relaxed);
        self.has_ended_query = true;
    }

    /// The result of a query, as `GetData` returns it.
    ///
    /// # Safety
    /// `to` is null, or there is room for that many bytes.
    pub unsafe fn result(
        &mut self,
        query: &QueryObject,
        to: *mut c_void,
        size: usize,
        flushes: bool,
    ) -> windows::core::Result<()> {
        let frame = query.frame.load(Ordering::Relaxed);
        if frame == 0 {
            return Err(DXGI_ERROR_INVALID_CALL.into());
        }
        live().check()?;
        if frame == live().device.current() && !flushes || !self.wait(frame, Wait::Never)? {
            return Err(S_FALSE.into());
        }
        if to.is_null() {
            return Ok(());
        }
        let value = query
            .query
            .as_ref()
            .map_or(Ok(0), |query| query.result(&mut self.turn));
        let value = match value {
            Ok(value) => value,
            Err(error) if live().is_loss(&*error) => return Err(DXGI_ERROR_DEVICE_REMOVED.into()),
            Err(error) => {
                log::once(format_args!("a query has no result: {error}"));
                0
            }
        };
        let bytes: &[u8] = match query.description.Query {
            D3D11_QUERY_EVENT => &1_u32.to_le_bytes(),
            D3D11_QUERY_OCCLUSION_PREDICATE => &u32::from(value != 0).to_le_bytes(),
            D3D11_QUERY_TIMESTAMP_DISJOINT => {
                let mut data = [0; 16];
                // The engine's dynamic resolution counts on nanoseconds, and does not look at this.
                data[..8].copy_from_slice(&1_000_000_000_u64.to_le_bytes());
                &{ data }
            }
            D3D11_QUERY_PIPELINE_STATISTICS => {
                &[0; size_of::<D3D11_QUERY_DATA_PIPELINE_STATISTICS>()]
            }
            _ => &value.to_le_bytes(),
        };
        if size != bytes.len() {
            return Err(E_INVALIDARG.into());
        }
        // SAFETY: the caller guarantees the room.
        unsafe {
            to.cast::<u8>()
                .copy_from_nonoverlapping(bytes.as_ptr(), size)
        };
        Ok(())
    }
}

fn draw_bound(
    mut building: Building<'_, LiveMemory, Pointers>,
    bound: &Immediate,
    draw: Draw,
    first_instance: u32,
) {
    if !bound.draws() {
        return;
    }
    let drawn = bound
        .problem()
        .map_or(Ok(()), |problem| Err(problem.into()))
        .and_then(|()| building.draw_own(&bound.bound, &bound.own, draw, first_instance));
    if let Err(error) = drawn {
        log::once(format_args!(
            "a draw outside of the queue is left out: {error}"
        ));
    }
}

fn dispatch_bound(
    mut building: Building<'_, LiveMemory, Pointers>,
    bound: &Immediate,
    groups: Groups,
) {
    if let Err(error) = building.dispatch_own(&bound.bound, &bound.own, groups) {
        log::once(format_args!(
            "a dispatch outside of the queue is left out: {error}"
        ));
    }
}

/// Gets what the engine's queue draws.
struct Queued {
    /// `None` while the engine's own code runs, which can use the device context.
    state: Option<MutexGuard<'static, State>>,
    context: *mut c_void,
    counter: *mut u32,
    /// Whether somebody wants to know about targets.
    has_listener: bool,
    /// Somebody wants to know when the UI begins, and it did not yet.
    awaits_ui: bool,
    /// Whether the game draws to the back buffer now, and whether it did before. Only known until the UI begins.
    is_in_window: bool,
    was_in_window: bool,
}

impl Queued {
    fn on(
        &mut self,
        what: &str,
        work: impl FnOnce(&mut Building<'_, LiveMemory, Pointers>) -> Result<()>,
    ) -> Result<()> {
        self.state
            .get_or_insert_with(|| live().state())
            .on(what, work);
        Ok(())
    }

    /// Looks for the first draw of the UI.
    fn look_for_ui(&mut self, bound: &Bound) {
        if !ending::is_ui(bound) {
            return;
        }
        let state = self.state.get_or_insert_with(|| live().state());
        if !ending::is_over_scene(bound, state.window_size()) {
            return;
        }
        state.has_seen_ui = true;
        // SAFETY: the engine keeps the targets of its queue alive until the queue is done.
        if let Some(scene) = unsafe { reshade::texture_of(bound.targets[0]) } {
            self.finish_scene(&scene);
        }
    }

    /// The game did all of this frame, and drew no UI. Then all of it is the scene.
    fn finish_without_ui(&mut self) {
        let state = self.state.get_or_insert_with(|| live().state());
        let window = state.window.as_ref().filter(|_| state.has_seen_ui);
        if let Some(scene) = window.map(|window| window.object.clone()) {
            self.finish_scene(&scene);
        }
    }

    /// The scene is in this texture, and the UI comes next.
    fn finish_scene(&mut self, scene: &ID3D11Texture2D) {
        self.awaits_ui = false;
        let mut state = self.state.take().unwrap_or_else(|| live().state());
        if reshade::is_there() {
            if state.builder.is_counting() {
                log::once("a query counts pixels, so a frame is without ReShade");
            } else {
                let facts = std::mem::take(&mut state.scene);
                state.builder.forget();
                let immediate = state.immediate.clone();
                drop(state);
                // Without this, there are no effects in this frame. Its window comes later.
                if choices::get().reshade {
                    // SAFETY: the state is not locked.
                    unsafe { reshade::render(scene, &facts) };
                }
                state = live().state();
                // The engine must not notice anything, and the memory of its constants can be another one now.
                state.immediate = immediate;
                state.builder.forget();
            }
        }
        if let Some(scene) = POINTERS.texture(address(Some(scene))) {
            state.keep_scene(scene);
        }
        self.state = Some(state);
    }

    /// Lets the engine run a command itself.
    fn leave(&mut self, payload: Address) {
        /// The list that commands are never dropped from.
        const LIST: u32 = ffxivk_cmd_ir::device::UNSKIPPED_LIST;
        self.state
            .get_or_insert_with(|| live().state())
            .builder
            .forget();
        self.state = None;
        let entry = CommandEntry {
            sort_key: u32::MAX,
            _pad_04: 0,
            command: payload,
        };
        if let Some(engine) = ENGINE.get() {
            // SAFETY: these are the arguments that the engine gave us, with a list of one of its commands.
            unsafe {
                (engine.execute_commands)(
                    self.context,
                    LIST,
                    self.counter,
                    ptr::from_ref(&entry),
                    1,
                );
            }
        }
    }
}

impl Renderer for Queued {
    type Error = Box<dyn std::error::Error>;

    fn targets(&mut self, bound: &Bound) -> Result<()> {
        if live().problem().is_some() {
            return Ok(());
        }
        if self.awaits_ui {
            let state = self.state.get_or_insert_with(|| live().state());
            let window = state.window.as_ref();
            let window = window.and_then(|window| POINTERS.texture(address(Some(&window.object))));
            let target = POINTERS.target(bound.targets[0]);
            self.is_in_window = window
                .zip(target)
                .is_some_and(|(window, target)| Arc::ptr_eq(window, target.texture()));
            if reshade::is_there() {
                let size = state.window_size();
                state.scene.follow(bound, size);
            }
        }
        if !self.has_listener {
            return Ok(());
        }
        let before = self.state.take().map(|state| state.builder.progress());
        // SAFETY: the engine keeps the targets of its queue alive until the queue is done, and the state is not locked.
        unsafe { listener::tell(bound) };
        let state = self.state.insert(live().state());
        state.immediate.follow_views(bound);
        if before != Some(state.builder.progress()) {
            // Whoever draws can change the game's memory, too.
            state.builder.forget();
        }
        Ok(())
    }

    fn draw(&mut self, bound: &Bound, draw: Draw) -> Result<()> {
        if self.awaits_ui {
            self.look_for_ui(bound);
        }
        let state = self.state.get_or_insert_with(|| live().state());
        if state.tones.keep(bound, draw) {
            return Ok(());
        }
        let is_drawn = state.on("a draw", |building| building.draw(bound, draw));
        self.was_in_window |= is_drawn && self.is_in_window;
        if tones::is_square(bound, draw) {
            if is_drawn {
                state.follow_between(bound, draw);
            }
        } else if is_drawn && self.awaits_ui && reshade::is_there() {
            let size = state.window_size();
            state.scene.draw(bound, size);
        }
        Ok(())
    }

    fn dispatch(&mut self, bound: &Bound, groups: Groups) -> Result<()> {
        let state = self.state.get_or_insert_with(|| live().state());
        if self.awaits_ui && reshade::is_there() {
            state.scene.dispatch(bound);
        }
        if !state.tones.is_empty() && state.tones.is_disjoint_dispatch(bound, groups) {
            state.on_disjoint("a dispatch", |building| building.dispatch(bound, groups));
            return Ok(());
        }
        self.on("a dispatch", |building| building.dispatch(bound, groups))
    }

    fn clear_color(&mut self, view: Address, color: [f32; 4]) -> Result<()> {
        self.on("a clear", |building| building.clear_color(view, color))
    }

    fn clear_depth(
        &mut self,
        view: Address,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> Result<()> {
        self.on("a clear", |building| {
            building.clear_depth(view, depth, stencil)
        })
    }

    fn copy_part(&mut self, copy: CopyPart) -> Result<()> {
        let state = self.state.get_or_insert_with(|| live().state());
        if state.tones.keep_copy(copy) {
            return Ok(());
        }
        self.on("a copy", |building| building.copy_part(copy))
    }

    fn copy_all(&mut self, destination: Address, source: Address) -> Result<()> {
        self.on("a copy", |building| building.copy_all(destination, source))
    }

    fn callback(&mut self, bound: &Bound, callback: &Callback) -> Result<()> {
        let state = self.state.get_or_insert_with(|| live().state());
        if self.has_listener {
            // The targets are those that the engine really set last, which are others than in `bound` after a reset.
            state.immediate.follow_views(bound);
        } else {
            // SAFETY: the engine keeps the targets of its queue alive until the queue is done.
            unsafe { state.immediate.follow(bound) };
        }
        self.leave(Address(ptr::from_ref(callback).addr() as u64));
        Ok(())
    }

    fn other(&mut self, command: Command) -> Result<()> {
        self.leave(command.payload);
        Ok(())
    }
}

/// Runs the engine's main list in its place.
///
/// # Safety
/// The arguments are those of [`ExecuteCommands`](crate::engine::ExecuteCommands).
pub unsafe extern "system" fn execute_commands(
    context: *mut c_void,
    _list: u32,
    counter: *mut u32,
    entries: *const CommandEntry,
    count: u32,
) {
    let live = live();
    if live.problem().is_some() {
        // The game hears of it when it shows the frame.
        return;
    }
    let start = Instant::now();
    let Some(engine) = ENGINE.get() else { return };
    // SAFETY: the engine keeps both numbers up to date, and changes neither while its queue runs.
    let (device, frame) = unsafe { (engine.device.read(), engine.buffered_frame.read()) };
    let queue = Queue {
        device: Address(device),
        entries: Address(entries.addr() as u64),
        entry_count: count,
    };
    let mut follower = live.context.lock().unwrap_or_else(PoisonError::into_inner);
    let mut state = live.state();
    // Nobody shows frames while the window is minimized, but the engine goes on drawing them.
    if state.has_queue
        && let Err(error) = state.end_frame()
    {
        log::once(format_args!("a frame does not end: {error}"));
        // Only a lost GPU does this, and the room of this frame can still be in use.
        return;
    }
    state.has_queue = true;
    state.beginnings.queue(start);
    state.leave_out_between();
    // From a frame that nobody showed.
    state.scene = Scene::default();
    let awaits_ui = state.is_looking();
    let mut queued = Queued {
        state: Some(state),
        context,
        counter,
        has_listener: listener::is_there(),
        awaits_ui,
        is_in_window: false,
        was_in_window: false,
    };
    let ran = follower.run(
        &MEMORY,
        &queue,
        Address(context.addr() as u64),
        frame as usize,
        &mut queued,
    );
    if let Err(error) = &ran {
        log::once(format_args!("the rest of the queue is left out: {error}"));
    }
    let is_whole = ran.is_ok();
    let state = queued.state.get_or_insert_with(|| live.state());
    state.finish_tones("the end of the queue");
    // Without a new picture, the last one is still there, with its UI.
    if queued.awaits_ui && queued.was_in_window && is_whole {
        queued.finish_without_ui();
    }
    let state = queued.state.get_or_insert_with(|| live.state());
    state.builder.forget();
    state.submitter.times.add(Part::Build, start);
}
