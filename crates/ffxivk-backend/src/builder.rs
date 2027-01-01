//! Turns the engine's draws into a [`Frame`].

use crate::{
    Device, Result,
    device::{FRAMES, subresources},
    frame::{Draw, Frame, Groups, IndexBuffer, Step, Targets, VertexBuffer, Work},
    own::{Layout, Own, States},
    pipelines::{BlendKey, Key, OutputKey, Pipeline, Pipelines, PlacedProgram},
    query::{self, Answer, Kind, Query},
    residency::Residency,
    resource::{Buffer, Part, Rounding, Shows, Staging, Target, Texture, TextureView, View},
    shader::{Program, Shader, VertexInput},
    state::{self, Fixed},
    sync::{Barrier, Conflict, Tracker, Use, Uses},
    turn::{Held, Turn},
};
use ash::vk;
use ffxivk_cmd_ir::{
    Address, Memory, Missing,
    command::Callback,
    context::{self, Bound, Constants, CopyPart, Data, Renderer, STREAMS, TARGETS},
    description, input,
    queue::Command,
    shape::{Region, Shape, mip},
    state::Stage,
};
use ffxivk_gpu::{
    depth_copy::DepthCopy,
    format, gpu, group_counts,
    light::Conversion,
    memory::{Buffers, Slice},
    pipeline::{Register, Slot},
};
use rustc_hash::FxHashMap;
use std::{
    ops::Range,
    sync::{Arc, Weak},
};

/// Finds D3D11's objects by their address in the game.
pub trait Objects {
    fn buffer(&self, object: Address) -> Option<&Arc<Buffer>>;
    fn texture(&self, object: Address) -> Option<&Arc<Texture>>;
    /// A texture that only the CPU uses.
    fn staging(&self, _: Address) -> Option<&Arc<Staging>> {
        None
    }
    /// For shaders.
    fn view(&self, object: Address) -> Option<&View>;
    fn target(&self, object: Address) -> Option<&Target>;
    fn shader(&self, object: Address) -> Option<&'static Shader>;
}

/// Memory and descriptors that a frame has for itself. The GPU has to be done with it before the next frame gets it.
struct Room {
    memory: Buffers<'static>,
    descriptors: Range<u32>,
    taken: u32,
    /// What the last of the descriptors that are taken will show. They are written together.
    unwritten: Vec<vk::DeviceAddressRangeEXT>,
}

impl Room {
    /// `number` is below [`FRAMES`], and every room has its own.
    fn new(device: &'static Device, number: u32) -> Self {
        let descriptors = device.heaps.of_frame(number);
        Self {
            memory: Buffers::new(device.gpu, gpu::Memory::Upload),
            taken: descriptors.start,
            descriptors,
            unwritten: Vec::new(),
        }
    }

    /// Writes the descriptors that are missing.
    fn write(&mut self, device: &Device) -> Result<()> {
        let first = self.taken - self.unwritten.len() as u32;
        // SAFETY: each range is a slice, which stays until the room is cleared, and so do the descriptors. Nobody else has
        // them, and the GPU has not seen them yet.
        let written = unsafe { device.heaps.write_constants(first, &self.unwritten) };
        self.unwritten.clear();
        written
    }

    /// # Safety
    /// The GPU is done with everything that was built in it.
    unsafe fn clear(&mut self) {
        // SAFETY: the caller guarantees it.
        unsafe { self.memory.reset() };
        self.taken = self.descriptors.start;
        self.unwritten.clear();
    }
}

/// Enough for constants on every device, and as much as the CPU writes at once.
const CONSTANT_ALIGNMENT: u64 = 64;

/// Builds frames, one after the other. Each can be built in parts: [`Self::with`] goes on where the last call ended.
pub struct Builder {
    pub(crate) device: &'static Device,
    pub(crate) tracker: Tracker,
    pub(crate) residency: Residency,
    inputs: FxHashMap<InputKey, &'static VertexInput>,
    /// The same, by the addresses of the shader and of the [`Layout`].
    laid_out: FxHashMap<(usize, usize), &'static VertexInput>,
    graphics: FxHashMap<Key, &'static Pipeline>,
    /// The last one of them. Draws with the same pipeline mostly come one after the other.
    last_graphics: Option<(Key, &'static Pipeline)>,
    computes: FxHashMap<&'static Program, &'static Pipeline>,
    samplers: FxHashMap<Option<u32>, u32>,
    rooms: Vec<Room>,
    /// The one of the frame that is being built.
    room: usize,
    /// What was built since the last [`Self::take`].
    pub(crate) frame: Frame,
    /// Where each state is in [`Frame::fixed`].
    fixed: FxHashMap<Fixed, usize>,
    /// The last one of them that came from the engine.
    last_fixed: Option<(PackedFixed, usize)>,
    seen: Seen,
    occlusion: Occlusion,
    /// The last copy of depth since the last [`Self::take`].
    last_depth_copy: Option<LastCopy>,
    /// How often a shader expected another kind of view than the one that was bound.
    pub mismatches: usize,
}

/// What `ClearUnorderedAccessViewUint` and `ClearUnorderedAccessViewFloat` write.
#[derive(Debug, Clone, Copy)]
pub enum Clear {
    Bits([u32; 4]),
    Floats([f32; 4]),
}

/// Where a copy of depth is, for as long as it can still be left out.
struct LastCopy {
    /// Its number for the [`Tracker`], and its place in [`Frame::steps`].
    number: u64,
    step: usize,
    to: vk::ImageView,
}

/// The occlusion queries that count what is drawn now.
#[derive(Default)]
struct Occlusion {
    /// Whoever begins a query can let go of it without ending it.
    active: Vec<Weak<Query>>,
    open: Option<Arc<Answer>>,
}

impl Occlusion {
    fn forget(&mut self, query: &Arc<Query>) {
        self.active
            .retain(|active| active.as_ptr() != Arc::as_ptr(query));
    }
}

/// What was made of the game's memory. That does not change while the engine runs its queue, and can change after.
#[derive(Default)]
struct Seen {
    /// Descriptors of copied constants, by address and size.
    constants: FxHashMap<(Address, u32), u32>,
    /// By the engine's declaration, its shader, the elements that step per instance, and D3D11's shader.
    inputs: FxHashMap<(Address, Address, u32, Address), &'static VertexInput>,
    /// The last pipeline.
    graphics: Option<(Recipe, &'static Pipeline)>,
}

/// All that a pipeline is made from, in the engine's form. A [`Key`] takes much longer to put together.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Recipe {
    declaration: Address,
    vertex_shader: Address,
    per_instance: u32,
    /// D3D11's, from [`Stage::Vertex`] to [`Stage::Pixel`].
    shaders: [Address; Stage::Pixel as usize + 1],
    topology: u32,
    rasterizer: u32,
    blend: [u32; TARGETS],
    independent_blend: bool,
    colors: [vk::Format; TARGETS],
    color_count: usize,
    depth: vk::Format,
}

/// What a [`Fixed`] is made from, in the engine's form: the rasterizer, the depth state, the stencil state, and the format of the depth
/// target.
type PackedFixed = (u32, u32, u64, Option<u32>);

/// The elements of an input layout with the shader that they are for.
type InputKey = (usize, Vec<input::InputElement>);

impl Builder {
    pub fn new(device: &'static Device) -> Self {
        Self {
            device,
            tracker: Tracker::default(),
            residency: Residency::default(),
            inputs: FxHashMap::default(),
            laid_out: FxHashMap::default(),
            graphics: FxHashMap::default(),
            last_graphics: None,
            computes: FxHashMap::default(),
            samplers: FxHashMap::default(),
            rooms: (0..FRAMES)
                .map(|number| Room::new(device, number))
                .collect(),
            room: 0,
            frame: Frame::default(),
            fixed: FxHashMap::default(),
            last_fixed: None,
            seen: Seen::default(),
            occlusion: Occlusion::default(),
            last_depth_copy: None,
            mismatches: 0,
        }
    }

    /// Starts the next frame.
    ///
    /// # Safety
    /// The GPU is done with the frame [`FRAMES`] before it.
    pub unsafe fn next_frame(&mut self) {
        self.forget();
        self.room = (self.room + 1) % self.rooms.len();
        // SAFETY: the caller guarantees it, because that is the frame that had this room last.
        unsafe { self.rooms[self.room].clear() };
    }

    /// Whether draws count for a query now.
    pub fn is_counting(&self) -> bool {
        let mut active = self.occlusion.active.iter();
        active.any(|query| query.strong_count() != 0)
    }

    /// This is another one after every draw and everything else that is built.
    pub fn progress(&self) -> (u64, usize) {
        (self.tracker.step(), self.frame.draws.len())
    }

    /// The game's memory can be different from now on.
    pub fn forget(&mut self) {
        self.seen.constants.clear();
        self.seen.inputs.clear();
        self.seen.graphics = None;
    }

    /// Goes on with the frame.
    pub fn with<'a, M, O>(
        &'a mut self,
        turn: &'a mut Turn,
        memory: &'a M,
        objects: &'a O,
    ) -> Building<'a, M, O> {
        if self.occlusion.open.is_none() && !self.occlusion.active.is_empty() {
            // Taking what was built closed it. Without a free one, the count is too low.
            _ = self.count_anew(turn);
        }
        Building {
            builder: self,
            turn,
            memory,
            objects,
        }
    }

    /// What was built since the last time. It comes after that, and before what is built from now on. After an error, it is
    /// gone.
    pub fn take(&mut self) -> Result<Frame> {
        self.stop_counting();
        self.end_step();
        self.fixed.clear();
        self.last_fixed = None;
        self.last_depth_copy = None;
        let frame = std::mem::replace(&mut self.frame, self.device.spare.take());
        self.rooms[self.room].write(self.device)?;
        Ok(frame)
    }

    /// How many draws there are since the last [`Self::take`], and whether the last step can still get more.
    pub fn draws(&self) -> (usize, bool) {
        let is_open = self.frame.steps.last().is_some_and(|step| !step.is_done);
        (self.frame.draws.len(), is_open)
    }

    /// How many steps there are since the last [`Self::take`]. What comes next starts a new one. With `is_seen`, somebody looks
    /// at what is there now, so no copy up to here is left out later.
    pub fn split(&mut self, is_seen: bool) -> usize {
        self.end_step();
        if is_seen {
            self.last_depth_copy = None;
        }
        self.frame.steps.len()
    }

    /// Ends the answer that is open.
    fn stop_counting(&mut self) {
        if let Some(open) = self.occlusion.open.take() {
            self.end_step();
            let work = Work::EndOcclusion(open.pool, open.number);
            self.step(Barrier::default(), work);
        }
    }

    /// Vulkan counts for one answer at a time. So whenever a query begins or ends, all that are active go on with a new
    /// one.
    fn count_anew(&mut self, turn: &mut Turn) -> Result<()> {
        self.stop_counting();
        self.occlusion.active.retain(|query| {
            let Some(query) = query.upgrade() else {
                return false;
            };
            let stays = query.answers.get(turn).len() < query::MOST_OF_ONE;
            if !stays {
                query.restart(turn, Vec::new());
            }
            stays
        });
        if self.occlusion.active.is_empty() {
            return Ok(());
        }
        let answer = self.device.answer(Kind::Occlusion)?;
        self.end_step();
        let work = Work::BeginOcclusion(answer.pool, answer.number);
        self.step(Barrier::default(), work);
        for query in self.occlusion.active.iter().filter_map(Weak::upgrade) {
            query.answers.get_mut(turn).push(answer.clone());
        }
        self.occlusion.open = Some(answer);
        Ok(())
    }

    /// The engine makes some copies of depth again before anybody used the ones from before. Those are left out: a new copy
    /// always covers everything. `last_use` is the number of the last step that used the target before this one.
    fn copy_depth(&mut self, barrier: Barrier, copy: DepthCopy, last_use: u64) {
        if let Some(last) = &self.last_depth_copy
            && last.to == copy.to
            && last.number == last_use
        {
            // Its barrier stays, because later steps count on it.
            self.frame.steps[last.step].work = Work::Wait;
        }
        self.last_depth_copy = Some(LastCopy {
            number: self.tracker.step(),
            step: self.frame.steps.len(),
            to: copy.to,
        });
        self.step(barrier, Work::CopyDepth(copy));
    }

    /// Lets nothing be added to the last step.
    pub(crate) fn end_step(&mut self) {
        if let Some(step) = self.frame.steps.last_mut()
            && !step.is_done
        {
            step.is_done = true;
            self.tracker.next(&step.barrier);
        }
    }

    /// Adds a step that is complete.
    pub(crate) fn step(&mut self, barrier: Barrier, work: Work) {
        self.frame.steps.push(Step {
            barrier,
            work,
            is_done: false,
        });
        self.end_step();
    }
}

/// What a [`Builder`] needs while it goes on with a frame.
pub struct Building<'a, M, O> {
    pub(crate) builder: &'a mut Builder,
    pub turn: &'a mut Turn,
    memory: &'a M,
    objects: &'a O,
}

fn missing(what: &'static str, object: Address) -> Missing {
    Missing(what, object)
}

fn conflict(Conflict: Conflict) -> Box<dyn std::error::Error> {
    "a resource that is written and used in another way at once".into()
}

impl<'a, M: Memory, O: Objects> Building<'a, M, O> {
    /// A view of a texture as our own compute shaders read or write it.
    fn flat(&self, view: Address, kind: vk::DescriptorType) -> Result<&'a TextureView> {
        let found = self.objects.view(view);
        match found.ok_or_else(|| missing("a view", view))? {
            View::Texture(view)
                if view.kind == kind
                    && view.view == vk::ImageViewType::TYPE_2D
                    && (kind != vk::DescriptorType::STORAGE_IMAGE
                        || view.format == vk::Format::R16G16B16A16_SFLOAT) =>
            {
                Ok(view)
            }
            _ => Err("a view of another kind".into()),
        }
    }

    fn target(&self, view: Address) -> Result<Option<&'a Target>> {
        if view.is_null() {
            return Ok(None);
        }
        let target = self.objects.target(view);
        Ok(Some(target.ok_or_else(|| missing("a target", view))?))
    }

    /// Ends the last step, and returns the barrier of the next one, which uses these resources.
    fn next_step<'u>(
        &mut self,
        uses: impl IntoIterator<Item = (&'u Held<Uses>, Use)>,
    ) -> Result<Barrier> {
        self.builder.end_step();
        let mut barrier = Barrier::default();
        for (uses, now) in uses {
            let tracker = &mut self.builder.tracker;
            let noted = tracker.note(uses.get_mut(self.turn), now, &mut barrier);
            if noted.is_err() {
                tracker.skip();
            }
            noted.map_err(conflict)?;
        }
        Ok(barrier)
    }

    /// Makes the last step one that draws to the bound targets. Returns the DXGI format of the depth target.
    fn render_to(&mut self, bound: &Bound) -> Result<(Targets, Option<u32>)> {
        let mut targets = Targets {
            color_count: bound.target_count,
            ..Targets::default()
        };
        let mut textures: [Option<&'a Arc<Texture>>; TARGETS + 1] = [None; _];
        for (slot, view) in bound.targets[..bound.target_count].iter().enumerate() {
            if let Some(target) = self.target(*view)? {
                targets.colors[slot] = Some(target.attachment);
                textures[slot] = Some(&target.texture);
            }
        }
        let depth = self.target(bound.depth)?;
        if let Some(target) = depth {
            targets.depth = Some(target.attachment);
            textures[TARGETS] = Some(&target.texture);
        }
        let dxgi = depth.map(|depth| depth.dxgi);
        if let Some(Step {
            work: Work::Render { targets: last, .. },
            is_done: false,
            ..
        }) = self.builder.frame.steps.last()
            && *last == targets
        {
            return Ok((targets, dxgi));
        }
        let uses = textures.iter().enumerate().filter_map(|(slot, texture)| {
            let now = if slot == TARGETS {
                Use::Depth
            } else {
                Use::Color
            };
            texture.map(|texture| (&texture.uses, now))
        });
        let barrier = self.next_step(uses)?;
        let first = self.builder.frame.draws.len();
        self.builder.frame.steps.push(Step {
            barrier,
            work: Work::Render {
                targets,
                draws: first..first,
            },
            is_done: false,
        });
        Ok((targets, dxgi))
    }

    /// Copies what a shader gets from the game's memory, and returns its descriptor.
    fn upload_constants(&mut self, data: &[u8]) -> Result<u32> {
        let room = &mut self.builder.rooms[self.builder.room];
        let slice = room.memory.take(data.len() as u64, CONSTANT_ALIGNMENT)?;
        // SAFETY: the slice is new.
        unsafe { slice.write(data) };
        self.show_constants(slice)
    }

    /// A descriptor for this frame. The slice has to stay as long.
    fn show_constants(&mut self, slice: Slice) -> Result<u32> {
        let room = &mut self.builder.rooms[self.builder.room];
        if room.taken == room.descriptors.end {
            return Err("a frame has too many constants".into());
        }
        let number = room.taken;
        room.taken += 1;
        room.unwritten.push(vk::DeviceAddressRangeEXT {
            address: slice.address,
            size: slice.size,
        });
        Ok(number)
    }

    /// The number of the descriptor for constants. `read` is how the stage reads.
    fn constants(&mut self, bound: &Bound, constants: &Constants, read: Use) -> Result<u32> {
        match constants.data {
            Data::Buffer(buffer) => {
                let object = self.objects.buffer(buffer);
                let buffer = object.ok_or_else(|| missing("a constant buffer", buffer))?;
                if *buffer.is_written.get(self.turn) {
                    self.note_in_step(&buffer.uses, read)?;
                }
                if constants.size == 0 {
                    return buffer.constants(self.turn);
                }
                // What a shader reads after the end of the buffer is zero.
                let slice = buffer.slice(self.turn);
                let left = slice.size.saturating_sub(constants.offset.into());
                if left == 0 {
                    return self
                        .builder
                        .device
                        .heaps
                        .empty(vk::DescriptorType::UNIFORM_BUFFER);
                }
                self.show_constants(Slice {
                    size: left.min(constants.size.into()),
                    ..slice.after(constants.offset.into())
                })
            }
            Data::Memory(address) if constants.size != 0 => {
                let key = (address, constants.size);
                if let Some(number) = self.builder.seen.constants.get(&key) {
                    return Ok(*number);
                }
                let memory = self.memory;
                let data = memory.bytes(address, constants.size as usize);
                let number = self.upload_constants(data.ok_or("constants are missing")?)?;
                self.builder.seen.constants.insert(key, number);
                Ok(number)
            }
            Data::Own => {
                let data: Vec<u8> = bound.own.iter().flat_map(|own| own.to_le_bytes()).collect();
                let data = data.get(..constants.size as usize);
                self.upload_constants(data.ok_or("too many constants for one draw")?)
            }
            Data::Nothing | Data::Memory(_) => self
                .builder
                .device
                .heaps
                .empty(vk::DescriptorType::UNIFORM_BUFFER),
        }
    }

    /// The number of the descriptor for a view. A view that is not what the shader expects counts as empty: the GPU would
    /// take one kind of descriptor for the other, and read from an address that is none.
    fn view(
        &mut self,
        (bound, states): (&Bound, States<'_>),
        view: Address,
        slot: &Slot,
        now: Use,
    ) -> Result<u32> {
        let heaps = &self.builder.device.heaps;
        if view.is_null() {
            return heaps.empty(slot.kind);
        }
        let view = self
            .objects
            .view(view)
            .ok_or_else(|| missing("a view", view))?;
        let (number, uses) = match view {
            View::Texture(view)
                if view.kind == slot.kind
                    && slot.image.is_some_and(|image| image.view == view.view) =>
            {
                (view.number(self.turn)?, &view.texture.uses)
            }
            View::Buffer(view) if slot.kind == vk::DescriptorType::STORAGE_BUFFER => {
                (view.number(self.turn)?, &view.buffer.uses)
            }
            _ => {
                self.builder.mismatches += 1;
                return heaps.empty(slot.kind);
            }
        };
        // An earlier slot or draw can have read another part of a target already. That says nothing about this part.
        let reads_target = matches!(view, View::Texture(_))
            && !now.writes()
            && self.builder.tracker.is_written(uses.get(self.turn));
        let noted = if reads_target {
            Err(conflict(Conflict))
        } else {
            self.note_in_step(uses, now)
        };
        if let Err(error) = noted {
            let View::Texture(view) = view else {
                return Err(error);
            };
            if !self.is_apart(bound, states, &view.texture, view.shows, now) {
                return Err(error);
            }
            let step = self.builder.frame.steps.last_mut().ok_or("no step")?;
            let uses = uses.get_mut(self.turn);
            let tracker = &self.builder.tracker;
            tracker.note_apart(uses, now, &mut step.barrier);
        }
        Ok(number)
    }

    /// Whether what a draw or dispatch reads of a texture and what it writes of it are different parts, as when each mip level
    /// is made from the one before it.
    fn is_apart(
        &self,
        bound: &Bound,
        states: States<'_>,
        texture: &Arc<Texture>,
        shown: Shows,
        now: Use,
    ) -> bool {
        let of_view = |address: Address| match self.objects.view(address) {
            Some(View::Texture(view)) if Arc::ptr_eq(&view.texture, texture) => Some(view.shows),
            _ => None,
        };
        let is_compute = matches!(now, Use::ReadByCompute | Use::WrittenByCompute);
        let written: Vec<Shows> = if is_compute {
            let views = (0..).map_while(|slot| states.unordered(bound, slot));
            views.filter_map(of_view).collect()
        } else {
            let targets = bound.targets[..bound.target_count].iter();
            targets
                .chain([&bound.depth])
                .filter_map(|target| self.objects.target(*target))
                .filter(|target| Arc::ptr_eq(&target.texture, texture))
                .map(|target| target.shows)
                .collect()
        };
        let read: Vec<Shows> = if is_compute {
            let views = (0..).map_while(|slot| states.resource(bound, Stage::Compute, slot));
            views.filter_map(of_view).collect()
        } else {
            vec![shown]
        };
        // Views of a texture with depth show all slices of a level, and targets on it name some.
        let has_depth = texture.kind == vk::ImageType::TYPE_3D;
        let whole = |shows: &Shows| Shows {
            layer: if has_depth { 0 } else { shows.layer },
            layers: if has_depth { 1 } else { shows.layers },
            ..*shows
        };
        let overlaps = |one: &Shows, other: &Shows| whole(one).overlaps(&whole(other));
        read.iter()
            .all(|read| !written.iter().any(|written| overlaps(written, read)))
    }

    fn sampler(&mut self, packed: Option<u32>) -> Result<u32> {
        if let Some(number) = self.builder.samplers.get(&packed) {
            return Ok(*number);
        }
        let number = self.builder.device.sampler(packed)?;
        self.builder.samplers.insert(packed, number);
        Ok(number)
    }

    /// Notes that the last step uses a resource.
    fn note_in_step(&mut self, uses: &Held<Uses>, now: Use) -> Result<()> {
        let step = self.builder.frame.steps.last_mut().ok_or("no step")?;
        let tracker = &self.builder.tracker;
        tracker
            .note(uses.get_mut(self.turn), now, &mut step.barrier)
            .map_err(conflict)
    }

    /// Writes down what the shaders of a pipeline read. Returns where, and the first word that they read.
    fn push(
        &mut self,
        bound: &Bound,
        states: States<'_>,
        pipeline: &Pipeline,
    ) -> Result<(Range<usize>, usize)> {
        const NO_SLOT: &str = "a slot that does not exist";
        let first_word = pipeline
            .shaders
            .iter()
            .find(|placed| !placed.program.code.slots.is_empty())
            .map_or(0, |placed| placed.first_word);
        let start = self.builder.frame.words.len();
        let count = pipeline.words.saturating_sub(first_word);
        self.builder.frame.words.resize(start + count, 0);
        for placed in &pipeline.shaders {
            let PlacedProgram { stage, program, .. } = *placed;
            let bindings = &bound.stages[stage as usize];
            let read = match stage {
                Stage::Pixel => Use::ReadByPixels,
                Stage::Compute => Use::ReadByCompute,
                _ => Use::ReadByGeometry,
            };
            for (index, slot) in program.code.slots.iter().enumerate() {
                let at = |slots: usize, number: u32| {
                    let number = number as usize;
                    (number < slots).then_some(number).ok_or(NO_SLOT)
                };
                let word = match slot.register {
                    Register::Constants(number) => {
                        let number = at(bindings.constants.len(), number)?;
                        self.constants(bound, &bindings.constants[number], read)?
                    }
                    Register::Resource(number) => {
                        let view = states.resource(bound, stage, number as usize);
                        self.view((bound, states), view.ok_or(NO_SLOT)?, slot, read)?
                    }
                    Register::Unordered(_) if stage != Stage::Compute => {
                        return Err("a draw with a view for shaders to write to".into());
                    }
                    Register::Unordered(number) => {
                        let view = states.unordered(bound, number as usize);
                        let view = view.ok_or(NO_SLOT)?;
                        self.view((bound, states), view, slot, Use::WrittenByCompute)?
                    }
                    Register::Sampler(number) => {
                        let number = at(bindings.samplers.len(), number)?;
                        match states {
                            States::Packed => self.sampler(bindings.samplers[number])?,
                            States::Own(own) => match own.samplers[stage as usize][number] {
                                Some(sampler) => sampler.0,
                                None => self.sampler(None)?,
                            },
                        }
                    }
                };
                self.builder.frame.words[start + placed.first_word - first_word + index] = word;
            }
        }
        Ok((start..start + count, first_word))
    }

    /// The elements of an input layout, joined with a vertex shader.
    fn joined(
        &mut self,
        shader: &'static Shader,
        elements: Vec<input::InputElement>,
    ) -> Result<&'static VertexInput> {
        let lasting = (std::ptr::from_ref(shader).addr(), elements);
        if let Some(input) = self.builder.inputs.get(&lasting) {
            return Ok(input);
        }
        let input = VertexInput::new(self.builder.device, shader, &lasting.1)?;
        let input: &'static VertexInput = Box::leak(Box::new(input));
        self.builder.inputs.insert(lasting, input);
        Ok(input)
    }

    /// For draws that have a layout of their own.
    fn laid_out(
        &mut self,
        bound: &Bound,
        layout: Option<&'static Layout>,
    ) -> Result<&'static VertexInput> {
        let object = bound.stages[Stage::Vertex as usize].shader;
        let shader = self.objects.shader(object).ok_or("no vertex shader")?;
        if shader.stage != Stage::Vertex {
            return Err("not a vertex shader".into());
        }
        // Shaders without inputs need no layout.
        let layout_address = layout.map_or(0, |layout| std::ptr::from_ref(layout).addr());
        let key = (std::ptr::from_ref(shader).addr(), layout_address);
        if let Some(input) = self.builder.laid_out.get(&key) {
            return Ok(input);
        }
        let elements = layout.map(|layout| layout.elements.clone());
        let input = self.joined(shader, elements.unwrap_or_default())?;
        self.builder.laid_out.insert(key, input);
        Ok(input)
    }

    fn vertex_input(&mut self, bound: &Bound) -> Result<&'static VertexInput> {
        let object = bound.stages[Stage::Vertex as usize].shader;
        let key = (
            bound.declaration,
            bound.vertex_shader,
            bound.per_instance,
            object,
        );
        if let Some(input) = self.builder.seen.inputs.get(&key) {
            return Ok(input);
        }
        let shader = self.objects.shader(object).ok_or("no vertex shader")?;
        if shader.stage != Stage::Vertex {
            return Err("not a vertex shader".into());
        }
        let elements = input::elements(
            self.memory,
            bound.declaration,
            bound.vertex_shader,
            bound.per_instance,
        )?;
        let input = self.joined(shader, elements)?;
        self.builder.seen.inputs.insert(key, input);
        Ok(input)
    }

    /// The program of a stage other than the vertex stage.
    fn program(&self, bound: &Bound, stage: Stage) -> Result<Option<&'static Program>> {
        let object = bound.stages[stage as usize].shader;
        if object.is_null() {
            return Ok(None);
        }
        let shader = self.objects.shader(object).ok_or("a shader is missing")?;
        if shader.stage != stage {
            return Err("a shader of another stage".into());
        }
        shader.program(self.builder.device, &[]).map(Some)
    }

    fn graphics(
        &mut self,
        bound: &Bound,
        states: States<'_>,
        targets: &Targets,
        rasterizer: &description::Rasterizer,
    ) -> Result<&'static Pipeline> {
        let colors = targets
            .colors
            .map(|color| color.map_or(vk::Format::UNDEFINED, |color| color.format));
        let color_count = targets.color_count;
        let depth = targets
            .depth
            .map_or(vk::Format::UNDEFINED, |depth| depth.format);
        let recipe = matches!(states, States::Packed).then(|| Recipe {
            declaration: bound.declaration,
            vertex_shader: bound.vertex_shader,
            per_instance: bound.per_instance,
            shaders: std::array::from_fn(|stage| bound.stages[stage].shader),
            topology: bound.topology,
            rasterizer: bound.rasterizer,
            blend: bound.blend,
            independent_blend: bound.independent_blend,
            colors,
            color_count,
            depth,
        });
        if let Some((last, pipeline)) = &self.builder.seen.graphics
            && recipe.as_ref() == Some(last)
        {
            return Ok(pipeline);
        }
        let (vertex, blend) = match states {
            States::Packed => (
                self.vertex_input(bound)?,
                BlendKey::Packed(bound.blend, bound.independent_blend),
            ),
            States::Own(own) => (self.laid_out(bound, own.layout)?, BlendKey::Own(own.blend)),
        };
        let key = Key {
            vertex,
            hull: self.program(bound, Stage::Hull)?,
            domain: self.program(bound, Stage::Domain)?,
            geometry: self.program(bound, Stage::Geometry)?,
            pixel: self.program(bound, Stage::Pixel)?,
            topology: bound.topology,
            depth_clip: state::clips(rasterizer),
            mode: state::polygon_mode(rasterizer),
            output: OutputKey {
                blend,
                colors,
                color_count,
                depth,
            },
        };
        let last = self.builder.last_graphics.as_ref();
        let last = last.and_then(|(last, pipeline)| (*last == key).then_some(*pipeline));
        let pipeline = last.unwrap_or_else(|| {
            let known = self.builder.graphics.get(&key).copied();
            let pipeline = known.unwrap_or_else(|| {
                let pipeline = Pipelines::graphics(self.builder.device, key.clone());
                self.builder.graphics.insert(key.clone(), pipeline);
                pipeline
            });
            self.builder.last_graphics = Some((key, pipeline));
            pipeline
        });
        if let Some(recipe) = recipe {
            self.builder.seen.graphics = Some((recipe, pipeline));
        }
        Ok(pipeline)
    }

    /// Where the state of a draw that is not in its pipeline is in [`Frame::fixed`].
    fn fixed(
        &mut self,
        bound: &Bound,
        states: States<'_>,
        rasterizer: &description::Rasterizer,
        depth_format: Option<u32>,
    ) -> Result<usize> {
        let packed: Option<PackedFixed> = matches!(states, States::Packed).then_some((
            bound.rasterizer,
            bound.depth_state,
            bound.stencil_state,
            depth_format,
        ));
        if let Some((last, at)) = self.builder.last_fixed
            && packed == Some(last)
        {
            return Ok(at);
        }
        let (depth, reference) = states.depth_stencil(bound);
        let fixed = Fixed::new(rasterizer, &depth, reference, depth_format)?;
        let list = &mut self.builder.frame.fixed;
        let at = *self.builder.fixed.entry(fixed).or_insert_with(|| {
            list.push(fixed);
            list.len() - 1
        });
        if let Some(packed) = packed {
            self.builder.last_fixed = Some((packed, at));
        }
        Ok(at)
    }

    /// Where a buffer with vertices or indices is.
    fn vertices(&mut self, buffer: Address) -> Result<Slice> {
        let object = self.objects.buffer(buffer);
        let buffer = object.ok_or_else(|| missing("a buffer", buffer))?;
        if *buffer.is_written.get(self.turn) {
            self.note_in_step(&buffer.uses, Use::Vertices)?;
        }
        Ok(buffer.slice(self.turn))
    }

    /// One stream for each that is bound, and for each that the pipeline reads: what the last draw bound would still be there.
    fn streams(&mut self, bound: &Bound, pipeline: &Pipeline) -> Result<Range<usize>> {
        const NOTHING: VertexBuffer = VertexBuffer {
            slice: Slice::NOTHING,
            stride: 0,
        };
        let first = self.builder.frame.vertex_buffers.len();
        let is_used = |stream: &context::Stream| stream.data != Data::Nothing;
        let bound_count = bound.streams.iter().rposition(is_used);
        let bound_count = bound_count.map_or(0, |last| last + 1);
        let read = pipeline.reads.iter().map(|read| read.stream as usize + 1);
        let count = read.fold(bound_count, usize::max);
        if count > STREAMS {
            return Err("a vertex stream that the engine does not have".into());
        }
        for stream in &bound.streams[..count] {
            let slice = match stream.data {
                Data::Nothing => {
                    self.builder.frame.vertex_buffers.push(NOTHING);
                    continue;
                }
                Data::Buffer(buffer) => self.vertices(buffer)?,
                Data::Own => {
                    let data: Vec<u8> =
                        bound.own.iter().flat_map(|own| own.to_le_bytes()).collect();
                    let memory = &mut self.builder.rooms[self.builder.room].memory;
                    let slice = memory.take(data.len() as u64, CONSTANT_ALIGNMENT)?;
                    // SAFETY: the slice is new.
                    unsafe { slice.write(&data) };
                    slice
                }
                Data::Memory(_) => return Err("vertices from the game's memory".into()),
            };
            self.builder.frame.vertex_buffers.push(VertexBuffer {
                slice: slice.after(u64::from(stream.offset)),
                stride: u64::from(stream.stride),
            });
        }
        Ok(first..self.builder.frame.vertex_buffers.len())
    }

    /// Copies one part of a resource, or all of them.
    fn copy(&mut self, from: Address, to: Address, part: Option<&CopyPart>) -> Result<()> {
        let objects = self.objects;
        if let Some(from) = objects.staging(from) {
            let to = objects.texture(to).ok_or("a copy to another kind")?;
            return self.transfer(to, from, part, false);
        }
        if let Some(to) = objects.staging(to) {
            let from = objects.texture(from).ok_or("a copy from another kind")?;
            return self.transfer(from, to, part, true);
        }
        if let (Some(from), Some(to)) = (objects.buffer(from), objects.buffer(to)) {
            return self.copy_buffer(from, to, part);
        }
        let texture = |object| {
            let texture = objects.texture(object);
            texture.ok_or("a copy of a resource that is missing")
        };
        let (from, to) = (texture(from)?, texture(to)?);
        if let Rounding::To(_, view) = to.rounds {
            let copy = depth_copy(from, to, view, part)?;
            // This is a draw, but none that a query of the game may count.
            self.builder.stop_counting();
            let last_use = to.uses.get(self.turn).latest();
            let uses = [(&from.uses, Use::ReadByPixels), (&to.uses, Use::Depth)];
            let barrier = self.next_step(uses)?;
            self.builder.copy_depth(barrier, copy, last_use);
            return self.builder.count_anew(self.turn);
        }
        if matches!(from.rounds, Rounding::To(..)) {
            return Err("a copy of rounded depth to where it could be tested against".into());
        }
        let first = self.builder.frame.copies.len();
        match part {
            Some(part) => self.builder.frame.copies.push(copy_region(from, to, part)?),
            None if from.shape.parts() != to.shape.parts() => {
                return Err("a copy between textures that do not match".into());
            }
            None => {
                for part in 0..from.shape.parts() {
                    let whole = CopyPart {
                        destination: Address(0),
                        destination_part: part,
                        at: [0; 2],
                        source: Address(0),
                        source_part: part,
                        region: None,
                    };
                    self.builder
                        .frame
                        .copies
                        .push(copy_region(from, to, &whole)?);
                }
            }
        }
        // Within one texture, a copy counts as the use that writes.
        let source = (!Arc::ptr_eq(from, to)).then_some((&from.uses, Use::CopySource));
        let uses = source.into_iter().chain([(&to.uses, Use::CopyTarget)]);
        let barrier = self.next_step(uses)?;
        let work = Work::Copy {
            from: from.image(),
            to: to.image(),
            regions: first..self.builder.frame.copies.len(),
        };
        self.builder.step(barrier, work);
        Ok(())
    }
}

impl<M: Memory, O: Objects> Building<'_, M, O> {
    fn copy_buffer(
        &mut self,
        from: &Arc<Buffer>,
        to: &Arc<Buffer>,
        part: Option<&CopyPart>,
    ) -> Result<()> {
        let (start, end, at): (u32, u32, u32) = match part {
            None if from.size != to.size => {
                return Err("a copy between buffers that do not match".into());
            }
            None => (0, from.size, 0),
            Some(CopyPart { region, at, .. }) => {
                let [start, end] = match *region {
                    None => [0, from.size],
                    Some([left, _, right, _]) => [left.try_into()?, right.try_into()?],
                };
                (start, end, at[0].try_into()?)
            }
        };
        let size = end.checked_sub(start).filter(|size| *size > 0);
        let size = size.ok_or("a copy of nothing")?;
        let fits = end <= from.size && at.checked_add(size).is_some_and(|end| end <= to.size);
        if !fits || Arc::ptr_eq(from, to) {
            return Err("a copy past the end of a buffer, or within one".into());
        }
        to.let_gpu_write(self.turn, size != to.size)?;
        let mut source = from.slice(self.turn).after(start.into());
        source.size = size.into();
        let work = Work::CopyBuffer {
            from: source,
            to: to.slice(self.turn).after(at.into()),
        };
        let barrier =
            self.next_step([(&from.uses, Use::CopySource), (&to.uses, Use::CopyTarget)])?;
        self.builder.step(barrier, work);
        for buffer in [from, to] {
            if buffer.is_staging {
                *buffer.used.get_mut(self.turn) = self.builder.device.current();
            }
        }
        Ok(())
    }

    /// Replaces the bytes of a buffer from `start` on (`UpdateSubresource`).
    pub fn update_buffer(&mut self, buffer: &Buffer, start: u32, data: &[u8]) -> Result<()> {
        let end = start as usize + data.len();
        if data.is_empty() || end > buffer.size as usize {
            return Err("an upload past the end of a buffer".into());
        }
        if !(*buffer.is_written.get(self.turn) || buffer.is_staging) {
            return if data.len() == buffer.size as usize {
                buffer.replace(self.turn, data)
            } else {
                buffer.replace_part(self.turn, start, data)
            };
        }
        let room = &mut self.builder.rooms[self.builder.room];
        let from = room.memory.take(data.len() as u64, TEXEL_ALIGNMENT)?;
        // SAFETY: the slice is new.
        unsafe { from.write(data) };
        let to = buffer.slice(self.turn).after(start.into());
        let barrier = self.next_step([(&buffer.uses, Use::CopyTarget)])?;
        self.builder.step(barrier, Work::CopyBuffer { from, to });
        *buffer.used.get_mut(self.turn) = self.builder.device.current();
        Ok(())
    }

    /// Fills each mip level that a view shows from the one before it (`GenerateMips`).
    pub fn make_mips(&mut self, view: &View) -> Result<()> {
        let View::Texture(TextureView {
            texture,
            shows,
            format,
            ..
        }) = view
        else {
            return Err("mip levels of a buffer".into());
        };
        // The scaled copy below goes by the format of the texture.
        if *format != texture.format {
            return Err(format!("mip levels of {:?} as {format:?}", texture.format).into());
        }
        let Shape::Texture { size, .. } = texture.shape else {
            return Err("not a texture".into());
        };
        let is_color = texture.aspects() == vk::ImageAspectFlags::COLOR;
        if !is_color || !self.builder.device.can_scale(texture.format) {
            return Err(format!("mip levels of {:?}", texture.format).into());
        }
        let part = |level| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: level,
            base_array_layer: shows.layer,
            layer_count: shows.layers,
        };
        let corners = |level| {
            let [x, y, z] = mip(size, level).map(|size| size as i32);
            [vk::Offset3D::default(), vk::Offset3D { x, y, z }]
        };
        for level in shows.level + 1..shows.level + shows.levels {
            let region = vk::ImageBlit2::default()
                .src_subresource(part(level - 1))
                .src_offsets(corners(level - 1))
                .dst_subresource(part(level))
                .dst_offsets(corners(level));
            let barrier = self.next_step([(&texture.uses, Use::CopyTarget)])?;
            self.builder
                .step(barrier, Work::Scale(texture.image(), Box::new(region)));
        }
        Ok(())
    }

    /// Copies between a texture and one that only the CPU uses. `reads` means from the first to the second.
    fn transfer(
        &mut self,
        texture: &Texture,
        staging: &Staging,
        part: Option<&CopyPart>,
        reads: bool,
    ) -> Result<()> {
        if texture.is_packed() {
            let is_whole = part.is_none_or(|part| part.region.is_none() && part.at == [0; 2]);
            return if is_whole && texture.shape == staging.shape {
                if reads {
                    self.read_packed(texture, staging)
                } else {
                    self.write_packed(texture, staging)
                }
            } else {
                Err("a copy between a part of 24-bit depth and what the CPU uses".into())
            };
        }
        let (Shape::Texture { block, .. }, Shape::Texture { block: other, .. }) =
            (texture.shape, staging.shape)
        else {
            return Err("not a texture".into());
        };
        if block != other {
            return Err("a copy between texels of different sizes".into());
        }
        let is_color = texture.aspects() == vk::ImageAspectFlags::COLOR;
        let first = self.builder.frame.transfers.len();
        let mut add = |parts: [u32; 2], region: Option<[i32; 4]>, at: [i32; 2]| -> Result<()> {
            let [part, of_staging] = parts;
            let Part {
                offset, row_pitch, ..
            } = *staging
                .parts
                .get(of_staging as usize)
                .ok_or("no such part")?;
            let sizes = (
                texture.shape.size_of(part),
                staging.shape.size_of(of_staging),
            );
            let (Some(whole), Some(room)) = sizes else {
                return Err("not a texture".into());
            };
            // D3D11 only copies depth as a whole, and Vulkan cannot start everywhere in it.
            if !is_color && (region.is_some() || at != [0; 2] || whole != room) {
                return Err("a copy of a part of depth".into());
            }
            // Where the copy starts in the source, and its size.
            let (from, size) = match region {
                None => ([0; 2], if reads { whole } else { room }),
                Some([left, top, right, bottom]) => {
                    let size = [right.checked_sub(left), bottom.checked_sub(top)];
                    let size = size.map(|size| size.and_then(|size| u32::try_from(size).ok()));
                    let [Some(width), Some(height)] = size else {
                        return Err("a copy of nothing".into());
                    };
                    ([left, top], [width, height, 1])
                }
            };
            let corner =
                |[x, y]: [i32; 2]| -> Result<[u32; 2]> { Ok([x.try_into()?, y.try_into()?]) };
            let (from, at) = (corner(from)?, corner(at)?);
            let (in_texture, in_staging) = if reads { (from, at) } else { (at, from) };
            let end = |start: [u32; 2]| -> Result<[u32; 3]> {
                let [x, y] = [0, 1].map(|axis| start[axis].checked_add(size[axis]));
                let (x, y) = x.zip(y).ok_or("a copy past the end of a texture")?;
                Ok([x, y, size[2]])
            };
            let end_in_staging = end(in_staging)?;
            // The last block of a small mip level is larger than what is left of the texture.
            let step = [block.size, block.size, 1];
            let ends = |axis: usize| room[axis].next_multiple_of(step[axis]);
            if (0..3).any(|axis| end_in_staging[axis] > ends(axis)) {
                return Err("a copy past the end of what the CPU uses".into());
            }
            let ([left, top], [right, bottom, back]) = (in_texture, end(in_texture)?);
            let texels = [left, top, 0, right, bottom, back];
            let mut copy = texture_region(texture, part, Some(texels))?;
            let (row_length, start_in_part) = staging
                .shape
                .texels(row_pitch, in_staging)
                .ok_or("a copy of a part of a block")?;
            copy.buffer_row_length = row_length;
            copy.buffer_image_height = room[1].next_multiple_of(block.size);
            copy.buffer_offset = staging.slice.offset + offset + start_in_part;
            self.builder.frame.transfers.push(copy);
            Ok(())
        };
        match part {
            Some(part) => {
                let parts = if reads {
                    [part.source_part, part.destination_part]
                } else {
                    [part.destination_part, part.source_part]
                };
                add(parts, part.region, part.at)?;
            }
            None if texture.shape == staging.shape => {
                for part in 0..texture.shape.parts() {
                    add([part; 2], None, [0; 2])?;
                }
            }
            None => return Err("a copy between textures that do not match".into()),
        }
        let regions = first..self.builder.frame.transfers.len();
        let (of_texture, of_staging, work) = if reads {
            let (from, to) = (texture.image(), staging.slice.buffer);
            let work = Work::Read { from, to, regions };
            (Use::CopySource, Use::CopyTarget, work)
        } else {
            let (from, to) = (staging.slice.buffer, texture.image());
            let work = Work::Fill { from, to, regions };
            (Use::CopyTarget, Use::CopySource, work)
        };
        let barrier = self.next_step([(&texture.uses, of_texture), (&staging.uses, of_staging)])?;
        *staging.used.get_mut(self.turn) = self.builder.device.current();
        self.builder.step(barrier, work);
        Ok(())
    }

    /// Copies 24-bit depth that the CPU wrote.
    fn write_packed(&mut self, texture: &Texture, staging: &Staging) -> Result<()> {
        if *staging.is_unpacked.get(self.turn) {
            return Err("a copy of 24-bit depth that the CPU never saw".into());
        }
        // SAFETY: the GPU never writes to this place, only to the one for depth that is not packed.
        let data = texture.to_vulkan(unsafe { staging.slice.read() });
        let room = &mut self.builder.rooms[self.builder.room];
        let from = room.memory.take(data.len() as u64, TEXEL_ALIGNMENT)?;
        // SAFETY: the slice is new.
        unsafe { from.write(&data) };
        let first = self.builder.frame.transfers.len();
        self.builder
            .frame
            .transfers
            .extend(texture.copies(from.offset));
        let work = Work::Fill {
            from: from.buffer,
            to: texture.image(),
            regions: first..self.builder.frame.transfers.len(),
        };
        let barrier = self.next_step([(&texture.uses, Use::CopyTarget)])?;
        self.builder.step(barrier, work);
        Ok(())
    }

    /// Copies 24-bit depth to where the CPU can pack it.
    fn read_packed(&mut self, texture: &Texture, staging: &Staging) -> Result<()> {
        let to = staging.unpacked.as_ref();
        let to = to.ok_or("24-bit depth with more than one part")?.slice;
        let first = self.builder.frame.transfers.len();
        self.builder
            .frame
            .transfers
            .extend(texture.copies(to.offset));
        let work = Work::Read {
            from: texture.image(),
            to: to.buffer,
            regions: first..self.builder.frame.transfers.len(),
        };
        let uses = [
            (&texture.uses, Use::CopySource),
            (&staging.uses, Use::CopyTarget),
        ];
        let barrier = self.next_step(uses)?;
        self.builder.step(barrier, work);
        *staging.used.get_mut(self.turn) = self.builder.device.current();
        *staging.is_unpacked.get_mut(self.turn) = true;
        Ok(())
    }

    /// Replaces a part of a texture, or a region of it, with rows of data (`UpdateSubresource`).
    ///
    /// # Safety
    /// `data` has the region with these pitches.
    pub unsafe fn update_texture(
        &mut self,
        texture: &Texture,
        part: u32,
        region: Option<Region>,
        data: *const u8,
        [row_pitch, depth_pitch]: [u32; 2],
    ) -> Result<()> {
        if texture.aspects() != vk::ImageAspectFlags::COLOR {
            return Err("depth that the CPU writes".into());
        }
        let mut copy = texture_region(texture, part, region)?;
        let [row, rows, slices] = texture.shape.extent(part, region);
        let room = &mut self.builder.rooms[self.builder.room];
        let slice = room
            .memory
            .take((row * rows * slices) as u64, TEXEL_ALIGNMENT)?;
        copy.buffer_offset = slice.offset;
        let mut to = 0;
        for slice_number in 0..slices {
            for line in 0..rows {
                let from = slice_number * depth_pitch as usize + line * row_pitch as usize;
                // SAFETY: the caller guarantees the data, and the slice is new.
                unsafe {
                    let row = std::slice::from_raw_parts(data.add(from), row);
                    slice.after(to).write(row);
                }
                to += row as u64;
            }
        }
        let first = self.builder.frame.transfers.len();
        self.builder.frame.transfers.push(copy);
        let barrier = self.next_step([(&texture.uses, Use::CopyTarget)])?;
        let work = Work::Fill {
            from: slice.buffer,
            to: texture.image(),
            regions: first..first + 1,
        };
        self.builder.step(barrier, work);
        Ok(())
    }
}

/// Enough for copies of every format.
const TEXEL_ALIGNMENT: u64 = 16;

/// A part of a texture, or a region of it, for copies from or to a buffer. Regions of compressed textures have to start and
/// end between blocks, or at the edge.
fn texture_region(
    texture: &Texture,
    part: u32,
    region: Option<Region>,
) -> Result<vk::BufferImageCopy2<'static>> {
    let Shape::Texture {
        size, mips, block, ..
    } = texture.shape
    else {
        return Err("not a texture".into());
    };
    if part >= texture.shape.parts() {
        return Err("a copy of a part that does not exist".into());
    }
    let level = part % mips;
    let size = mip(size, level);
    let region = region.unwrap_or([0, 0, 0, size[0], size[1], size[2]]);
    let mut extent = [0; 3];
    for axis in 0..3 {
        let (start, end) = (region[axis], region[axis + 3]);
        let step = if axis < 2 { block.size } else { 1 };
        // The last block of a small mip level is larger than what is left of the texture.
        let fits = start < end
            && end.next_multiple_of(step) <= size[axis].next_multiple_of(step)
            && start.is_multiple_of(step)
            && (end.is_multiple_of(step) || end == size[axis]);
        if !fits {
            return Err("a copy past the end of a texture, or of a part of a block".into());
        }
        extent[axis] = end.min(size[axis]) - start;
    }
    Ok(vk::BufferImageCopy2::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: texture.aspects(),
            mip_level: level,
            base_array_layer: part / mips,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: region[0] as i32,
            y: region[1] as i32,
            z: region[2] as i32,
        })
        .image_extent(vk::Extent3D {
            width: extent[0],
            height: extent[1],
            depth: extent[2],
        }))
}

impl<M, O> Building<'_, M, O> {
    /// Starts to count samples, for queries that do.
    pub fn begin(&mut self, query: &Arc<Query>) -> Result<()> {
        if query.kind == Kind::Occlusion {
            query.restart(self.turn, Vec::new());
            self.builder.occlusion.forget(query);
            self.builder.occlusion.active.push(Arc::downgrade(query));
            self.builder.count_anew(self.turn)?;
        }
        Ok(())
    }

    /// Asks for the time, or stops to count.
    pub fn end(&mut self, query: &Arc<Query>) -> Result<()> {
        match query.kind {
            Kind::Occlusion => {
                self.builder.occlusion.forget(query);
                self.builder.count_anew(self.turn)?;
            }
            Kind::Timestamp => {
                let answer = self.builder.device.answer(Kind::Timestamp)?;
                self.builder.end_step();
                let work = Work::Timestamp(answer.pool, answer.number);
                self.builder.step(Barrier::default(), work);
                query.restart(self.turn, vec![answer]);
            }
        }
        Ok(())
    }
}

impl<M: Memory, O: Objects> Building<'_, M, O> {
    /// Like [`Renderer::draw`], and checks that the pipeline compiled before keeping the draw.
    pub fn draw_checked(&mut self, bound: &Bound, counts: context::Draw) -> Result<()> {
        self.draw_with(bound, States::Packed, counts, 0, true)
    }

    /// A draw whose states do not come from the engine.
    pub fn draw_own(
        &mut self,
        bound: &Bound,
        own: &Own,
        counts: context::Draw,
        first_instance: u32,
    ) -> Result<()> {
        self.draw_with(bound, States::Own(own), counts, first_instance, false)
    }

    /// The same for a dispatch.
    pub fn dispatch_own(
        &mut self,
        bound: &Bound,
        own: &Own,
        groups: context::Groups,
    ) -> Result<()> {
        self.dispatch_with(bound, States::Own(own), groups)
    }

    /// Lets somebody else's compute shaders use these textures in any way, right after what was built so far.
    pub fn hand_over<'t>(&mut self, textures: impl IntoIterator<Item = &'t Texture>) -> Result<()> {
        let uses = textures.into_iter();
        let uses = uses.map(|texture| (&texture.uses, Use::WrittenByCompute));
        let barrier = self.next_step(uses)?;
        self.builder.step(barrier, Work::Wait);
        Ok(())
    }

    /// Copies data for vertices, indices and the like of commands that somebody else records for this frame.
    pub fn upload(&mut self, data: &[u8]) -> Result<Slice> {
        let room = &mut self.builder.rooms[self.builder.room];
        let slice = room.memory.take(data.len() as u64, CONSTANT_ALIGNMENT)?;
        // SAFETY: the slice is new.
        unsafe { slice.write(data) };
        Ok(slice)
    }

    /// The number of the descriptor of a texture, for shaders of somebody else in this frame. Only for textures that nobody
    /// writes to after they were filled.
    pub fn number(&mut self, view: &View) -> Result<u32> {
        match view {
            View::Texture(view) => view.number(self.turn),
            View::Buffer(_) => Err("a view of a buffer, not of a texture".into()),
        }
    }

    /// Makes light of the game's picture. The second view is for shaders to write to, and shows an
    /// `R16G16B16A16_SFLOAT` texture.
    pub fn to_light(&mut self, from: Address, to: Address, size: [u32; 2]) -> Result<()> {
        let from = self.flat(from, vk::DescriptorType::SAMPLED_IMAGE)?;
        let to = self.flat(to, vk::DescriptorType::STORAGE_IMAGE)?;
        let barrier = self.next_step([
            (&from.texture.uses, Use::ReadByCompute),
            (&to.texture.uses, Use::WrittenByCompute),
        ])?;
        let conversion = Conversion::ToLight {
            from: from.number(self.turn)?,
            to: to.number(self.turn)?,
        };
        self.builder.step(barrier, Work::Convert(conversion, size));
        Ok(())
    }

    /// The other way around, in place.
    pub fn to_roots(&mut self, both: Address, size: [u32; 2]) -> Result<()> {
        let both = self.flat(both, vk::DescriptorType::STORAGE_IMAGE)?;
        let barrier = self.next_step([(&both.texture.uses, Use::WrittenByCompute)])?;
        let conversion = Conversion::ToRoots(both.number(self.turn)?);
        self.builder.step(barrier, Work::Convert(conversion, size));
        Ok(())
    }

    /// Clears what a view for shaders to write to shows.
    pub fn clear_unordered(&mut self, view: Address, clear: Clear) -> Result<()> {
        let object = self.objects.view(view);
        match object.ok_or_else(|| missing("a view", view))? {
            View::Texture(view) => {
                let color = match clear {
                    Clear::Bits(bits) => format::clear_bits(view.format, bits),
                    Clear::Floats(color) => Some(format::clear_value(view.format, color)),
                };
                let color = color.ok_or_else(|| format!("a clear of {:?}", view.format))?;
                let texture = &view.texture;
                if view.kind != vk::DescriptorType::STORAGE_IMAGE {
                    return Err("a clear of a view that is only for reading".into());
                }
                let is_zero = matches!(clear, Clear::Bits([0, 0, 0, 0]));
                if view.format != texture.format && !is_zero {
                    return Err("a clear in another format than that of the texture".into());
                }
                let barrier = self.next_step([(&texture.uses, Use::CopyTarget)])?;
                let range = Box::new(subresources(texture.aspects(), view.shows));
                self.builder
                    .step(barrier, Work::ClearImage(texture.image(), color, range));
            }
            View::Buffer(view) => {
                let Clear::Bits([bits, ..]) = clear else {
                    return Err("a clear of a buffer with fractions".into());
                };
                if !view.buffer.is_unordered {
                    return Err("a clear of a view that is only for reading".into());
                }
                let mut slice = view.buffer.slice(self.turn).after(view.first);
                slice.size = slice.size.min(view.size) & !3;
                if slice.size == 0 {
                    return Ok(());
                }
                let barrier = self.next_step([(&view.buffer.uses, Use::CopyTarget)])?;
                self.builder.step(barrier, Work::ClearBuffer(slice, bits));
            }
        }
        Ok(())
    }

    fn draw_with(
        &mut self,
        bound: &Bound,
        states: States<'_>,
        counts: context::Draw,
        first_instance: u32,
        checks_pipeline: bool,
    ) -> Result<()> {
        let has_target = |view: &Address| !view.is_null();
        if !has_target(&bound.depth) && !bound.targets[..bound.target_count].iter().any(has_target)
        {
            // Pixel shaders do nothing else than to write to targets.
            return Ok(());
        }
        let (targets, depth_format) = self.render_to(bound)?;
        let rasterizer = states.rasterizer(bound);
        let pipeline = self.graphics(bound, states, &targets, &rasterizer)?;
        if checks_pipeline {
            pipeline.handle()?;
        }
        let fixed = self.fixed(bound, states, &rasterizer, depth_format)?;
        let (push, first_word) = self.push(bound, states, pipeline)?;
        let vertex_buffers = self.streams(bound, pipeline)?;
        let indices = if counts.indexed {
            let (kind, bytes) = if bound.wide_indices {
                (vk::IndexType::UINT32, 4)
            } else {
                (vk::IndexType::UINT16, 2)
            };
            let mut slice = self.vertices(bound.index_buffer)?;
            if let States::Own(own) = states {
                if own.index_offset % bytes != 0 {
                    return Err("indices that start between two numbers".into());
                }
                slice = slice.after(own.index_offset.into());
            }
            // Vulkan only takes whole indices.
            slice.size -= slice.size % u64::from(bytes);
            Some(IndexBuffer { slice, kind })
        } else {
            None
        };
        let blend_constants = match states {
            States::Packed => None,
            States::Own(own) => Some(own.blend_factor),
        };
        self.builder.frame.draws.push(Draw {
            pipeline,
            fixed,
            push,
            first_word,
            vertex_buffers,
            indices,
            counts,
            topology: bound.topology,
            blend_constants,
            first_instance,
            // The others need a shader that picks one, which `Shader` refuses.
            viewport: bound.viewports[0],
            scissor: state::scissors(&rasterizer).then_some(bound.scissor),
        });
        // Only now, so that a draw that fails is not in it.
        if let Some(Step {
            work: Work::Render { draws, .. },
            ..
        }) = self.builder.frame.steps.last_mut()
        {
            draws.end = self.builder.frame.draws.len();
        }
        Ok(())
    }

    fn dispatch_with(
        &mut self,
        bound: &Bound,
        states: States<'_>,
        groups: context::Groups,
    ) -> Result<()> {
        let program = self.program(bound, Stage::Compute)?;
        let program = program.ok_or("no compute shader")?;
        let groups = match groups {
            context::Groups::Direct(groups) if !group_counts::fits(groups) => {
                return Err(format!("a dispatch of {groups:?} groups").into());
            }
            context::Groups::Direct(groups) => Groups::Direct(groups),
            context::Groups::Indirect { arguments, offset } => {
                Groups::Indirect(self.check_groups(arguments, offset)?)
            }
        };
        let device = self.builder.device;
        let pipeline = *self
            .builder
            .computes
            .entry(program)
            .or_insert_with(|| Pipelines::compute(device, program));
        self.builder.end_step();
        self.builder.frame.steps.push(Step {
            barrier: Barrier::default(),
            work: Work::Dispatch {
                pipeline,
                push: 0..0,
                groups,
            },
            is_done: false,
        });
        let words = self.push(bound, states, pipeline).and_then(|(words, _)| {
            if matches!(groups, Groups::Indirect(_)) {
                self.note_in_step(&device.checked_groups, Use::Arguments)?;
            }
            Ok(words)
        });
        let words = words.inspect_err(|_| {
            // Nothing of it is left.
            self.builder.frame.steps.pop();
            self.builder.tracker.skip();
        })?;
        if let Some(Step {
            work: Work::Dispatch { push, .. },
            ..
        }) = self.builder.frame.steps.last_mut()
        {
            *push = words;
        }
        self.builder.end_step();
        Ok(())
    }

    /// Checks the group counts at this place of a buffer on the GPU, right before the dispatch that uses them. Returns where
    /// that finds them.
    fn check_groups(&mut self, arguments: Address, offset: u32) -> Result<Slice> {
        if !offset.is_multiple_of(4) {
            return Err("group counts that start between two numbers".into());
        }
        let buffer = self.objects.buffer(arguments);
        let buffer = buffer.ok_or_else(|| missing("the group counts", arguments))?;
        let mut asked = buffer.slice(self.turn).after(u64::from(offset));
        if asked.size < group_counts::SIZE {
            return Err("group counts past the end of their buffer".into());
        }
        asked.size = group_counts::SIZE;
        let room = &mut self.builder.rooms[self.builder.room];
        let allowed = room.memory.take(group_counts::SIZE, TEXEL_ALIGNMENT)?;
        let device = self.builder.device;
        let barrier = self.next_step([
            (&buffer.uses, Use::ReadByCompute),
            (&device.checked_groups, Use::WrittenByCompute),
        ])?;
        self.builder
            .step(barrier, Work::CheckGroups { asked, allowed });
        Ok(allowed)
    }
}

impl<M: Memory, O: Objects> Renderer for Building<'_, M, O> {
    type Error = Box<dyn std::error::Error>;

    fn draw(&mut self, bound: &Bound, counts: context::Draw) -> Result<()> {
        self.draw_with(bound, States::Packed, counts, 0, false)
    }

    fn dispatch(&mut self, bound: &Bound, groups: context::Groups) -> Result<()> {
        self.dispatch_with(bound, States::Packed, groups)
    }

    fn clear_color(&mut self, view: Address, color: [f32; 4]) -> Result<()> {
        let target = self.target(view)?.ok_or("nothing to clear")?;
        let barrier = self.next_step([(&target.texture.uses, Use::Color)])?;
        self.builder
            .step(barrier, Work::ClearColor(target.attachment, color));
        Ok(())
    }

    fn clear_depth(
        &mut self,
        view: Address,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> Result<()> {
        let target = self.target(view)?.ok_or("nothing to clear")?;
        let barrier = self.next_step([(&target.texture.uses, Use::Depth)])?;
        let has_stencil = target.attachment.format == format::DEPTH_STENCIL;
        let stencil = stencil.filter(|_| has_stencil);
        self.builder
            .step(barrier, Work::ClearDepth(target.attachment, depth, stencil));
        Ok(())
    }

    fn copy_part(&mut self, copy: CopyPart) -> Result<()> {
        self.copy(copy.source, copy.destination, Some(&copy))
    }

    fn copy_all(&mut self, destination: Address, source: Address) -> Result<()> {
        self.copy(source, destination, None)
    }

    fn callback(&mut self, _: &Bound, callback: &Callback) -> Result<()> {
        Err(format!("a callback to {:#x}", callback.function.0).into())
    }

    fn other(&mut self, _: Command) -> Result<()> {
        Ok(())
    }
}

/// The rounded copy that takes the place of a plain one if `to` holds 24-bit depth and the game cannot draw to it. Nothing
/// can be tested against such a texture. What it holds could still get back into a depth target: by a copy, which is an
/// error, or by a shader that reads it and writes depth, which nothing notices.
fn depth_copy(
    from: &Arc<Texture>,
    to: &Arc<Texture>,
    view: vk::ImageView,
    part: Option<&CopyPart>,
) -> Result<DepthCopy> {
    let is_whole = part.is_none_or(|part| {
        part.source_part == 0
            && part.destination_part == 0
            && part.at == [0, 0]
            && part.region.is_none()
    });
    let (Rounding::From(parts) | Rounding::To(parts, _)) = from.rounds else {
        return Err("a copy to a depth texture from another kind of texture".into());
    };
    // D3D11 only copies depth as a whole, and these textures have one part.
    if !is_whole || from.shape != to.shape || Arc::ptr_eq(from, to) {
        return Err("a copy between depth textures that do not match".into());
    }
    let Shape::Texture {
        size: [width, height, _],
        ..
    } = to.shape
    else {
        return Err("not a texture".into());
    };
    Ok(DepthCopy {
        from: parts,
        to: view,
        extent: vk::Extent2D { width, height },
    })
}

fn copy_region(from: &Texture, to: &Texture, copy: &CopyPart) -> Result<vk::ImageCopy2<'static>> {
    let (Shape::Texture { block, .. }, Shape::Texture { block: other, .. }) =
        (from.shape, to.shape)
    else {
        return Err("not a texture".into());
    };
    if from.kind != to.kind || block != other {
        return Err("a copy between textures of different kinds".into());
    }
    if from.aspects() != to.aspects() {
        return Err("a copy between depth and colour".into());
    }
    let layers = |texture: &Texture, part: u32| -> Result<_> {
        let Shape::Texture { size, mips, .. } = texture.shape else {
            return Err("not a texture".into());
        };
        if part >= texture.shape.parts() {
            return Err("a copy of a part that does not exist".into());
        }
        let level = part % mips;
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: texture.aspects(),
            mip_level: level,
            base_array_layer: part / mips,
            layer_count: 1,
        };
        Ok((layers, mip(size, level).map(|size| size as i32)))
    };
    let (from_layers, size) = layers(from, copy.source_part)?;
    let (to_layers, to_size) = layers(to, copy.destination_part)?;
    // The engine copies one slice when it names a region.
    let (start, end) = match copy.region {
        Some([left, top, right, bottom]) => ([left, top, 0], [right, bottom, 1]),
        None => ([0; 3], size),
    };
    let at = [copy.at[0], copy.at[1], 0];
    let mut extent = [0; 3];
    for axis in 0..3 {
        // Regions of compressed textures start between blocks, and end there or at the edge. The last block can reach over the
        // edge, which D3D11 counts and Vulkan does not.
        let step = if axis < 2 { block.size } else { 1 };
        let end_of_blocks = (size[axis] as u32).next_multiple_of(step) as i32;
        let end = if end[axis] <= end_of_blocks {
            end[axis].min(size[axis])
        } else {
            return Err("a copy past the end of a texture".into());
        };
        let step = step as i32;
        let length = end.checked_sub(start[axis]);
        let length = length.filter(|length| *length > 0);
        let length = length.ok_or("a copy of nothing")?;
        let to_end = at[axis].checked_add(length);
        let to_end = to_end.filter(|end| *end <= to_size[axis]);
        let (true, Some(to_end)) = (start[axis] >= 0 && at[axis] >= 0, to_end) else {
            return Err("a copy past the end of a texture".into());
        };
        let is_whole =
            |start: i32, end: i32, edge: i32| start % step == 0 && (end % step == 0 || end == edge);
        if !is_whole(start[axis], end, size[axis]) || !is_whole(at[axis], to_end, to_size[axis]) {
            return Err("a copy of a part of a block".into());
        }
        extent[axis] = length as u32;
    }
    let offset = |[x, y, z]: [i32; 3]| vk::Offset3D { x, y, z };
    Ok(vk::ImageCopy2::default()
        .src_subresource(from_layers)
        .src_offset(offset(start))
        .dst_subresource(to_layers)
        .dst_offset(offset(at))
        .extent(vk::Extent3D {
            width: extent[0],
            height: extent[1],
            depth: extent[2],
        }))
}
