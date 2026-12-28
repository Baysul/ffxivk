//! Turns the recorded D3D11 calls into steps that name Vulkan objects. Everything that can be worked out before the GPU
//! starts is worked out here.

use super::{
    Result,
    objects::{Attachment, Objects, Origin, check_size},
    state::{self, Fixed},
};
use ash::vk;
use ffxivk_frame::{
    Call, Stage,
    pairing::{InputElement, InputLayout, Pairing},
    passes::Pass,
    recording::Recording,
};
use ffxivk_gpu::{
    depth_copy::DepthCopy,
    format,
    gpu::Gpu,
    memory::Slice,
    pipeline::{self, Layout, Register, Shader, TARGETS},
};
use ffxivk_shaders::{
    Compiler,
    signature::{self, Input, Kind},
    spirv,
};
use std::{
    collections::HashMap,
    hash::Hash,
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

const STAGES: usize = 6;
const GRAPHICS_STAGES: [Stage; 5] = [
    Stage::Vertex,
    Stage::Hull,
    Stage::Domain,
    Stage::Geometry,
    Stage::Pixel,
];
const CONSTANT_SLOTS: usize = 14;
const RESOURCE_SLOTS: usize = 128;
const SAMPLER_SLOTS: usize = 16;
const UNORDERED_SLOTS: usize = 8;
const STREAMS: usize = 32;
const THREADS: usize = 12;

#[derive(Debug, Clone, Copy)]
pub struct VertexBuffer {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub stride: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct IndexBuffer {
    pub slice: Slice,
    pub offset: u64,
    pub kind: vk::IndexType,
}

#[derive(Debug, Clone, Copy)]
pub struct Counts {
    /// Vertices, or indices if there is an index buffer.
    pub vertices: u32,
    pub instances: u32,
    pub first: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[derive(Debug, Clone)]
pub struct Draw {
    pub pipeline: usize,
    /// In [`Prepared::fixed`].
    pub fixed: usize,
    /// In [`Prepared::words`].
    pub push: Range<usize>,
    /// In [`Prepared::vertex_buffers`]: one for each stream from the first on.
    pub vertex_buffers: Range<usize>,
    pub indices: Option<IndexBuffer>,
    pub counts: Counts,
    pub topology: vk::PrimitiveTopology,
    pub viewport: [f32; 6],
    pub scissor: Option<[i32; 4]>,
}

#[derive(Debug, Clone, Copy)]
pub enum Groups {
    Direct([u32; 3]),
    /// At this offset in this buffer of the game. Shaders write it, so it stays in one place.
    Indirect {
        buffer: u64,
        slice: Slice,
        offset: u64,
    },
}

pub enum Step {
    Render {
        colors: Vec<Option<Attachment>>,
        depth: Option<Attachment>,
        /// In [`Prepared::draws`].
        draws: Range<usize>,
    },
    Dispatch {
        pipeline: usize,
        push: Range<usize>,
        groups: Groups,
    },
    ClearColor(Attachment, [f32; 4]),
    /// Clears depth, stencil or both.
    ClearDepth(Attachment, Option<f32>, Option<u32>),
    Copy {
        from: u64,
        to: u64,
        /// `None` copies everything.
        region: Option<CopyRegion>,
    },
    /// Copies 24-bit depth for shaders to read, and rounds it.
    CopyDepth(DepthCopy),
}

pub struct CopyRegion {
    pub from_part: u32,
    pub to_part: u32,
    pub at: [u32; 3],
    /// Left, top, front, right, bottom, back.
    pub from: Option<[u32; 6]>,
}

impl CopyRegion {
    /// Whether it is the whole first part of a texture.
    const fn is_first_part(&self) -> bool {
        self.from_part == 0
            && self.to_part == 0
            && matches!(self.at, [0, 0, 0])
            && self.from.is_none()
    }
}

#[derive(Default)]
pub struct Prepared {
    /// By pass.
    pub steps: Vec<Vec<Step>>,
    pub draws: Vec<Draw>,
    pub words: Vec<u32>,
    pub vertex_buffers: Vec<VertexBuffer>,
    pub fixed: Vec<Fixed>,
    pub pipelines: Vec<vk::Pipeline>,
    /// By pipeline: what it reads of each vertex stream.
    pub reads: Vec<Vec<StreamRead>>,
}

/// What a pipeline reads of a vertex stream.
pub struct StreamRead {
    pub binding: u32,
    pub per_instance: bool,
    /// Up to which byte of an element.
    pub bytes: u32,
}

/// Numbers things in the order in which they first appear.
struct Numbered<K> {
    numbers: HashMap<K, usize>,
}

impl<K: Eq + Hash> Numbered<K> {
    fn new() -> Self {
        Self {
            numbers: HashMap::new(),
        }
    }

    /// The number of `key`, and whether it is new.
    fn number(&mut self, key: K) -> (usize, bool) {
        let next = self.numbers.len();
        let number = *self.numbers.entry(key).or_insert(next);
        (number, number == next)
    }
}

/// All that a graphics pipeline depends on, or a compute pipeline.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Graphics {
        shaders: [u64; GRAPHICS_STAGES.len()],
        input_layout: u64,
        topology: vk::PrimitiveTopology,
        patch_control_points: u32,
        blend: u64,
        colors: Vec<vk::Format>,
        depth: vk::Format,
        depth_clip: bool,
    },
    Compute(u64),
}

struct Bound {
    shaders: [u64; STAGES],
    constants: [[u64; CONSTANT_SLOTS]; STAGES],
    resources: [[u64; RESOURCE_SLOTS]; STAGES],
    samplers: [[u64; SAMPLER_SLOTS]; STAGES],
    unordered: [u64; UNORDERED_SLOTS],
    input_layout: u64,
    /// Buffer, stride and offset.
    streams: [(u64, u32, u32); STREAMS],
    index_buffer: (u64, u32, u32),
    topology: u32,
    targets: Vec<u64>,
    depth: u64,
    blend: u64,
    depth_state: (u64, u32),
    raster: u64,
    viewport: [f32; 6],
    scissor: [i32; 4],
}

impl Bound {
    const fn new() -> Self {
        Self {
            shaders: [0; STAGES],
            constants: [[0; CONSTANT_SLOTS]; STAGES],
            resources: [[0; RESOURCE_SLOTS]; STAGES],
            samplers: [[0; SAMPLER_SLOTS]; STAGES],
            unordered: [0; UNORDERED_SLOTS],
            input_layout: 0,
            streams: [(0, 0, 0); STREAMS],
            index_buffer: (0, 0, 0),
            topology: 0,
            targets: Vec::new(),
            depth: 0,
            blend: 0,
            depth_state: (0, 0),
            raster: 0,
            viewport: [0.0; 6],
            scissor: [0; 4],
        }
    }
}

/// Pipelines with one stage of each kind have a descriptor set for each, and this is the inverse.
const fn stage_of_set(set: u32, compute: bool) -> usize {
    if compute {
        Stage::Compute as usize
    } else {
        GRAPHICS_STAGES[set as usize] as usize
    }
}

/// The inputs of every vertex shader, with whole numbers signed or unsigned like the vertex data. The game's shaders say
/// signed for both. D3D11 allows that, because the bits are the same, but Vulkan does not.
fn vertex_inputs(recording: &Recording, pairing: &Pairing) -> Result<HashMap<u64, Vec<Input>>> {
    let mut all = HashMap::new();
    for (address, shader) in &recording.shaders {
        if shader.stage == Stage::Vertex {
            let inputs = signature::inputs(&shader.dxbc)
                .ok_or_else(|| format!("{} {}: no inputs", shader.file, shader.index))?;
            all.insert(*address, inputs);
        }
    }
    let (mut vertex, mut layout) = (0, 0);
    for (call, _) in recording.calls() {
        match call {
            Call::SetShader {
                stage: Stage::Vertex,
                shader,
            } => vertex = *shader,
            Call::SetInputLayout { layout: set } => layout = *set,
            Call::ClearState => (vertex, layout) = (0, 0),
            Call::Draw { .. }
            | Call::DrawInstanced { .. }
            | Call::DrawIndexed { .. }
            | Call::DrawIndexedInstanced { .. } => {
                let (Some(inputs), Some(layout)) =
                    (all.get_mut(&vertex), pairing.layouts.get(&layout))
                else {
                    continue;
                };
                for input in inputs.iter_mut().filter(|input| input.kind != Kind::Float) {
                    let kind = element(layout, input).map(|element| kind(element.format));
                    input.kind = kind
                        .filter(|kind| *kind != Kind::Float)
                        .unwrap_or(input.kind);
                }
            }
            _ => {}
        }
    }
    Ok(all)
}

/// `inputs` are those of [`vertex_inputs`].
fn compile(
    recording: &Recording,
    compiler: &dyn Compiler,
    inputs: &HashMap<u64, Vec<Input>>,
) -> Result<HashMap<u64, Shader>> {
    let shaders: Vec<_> = recording.shaders.iter().collect();
    let made = in_parallel(shaders.len(), |index| {
        let (address, shader) = shaders[index];
        let (stage, set) = match shader.stage {
            Stage::Vertex => (vk::ShaderStageFlagBits::VERTEX, 0),
            Stage::Hull => (vk::ShaderStageFlagBits::TESSELLATION_CONTROL, 1),
            Stage::Domain => (vk::ShaderStageFlagBits::TESSELLATION_EVALUATION, 2),
            Stage::Geometry => (vk::ShaderStageFlagBits::GEOMETRY, 3),
            Stage::Pixel => (vk::ShaderStageFlagBits::FRAGMENT, 4),
            Stage::Compute => (vk::ShaderStageFlagBits::COMPUTE, 0),
        };
        let dxbc = inputs
            .get(address)
            .and_then(|inputs| signature::with_kinds(&shader.dxbc, inputs));
        let made = compiler
            .compile(dxbc.as_ref().unwrap_or(&shader.dxbc), set)
            .and_then(|code| Ok((spirv::reflect(&code)?, code)))
            .map_err(|error| format!("{} {}: {error}", shader.file, shader.index))?;
        let (interface, code) = made;
        if interface.picks_target {
            let name = format!("{} {}", shader.file, shader.index);
            return Err(format!("{name} picks a viewport or a layer"));
        }
        let shader = Shader {
            stage,
            set,
            code,
            interface,
        };
        Ok((*address, shader))
    });
    made.into_iter()
        .collect::<std::result::Result<_, String>>()
        .map_err(Into::into)
}

/// Runs `job` for every number below `count`, and returns the results in order.
fn in_parallel<T: Send>(count: usize, job: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, T)> = thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= count {
                            return done;
                        }
                        done.push((index, job(index)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a worker panicked"))
            .collect()
    });
    done.sort_unstable_by_key(|(index, _)| *index);
    done.into_iter().map(|(_, value)| value).collect()
}

struct Preparation<'a, 'gpu> {
    objects: &'a mut Objects<'gpu>,
    shaders: HashMap<u64, Shader>,
    /// Of the vertex shaders.
    inputs: HashMap<u64, Vec<Input>>,
    keys: Numbered<Key>,
    layouts: Vec<Layout>,
    fixed: Numbered<Fixed>,
    /// The number of the call being prepared.
    index: usize,
    out: Prepared,
}

pub fn prepare(
    gpu: &Gpu,
    objects: &mut Objects<'_>,
    recording: &Recording,
    pairing: &Pairing,
    passes: &[Pass],
    compiler: &dyn Compiler,
) -> Result<Prepared> {
    let inputs = vertex_inputs(recording, pairing)?;
    let mut preparation = Preparation {
        shaders: compile(recording, compiler, &inputs)?,
        inputs,
        objects,
        keys: Numbered::new(),
        layouts: Vec::new(),
        fixed: Numbered::new(),
        index: 0,
        out: Prepared::default(),
    };
    let mut bound = Bound::new();
    let mut calls = recording.calls().enumerate();
    for pass in passes {
        preparation.out.steps.push(Vec::new());
        for (index, (call, data)) in calls.by_ref() {
            preparation.index = index;
            preparation
                .call(&mut bound, call, data)
                .map_err(|error| format!("call {index}, {call:?}: {error}"))?;
            if index == *pass.calls.end() {
                break;
            }
        }
    }
    preparation.make_pipelines(gpu, pairing)?;
    Ok(preparation.out)
}

fn set<T: Copy>(slots: &mut [T], first: u32, values: &[T]) -> Result<()> {
    slots
        .get_mut(first as usize..first as usize + values.len())
        .ok_or("a slot that does not exist")?
        .copy_from_slice(values);
    Ok(())
}

impl Preparation<'_, '_> {
    fn step(&mut self, step: Step) {
        if let Some(steps) = self.out.steps.last_mut() {
            steps.push(step);
        }
    }

    fn call(&mut self, bound: &mut Bound, call: &Call, data: &[u8]) -> Result<()> {
        match call {
            Call::ClearState => *bound = Bound::new(),
            Call::SetShader { stage, shader } => bound.shaders[*stage as usize] = *shader,
            Call::SetConstantBuffers {
                stage,
                first,
                buffers,
            } => set(&mut bound.constants[*stage as usize], *first, buffers)?,
            Call::SetShaderResources {
                stage,
                first,
                views,
            } => set(&mut bound.resources[*stage as usize], *first, views)?,
            Call::SetSamplers {
                stage,
                first,
                samplers,
            } => set(&mut bound.samplers[*stage as usize], *first, samplers)?,
            Call::SetUnorderedAccessViews { first, views, .. } => {
                set(&mut bound.unordered, *first, views)?;
            }
            Call::SetInputLayout { layout } => bound.input_layout = *layout,
            Call::SetVertexBuffers {
                first,
                buffers,
                strides,
                offsets,
            } => {
                let streams: Vec<_> = buffers
                    .iter()
                    .zip(strides)
                    .zip(offsets)
                    .map(|((buffer, stride), offset)| (*buffer, *stride, *offset))
                    .collect();
                set(&mut bound.streams, *first, &streams)?;
            }
            Call::SetIndexBuffer {
                buffer,
                format,
                offset,
            } => bound.index_buffer = (*buffer, *format, *offset),
            Call::SetTopology { topology } => bound.topology = *topology,
            Call::SetRenderTargets { targets, depth } => {
                bound.targets.clone_from(targets);
                bound.depth = *depth;
            }
            Call::SetBlendState {
                state, sample_mask, ..
            } => {
                if *sample_mask != u32::MAX {
                    return Err("a sample mask".into());
                }
                bound.blend = *state;
            }
            Call::SetDepthStencilState { state, reference } => {
                bound.depth_state = (*state, *reference);
            }
            Call::SetRasterizerState { state } => bound.raster = *state,
            Call::SetViewports { viewports } => {
                // The others need a shader that picks one, which `compile` refuses.
                bound.viewport = viewports.first().copied().unwrap_or_default();
            }
            Call::SetScissors { scissors } => {
                bound.scissor = scissors.first().copied().unwrap_or_default();
            }
            Call::Draw {
                vertices,
                first_vertex,
            } => self.draw(bound, false, *vertices, 1, *first_vertex, 0, 0)?,
            Call::DrawInstanced {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => self.draw(
                bound,
                false,
                *vertices,
                *instances,
                *first_vertex,
                0,
                *first_instance,
            )?,
            Call::DrawIndexed {
                indices,
                first_index,
                base_vertex,
            } => self.draw(bound, true, *indices, 1, *first_index, *base_vertex, 0)?,
            Call::DrawIndexedInstanced {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => self.draw(
                bound,
                true,
                *indices,
                *instances,
                *first_index,
                *base_vertex,
                *first_instance,
            )?,
            Call::Dispatch { groups } => self.dispatch(bound, Groups::Direct(*groups))?,
            Call::DispatchIndirect { arguments, offset } => {
                // One that the CPU writes would move, and the check of the counts would look in the wrong place.
                let buffer = self.objects.buffers.get(arguments);
                if !buffer.is_some_and(|buffer| buffer.is_written) {
                    return Err("group counts that no shader writes".into());
                }
                let groups = Groups::Indirect {
                    buffer: *arguments,
                    slice: self.buffer(*arguments)?,
                    offset: u64::from(*offset),
                };
                self.dispatch(bound, groups)?;
            }
            Call::ClearRenderTarget { view, color } => {
                let target = self.attachment(*view)?.ok_or("nothing to clear")?;
                self.step(Step::ClearColor(target, *color));
            }
            Call::ClearDepthStencil {
                view,
                flags,
                depth,
                stencil,
            } => {
                let target = self.attachment(*view)?.ok_or("nothing to clear")?;
                let has_stencil = target.format == format::DEPTH_STENCIL;
                self.step(Step::ClearDepth(
                    target,
                    (flags & 1 != 0).then_some(*depth),
                    (flags & 2 != 0 && has_stencil).then_some(u32::from(*stencil)),
                ));
            }
            Call::CopyResource {
                destination,
                source,
            } => self.copy(*source, *destination, None)?,
            Call::CopyRegion {
                destination,
                destination_part,
                at,
                source,
                source_part,
                region,
            } => {
                let region = CopyRegion {
                    from_part: *source_part,
                    to_part: *destination_part,
                    at: *at,
                    from: *region,
                };
                self.copy(*source, *destination, Some(region))?;
            }
            Call::Update {
                resource,
                region: None,
                ..
            }
            | Call::Write { resource, .. } => self.replace(*resource, data)?,
            Call::Update { .. }
            | Call::ClearUnorderedAccessUint { .. }
            | Call::ClearUnorderedAccessFloat { .. }
            | Call::GenerateMips { .. } => {
                return Err("no recorded frame has needed this so far".into());
            }
        }
        Ok(())
    }

    /// `region` is `None` to copy everything.
    fn copy(&mut self, from: u64, to: u64, region: Option<CopyRegion>) -> Result<()> {
        let step = match self.objects.depth_copy(from, to)? {
            None => Step::Copy { from, to, region },
            Some(copy) if region.is_none_or(|region| region.is_first_part()) => {
                Step::CopyDepth(copy)
            }
            // D3D11 only copies depth as a whole, and these textures have one part.
            Some(_) => return Err("a copy of a part of a depth texture".into()),
        };
        self.step(step);
        Ok(())
    }

    /// Gives a buffer new contents in a new place, so that earlier draws still see the old ones.
    fn replace(&mut self, buffer: u64, data: &[u8]) -> Result<()> {
        let slice = self.objects.upload(Origin::Call(self.index), data)?;
        let buffer = self
            .objects
            .buffers
            .get_mut(&buffer)
            .ok_or("only buffers can be replaced so far")?;
        if buffer.is_written {
            return Err("a buffer that the CPU and shaders write to".into());
        }
        check_size(data, buffer.size)?;
        buffer.slice = slice;
        Ok(())
    }

    fn buffer(&self, address: u64) -> Result<Slice> {
        let buffer = self.objects.buffers.get(&address);
        Ok(buffer.ok_or("a buffer is missing")?.slice)
    }

    fn attachment(&self, view: u64) -> Result<Option<Attachment>> {
        if view == 0 {
            return Ok(None);
        }
        let attachment = self.objects.attachments.get(&view);
        Ok(Some(*attachment.ok_or("a target is missing")?))
    }

    /// The number of a pipeline. Its layout is made right away, and the pipeline later.
    fn pipeline(&mut self, key: Key) -> Result<usize> {
        let (number, is_new) = self.keys.number(key.clone());
        if is_new {
            let shaders = self.shaders_of(&key)?;
            let layout = Layout::new(&shaders, self.objects.heaps.strides())?;
            self.layouts.push(layout);
        }
        Ok(number)
    }

    fn shaders_of(&self, key: &Key) -> Result<Vec<&Shader>> {
        let addresses = match key {
            Key::Graphics { shaders, .. } => &shaders[..],
            Key::Compute(shader) => &[*shader],
        };
        addresses
            .iter()
            .filter(|address| **address != 0)
            .map(|address| {
                let shader = self.shaders.get(address);
                shader.ok_or_else(|| format!("shader {address:#x} is missing").into())
            })
            .collect()
    }

    /// Writes down what the shaders of a pipeline read.
    fn push(&mut self, bound: &Bound, pipeline: usize, compute: bool) -> Result<Range<usize>> {
        let start = self.out.words.len();
        let layout = &self.layouts[pipeline];
        self.out.words.resize(start + layout.words, 0);
        for slot in &layout.slots {
            let stage = stage_of_set(slot.set, compute);
            let at = start + slot.word;
            self.out.words[at] = match slot.register {
                Register::Constants(number) => {
                    let buffer = bound.constants[stage][number as usize];
                    self.objects.constants(buffer)?
                }
                Register::Resource(number) => {
                    let view = bound.resources[stage][number as usize];
                    self.objects.descriptor(view, slot)?
                }
                Register::Unordered(number) => {
                    let view = bound.unordered[number as usize];
                    self.objects.descriptor(view, slot)?
                }
                Register::Sampler(number) => self
                    .objects
                    .sampler(bound.samplers[stage][number as usize])?,
            };
        }
        Ok(start..self.out.words.len())
    }

    fn dispatch(&mut self, bound: &Bound, groups: Groups) -> Result<()> {
        let pipeline = self.pipeline(Key::Compute(bound.shaders[Stage::Compute as usize]))?;
        let push = self.push(bound, pipeline, true)?;
        self.step(Step::Dispatch {
            pipeline,
            push,
            groups,
        });
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "they are those of the D3D11 call"
    )]
    fn draw(
        &mut self,
        bound: &Bound,
        indexed: bool,
        vertices: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Result<()> {
        let colors: Vec<_> = bound
            .targets
            .iter()
            .map(|view| self.attachment(*view))
            .collect::<Result<_>>()?;
        let depth = self.attachment(bound.depth)?;
        let (topology, patch_control_points) =
            state::topology(bound.topology).ok_or("an unusual topology")?;
        let raster = self.objects.state(bound.raster);
        let key = Key::Graphics {
            shaders: GRAPHICS_STAGES.map(|stage| bound.shaders[stage as usize]),
            input_layout: bound.input_layout,
            topology,
            patch_control_points,
            blend: bound.blend,
            colors: colors
                .iter()
                .map(|color| color.map_or(vk::Format::UNDEFINED, |color| color.format))
                .collect(),
            depth: depth.map_or(vk::Format::UNDEFINED, |depth| depth.format),
            depth_clip: state::clips(raster),
        };
        let fixed = Fixed::new(
            raster,
            self.objects.state(bound.depth_state.0),
            bound.depth_state.1,
            depth.map(|depth| depth.dxgi),
        )?;
        let scissor = state::scissors(raster).then_some(bound.scissor);
        let pipeline = self.pipeline(key)?;
        let (fixed_number, is_new) = self.fixed.number(fixed);
        if is_new {
            self.out.fixed.push(fixed);
        }
        let push = self.push(bound, pipeline, false)?;

        let first_stream = self.out.vertex_buffers.len();
        let used = bound
            .streams
            .iter()
            .rposition(|(buffer, ..)| *buffer != 0)
            .map_or(0, |last| last + 1);
        for (buffer, stride, offset) in &bound.streams[..used] {
            let stream = if *buffer == 0 {
                VertexBuffer {
                    buffer: vk::Buffer::null(),
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                    stride: 0,
                }
            } else {
                let slice = self.buffer(*buffer)?;
                let offset = u64::from(*offset);
                VertexBuffer {
                    buffer: slice.buffer,
                    offset: slice.offset + offset,
                    size: slice.size.saturating_sub(offset),
                    stride: u64::from(*stride),
                }
            };
            self.out.vertex_buffers.push(stream);
        }
        let indices = if indexed {
            const R32_UINT: u32 = 42;
            let (buffer, format, offset) = bound.index_buffer;
            Some(IndexBuffer {
                slice: self.buffer(buffer)?,
                offset: u64::from(offset),
                kind: if format == R32_UINT {
                    vk::IndexType::UINT32
                } else {
                    vk::IndexType::UINT16
                },
            })
        } else {
            None
        };
        let draw = self.out.draws.len();
        self.out.draws.push(Draw {
            pipeline,
            fixed: fixed_number,
            push,
            vertex_buffers: first_stream..self.out.vertex_buffers.len(),
            indices,
            counts: Counts {
                vertices,
                instances,
                first,
                base_vertex,
                first_instance,
            },
            topology,
            viewport: bound.viewport,
            scissor,
        });

        let views = |colors: &[Option<Attachment>], depth: &Option<Attachment>| -> Vec<_> {
            let targets = colors.iter().chain([depth]);
            targets
                .map(|target| target.map(|target| target.view))
                .collect()
        };
        if let Some(Step::Render {
            colors: last_colors,
            depth: last_depth,
            draws,
        }) = self.out.steps.last_mut().and_then(|steps| steps.last_mut())
            && views(last_colors, last_depth) == views(&colors, &depth)
        {
            draws.end = draw + 1;
        } else {
            self.step(Step::Render {
                colors,
                depth,
                draws: draw..draw + 1,
            });
        }
        Ok(())
    }

    fn make_pipelines(&mut self, gpu: &Gpu, pairing: &Pairing) -> Result<()> {
        let mut keys: Vec<_> = self.keys.numbers.iter().collect();
        keys.sort_unstable_by_key(|(_, number)| **number);
        let jobs = keys
            .iter()
            .zip(&self.layouts)
            .map(|((key, _), layout)| {
                let blend = match key {
                    Key::Graphics { blend, .. } => self.objects.state(*blend),
                    Key::Compute(_) => None,
                };
                Ok((*key, layout, self.shaders_of(key)?, blend))
            })
            .collect::<Result<Vec<_>>>()?;
        let made = in_parallel(jobs.len(), |index| {
            let (key, layout, shaders, blend) = &jobs[index];
            make_pipeline(gpu, &self.inputs, pairing, key, layout, shaders, *blend)
                .map_err(|error| error.to_string())
        });
        for made in made {
            let (pipeline, reads) = made?;
            self.out.pipelines.push(pipeline);
            self.out.reads.push(reads);
        }
        Ok(())
    }
}

/// `inputs` are those of [`vertex_inputs`], `shaders` are those of the key, and `blend_state` is the description of its
/// blend state.
fn make_pipeline(
    gpu: &Gpu,
    inputs: &HashMap<u64, Vec<Input>>,
    pairing: &Pairing,
    key: &Key,
    layout: &Layout,
    shaders: &[&Shader],
    blend_state: Option<&[u32]>,
) -> Result<(vk::Pipeline, Vec<StreamRead>)> {
    let Key::Graphics {
        shaders: addresses,
        input_layout,
        topology,
        patch_control_points,
        colors,
        depth,
        depth_clip,
        ..
    } = key
    else {
        return Ok((pipeline::compute(gpu, layout, shaders[0])?, Vec::new()));
    };
    let interface = |stage| {
        let shader = shaders.iter().find(|shader| shader.stage == stage);
        shader.map(|shader| &shader.interface)
    };
    let (bindings, attributes) = match pairing.layouts.get(input_layout) {
        Some(input_layout) => vertex_input(
            input_layout,
            inputs.get(&addresses[0]).ok_or("no vertex shader")?,
            interface(vk::ShaderStageFlagBits::VERTEX).ok_or("no vertex shader")?,
        )?,
        None if *input_layout == 0 => (Vec::new(), Vec::new()),
        None => return Err("an unknown input layout".into()),
    };
    let outputs = interface(vk::ShaderStageFlagBits::FRAGMENT)
        .map_or(&[][..], |interface| &interface.outputs);
    if state::covers_by_alpha(blend_state) {
        return Err("alpha to coverage".into());
    }
    let blend: Vec<_> = (0..colors.len().min(TARGETS))
        .map(|target| {
            let mut blend = state::blend(blend_state, target)?;
            // What the shader does not write stays as it is.
            if !outputs.iter().any(|out| out.number as usize == target) {
                blend.color_write_mask = vk::ColorComponentFlags::empty();
            }
            Ok(blend)
        })
        .collect::<Result<_>>()?;
    let state = pipeline::Graphics {
        shaders,
        bindings: &bindings,
        attributes: &attributes,
        topology: *topology,
        patch_control_points: *patch_control_points,
        depth_clip: *depth_clip,
        blend: &blend,
        colors,
        depth: *depth,
        stencil: if *depth == format::DEPTH_STENCIL {
            *depth
        } else {
            vk::Format::UNDEFINED
        },
    };
    let reads = bindings
        .iter()
        .map(|binding| {
            let ends = attributes
                .iter()
                .filter(|attribute| attribute.binding == binding.binding)
                .map(|attribute| attribute.offset + attribute_size(attribute.format));
            StreamRead {
                binding: binding.binding,
                per_instance: binding.input_rate == vk::VertexInputRate::INSTANCE,
                bytes: ends.max().unwrap_or(0),
            }
        })
        .collect();
    Ok((pipeline::graphics(gpu, layout, &state)?, reads))
}

/// Bytes of a vertex attribute.
const fn attribute_size(format: vk::Format) -> u32 {
    match format {
        vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32B32A32_UINT => 16,
        vk::Format::R32G32B32_SFLOAT => 12,
        vk::Format::R32G32_SFLOAT
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT => 8,
        _ => 4,
    }
}

type VertexInput = (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
);

/// The numbers in a vertex attribute of a DXGI format.
const fn kind(dxgi: u32) -> Kind {
    match dxgi {
        3 | 12 | 30 | 36 | 42 | 57 | 62 => Kind::Unsigned,
        14 | 38 => Kind::Signed,
        _ => Kind::Float,
    }
}

/// The element that an input of a vertex shader reads.
fn element<'a>(layout: &'a InputLayout, input: &Input) -> Option<&'a InputElement> {
    layout.elements.iter().find(|element| {
        element.semantic.0.eq_ignore_ascii_case(&input.semantic)
            && element.semantic.1 == input.index
    })
}

/// Joins the elements of an input layout with the registers of a vertex shader.
fn vertex_input(
    layout: &InputLayout,
    inputs: &[Input],
    interface: &spirv::Interface,
) -> Result<VertexInput> {
    let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
    let mut attributes = Vec::new();
    for location in &interface.inputs {
        let input = inputs
            .iter()
            .find(|input| input.register == location.number)
            .ok_or("an input without a semantic")?;
        let element = element(layout, input)
            .ok_or_else(|| format!("no element for {}{}", input.semantic, input.index))?;
        if input.kind != kind(element.format) {
            return Err(format!(
                "{:?} numbers for {}{} from vertex format {}",
                input.kind, input.semantic, input.index, element.format
            )
            .into());
        }
        attributes.push(vk::VertexInputAttributeDescription {
            location: location.number,
            binding: element.stream,
            format: format::plain(element.format)
                .ok_or_else(|| format!("vertex format {}", element.format))?,
            offset: element.offset,
        });
        if !bindings
            .iter()
            .any(|binding| binding.binding == element.stream)
        {
            bindings.push(vk::VertexInputBindingDescription {
                binding: element.stream,
                stride: 0,
                input_rate: if element.per_instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                },
            });
        }
    }
    Ok((bindings, attributes))
}
