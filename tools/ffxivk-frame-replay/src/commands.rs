//! Runs the recorded queue through our own version of the engine's immediate context, and compares each of its draws,
//! dispatches, clears and copies with what the engine made of it through D3D11.

use crate::Result;
use ffxivk_cmd_ir::{
    Address, CommandType, Memory,
    command::Callback,
    context::{
        self, Bound, CONSTANT_SLOTS, Context, CopyPart, Data, Groups, RESOURCE_SLOTS, Renderer,
        SAMPLER_SLOTS, STREAMS, UNORDERED_SLOTS,
    },
    description,
    object::ShaderBuffer,
    queue::Command,
    state::Stage,
};
use ffxivk_frame::{Call, Moment, ObjectKind, pairing, recording::Recording};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
};

const STAGES: [Stage; Stage::COUNT] = [
    Stage::Vertex,
    Stage::Hull,
    Stage::Domain,
    Stage::Geometry,
    Stage::Pixel,
    Stage::Compute,
];

/// One value that a piece of work depends on, by name.
type Facts = BTreeMap<String, String>;

/// Something that draws, clears or copies.
struct Work<'a> {
    kind: &'static str,
    facts: Facts,
    /// What constants and vertices hold, by the name of their slot: how much of it matters is up to the engine's side.
    data: BTreeMap<String, Cow<'a, [u8]>>,
}

fn fact(facts: &mut Facts, name: impl Into<String>, value: impl std::fmt::Debug) {
    facts.insert(name.into(), format!("{value:x?}"));
}

/// What D3D11 has bound, from the recorded calls.
struct Calls<'a> {
    recording: &'a Recording,
    descriptions: HashMap<u64, Vec<u32>>,
    /// The resource that each view shows.
    shown: HashMap<u64, u64>,
    contents: HashMap<u64, &'a [u8]>,
    shaders: [u64; Stage::COUNT],
    constants: [[u64; CONSTANT_SLOTS]; Stage::COUNT],
    views: [[u64; 128]; Stage::COUNT],
    samplers: [[u64; SAMPLER_SLOTS]; Stage::COUNT],
    unordered: [u64; UNORDERED_SLOTS],
    layout: u64,
    streams: [(u64, u32, u32); 32],
    indices: (u64, u32, u32),
    topology: u32,
    targets: Vec<u64>,
    depth: u64,
    blend: u64,
    depth_state: (u64, u32),
    rasterizer: u64,
    viewports: Vec<[f32; 6]>,
    scissor: [i32; 4],
}

fn words(description: &[u8]) -> Vec<u32> {
    let (words, _) = description.as_chunks();
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

/// Whether a `D3D11_RASTERIZER_DESC` uses the scissor rectangle.
fn uses_scissor(rasterizer: &[u32]) -> bool {
    rasterizer.get(7).is_some_and(|word| *word != 0)
}

impl<'a> Calls<'a> {
    fn new(recording: &'a Recording) -> Self {
        let descriptions = recording.objects.iter().map(|object| {
            let mut words = words(&object.description);
            if object.kind == ObjectKind::BlendState {
                // The last byte of each target is followed by padding.
                for word in words[2..].iter_mut().skip(7).step_by(8) {
                    *word &= 0xFF;
                }
            }
            if object.kind == ObjectKind::DepthStencilState {
                words[description::STENCIL_MASKS] &= 0xFFFF;
            }
            (object.address, words)
        });
        let contents = recording
            .objects
            .iter()
            .filter(|object| object.kind == ObjectKind::Buffer)
            .filter_map(|object| {
                let parts = recording.contents(object.address, Moment::Before)?;
                Some((object.address, parts.first()?.1))
            });
        let shown = recording
            .objects
            .iter()
            .filter(|object| object.resource != 0)
            .map(|object| (object.address, object.resource));
        Self {
            recording,
            descriptions: descriptions.collect(),
            shown: shown.collect(),
            contents: contents.collect(),
            shaders: [0; Stage::COUNT],
            constants: [[0; CONSTANT_SLOTS]; Stage::COUNT],
            views: [[0; 128]; Stage::COUNT],
            samplers: [[0; SAMPLER_SLOTS]; Stage::COUNT],
            unordered: [0; UNORDERED_SLOTS],
            layout: 0,
            streams: [(0, 0, 0); 32],
            indices: (0, 0, 0),
            topology: 0,
            targets: Vec::new(),
            depth: 0,
            blend: 0,
            depth_state: (0, 0),
            rasterizer: 0,
            viewports: Vec::new(),
            scissor: [0; 4],
        }
    }

    fn description(&self, address: u64) -> &[u32] {
        self.descriptions.get(&address).map_or(&[], Vec::as_slice)
    }

    /// Whether what this view shows is bound as an output. Views count as showing all of a resource, which is right for
    /// those that the engine makes for shaders.
    fn is_output(&self, view: u64) -> bool {
        let Some(resource) = self.shown.get(&view) else {
            return false;
        };
        let outputs = self.targets.iter().chain(&self.unordered);
        outputs
            .chain([&self.depth])
            .any(|output| self.shown.get(output) == Some(resource))
    }

    /// D3D11 takes what becomes an output out of the inputs.
    fn unbind_inputs(&mut self) {
        for stage in 0..Stage::COUNT {
            for slot in 0..self.views[stage].len() {
                if self.is_output(self.views[stage][slot]) {
                    self.views[stage][slot] = 0;
                }
            }
        }
    }

    fn stage(&self, stage: Stage, work: &mut Work<'a>) {
        let number = stage as usize;
        fact(
            &mut work.facts,
            format!("{stage:?} shader"),
            self.shaders[number],
        );
        if self.shaders[number] == 0 {
            return;
        }
        for (slot, buffer) in self.constants[number].iter().enumerate() {
            let name = format!("{stage:?} constants {slot}");
            fact(&mut work.facts, &name, buffer);
            let held = self.contents.get(buffer).copied().unwrap_or_default();
            work.data.insert(name, Cow::Borrowed(held));
        }
        let (views, others) = self.views[number].split_at(RESOURCE_SLOTS);
        for (slot, view) in views.iter().enumerate() {
            fact(&mut work.facts, format!("{stage:?} view {slot}"), view);
        }
        if others.iter().any(|view| *view != 0) {
            fact(
                &mut work.facts,
                format!("{stage:?} view past the last"),
                others,
            );
        }
        for (slot, sampler) in self.samplers[number].iter().enumerate() {
            let words = self.description(*sampler);
            fact(&mut work.facts, format!("{stage:?} sampler {slot}"), words);
        }
    }

    fn draw(&self, pairing: &pairing::Pairing, counts: context::Draw) -> Work<'a> {
        let mut work = Work {
            kind: "draw",
            facts: Facts::new(),
            data: BTreeMap::new(),
        };
        for stage in &STAGES[..5] {
            self.stage(*stage, &mut work);
        }
        let facts = &mut work.facts;
        fact(facts, "counts", counts);
        let layout = pairing.layouts.get(&self.layout);
        fact(facts, "input layout", layout.map(|layout| &layout.elements));
        let (streams, others) = self.streams.split_at(STREAMS);
        for (slot, (buffer, stride, offset)) in streams.iter().enumerate() {
            let name = format!("stream {slot}");
            fact(facts, &name, (buffer, stride, offset));
            fact(facts, format!("stride of stream {slot}"), stride);
            let held = self.contents.get(buffer);
            let from = held.and_then(|held| held.get(*offset as usize..));
            let from = from.unwrap_or_default();
            work.data.insert(name, Cow::Borrowed(from));
        }
        if others.iter().any(|(buffer, ..)| *buffer != 0) {
            fact(facts, "stream past the last", others);
        }
        if counts.indexed {
            let (buffer, format, offset) = self.indices;
            const R32_UINT: u32 = 42;
            fact(facts, "indices", (buffer, format == R32_UINT, offset));
        }
        fact(facts, "topology", self.topology);
        fact(facts, "targets", &self.targets);
        fact(facts, "depth target", self.depth);
        fact(facts, "viewports", &self.viewports);
        let rasterizer = self.description(self.rasterizer);
        if uses_scissor(rasterizer) {
            fact(facts, "scissor", self.scissor);
        }
        fact(facts, "rasterizer", rasterizer);
        fact(facts, "blend", self.description(self.blend));
        fact(facts, "depth state", self.description(self.depth_state.0));
        fact(facts, "stencil reference", self.depth_state.1);
        work
    }

    fn dispatch(&self, groups: Groups) -> Work<'a> {
        let mut work = Work {
            kind: "dispatch",
            facts: Facts::new(),
            data: BTreeMap::new(),
        };
        self.stage(Stage::Compute, &mut work);
        fact(&mut work.facts, "unordered", self.unordered);
        fact(&mut work.facts, "groups", groups);
        work
    }

    /// All the work in the calls, with the index of the call.
    fn all(mut self, pairing: &pairing::Pairing) -> Result<Vec<(usize, Work<'a>)>> {
        let mut all = Vec::new();
        for (index, (call, data)) in self.recording.calls().enumerate() {
            if let Some(work) = self.call(pairing, call, data)? {
                all.push((index, work));
            }
        }
        Ok(all)
    }

    fn call(
        &mut self,
        pairing: &pairing::Pairing,
        call: &Call,
        data: &'a [u8],
    ) -> Result<Option<Work<'a>>> {
        fn set<T: Copy>(slots: &mut [T], first: u32, values: &[T]) -> Result<()> {
            slots
                .get_mut(first as usize..first as usize + values.len())
                .ok_or("a slot that does not exist")?
                .copy_from_slice(values);
            Ok(())
        }
        let counts =
            |indexed, count: &u32, instances: &u32, first: &u32, base: &i32| context::Draw {
                indexed,
                count: *count,
                instances: *instances,
                first: *first,
                base_vertex: *base,
            };
        let simple = |kind, facts: &[(&str, String)]| {
            let facts = facts
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()));
            Work {
                kind,
                facts: facts.collect(),
                data: BTreeMap::new(),
            }
        };
        match call {
            Call::ClearState => return Err("the state is cleared in the middle of a frame".into()),
            Call::SetShader { stage, shader } => self.shaders[*stage as usize] = *shader,
            Call::SetConstantBuffers {
                stage,
                first,
                buffers,
            } => set(&mut self.constants[*stage as usize], *first, buffers)?,
            Call::SetShaderResources {
                stage,
                first,
                views,
            } => {
                // D3D11 leaves a slot empty when the resource is an output.
                let views: Vec<_> = views
                    .iter()
                    .map(|view| if self.is_output(*view) { 0 } else { *view })
                    .collect();
                set(&mut self.views[*stage as usize], *first, &views)?;
            }
            Call::SetSamplers {
                stage,
                first,
                samplers,
            } => set(&mut self.samplers[*stage as usize], *first, samplers)?,
            Call::SetUnorderedAccessViews { first, views, .. } => {
                set(&mut self.unordered, *first, views)?;
                self.unbind_inputs();
            }
            Call::SetInputLayout { layout } => self.layout = *layout,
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
                set(&mut self.streams, *first, &streams)?;
            }
            Call::SetIndexBuffer {
                buffer,
                format,
                offset,
            } => self.indices = (*buffer, *format, *offset),
            Call::SetTopology { topology } => self.topology = *topology,
            Call::SetRenderTargets { targets, depth } => {
                self.targets.clone_from(targets);
                self.depth = *depth;
                self.unbind_inputs();
            }
            Call::SetBlendState {
                state, sample_mask, ..
            } => {
                if *sample_mask != u32::MAX {
                    return Err("a sample mask, which the engine never sets".into());
                }
                self.blend = *state;
            }
            Call::SetDepthStencilState { state, reference } => {
                self.depth_state = (*state, *reference);
            }
            Call::SetRasterizerState { state } => self.rasterizer = *state,
            Call::SetViewports { viewports } => self.viewports.clone_from(viewports),
            Call::SetScissors { scissors } => {
                if scissors.windows(2).any(|two| two[0] != two[1]) {
                    return Err("more than one scissor rectangle".into());
                }
                self.scissor = scissors.first().copied().unwrap_or_default();
            }
            Call::Draw {
                vertices,
                first_vertex,
            } => {
                let counts = counts(false, vertices, &1, first_vertex, &0);
                return Ok(Some(self.draw(pairing, counts)));
            }
            Call::DrawIndexed {
                indices,
                first_index,
                base_vertex,
            } => {
                let counts = counts(true, indices, &1, first_index, base_vertex);
                return Ok(Some(self.draw(pairing, counts)));
            }
            Call::DrawIndexedInstanced {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance: 0,
            } => {
                let counts = counts(true, indices, instances, first_index, base_vertex);
                return Ok(Some(self.draw(pairing, counts)));
            }
            Call::DrawInstanced { .. } | Call::DrawIndexedInstanced { .. } => {
                return Err("a draw that the engine does not make".into());
            }
            Call::Dispatch { groups } => return Ok(Some(self.dispatch(Groups::Direct(*groups)))),
            Call::DispatchIndirect { arguments, offset } => {
                return Ok(Some(self.dispatch(Groups::Indirect {
                    arguments: Address(*arguments),
                    offset: *offset,
                })));
            }
            Call::ClearRenderTarget { view, color } => {
                let facts = [
                    ("view", format!("{view:x}")),
                    ("color", format!("{color:?}")),
                ];
                return Ok(Some(simple("clear color", &facts)));
            }
            Call::ClearDepthStencil {
                view,
                flags,
                depth,
                stencil,
            } => {
                let depth = (flags & 1 != 0).then_some(*depth);
                let stencil = (flags & 2 != 0).then_some(*stencil);
                let facts = [
                    ("view", format!("{view:x}")),
                    ("depth", format!("{depth:?}")),
                    ("stencil", format!("{stencil:?}")),
                ];
                return Ok(Some(simple("clear depth", &facts)));
            }
            Call::CopyRegion {
                destination,
                destination_part,
                at,
                source,
                source_part,
                region,
            } => {
                if at[2] != 0 || region.is_some_and(|region| [region[2], region[5]] != [0, 1]) {
                    return Err("a copy of a part of a 3D texture".into());
                }
                let region = region.map(|[left, top, _, right, bottom, _]| {
                    [left as i32, top as i32, right as i32, bottom as i32]
                });
                let copy = CopyPart {
                    destination: Address(*destination),
                    destination_part: *destination_part,
                    at: [at[0] as i32, at[1] as i32],
                    source: Address(*source),
                    source_part: *source_part,
                    region,
                };
                return Ok(Some(simple("copy", &[("what", format!("{copy:x?}"))])));
            }
            Call::CopyResource {
                destination,
                source,
            } => {
                let what = format!("{destination:x} {source:x}");
                return Ok(Some(simple("copy all", &[("what", what)])));
            }
            // The queue starts with uploads, which are not commands. The engine also fills its own buffers.
            Call::Update { resource, .. } | Call::Write { resource, .. } => {
                self.contents.insert(*resource, data);
            }
            Call::ClearUnorderedAccessUint { .. }
            | Call::ClearUnorderedAccessFloat { .. }
            | Call::GenerateMips { .. } => {
                return Err("a call that the engine does not make".into());
            }
        }
        Ok(None)
    }
}

/// Our own context's side of it.
struct Commands<'a> {
    recording: &'a Recording,
    all: Vec<Work<'a>>,
    problems: Vec<String>,
}

impl<'a> Commands<'a> {
    fn data(&mut self, bound: &Bound, data: Data, size: u32) -> Cow<'a, [u8]> {
        match data {
            Data::Nothing | Data::Buffer(_) => Cow::default(),
            Data::Memory(address) => {
                let bytes = self.recording.bytes(address, size as usize);
                if bytes.is_none() {
                    self.problems.push(format!(
                        "{size} bytes at {:#x} were not recorded",
                        address.0
                    ));
                }
                Cow::Borrowed(bytes.unwrap_or_default())
            }
            Data::Own => bound.own.iter().flat_map(|own| own.to_le_bytes()).collect(),
        }
    }

    fn stage(&mut self, bound: &Bound, stage: Stage, work: &mut Work<'a>) {
        let bindings = &bound.stages[stage as usize];
        fact(
            &mut work.facts,
            format!("{stage:?} shader"),
            bindings.shader.0,
        );
        if bindings.shader.is_null() {
            return;
        }
        for (slot, constants) in bindings.constants.iter().enumerate() {
            let name = format!("{stage:?} constants {slot}");
            match constants.data {
                Data::Buffer(buffer) => fact(&mut work.facts, name, buffer.0),
                // The shader does not use it, and the engine can leave something there.
                Data::Nothing => {}
                data => {
                    let mut held = self.data(bound, data, constants.size);
                    if held.len() > constants.size as usize {
                        held.to_mut().truncate(constants.size as usize);
                    }
                    work.data.insert(name, held);
                }
            }
        }
        for (slot, view) in bindings.views.iter().enumerate() {
            fact(&mut work.facts, format!("{stage:?} view {slot}"), view.0);
        }
        for (slot, sampler) in bindings.samplers.iter().enumerate() {
            let words = sampler.map(description::sampler);
            let words = words.as_ref().map_or(&[][..], <[u32; 13]>::as_slice);
            fact(&mut work.facts, format!("{stage:?} sampler {slot}"), words);
        }
    }
}

impl Renderer for Commands<'_> {
    type Error = Box<dyn std::error::Error>;

    fn draw(&mut self, bound: &Bound, draw: context::Draw) -> Result<()> {
        let mut work = Work {
            kind: "draw",
            facts: Facts::new(),
            data: BTreeMap::new(),
        };
        for stage in &STAGES[..5] {
            self.stage(bound, *stage, &mut work);
        }
        let layout = pairing::input_layout(
            self.recording,
            bound.declaration,
            bound.vertex_shader,
            bound.per_instance,
        )?;
        let facts = &mut work.facts;
        fact(facts, "counts", draw);
        fact(facts, "input layout", Some(&layout.elements));
        for (slot, stream) in bound.streams.iter().enumerate() {
            let name = format!("stream {slot}");
            match stream.data {
                Data::Buffer(Address(buffer)) => {
                    fact(facts, name, (buffer, stream.stride, stream.offset));
                }
                // The engine can leave a stream bound that the draw does not name. That matters only if it is read.
                Data::Nothing => {
                    let mut elements = layout.elements.iter();
                    if elements.any(|element| element.stream as usize == slot) {
                        fact(facts, name, (0, 0, 0));
                    }
                }
                data => {
                    fact(facts, format!("stride of {name}"), stream.stride);
                    let held = self.data(bound, data, 0);
                    let from = held[stream.offset as usize..].to_vec();
                    work.data.insert(name, Cow::Owned(from));
                }
            }
        }
        if draw.indexed {
            fact(
                facts,
                "indices",
                (bound.index_buffer.0, bound.wide_indices, 0),
            );
        }
        fact(facts, "topology", bound.topology);
        let targets: Vec<_> = bound.targets[..bound.target_count]
            .iter()
            .map(|target| target.0)
            .collect();
        fact(facts, "targets", targets);
        fact(facts, "depth target", bound.depth.0);
        fact(facts, "viewports", &bound.viewports[..bound.viewport_count]);
        let rasterizer = description::rasterizer(bound.rasterizer);
        if uses_scissor(&rasterizer) {
            fact(facts, "scissor", bound.scissor);
        }
        fact(facts, "rasterizer", rasterizer);
        let blend = description::blend(&bound.blend, bound.independent_blend);
        fact(facts, "blend", blend);
        let (depth, reference) = description::depth_stencil(bound.depth_state, bound.stencil_state);
        fact(facts, "depth state", depth);
        fact(facts, "stencil reference", reference);
        self.all.push(work);
        Ok(())
    }

    fn dispatch(&mut self, bound: &Bound, groups: Groups) -> Result<()> {
        let mut work = Work {
            kind: "dispatch",
            facts: Facts::new(),
            data: BTreeMap::new(),
        };
        self.stage(bound, Stage::Compute, &mut work);
        fact(
            &mut work.facts,
            "unordered",
            bound.unordered.map(|view| view.0),
        );
        fact(&mut work.facts, "groups", groups);
        self.all.push(work);
        Ok(())
    }

    fn clear_color(&mut self, view: Address, color: [f32; 4]) -> Result<()> {
        self.simple(
            "clear color",
            &[
                ("view", format!("{:x}", view.0)),
                ("color", format!("{color:?}")),
            ],
        );
        Ok(())
    }

    fn clear_depth(
        &mut self,
        view: Address,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> Result<()> {
        self.simple(
            "clear depth",
            &[
                ("view", format!("{:x}", view.0)),
                ("depth", format!("{depth:?}")),
                ("stencil", format!("{stencil:?}")),
            ],
        );
        Ok(())
    }

    fn copy_part(&mut self, copy: CopyPart) -> Result<()> {
        self.simple("copy", &[("what", format!("{copy:x?}"))]);
        Ok(())
    }

    fn copy_all(&mut self, destination: Address, source: Address) -> Result<()> {
        let what = format!("{:x} {:x}", destination.0, source.0);
        self.simple("copy all", &[("what", what)]);
        Ok(())
    }

    fn callback(&mut self, _: &Bound, callback: &Callback) -> Result<()> {
        self.problems
            .push(format!("a callback to {:#x}", callback.function.0));
        Ok(())
    }

    fn other(&mut self, command: Command) -> Result<()> {
        if command.kind != CommandType::Query {
            self.problems.push(format!("{:?}", command.kind));
        }
        Ok(())
    }
}

impl Commands<'_> {
    fn simple(&mut self, kind: &'static str, facts: &[(&str, String)]) {
        let facts = facts
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.clone()));
        self.all.push(Work {
            kind,
            facts: facts.collect(),
            data: BTreeMap::new(),
        });
    }
}

/// Whether D3D11 can have this bound although the engine does not name it: leftovers in slots that no shader reads.
fn can_be_left_over(name: &str) -> bool {
    let is_constant = name.contains(" constants ");
    let is_stream = name.starts_with("stream ") && !name.ends_with("past the last");
    is_constant || is_stream || name.starts_with("stride of ")
}

/// What differs, by kind, with how often and where first.
type Different = BTreeMap<String, (usize, String)>;

/// Compares a piece of work with what D3D11 had, and counts the values.
fn compare(
    index: usize,
    call: &Work<'_>,
    command: &Work<'_>,
    different: &mut Different,
    left_over: &mut BTreeMap<String, usize>,
) -> usize {
    let mut note = |name: String, place: String| {
        different.entry(name).or_insert((0, place)).0 += 1;
    };
    for (name, value) in &command.facts {
        let theirs = call.facts.get(name);
        if theirs != Some(value) {
            let place = format!("call {index}, {name}: {value}, and D3D11 had {theirs:?}");
            note(general(name), place);
        }
    }
    for (name, held) in &command.data {
        let theirs = call.data.get(name);
        if held.is_empty() || !theirs.is_some_and(|theirs| theirs.starts_with(held)) {
            note(
                format!("contents of {}", general(name)),
                format!("call {index}, {} bytes", held.len()),
            );
        }
    }
    for (name, value) in &call.facts {
        if command.facts.contains_key(name) || command.data.contains_key(name) {
            continue;
        }
        if can_be_left_over(name) {
            let is_empty = ["0", "(0, 0, 0)"].contains(&value.as_str());
            if !is_empty && !name.starts_with("stride of ") {
                *left_over.entry(general(name)).or_default() += 1;
            }
        } else {
            note(
                format!("{} only in D3D11", general(name)),
                format!("call {index}, {name}: {value}"),
            );
        }
    }
    command.facts.len() + command.data.len()
}

/// Fails if anything differs or cannot be compared.
pub fn run(recording: &Recording) -> Result<()> {
    let end = recording.end.as_ref();
    let end = end.ok_or("the recording was cut short")?;
    if !end.problems.is_empty() {
        return Err(format!("the recording is not complete: {:?}", end.problems).into());
    }
    let pairing = pairing::pair(recording)?;
    let calls = Calls::new(recording).all(&pairing)?;
    let frame = recording.buffered_frame();
    let frame = frame.ok_or("the recording does not tell which buffers belong to its frame")?;
    println!("the buffers of this frame are number {frame}");
    let mut commands = Commands {
        recording,
        all: Vec::new(),
        problems: Vec::new(),
    };
    let engine = Address(recording.info.immediate_context);
    let mut context = Context::new(ShaderBuffer::RECORDED);
    let ran = context.run(recording, &recording.queue(), engine, frame, &mut commands);
    let mut failures = commands.problems.len();
    if let Err(error) = ran {
        failures += 1;
        println!(
            "STOPPED after {} pieces of work: {error}",
            commands.all.len()
        );
    }
    for problem in &commands.problems {
        println!("PROBLEM: {problem}");
    }

    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    let mut values = 0;
    let mut different = Different::new();
    let mut left_over = BTreeMap::new();
    for ((index, call), command) in calls.iter().zip(&commands.all) {
        *kinds.entry(call.kind).or_default() += 1;
        if call.kind != command.kind {
            failures += 1;
            println!(
                "OUT OF STEP: call {index} is a {}, and the command gave a {}",
                call.kind, command.kind
            );
            break;
        }
        values += compare(*index, call, command, &mut different, &mut left_over);
    }
    println!("compared: {kinds:?}, with {values} values");
    println!(
        "{} pieces of work from calls and {} from commands",
        calls.len(),
        commands.all.len()
    );
    println!("bound in D3D11, but in slots that no shader reads: {left_over:?}");
    for (name, (count, place)) in &different {
        println!("DIFFERENT {count} x {name}; first at {place}");
    }
    failures += different.len() + usize::from(calls.len() != commands.all.len());
    if failures != 0 {
        return Err(format!("{failures} kinds of difference").into());
    }
    println!("all of it is the same");
    Ok(())
}

/// A name without the number of its slot.
fn general(name: &str) -> String {
    name.trim_end_matches(|character: char| character.is_ascii_digit() || character == ' ')
        .to_owned()
}
