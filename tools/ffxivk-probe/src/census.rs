//! Counts what passes through the render command queue.

use bytemuck::{AnyBitPattern, Zeroable};
use ffxivk_cmd_ir::{
    Address, CommandEntry, CommandType,
    command::{
        Callback, CopySubresourceRegion, Draw, DrawIndexed, ExecuteSubCommandList, LIST_COUNT,
    },
    device,
    state::{DrawState, GeometryStage, TessellationStage},
};
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write,
    time::{Duration, Instant},
};

/// Sub lists nest at most this deep before the walk stops and reports it.
const MAX_DEPTH: u32 = 4;

/// Everything a Vulkan pipeline would be keyed on, as far as the draw itself says.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    /// Vertex, pixel, geometry, hull and domain.
    shaders: [Address; 5],
    vertex_declaration: Address,
    depth_stencil: u64,
    blend: [u32; 5],
    rasterizer: u32,
    topology: i32,
}

#[derive(Default)]
pub struct Census {
    started: Option<Instant>,
    frames: u64,
    commands: [u64; CommandType::COUNT],
    most_commands_in_a_frame: u64,
    null_entries: u64,
    unknown_tags: BTreeMap<i32, u64>,
    /// Keyed by function address and flags.
    callbacks: BTreeMap<(u64, u32), u64>,
    sub_lists: BTreeMap<u32, u64>,
    refused_sub_lists: u64,
    frames_with_skip_key: u64,
    draws_without_shaders: u64,
    geometry_draws: u64,
    tessellated_draws: u64,
    independent_blend_draws: u64,
    instances: u64,
    most_instances: u32,
    shader_copies: u64,
    shader_sets: HashSet<[Address; 5]>,
    pipelines: HashSet<PipelineKey>,
    last_pipeline: Option<PipelineKey>,
    /// Distinct values of each part of the key, to tell which parts make pipelines numerous.
    vertex_declarations: HashSet<Address>,
    depth_stencils: HashSet<u64>,
    blends: HashSet<[u32; 5]>,
    rasterizers: HashSet<u32>,
    /// Draws whose pipeline differs from that of the draw before.
    pipeline_changes: u64,
    time: Duration,
}

/// # Safety
/// `address` is null or points to a live `T`.
unsafe fn read<T: AnyBitPattern>(address: Address) -> Option<T> {
    // SAFETY: the caller guarantees it, and `AnyBitPattern` accepts whatever bytes are there.
    (!address.is_null()).then(|| unsafe { (address.0 as *const T).read_unaligned() })
}

impl Census {
    /// # Safety
    /// `game_device` is the engine's device and `entries` its `count` queue records, both valid for the call.
    pub unsafe fn frame(&mut self, game_device: Address, entries: Address, count: u32) {
        self.started.get_or_insert_with(Instant::now);
        let before: u64 = self.commands.iter().sum();
        // SAFETY: the caller guarantees both pointers.
        unsafe {
            let skip = read::<u32>(Address(game_device.0 + device::SKIP_BELOW_KEY as u64));
            self.frames_with_skip_key += u64::from(skip.is_some_and(|key| key != 0));
            self.list(game_device, entries, count, 0);
        }
        self.frames += 1;
        let total = self.commands.iter().sum::<u64>() - before;
        self.most_commands_in_a_frame = self.most_commands_in_a_frame.max(total);
    }

    pub fn add_time(&mut self, time: Duration) {
        self.time += time;
    }

    /// # Safety
    /// As for [`Self::frame`].
    unsafe fn list(&mut self, game_device: Address, entries: Address, count: u32, depth: u32) {
        if entries.is_null() {
            return;
        }
        for index in 0..u64::from(count) {
            let at = Address(entries.0 + index * size_of::<CommandEntry>() as u64);
            // SAFETY: `at` is inside the list, and a queued command starts with its tag.
            let (command, tag) = unsafe {
                let command = read(at).unwrap_or(CommandEntry::zeroed()).command;
                (command, read::<i32>(command))
            };
            let Some(tag) = tag else {
                self.null_entries += 1;
                continue;
            };
            let Some(kind) = CommandType::from_tag(tag) else {
                *self.unknown_tags.entry(tag).or_default() += 1;
                continue;
            };
            self.commands[kind as usize] += 1;
            // SAFETY: the tag says which payload the command holds.
            unsafe { self.payload(game_device, kind, command, depth) };
        }
    }

    /// # Safety
    /// As for [`Self::frame`], and `command` holds the payload of `kind`.
    unsafe fn payload(
        &mut self,
        game_device: Address,
        kind: CommandType,
        command: Address,
        depth: u32,
    ) {
        // SAFETY: the caller guarantees that the payload matches `kind`.
        unsafe {
            match kind {
                CommandType::Draw => {
                    if let Some(draw) = read::<Draw>(command) {
                        self.draw(&draw.state, draw.topology, 1);
                    }
                }
                CommandType::DrawIndexed => {
                    if let Some(draw) = read::<DrawIndexed>(command) {
                        self.draw(&draw.state, draw.topology, 1);
                    }
                }
                CommandType::DrawIndexedInstanced => {
                    if let Some(draw) = read::<DrawIndexed>(command) {
                        self.draw(&draw.state, draw.topology, draw.instance_count);
                    }
                }
                CommandType::Callback => {
                    if let Some(call) = read::<Callback>(command) {
                        *self
                            .callbacks
                            .entry((call.function.0, call.flags))
                            .or_default() += 1;
                    }
                }
                CommandType::CopySubresourceRegion => {
                    if let Some(copy) = read::<CopySubresourceRegion>(command) {
                        self.shader_copies += u64::from(copy.uses_shader(true));
                    }
                }
                CommandType::ExecuteSubCommandList => {
                    if let Some(sub) = read::<ExecuteSubCommandList>(command) {
                        self.sub_list(game_device, sub.list, depth + 1);
                    }
                }
                _ => {}
            }
        }
    }

    /// # Safety
    /// As for [`Self::frame`].
    unsafe fn sub_list(&mut self, game_device: Address, list: u32, depth: u32) {
        *self.sub_lists.entry(list).or_default() += 1;
        // SAFETY: the offsets are inside the device, and the list index is checked before use.
        unsafe {
            let frame =
                read::<u32>(Address(game_device.0 + device::READ_FRAME as u64)).unwrap_or(u32::MAX);
            if depth > MAX_DEPTH || frame > 1 || list as usize >= LIST_COUNT {
                self.refused_sub_lists += 1;
                return;
            }
            let slot = u64::from(frame) * LIST_COUNT as u64 + u64::from(list);
            let entries = read(Address(game_device.0 + device::LISTS as u64 + slot * 8));
            let count = read(Address(
                game_device.0 + device::LIST_COUNTS as u64 + slot * 4,
            ));
            if let (Some(entries), Some(count)) = (entries, count) {
                self.list(game_device, entries, count, depth);
            }
        }
    }

    /// # Safety
    /// `state` comes from a queued draw, so its stage records are null or valid.
    unsafe fn draw(&mut self, state: &DrawState, topology: i32, instances: u32) {
        if state.vertex_shader.is_null() || state.pixel_shader.is_null() {
            self.draws_without_shaders += 1;
            return;
        }
        self.geometry_draws += u64::from(!state.geometry.is_null());
        self.tessellated_draws += u64::from(!state.tessellation.is_null());
        self.independent_blend_draws += u64::from(state.independent_blend != 0);
        self.instances += u64::from(instances);
        self.most_instances = self.most_instances.max(instances);
        // SAFETY: the caller guarantees both.
        let (geometry, tessellation) = unsafe {
            (
                read::<GeometryStage>(state.geometry).unwrap_or(GeometryStage::zeroed()),
                read::<TessellationStage>(state.tessellation)
                    .unwrap_or(TessellationStage::zeroed()),
            )
        };
        let pipeline = PipelineKey {
            shaders: [
                state.vertex_shader,
                state.pixel_shader,
                geometry.shader,
                tessellation.hull_shader,
                tessellation.domain_shader,
            ],
            vertex_declaration: state.vertex_declaration,
            depth_stencil: state.depth_stencil & (DrawState::DEPTH_MASK | DrawState::STENCIL_MASK),
            blend: state.blend_states(),
            rasterizer: state.rasterizer,
            topology,
        };
        self.pipeline_changes += u64::from(self.last_pipeline.replace(pipeline) != Some(pipeline));
        if self.pipelines.insert(pipeline) {
            self.shader_sets.insert(pipeline.shaders);
            self.vertex_declarations.insert(pipeline.vertex_declaration);
            self.depth_stencils.insert(pipeline.depth_stencil);
            self.blends.insert(pipeline.blend);
            self.rasterizers.insert(pipeline.rasterizer);
        }
    }

    /// The report, with a list of audited calls and how many of them were not counted.
    pub fn to_json(&self, calls: &str, calls_dropped: u64) -> String {
        let mut out = String::from("{\n");
        // Writing to a `String` cannot fail.
        let mut field = |name: &str, value: &dyn std::fmt::Display| {
            let _ = writeln!(out, "  \"{name}\": {value},");
        };
        field("frames", &self.frames);
        let seconds = self
            .started
            .map_or(0.0, |start| start.elapsed().as_secs_f64());
        field("seconds", &format_args!("{seconds:.1}"));
        field(
            "microseconds_per_frame",
            &(self.time.as_micros() / u128::from(self.frames.max(1))),
        );
        field("most_commands_in_a_frame", &self.most_commands_in_a_frame);
        field("null_entries", &self.null_entries);
        field("frames_with_skip_key", &self.frames_with_skip_key);
        field("refused_sub_lists", &self.refused_sub_lists);
        field("draws_without_shaders", &self.draws_without_shaders);
        field("geometry_draws", &self.geometry_draws);
        field("tessellated_draws", &self.tessellated_draws);
        field("independent_blend_draws", &self.independent_blend_draws);
        field("instances", &self.instances);
        field("most_instances", &self.most_instances);
        field("forced_shader_copies", &self.shader_copies);
        field("distinct_shader_sets", &self.shader_sets.len());
        field(
            "distinct_vertex_declarations",
            &self.vertex_declarations.len(),
        );
        field("distinct_depth_stencils", &self.depth_stencils.len());
        field("distinct_blends", &self.blends.len());
        field("distinct_rasterizers", &self.rasterizers.len());
        field("distinct_pipelines", &self.pipelines.len());
        field("pipeline_changes", &self.pipeline_changes);
        let join = |items: Vec<String>| items.join(", ");
        let commands = CommandType::ALL
            .iter()
            .map(|kind| format!("\"{kind:?}\": {}", self.commands[*kind as usize]));
        field(
            "commands",
            &format_args!("{{{}}}", join(commands.collect())),
        );
        let unknown = self
            .unknown_tags
            .iter()
            .map(|(tag, count)| format!("\"{tag}\": {count}"));
        field(
            "unknown_tags",
            &format_args!("{{{}}}", join(unknown.collect())),
        );
        let sub_lists = self
            .sub_lists
            .iter()
            .map(|(list, count)| format!("\"{list}\": {count}"));
        field(
            "sub_lists",
            &format_args!("{{{}}}", join(sub_lists.collect())),
        );
        field("calls_dropped", &calls_dropped);
        field("calls", &calls);
        let callbacks = self.callbacks.iter().map(|((function, flags), count)| {
            format!("{{\"function\": {function}, \"flags\": {flags}, \"count\": {count}}}")
        });
        let callbacks = join(callbacks.collect());
        let _ = write!(out, "  \"callbacks\": [{callbacks}]\n}}\n");
        out
    }
}
