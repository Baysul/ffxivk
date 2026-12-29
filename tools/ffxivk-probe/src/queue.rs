//! Saves the render command queue of one frame, with every engine object that its commands lead to.

use crate::memory;
use bytemuck::AnyBitPattern;
use ffxivk_cmd_ir::{
    Address, CommandEntry, CommandType,
    command::{
        Clear, CopyResource, CopySubresourceRegion, CopyTexture, Dispatch, DispatchIndirect, Draw,
        DrawIndexed, ExecuteSubCommandList, LIST_COUNT, Query, Rectangle, SetTarget,
    },
    device,
    object::{
        BUFFER_VTABLE, CONSTANT_POOL, CONSTANT_POOL_SIZE, ConstantBinding, HELPER_BUFFERS,
        HELPER_DECLARATIONS, HELPER_PIXEL_SHADERS, HELPER_VERTEX_SHADERS, IMMEDIATE_CONTEXT_SIZE,
        MOST_REGISTERS, OBJECT_SIZE, Shader, ShaderParameter, SwapChain, Texture,
        VertexDeclaration, VertexElement, VertexShader,
    },
    state::{DrawState, GeometryStage, ResourceBinding, TessellationStage, VertexStream},
};
use ffxivk_frame::{Record, Writer};
use std::{
    collections::{BTreeMap, HashMap},
    io::{self, Write},
};

/// Sub lists nest at most this deep before the walk stops.
const MAX_DEPTH: u32 = 4;
/// Larger lists than this are a sign that a structure was read wrongly.
const MOST_ENTRIES: u32 = 1 << 20;
const MOST_ITEMS: u32 = 128;
const PAGE: u64 = 4096;
/// Bytes to keep of a command whose payload is not known.
const UNKNOWN_COMMAND: usize = 0x80;

pub struct Snapshot<'a, W> {
    writer: &'a mut Writer<W>,
    /// How much was saved at each address.
    saved: HashMap<u64, usize>,
    device: Address,
    buffer_vtable: u64,
    pub commands: u64,
    /// What could not be read, and how often.
    pub problems: BTreeMap<&'static str, u64>,
    failure: Option<io::Error>,
}

impl<'a, W: Write> Snapshot<'a, W> {
    /// Saves the queue that `ProcessCommands` is about to run.
    pub fn save(
        writer: &'a mut Writer<W>,
        engine_device: Address,
        immediate_context: Address,
        entries: Address,
        count: u32,
    ) -> io::Result<Self> {
        let mut snapshot = Self {
            writer,
            saved: HashMap::new(),
            device: engine_device,
            buffer_vtable: 0,
            commands: 0,
            problems: BTreeMap::new(),
            failure: None,
        };
        snapshot.bytes(engine_device, device::SIZE, "the device");
        snapshot.bytes(
            immediate_context,
            IMMEDIATE_CONTEXT_SIZE,
            "the immediate context",
        );
        if let Some(swap_chain) = memory::read_word(engine_device.0 + device::SWAP_CHAIN as u64)
            && let Some(swap_chain) =
                snapshot.object::<SwapChain>(Address(swap_chain), "the swap chain")
        {
            snapshot.texture(swap_chain.back_buffer);
        }
        if let Some(pool) = memory::read_word(immediate_context.0 + CONSTANT_POOL as u64) {
            snapshot.bytes(Address(pool), CONSTANT_POOL_SIZE, "the constant pool");
            snapshot.buffer_vtable =
                memory::read_word(pool + BUFFER_VTABLE as u64).unwrap_or_default();
        }
        snapshot.helpers(immediate_context);
        snapshot.list(entries, count, 0);
        match snapshot.failure.take() {
            Some(error) => Err(error),
            None => Ok(snapshot),
        }
    }

    fn problem(&mut self, what: &'static str) {
        *self.problems.entry(what).or_default() += 1;
    }

    /// Saves and returns `size` bytes. Null is nothing to save, and not a problem.
    fn bytes(&mut self, address: Address, size: usize, what: &'static str) -> Option<Vec<u8>> {
        if address.is_null() || size == 0 {
            return None;
        }
        let mut bytes = vec![0; size];
        if !memory::read(address.0, &mut bytes) {
            self.problem(what);
            return None;
        }
        self.keep(address, &bytes);
        Some(bytes)
    }

    fn keep(&mut self, address: Address, bytes: &[u8]) {
        let saved = self.saved.entry(address.0).or_default();
        if *saved >= bytes.len() {
            return;
        }
        *saved = bytes.len();
        if let Err(error) = self
            .writer
            .write(&Record::Memory { address: address.0 }, bytes)
        {
            self.failure.get_or_insert(error);
        }
    }

    fn value<T: AnyBitPattern>(&mut self, address: Address, what: &'static str) -> Option<T> {
        self.bytes(address, size_of::<T>(), what)
            .map(|bytes| bytemuck::pod_read_unaligned(&bytes))
    }

    fn array<T: AnyBitPattern>(
        &mut self,
        address: Address,
        count: u32,
        what: &'static str,
    ) -> Vec<T> {
        if count > MOST_ITEMS {
            self.problem(what);
            return Vec::new();
        }
        self.bytes(address, count as usize * size_of::<T>(), what)
            .map(|bytes| {
                bytes
                    .chunks_exact(size_of::<T>())
                    .map(bytemuck::pod_read_unaligned)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Saves an engine object, with some room for fields that are not known yet.
    fn object<T: AnyBitPattern>(&mut self, address: Address, what: &'static str) -> Option<T> {
        if address.is_null() {
            return None;
        }
        let mut bytes = vec![0; OBJECT_SIZE];
        if !memory::read(address.0, &mut bytes) {
            // The object itself may still end before the unreadable page.
            bytes.truncate((PAGE - address.0 % PAGE).min(OBJECT_SIZE as u64) as usize);
            if bytes.len() < size_of::<T>() || !memory::read(address.0, &mut bytes) {
                self.problem(what);
                return None;
            }
        }
        self.keep(address, &bytes);
        Some(bytemuck::pod_read_unaligned(&bytes[..size_of::<T>()]))
    }

    /// What the engine uses for draws of its own.
    fn helpers(&mut self, immediate_context: Address) {
        let at = |offset: usize| {
            Address(memory::read_word(immediate_context.0 + offset as u64).unwrap_or_default())
        };
        for offset in HELPER_VERTEX_SHADERS {
            self.vertex_shader(at(offset));
            self.stage(at(offset), Address(0), Address(0));
        }
        for offset in HELPER_PIXEL_SHADERS {
            self.stage(at(offset), Address(0), Address(0));
        }
        for offset in HELPER_BUFFERS {
            self.any_object(at(offset));
        }
        for offset in HELPER_DECLARATIONS {
            self.vertex_declaration(at(offset));
        }
    }

    fn list(&mut self, entries: Address, count: u32, depth: u32) {
        if count > MOST_ENTRIES || depth > MAX_DEPTH {
            self.problem("a list");
            return;
        }
        let size = count as usize * size_of::<CommandEntry>();
        let Some(bytes) = self.bytes(entries, size, "a list") else {
            return;
        };
        for entry in bytes.as_chunks::<{ size_of::<CommandEntry>() }>().0 {
            let command = bytemuck::pod_read_unaligned::<CommandEntry>(entry).command;
            let mut tag = [0; 4];
            if !command.is_null() && memory::read(command.0, &mut tag) {
                self.commands += 1;
                self.command(i32::from_le_bytes(tag), command, depth);
            }
        }
    }

    fn command(&mut self, tag: i32, command: Address, depth: u32) {
        const WHAT: &str = "a command";
        match CommandType::from_tag(tag) {
            Some(CommandType::SetTarget) => {
                if let Some(set) = self.value::<SetTarget>(command, WHAT) {
                    for texture in set.targets.into_iter().chain([set.depth]) {
                        self.texture(texture);
                    }
                }
            }
            Some(CommandType::Clear) => {
                if let Some(clear) = self.value::<Clear>(command, WHAT) {
                    self.bytes(clear.region, 0x10, "a region");
                }
            }
            Some(CommandType::Draw) => {
                if let Some(draw) = self.value::<Draw>(command, WHAT) {
                    self.draw(&draw.state);
                }
            }
            Some(CommandType::DrawIndexed | CommandType::DrawIndexedInstanced) => {
                if let Some(draw) = self.value::<DrawIndexed>(command, WHAT) {
                    self.draw(&draw.state);
                }
            }
            Some(CommandType::Dispatch) => {
                if let Some(dispatch) = self.value::<Dispatch>(command, WHAT) {
                    self.stage(dispatch.shader, dispatch.constants, dispatch.resources);
                    self.unordered(dispatch.shader, dispatch.unordered_access);
                }
            }
            Some(CommandType::DispatchIndirect) => {
                if let Some(dispatch) = self.value::<DispatchIndirect>(command, WHAT) {
                    self.stage(dispatch.shader, dispatch.constants, dispatch.resources);
                    self.unordered(dispatch.shader, dispatch.unordered_access);
                    self.any_object(dispatch.arguments);
                }
            }
            Some(CommandType::CopySubresourceRegion) => {
                if let Some(copy) = self.value::<CopySubresourceRegion>(command, WHAT) {
                    self.texture(copy.destination);
                    self.texture(copy.source);
                    self.texture(copy.depth);
                    self.bytes(copy.source_region, size_of::<Rectangle>(), "a region");
                    let stencil = command.offset(CopySubresourceRegion::STENCIL_STATE);
                    self.bytes(stencil, size_of::<u64>(), "a stencil state");
                }
            }
            Some(CommandType::CopyTexture) => {
                if let Some(copy) = self.value::<CopyTexture>(command, WHAT) {
                    self.texture(copy.destination);
                    self.texture(copy.source);
                    for region in [copy.destination_region, copy.source_region] {
                        self.bytes(region, size_of::<Rectangle>(), "a region");
                    }
                }
            }
            Some(CommandType::CopyResource) => {
                if let Some(copy) = self.value::<CopyResource>(command, WHAT) {
                    self.texture(copy.texture);
                }
            }
            Some(CommandType::Query) => {
                if let Some(query) = self.value::<Query>(command, WHAT) {
                    self.any_object(query.query);
                }
            }
            Some(CommandType::ExecuteSubCommandList) => {
                if let Some(sub) = self.value::<ExecuteSubCommandList>(command, WHAT) {
                    self.sub_list(sub.list, depth + 1);
                }
            }
            Some(_) => {
                self.bytes(command, UNKNOWN_COMMAND, WHAT);
            }
            None => self.problem("an unknown command"),
        }
    }

    fn sub_list(&mut self, list: u32, depth: u32) {
        let at =
            |offset: usize, slot: usize| memory::read_word(self.device.0 + (offset + slot) as u64);
        let frame = at(device::READ_FRAME, 0).map_or(usize::MAX, |frame| frame as u32 as usize);
        if frame > 1 || list as usize >= LIST_COUNT {
            self.problem("a list");
            return;
        }
        let slot = frame * LIST_COUNT + list as usize;
        let entries = at(device::LISTS, slot * 8);
        let count = at(device::LIST_COUNTS, slot * 4);
        if let (Some(entries), Some(count)) = (entries, count) {
            self.list(Address(entries), count as u32, depth);
        }
    }

    fn draw(&mut self, state: &DrawState) {
        self.any_object(state.index_buffer);
        self.vertex_declaration(state.vertex_declaration);
        self.vertex_shader(state.vertex_shader);
        for stream in self.array::<VertexStream>(
            state.vertex_streams,
            state.vertex_stream_count,
            "vertex streams",
        ) {
            self.any_object(stream.buffer);
        }
        self.stage(
            state.vertex_shader,
            state.vertex_constants,
            state.vertex_resources,
        );
        self.stage(
            state.pixel_shader,
            state.pixel_constants,
            state.pixel_resources,
        );
        if let Some(stage) = self.value::<GeometryStage>(state.geometry, "a geometry stage") {
            self.stage(stage.shader, stage.constants, stage.resources);
        }
        if let Some(stage) =
            self.value::<TessellationStage>(state.tessellation, "a tessellation stage")
        {
            self.stage(
                stage.hull_shader,
                stage.hull_constants,
                stage.hull_resources,
            );
            self.stage(
                stage.domain_shader,
                stage.domain_constants,
                stage.domain_resources,
            );
        }
    }

    fn vertex_declaration(&mut self, declaration: Address) {
        if let Some(declaration) =
            self.object::<VertexDeclaration>(declaration, "a vertex declaration")
        {
            self.array::<VertexElement>(
                declaration.elements,
                declaration.element_count,
                "vertex elements",
            );
        }
    }

    /// The code of a vertex shader; [`Self::stage`] does the rest.
    fn vertex_shader(&mut self, shader: Address) {
        if let Some(shader) = self.object::<VertexShader>(shader, "a shader") {
            self.bytes(
                shader.code,
                shader.shader.code_size as usize,
                "a vertex shader's code",
            );
        }
    }

    /// A shader and what is bound for it.
    fn stage(&mut self, shader: Address, constants: Address, resources: Address) {
        let Some(shader) = self.object::<Shader>(shader, "a shader") else {
            return;
        };
        for (list, count) in [
            (shader.constants, shader.constant_count),
            (shader.resources, shader.resource_count),
            (shader.unordered, shader.unordered_count),
        ] {
            self.array::<ShaderParameter>(list, count, "shader parameters");
        }
        for binding in
            self.array::<ConstantBinding>(constants, shader.constant_count, "constant bindings")
        {
            // A buffer's contents come with the D3D11 calls. Its first bytes are enough to recognise it.
            let is_buffer = memory::read_word(binding.source.0) == Some(self.buffer_vtable);
            let size = if is_buffer {
                8
            } else {
                binding.size.min(MOST_REGISTERS) as usize * 16
            };
            self.bytes(binding.source, size, "constants");
        }
        self.resources(resources, shader.resource_count);
    }

    fn unordered(&mut self, shader: Address, bindings: Address) {
        let count = self
            .object::<Shader>(shader, "a shader")
            .map_or(0, |shader| shader.unordered_count);
        self.resources(bindings, count);
    }

    fn resources(&mut self, bindings: Address, count: u32) {
        for binding in self.array::<ResourceBinding>(bindings, count, "resource bindings") {
            self.any_object(binding.buffer);
            self.texture(binding.texture);
        }
    }

    fn texture(&mut self, texture: Address) {
        let Some(texture) = self.object::<Texture>(texture, "a texture") else {
            return;
        };
        let mips = u32::from(texture.mip_count);
        let layers = u32::from(texture.layer_count).max(1);
        self.bytes(
            texture.unordered_views,
            mips as usize * 8,
            "a texture's views",
        );
        self.bytes(
            texture.target_views,
            (mips * layers) as usize * 8,
            "a texture's views",
        );
    }

    fn any_object(&mut self, address: Address) {
        self.object::<[u8; 1]>(address, "an object");
    }
}
