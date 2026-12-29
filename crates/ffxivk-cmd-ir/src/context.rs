//! What the engine's immediate context does with the queue: it turns commands into draws, with everything that is bound for
//! them. [`Context`] keeps the state that the engine and D3D11 keep, and a [`Renderer`] gets the draws.
//!
//! The rules were read from the decompilation of the build before the installed one, and where they matter most from the
//! installed one's disassembly. `commands` in ffxivk-frame-replay compares what is bound here, for each draw of a recorded
//! frame, with what the engine bound through D3D11.

use crate::{
    Address, CommandType, Memory, Missing,
    command::{
        Callback, Clear, CopyResource, CopySubresourceRegion, CopyTexture, Dispatch,
        DispatchIndirect, Draw as DrawCommand, DrawIndexed, MultiViewport, Rectangle, ScissorRect,
        SetTarget, Viewport,
    },
    description::{REVERSED_DEPTH, reverse_depth_state, reverse_rasterizer},
    object::{
        BUFFER_VTABLE, BUFFERED, CONSTANT_POOL, ConstantBinding, HELPER_BUFFERS,
        HELPER_DECLARATIONS, HELPER_PIXEL_SHADERS, HELPER_VERTEX_SHADERS, IndexBuffer,
        MOST_ELEMENTS, MOST_REGISTERS, REVERSES_DEPTH, SHADER_OBJECT, Shader, ShaderBuffer,
        ShaderParameter, SwapChain, Texture, VertexBuffer, VertexDeclaration, VertexElement,
        VertexShader,
    },
    queue::{Command, Queue},
    state::{DrawState, GeometryStage, ResourceBinding, Stage, TessellationStage, VertexStream},
};
use std::{collections::HashMap, mem::offset_of};

pub const CONSTANT_SLOTS: usize = 14;
pub const RESOURCE_SLOTS: usize = 32;
pub const SAMPLER_SLOTS: usize = 16;
pub const UNORDERED_SLOTS: usize = 8;
pub const STREAMS: usize = 8;
pub const TARGETS: usize = 5;
/// Numbers in [`Bound::own`].
const OWN: usize = 24;

/// Where the numbers in constants and vertices are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Data {
    /// Nothing is bound.
    #[default]
    Nothing,
    /// In this `ID3D11Buffer`.
    Buffer(Address),
    /// In the game's memory, from here on.
    Memory(Address),
    /// In [`Bound::own`].
    Own,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Constants {
    pub data: Data,
    /// Bytes. Zero for a buffer that counts as a whole. What a shader reads after them is up to us: the engine's buffers are
    /// larger, and hold what was left there by others.
    pub size: u32,
    /// Where they start in a buffer that does not count as a whole.
    pub offset: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stream {
    pub data: Data,
    pub stride: u32,
    pub offset: u32,
}

/// What a shader stage has. Slots that its shader does not use can hold leftovers.
#[derive(Debug, Clone, Default)]
pub struct Bindings {
    /// The D3D11 object, or null.
    pub shader: Address,
    pub constants: [Constants; CONSTANT_SLOTS],
    /// `ID3D11ShaderResourceView`s
    pub views: [Address; RESOURCE_SLOTS],
    /// As the engine packs them; see [`description::sampler`](crate::description::sampler). `None` is D3D11's default.
    pub samplers: [Option<u32>; SAMPLER_SLOTS],
}

/// Everything that a draw or dispatch depends on, besides its counts.
#[derive(Debug, Clone, Default)]
pub struct Bound {
    /// By [`Stage`].
    pub stages: [Bindings; Stage::COUNT],
    /// `ID3D11UnorderedAccessView`s of the compute stage.
    pub unordered: [Address; UNORDERED_SLOTS],
    /// `ID3D11RenderTargetView`s. Those from `target_count` on are not in use.
    pub targets: [Address; TARGETS],
    pub target_count: usize,
    /// An `ID3D11DepthStencilView`.
    pub depth: Address,
    /// Left, top, width, height, nearest and farthest depth.
    pub viewports: [[f32; 6]; TARGETS],
    pub viewport_count: usize,
    /// Only in use if the rasterizer state says so.
    pub scissor: Rectangle,
    /// See [`description`](crate::description) for these.
    pub blend: [u32; TARGETS],
    pub independent_blend: bool,
    pub depth_state: u32,
    pub stencil_state: u64,
    pub rasterizer: u32,
    /// The engine's objects that the input layout is made from.
    pub declaration: Address,
    pub vertex_shader: Address,
    /// Bit per element of the declaration: whether it steps once per instance.
    pub per_instance: u32,
    pub streams: [Stream; STREAMS],
    /// An `ID3D11Buffer`, and whether its indices have 32 bits.
    pub index_buffer: Address,
    pub wide_indices: bool,
    /// `D3D_PRIMITIVE_TOPOLOGY`
    pub topology: u32,
    /// Constants or vertices of the engine's own draws.
    pub own: [f32; OWN],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Draw {
    pub indexed: bool,
    /// Vertices or indices.
    pub count: u32,
    pub instances: u32,
    pub first: u32,
    pub base_vertex: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Groups {
    Direct([u32; 3]),
    /// The counts are in an `ID3D11Buffer`.
    Indirect {
        arguments: Address,
        offset: u32,
    },
}

/// A copy of a part of a texture to another one with the same format. Both are `ID3D11Resource`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyPart {
    pub destination: Address,
    pub destination_part: u32,
    pub at: [i32; 2],
    pub source: Address,
    pub source_part: u32,
    /// `None` for everything.
    pub region: Option<Rectangle>,
}

pub trait Renderer {
    type Error: From<Missing>;

    /// The engine calls `OMSetRenderTargets` here, with the targets that are in `bound`. What draws comes with its targets
    /// anyway, so this is only for somebody who listens.
    fn targets(&mut self, _bound: &Bound) -> Result<(), Self::Error> {
        Ok(())
    }
    fn draw(&mut self, bound: &Bound, draw: Draw) -> Result<(), Self::Error>;
    fn dispatch(&mut self, bound: &Bound, groups: Groups) -> Result<(), Self::Error>;
    /// `view` is an `ID3D11RenderTargetView`.
    fn clear_color(&mut self, view: Address, color: [f32; 4]) -> Result<(), Self::Error>;
    /// `view` is an `ID3D11DepthStencilView`. What is `None` stays.
    fn clear_depth(
        &mut self,
        view: Address,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> Result<(), Self::Error>;
    fn copy_part(&mut self, copy: CopyPart) -> Result<(), Self::Error>;
    /// Both are `ID3D11Resource`s.
    fn copy_all(&mut self, destination: Address, source: Address) -> Result<(), Self::Error>;
    /// Calls a function of the game or a plugin. It can use D3D11 as it likes, and finds there what is in `bound`, which
    /// is the engine's default state if the callback asks for a reset.
    fn callback(&mut self, bound: &Bound, callback: &Callback) -> Result<(), Self::Error>;
    /// The commands that draw nothing, such as queries and screenshots.
    fn other(&mut self, command: Command) -> Result<(), Self::Error>;
}

/// A texture that is a target, as the engine keeps track of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Targets {
    colors: [Address; TARGETS],
    depth: Address,
    level: u16,
    depth_level: u16,
    slice: u16,
    depth_slice: u16,
}

/// What a slot holds for the engine: a buffer or a texture, and a sampler, or the mip level of an unordered access view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Kept {
    buffer: Address,
    texture: Address,
    /// Packed. `None` never equals what a command has.
    sampler: Option<u32>,
}

/// An address that no object has, so that everything counts as changed.
const NOTHING_YET: Address = Address(1);

impl Kept {
    /// For slots that the engine does not keep track of.
    const ZERO: Self = Self {
        buffer: Address(0),
        texture: Address(0),
        sampler: Some(0),
    };
    const UNKNOWN: Self = Self {
        buffer: NOTHING_YET,
        texture: NOTHING_YET,
        sampler: None,
    };
}

/// A view, and the `ID3D11Resource` that it shows. Two of the engine's objects can have the same.
type Owned = (Address, Address);
const NO_VIEW: Owned = (Address(0), Address(0));

/// The resources of one stage. The engine first notes changes, and then binds all slots from the first changed one to the
/// last. It can leave a slot as it is although the command names nothing for it, so this follows it step by step.
#[derive(Debug, Clone)]
struct Slots {
    kept: [Kept; RESOURCE_SLOTS],
    /// Slots in use by the last shader, for what is in `kept`.
    kept_in_use: u32,
    /// What the engine binds when a slot changes.
    views: [Owned; RESOURCE_SLOTS],
    samplers: [Option<u32>; SAMPLER_SLOTS],
    changed_views: u32,
    changed_samplers: u32,
    /// Slots in use when the engine last bound them.
    in_use: u32,
    /// The resources of the views that D3D11 has bound.
    owners: [Address; RESOURCE_SLOTS],
}

impl Slots {
    /// How the engine resets them. The next shader then binds or empties every slot.
    const NEW: Self = Self {
        kept: [Kept::UNKNOWN; RESOURCE_SLOTS],
        kept_in_use: u32::MAX,
        views: [NO_VIEW; RESOURCE_SLOTS],
        samplers: [None; SAMPLER_SLOTS],
        changed_views: 0,
        changed_samplers: 0,
        in_use: u32::MAX,
        owners: [Address(0); RESOURCE_SLOTS],
    };
}

/// The states that the engine starts a frame with and uses for its own draws.
mod defaults {
    /// Does not blend, and writes all channels.
    pub const BLEND: u32 = 0x0780_8010;
    /// Neither tests nor writes depth.
    pub const DEPTH: u32 = 0x0C;
    /// Writes depth without a test.
    pub const WRITES_DEPTH: u32 = 0x1F;
    pub const STENCIL: u64 = 0xFFFF_0000_1C00_0000;
    /// Writes stencil without a test.
    pub const WRITES_STENCIL: u64 = 0xFFFF_0024_3E00_0000;
    /// Solid, and culls the back.
    pub const RASTERIZER: u32 = 0x07;
    /// Solid, without culling.
    pub const NO_CULLING: u32 = 0x03;
}

/// The engine's topologies as `D3D_PRIMITIVE_TOPOLOGY`. Those with tessellation are the second half.
const TOPOLOGIES: [u32; 16] = [0, 1, 2, 0, 3, 4, 5, 0, 0, 33, 34, 0, 0, 35, 0, 0];
const TRIANGLES: u32 = 4;
const TRIANGLE_STRIP: u32 = 5;

/// No request has this key.
const NO_BLEND: (u32, bool) = (u32::MAX, false);

/// The engine draws with viewports that are moved by this.
const VIEWPORT_OFFSET: f32 = 0.5;

pub struct Context {
    /// The engine's immediate context.
    engine: Address,
    shader_buffer: ShaderBuffer,
    /// Which of the [`BUFFERED`](crate::object::BUFFERED) buffers belongs to this frame.
    frame: usize,
    /// The first 8 bytes of every `ID3D11Buffer`.
    buffer_vtable: u64,
    bound: Bound,
    /// The blend state that was last asked for, by its key and whether it is independent.
    blend_key: (u32, bool),
    /// All of them that the engine has made, by key.
    blend_states: HashMap<u32, ([u32; TARGETS], bool)>,
    targets: Targets,
    /// The resources of the targets that D3D11 has bound, with that of the depth target at the end.
    target_owners: [Address; TARGETS + 1],
    /// Whether the renderer does not know of these yet.
    has_new_targets: bool,
    saved_targets: Targets,
    saves: u8,
    /// Whether the last thing that ran was a dispatch.
    computes: bool,
    /// Whether the depth target is one that the engine reverses depth for. It stays as it is from frame to frame, and
    /// before the first one only the engine knows.
    is_reversed: Option<bool>,
    slots: [Slots; Stage::COUNT],
    unordered: [Kept; UNORDERED_SLOTS],
    unordered_in_use: u32,
    unordered_owners: [Address; UNORDERED_SLOTS],
}

/// How many slots of the vertex stage the engine keeps track of. For the others it is all of them.
const KEPT_BY_VERTEX_STAGE: usize = 8;

fn get<T: bytemuck::AnyBitPattern>(
    memory: &impl Memory,
    address: Address,
    what: &'static str,
) -> Result<T, Missing> {
    memory.value(address).ok_or(Missing(what, address))
}

fn item<T: bytemuck::AnyBitPattern>(
    memory: &impl Memory,
    array: Address,
    index: usize,
    what: &'static str,
) -> Result<T, Missing> {
    memory.item(array, index).ok_or(Missing(what, array))
}

fn level(size: u32, level: u32) -> u32 {
    size.checked_shr(level).unwrap_or(0)
}

/// The width and height of a rectangle, and its left and top edge.
fn span([left, top, right, bottom]: Rectangle) -> [f32; 4] {
    [
        right.wrapping_sub(left) as f32,
        bottom.wrapping_sub(top) as f32,
        left as f32,
        top as f32,
    ]
}

impl Context {
    /// `shader_buffer` depends on the version of the engine.
    pub fn new(shader_buffer: ShaderBuffer) -> Self {
        const NO_TARGETS: Targets = Targets {
            colors: [Address(0); TARGETS],
            depth: Address(0),
            level: 0,
            depth_level: 0,
            slice: 0,
            depth_slice: 0,
        };
        const NO_BINDINGS: Bindings = Bindings {
            shader: Address(0),
            constants: [Constants {
                data: Data::Nothing,
                size: 0,
                offset: 0,
            }; CONSTANT_SLOTS],
            views: [Address(0); RESOURCE_SLOTS],
            samplers: [None; SAMPLER_SLOTS],
        };
        Self {
            engine: Address(0),
            shader_buffer,
            frame: 0,
            buffer_vtable: 0,
            bound: Bound {
                stages: [NO_BINDINGS; Stage::COUNT],
                unordered: [Address(0); UNORDERED_SLOTS],
                targets: [Address(0); TARGETS],
                target_count: 0,
                depth: Address(0),
                viewports: [[0.0; 6]; TARGETS],
                viewport_count: 0,
                scissor: [0; 4],
                blend: [0; TARGETS],
                independent_blend: false,
                depth_state: 0,
                stencil_state: 0,
                rasterizer: 0,
                declaration: Address(0),
                vertex_shader: Address(0),
                per_instance: 0,
                streams: [Stream {
                    data: Data::Nothing,
                    stride: 0,
                    offset: 0,
                }; STREAMS],
                index_buffer: Address(0),
                wide_indices: false,
                topology: 0,
                own: [0.0; OWN],
            },
            blend_key: NO_BLEND,
            blend_states: HashMap::new(),
            targets: NO_TARGETS,
            target_owners: [Address(0); TARGETS + 1],
            has_new_targets: false,
            saved_targets: NO_TARGETS,
            saves: 0,
            computes: false,
            is_reversed: None,
            slots: [Slots::NEW; Stage::COUNT],
            unordered: [Kept::UNKNOWN; UNORDERED_SLOTS],
            unordered_in_use: u32::MAX,
            unordered_owners: [Address(0); UNORDERED_SLOTS],
        }
    }

    /// Runs the queue of one frame. `engine` is the engine's immediate context, and `frame` the number of the buffers that
    /// belong to this frame. D3D11 starts the frame with nothing bound.
    pub fn run<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        queue: &Queue,
        engine: Address,
        frame: usize,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        let pool = get::<Address>(
            memory,
            engine.offset(CONSTANT_POOL),
            "the immediate context",
        )?;
        if frame >= BUFFERED {
            return Err(Missing("a buffered frame of that number", engine).into());
        }
        let is_reversed = match self.is_reversed {
            Some(is_reversed) => is_reversed,
            None => {
                let at = engine.offset(REVERSES_DEPTH);
                get::<u8>(memory, at, "the immediate context")? != 0
            }
        };
        *self = Self {
            is_reversed: Some(is_reversed),
            blend_states: std::mem::take(&mut self.blend_states),
            ..Self::new(self.shader_buffer)
        };
        self.engine = engine;
        self.frame = frame;
        self.buffer_vtable = get(memory, pool.offset(BUFFER_VTABLE), "the constant pool")?;
        self.set_default_state(memory, queue.device);
        queue.run(memory, &mut |command| {
            self.command(memory, queue.device, command, renderer)?;
            self.announce_targets(renderer)
        })
    }

    fn announce_targets<R: Renderer>(&mut self, renderer: &mut R) -> Result<(), R::Error> {
        if std::mem::take(&mut self.has_new_targets) {
            renderer.targets(&self.bound)?;
        }
        Ok(())
    }

    fn command<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        device: Address,
        command: Command,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        const WHAT: &str = "a command";
        let payload = command.payload;
        match command.kind {
            CommandType::SetTarget => {
                let set: SetTarget = get(memory, payload, WHAT)?;
                let targets = Targets {
                    colors: set.targets,
                    depth: set.depth,
                    level: set.target_mip,
                    depth_level: set.depth_mip,
                    slice: set.target_slice,
                    depth_slice: set.depth_slice,
                };
                self.set_targets(memory, targets, set.target_count as usize)?;
            }
            CommandType::Viewport => {
                let set: Viewport = get(memory, payload, WHAT)?;
                self.set_viewport(set.region, VIEWPORT_OFFSET, [set.nearest, set.farthest]);
            }
            CommandType::MultiViewport => {
                let set: MultiViewport = get(memory, payload, WHAT)?;
                let count = set.count as usize;
                if count > TARGETS {
                    return Err(Missing("viewports that exist", payload).into());
                }
                for index in 0..count {
                    let depth = [set.nearest[index], set.farthest[index]];
                    self.bound.viewports[index] =
                        viewport(set.regions[index], VIEWPORT_OFFSET, depth);
                }
                self.bound.viewport_count = count;
            }
            CommandType::ScissorRect => {
                let set: ScissorRect = get(memory, payload, WHAT)?;
                self.set_scissor(memory, set.region)?;
            }
            CommandType::Clear => {
                let clear: Clear = get(memory, payload, WHAT)?;
                self.clear(memory, &clear, renderer)?;
            }
            CommandType::Draw => {
                let draw: DrawCommand = get(memory, payload, WHAT)?;
                let counts = Draw {
                    indexed: false,
                    count: draw.vertex_count,
                    instances: 1,
                    first: draw.first_vertex,
                    base_vertex: 0,
                };
                self.draw(memory, &draw.state, draw.topology, false, counts, renderer)?;
            }
            CommandType::DrawIndexed | CommandType::DrawIndexedInstanced => {
                let draw: DrawIndexed = get(memory, payload, WHAT)?;
                let is_instanced = command.kind == CommandType::DrawIndexedInstanced;
                let counts = Draw {
                    indexed: true,
                    count: draw.index_count,
                    instances: if is_instanced { draw.instance_count } else { 1 },
                    first: draw.first_index,
                    base_vertex: draw.base_vertex,
                };
                // The engine tells instanced draws apart by their count.
                let steps = is_instanced && draw.instance_count != 0;
                self.draw(memory, &draw.state, draw.topology, steps, counts, renderer)?;
            }
            CommandType::Dispatch => {
                let dispatch: Dispatch = get(memory, payload, WHAT)?;
                let groups = Groups::Direct(dispatch.group_count());
                self.dispatch(memory, &dispatch, groups, renderer)?;
            }
            CommandType::DispatchIndirect => {
                let indirect: DispatchIndirect = get(memory, payload, WHAT)?;
                let buffers = indirect.arguments.offset(self.shader_buffer.buffers);
                let groups = Groups::Indirect {
                    arguments: item(memory, buffers, self.frame, "indirect arguments")?,
                    offset: indirect.arguments_offset,
                };
                let dispatch = Dispatch {
                    shader: indirect.shader,
                    constants: indirect.constants,
                    resources: indirect.resources,
                    unordered_access: indirect.unordered_access,
                    ..bytemuck::Zeroable::zeroed()
                };
                self.dispatch(memory, &dispatch, groups, renderer)?;
            }
            CommandType::CopySubresourceRegion => {
                let copy: CopySubresourceRegion = get(memory, payload, WHAT)?;
                self.copy_region(memory, payload, &copy, renderer)?;
            }
            CommandType::CopyTexture => {
                let copy: CopyTexture = get(memory, payload, WHAT)?;
                self.copy_texture(memory, &copy, renderer)?;
            }
            CommandType::CopyResource => {
                let copy: CopyResource = get(memory, payload, WHAT)?;
                let texture = texture(memory, copy.texture)?;
                renderer.copy_all(texture.readable[self.frame], texture.texture)?;
            }
            CommandType::Callback => {
                let callback: Callback = get(memory, payload, WHAT)?;
                let resets = callback.flags & Callback::RESETS != 0;
                if resets {
                    self.set_default_state(memory, device);
                }
                renderer.callback(&self.bound, &callback)?;
                if resets {
                    self.forget();
                    self.set_default_state(memory, device);
                }
            }
            CommandType::SaveRenderTargets => {
                if self.saves == 0 {
                    self.saved_targets = self.targets;
                }
                self.saves = self.saves.wrapping_add(1);
            }
            CommandType::RestoreRenderTargets => {
                if self.saves == 0 {
                    return Ok(());
                }
                self.saves -= 1;
                if self.saves == 0 && !self.saved_targets.colors[0].is_null() {
                    let targets = self.saved_targets;
                    self.set_targets(memory, targets, targets.color_count())?;
                }
            }
            // The engine knows what the last two do. In some of its versions, that is nothing.
            CommandType::Query
            | CommandType::SaveTextureToFile
            | CommandType::SetSaveTextureFilePath
            | CommandType::None
            | CommandType::None2 => renderer.other(command)?,
            CommandType::ExecuteSubCommandList => {}
        }
        Ok(())
    }

    /// Makes the engine set everything again.
    fn forget(&mut self) {
        self.blend_key = NO_BLEND;
        self.slots = [Slots::NEW; Stage::COUNT];
        self.unordered = [Kept::UNKNOWN; UNORDERED_SLOTS];
        self.unordered_in_use = u32::MAX;
    }

    fn set_default_state(&mut self, memory: &impl Memory, device: Address) {
        self.set_blend([defaults::BLEND; TARGETS], false);
        self.set_depth_state(defaults::DEPTH, defaults::STENCIL);
        self.set_rasterizer(defaults::RASTERIZER);
        // Older recordings do not have the swap chain.
        let swap_chain: SwapChain = memory
            .value(device.offset(crate::device::SWAP_CHAIN))
            .and_then(|swap_chain| memory.value(swap_chain))
            .unwrap_or(bytemuck::Zeroable::zeroed());
        self.targets = Targets {
            colors: [
                swap_chain.back_buffer,
                Address(0),
                Address(0),
                Address(0),
                Address(0),
            ],
            ..Targets::default()
        };
        // The engine does not set a target again that it takes for bound, so it has to be bound here.
        self.bound.targets = [Address(0); TARGETS];
        self.bound.target_count = 0;
        self.bound.depth = Address(0);
        self.target_owners = [Address(0); TARGETS + 1];
        let count = self.targets.color_count();
        // Recordings can be without its views. Then nothing is bound until the first command that sets a target.
        _ = self.bind_targets(memory, count);
        // The engine only writes them down, and D3D11 keeps those that it had.
        self.has_new_targets = false;
        // Whatever these were can be gone.
        self.bound.streams = [Stream::default(); STREAMS];
        self.bound.index_buffer = Address(0);
        self.computes = false;
        let region = [0, 0, swap_chain.width as i32, swap_chain.height as i32];
        self.set_viewport(region, VIEWPORT_OFFSET, [0.0, 1.0]);
    }

    /// The engine finds a state by a number that is not always its own: two different ones can have the same, and then it
    /// uses the one that it met first.
    fn set_blend(&mut self, blend: [u32; TARGETS], independent: bool) {
        const MASK: u32 = 0x07FF_FFFF;
        let blend = blend.map(|blend| blend & MASK);
        let key = if independent {
            let [first, rest @ ..] = blend;
            let hash = rest.iter().rev().fold(0_u32, |hash, blend| {
                hash.wrapping_mul(31).wrapping_add(*blend)
            });
            hash.wrapping_mul(31).wrapping_add(first)
        } else {
            blend[0]
        };
        if self.blend_key != (key, independent) {
            self.blend_key = (key, independent);
            let states = self.blend_states.entry(key);
            (self.bound.blend, self.bound.independent_blend) =
                *states.or_insert((blend, independent));
        }
    }

    fn set_depth_state(&mut self, depth: u32, stencil: u64) {
        let depth = depth & DrawState::DEPTH_MASK as u32;
        self.bound.depth_state = if self.is_reversed == Some(true) {
            reverse_depth_state(depth)
        } else {
            depth
        };
        self.bound.stencil_state = stencil & DrawState::STENCIL_MASK;
    }

    fn set_rasterizer(&mut self, packed: u32) {
        let packed = if self.is_reversed == Some(true) {
            reverse_rasterizer(packed)
        } else {
            packed
        };
        self.bound.rasterizer = packed & 0x7FFF_FFFF;
    }

    fn set_viewport(&mut self, region: Rectangle, offset: f32, depth: [f32; 2]) {
        self.bound.viewports[0] = viewport(region, offset, depth);
        self.bound.viewport_count = 1;
    }

    /// The first target, or the one for depth if there are none for colours, with the mip level. `None` without any.
    fn first_target(&self, memory: &impl Memory) -> Result<Option<(Texture, u32)>, Missing> {
        let Targets {
            colors: [color, ..],
            depth,
            level,
            depth_level,
            ..
        } = self.targets;
        let (target, level) = if color.is_null() {
            (depth, depth_level)
        } else {
            (color, level)
        };
        if target.is_null() {
            return Ok(None);
        }
        Ok(Some((texture(memory, target)?, level.into())))
    }

    /// Cuts the region off at the edges of the first target.
    fn set_scissor(
        &mut self,
        memory: &impl Memory,
        [left, top, right, bottom]: Rectangle,
    ) -> Result<(), Missing> {
        let Some((target, mip)) = self.first_target(memory)? else {
            return Ok(());
        };
        let [left, top] = [left.max(0), top.max(0)];
        let right = right.min(level(target.allocated_width, mip) as i32);
        let bottom = bottom.min(level(target.allocated_height, mip) as i32);
        let [left, right] = if right < left { [0, 0] } else { [left, right] };
        let [top, bottom] = if bottom < top { [0, 0] } else { [top, bottom] };
        self.bound.scissor = [left, top, right, bottom];
        Ok(())
    }

    /// Lets draws reach the whole of the first target.
    fn use_whole_target(&mut self, memory: &impl Memory) -> Result<(), Missing> {
        let Some((target, mip)) = self.first_target(memory)? else {
            return Ok(());
        };
        let whole = [
            0,
            0,
            level(target.used_width, mip) as i32,
            level(target.used_height, mip) as i32,
        ];
        self.set_scissor(memory, whole)?;
        self.set_viewport(whole, VIEWPORT_OFFSET, [0.0, 1.0]);
        Ok(())
    }

    fn set_targets(
        &mut self,
        memory: &impl Memory,
        targets: Targets,
        count: usize,
    ) -> Result<(), Missing> {
        // The engine does not look at the count here.
        if self.targets != targets {
            self.targets = targets;
            let all = targets.colors.into_iter().chain([targets.depth]);
            for target in all.filter(|target| !target.is_null()) {
                self.unbind_for_target(target);
            }
            if !targets.depth.is_null() {
                let depth = texture(memory, targets.depth)?;
                self.is_reversed = Some(depth.format == REVERSED_DEPTH);
            }
            self.bind_targets(memory, count)?;
        }
        self.use_whole_target(memory)
    }

    /// The engine takes a new target out of the slots of three stages.
    fn unbind_for_target(&mut self, target: Address) {
        for stage in [Stage::Vertex, Stage::Pixel, Stage::Compute] {
            let slots = &mut self.slots[stage as usize];
            let kept = if stage == Stage::Vertex {
                KEPT_BY_VERTEX_STAGE
            } else {
                RESOURCE_SLOTS
            };
            for slot in 0..kept {
                if slots.kept[slot].texture == target {
                    slots.kept[slot].texture = Address(0);
                    slots.kept_in_use &= !(1 << slot);
                    slots.owners[slot] = Address(0);
                    self.bound.stages[stage as usize].views[slot] = Address(0);
                }
            }
        }
    }

    /// Gives D3D11 the targets that the engine keeps, the first `count` of the colours.
    fn bind_targets(&mut self, memory: &impl Memory, count: usize) -> Result<(), Missing> {
        let Targets {
            colors,
            depth,
            level,
            depth_level,
            slice,
            depth_slice,
        } = self.targets;
        if count > TARGETS {
            return Err(Missing("targets that exist", colors[0]));
        }
        let mut views = [Address(0); TARGETS];
        let mut owners = [Address(0); TARGETS + 1];
        for ((view, owner), color) in views.iter_mut().zip(&mut owners).zip(&colors[..count]) {
            (*view, *owner) = target_view(memory, *color, level, slice)?;
        }
        (self.bound.depth, owners[TARGETS]) = target_view(memory, depth, depth_level, depth_slice)?;
        self.bound.targets = views;
        self.bound.target_count = count;
        self.target_owners = owners;
        self.has_new_targets = true;
        for owner in owners {
            self.unbind_input(owner);
        }
        Ok(())
    }

    /// D3D11 takes what becomes an output out of the inputs of every stage. It goes by the parts of a resource that a view
    /// shows. The engine's views for shaders show all of them, so here it is the whole resource.
    fn unbind_input(&mut self, owner: Address) {
        if owner.is_null() {
            return;
        }
        for (slots, bound) in self.slots.iter_mut().zip(&mut self.bound.stages) {
            for (view, kept) in bound.views.iter_mut().zip(&mut slots.owners) {
                if *kept == owner {
                    *kept = Address(0);
                    *view = Address(0);
                }
            }
        }
    }

    /// Whether D3D11 has this resource bound as an output, so that it cannot be an input.
    fn is_output(&self, owner: Address) -> bool {
        !owner.is_null()
            && (self.target_owners.contains(&owner) || self.unordered_owners.contains(&owner))
    }

    /// Notes what a shader wants for its slots. Null for `bindings` is only for shaders without resources.
    fn set_resources(
        &mut self,
        memory: &impl Memory,
        stage: Stage,
        shader: &Shader,
        bindings: Address,
    ) -> Result<(), Missing> {
        const WHAT: &str = "a resource binding";
        let slots = &mut self.slots[stage as usize];
        let keeps = if stage == Stage::Vertex {
            KEPT_BY_VERTEX_STAGE
        } else {
            RESOURCE_SLOTS
        };
        let sampler_count =
            shader.resource_count - shader.separate_count.min(shader.resource_count);
        for index in 0..shader.resource_count {
            let parameter: ShaderParameter = item(
                memory,
                shader.resources,
                index as usize,
                "a shader parameter",
            )?;
            let binding: ResourceBinding = item(memory, bindings, index as usize, WHAT)?;
            let slot = usize::from(parameter.slot);
            if slot >= RESOURCE_SLOTS {
                return Err(Missing("a slot that exists", shader.resources));
            }
            let (has_view, has_sampler) = if shader.separate_count == 0 {
                (true, true)
            } else {
                (index >= sampler_count, index < sampler_count)
            };
            let mut kept = if slot < keeps {
                slots.kept[slot]
            } else {
                Kept::ZERO
            };
            if has_view {
                let new = if !binding.buffer.is_null() && binding.buffer != kept.buffer {
                    let views = binding.buffer.offset(self.shader_buffer.resource_views());
                    let buffers = binding.buffer.offset(self.shader_buffer.buffers);
                    kept.buffer = binding.buffer;
                    kept.texture = Address(0);
                    Some((
                        item(memory, views, self.frame, WHAT)?,
                        item(memory, buffers, self.frame, WHAT)?,
                    ))
                } else if !binding.texture.is_null() && binding.texture != kept.texture {
                    kept.buffer = Address(0);
                    kept.texture = binding.texture;
                    Some(shown_texture(memory, binding.texture)?)
                } else {
                    None
                };
                if let Some(new) = new.filter(|(view, _): &Owned| !view.is_null()) {
                    slots.views[slot] = new;
                    slots.changed_views |= 1 << slot;
                }
            }
            if has_sampler {
                if kept.sampler != Some(binding.sampler) {
                    let Some(sampler) = slots.samplers.get_mut(slot) else {
                        return Err(Missing("a sampler slot that exists", shader.resources));
                    };
                    *sampler = Some(binding.sampler);
                    slots.changed_samplers |= 1 << slot;
                }
                kept.sampler = Some(binding.sampler);
            }
            if slot < keeps {
                slots.kept[slot] = kept;
            }
        }
        if stage != Stage::Vertex {
            let unused = !shader.resource_slots & slots.kept_in_use;
            for (slot, kept) in slots.kept.iter_mut().enumerate() {
                if unused >> slot & 1 != 0 {
                    kept.buffer = Address(0);
                    kept.texture = Address(0);
                }
            }
        }
        slots.kept_in_use = shader.resource_slots;
        self.bind_resources(stage, shader.resource_slots);
        Ok(())
    }

    /// Gives D3D11 the noted changes. `in_use` has a bit for each slot that the shader uses.
    fn bind_resources(&mut self, stage: Stage, in_use: u32) {
        let slots = &self.slots[stage as usize];
        let dropped = slots.in_use & !in_use;
        let changed = (in_use ^ slots.in_use) | slots.changed_views;
        let changed_samplers = (in_use ^ slots.in_use) & 0xFFFF | slots.changed_samplers;
        for slot in range_of(changed) {
            let (view, owner) = if dropped >> slot & 1 != 0 {
                NO_VIEW
            } else {
                self.slots[stage as usize].views[slot]
            };
            let (view, owner) = if self.is_output(owner) {
                NO_VIEW
            } else {
                (view, owner)
            };
            self.bound.stages[stage as usize].views[slot] = view;
            self.slots[stage as usize].owners[slot] = owner;
        }
        let slots = &mut self.slots[stage as usize];
        for slot in range_of(changed_samplers) {
            self.bound.stages[stage as usize].samplers[slot] = if dropped >> slot & 1 != 0 {
                None
            } else {
                slots.samplers[slot]
            };
        }
        slots.changed_views = 0;
        slots.changed_samplers = 0;
        slots.in_use = in_use;
    }

    /// Binds a shader and its constants. Null is no shader. Returns the shader's lists.
    fn set_shader(
        &mut self,
        memory: &impl Memory,
        stage: Stage,
        address: Address,
        constants: Address,
    ) -> Result<Option<Shader>, Missing> {
        const WHAT: &str = "a shader";
        let bound = &mut self.bound.stages[stage as usize];
        if address.is_null() {
            // Its constants can stay, because nobody reads them without a shader.
            bound.shader = Address(0);
            return Ok(None);
        }
        bound.constants = [Constants::default(); CONSTANT_SLOTS];
        let shader: Shader = get(memory, address, WHAT)?;
        let object = if stage == Stage::Vertex {
            offset_of!(VertexShader, object)
        } else {
            SHADER_OBJECT
        };
        bound.shader = get(memory, address.offset(object), WHAT)?;
        for index in 0..shader.constant_count as usize {
            let parameter: ShaderParameter =
                item(memory, shader.constants, index, "a shader parameter")?;
            let binding: ConstantBinding = item(memory, constants, index, "a constant binding")?;
            let slot = bound
                .constants
                .get_mut(usize::from(parameter.slot))
                .ok_or(Missing("a constant slot that exists", shader.constants))?;
            if binding.source.is_null() {
                continue;
            }
            let first: u64 = get(memory, binding.source, "constants")?;
            *slot = if first == self.buffer_vtable {
                Constants {
                    data: Data::Buffer(binding.source),
                    ..Constants::default()
                }
            } else {
                Constants {
                    data: Data::Memory(binding.source),
                    size: binding.size.min(MOST_REGISTERS) * 16,
                    offset: 0,
                }
            };
        }
        Ok(Some(shader))
    }

    fn set_stage(
        &mut self,
        memory: &impl Memory,
        stage: Stage,
        shader: Address,
        constants: Address,
        resources: Address,
    ) -> Result<(), Missing> {
        if let Some(shader) = self.set_shader(memory, stage, shader, constants)? {
            self.set_resources(memory, stage, &shader, resources)?;
        }
        Ok(())
    }

    /// `is_instanced` lets streams step once per instance.
    fn set_vertex_buffers(
        &mut self,
        memory: &impl Memory,
        declaration_address: Address,
        shader: Address,
        streams: &[VertexStream],
        is_instanced: bool,
    ) -> Result<(), Missing> {
        const WHAT: &str = "a vertex declaration";
        let declaration: VertexDeclaration = get(memory, declaration_address, WHAT)?;
        if declaration.element_count > MOST_ELEMENTS {
            return Err(Missing(WHAT, declaration_address));
        }
        let mut per_instance = 0;
        if is_instanced {
            let used = shader.offset(offset_of!(VertexShader, used_inputs));
            let used = get::<u32>(memory, used, "a shader")? & declaration.inputs;
            for index in 0..declaration.element_count as usize {
                let element: VertexElement = item(memory, declaration.elements, index, WHAT)?;
                let stream = streams.get(usize::from(element.stream));
                if element.semantic >= 32 {
                    return Err(Missing(WHAT, declaration_address));
                }
                if used >> element.semantic & 1 != 0
                    && stream.is_some_and(VertexStream::steps_per_instance)
                {
                    per_instance |= 1 << index;
                }
            }
        }
        self.bound.declaration = declaration_address;
        self.bound.vertex_shader = shader;
        self.bound.per_instance = per_instance;
        // D3D11 still has the buffers of earlier draws in the other slots, where they stay alive. Here, they could be gone.
        self.bound.streams = [Stream::default(); STREAMS];
        for (number, stream) in streams.iter().enumerate().take(STREAMS) {
            self.bound.streams[number] = if declaration.used_streams >> number & 1 != 0 {
                let buffers = stream.buffer.offset(offset_of!(VertexBuffer, buffers));
                Stream {
                    data: Data::Buffer(item(memory, buffers, self.frame, "a vertex buffer")?),
                    stride: stream.stride(),
                    offset: stream.offset(),
                }
            } else {
                Stream::default()
            };
        }
        Ok(())
    }

    fn draw<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        state: &DrawState,
        topology: i32,
        is_instanced: bool,
        draw: Draw,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        if state.vertex_shader.is_null() || state.pixel_shader.is_null() {
            return Ok(());
        }
        self.set_blend(state.blend, state.independent_blend != 0);
        self.set_depth_state(state.depth_stencil as u32, state.depth_stencil);
        self.set_rasterizer(state.rasterizer);

        let mut streams = [VertexStream::NONE; STREAMS];
        let count = state.vertex_stream_count as usize;
        if count > STREAMS {
            return Err(Missing("vertex streams that exist", state.vertex_streams).into());
        }
        for (index, stream) in streams[..count].iter_mut().enumerate() {
            *stream = item(memory, state.vertex_streams, index, "a vertex stream")?;
        }
        self.set_vertex_buffers(
            memory,
            state.vertex_declaration,
            state.vertex_shader,
            &streams[..count],
            is_instanced,
        )?;
        if !state.index_buffer.is_null() {
            let buffer = state.index_buffer;
            let buffers = buffer.offset(offset_of!(IndexBuffer, buffers));
            let kind = buffer.offset(offset_of!(IndexBuffer, kind));
            self.bound.index_buffer = item(memory, buffers, self.frame, "an index buffer")?;
            self.bound.wide_indices =
                get::<u32>(memory, kind, "an index buffer")? == IndexBuffer::WIDE;
        }

        self.set_stage(
            memory,
            Stage::Vertex,
            state.vertex_shader,
            state.vertex_constants,
            state.vertex_resources,
        )?;
        self.set_stage(
            memory,
            Stage::Pixel,
            state.pixel_shader,
            state.pixel_constants,
            state.pixel_resources,
        )?;
        let geometry: GeometryStage = if state.geometry.is_null() {
            bytemuck::Zeroable::zeroed()
        } else {
            get(memory, state.geometry, "a geometry stage")?
        };
        self.set_stage(
            memory,
            Stage::Geometry,
            geometry.shader,
            geometry.constants,
            geometry.resources,
        )?;
        let tessellation: TessellationStage = if state.tessellation.is_null() {
            bytemuck::Zeroable::zeroed()
        } else {
            get(memory, state.tessellation, "a tessellation stage")?
        };
        self.set_stage(
            memory,
            Stage::Hull,
            tessellation.hull_shader,
            tessellation.hull_constants,
            tessellation.hull_resources,
        )?;
        self.set_stage(
            memory,
            Stage::Domain,
            tessellation.domain_shader,
            tessellation.domain_constants,
            tessellation.domain_resources,
        )?;

        let half = if state.tessellation.is_null() { 0 } else { 8 };
        self.bound.topology = usize::try_from(topology)
            .ok()
            .and_then(|topology| TOPOLOGIES.get(topology + half).copied())
            .ok_or(Missing("a topology that exists", state.vertex_shader))?;
        self.computes = false;
        renderer.draw(&self.bound, draw)
    }

    fn dispatch<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        dispatch: &Dispatch,
        groups: Groups,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        if !self.computes {
            self.targets.colors = [Address(0); TARGETS];
            self.targets.depth = Address(0);
            self.bind_targets(memory, 0)?;
            self.announce_targets(renderer)?;
        }
        self.set_stage(
            memory,
            Stage::Compute,
            dispatch.shader,
            dispatch.constants,
            dispatch.resources,
        )?;
        self.set_unordered(memory, dispatch)?;
        renderer.dispatch(&self.bound, groups)?;
        // The engine unbinds them after each dispatch.
        for (slot, kept) in self.unordered.iter_mut().enumerate() {
            if self.unordered_in_use >> slot & 1 != 0 {
                kept.buffer = Address(0);
                kept.texture = Address(0);
                self.bound.unordered[slot] = Address(0);
                self.unordered_owners[slot] = Address(0);
            }
        }
        self.unordered_in_use = 0;
        self.computes = true;
        Ok(())
    }

    fn set_unordered(&mut self, memory: &impl Memory, dispatch: &Dispatch) -> Result<(), Missing> {
        const WHAT: &str = "an unordered access binding";
        let shader: Shader = get(memory, dispatch.shader, "a shader")?;
        let mut in_use = 0;
        for index in 0..shader.unordered_count as usize {
            let parameter: ShaderParameter =
                item(memory, shader.unordered, index, "a shader parameter")?;
            let binding: ResourceBinding = item(memory, dispatch.unordered_access, index, WHAT)?;
            let slot = usize::from(parameter.slot);
            let kept = self.unordered.get_mut(slot).ok_or(Missing(
                "an unordered access slot that exists",
                shader.unordered,
            ))?;
            // The field that has the sampler elsewhere is the mip level here.
            let level = binding.sampler;
            let new: Option<Owned> = if !binding.buffer.is_null() && binding.buffer != kept.buffer {
                let views = binding.buffer.offset(self.shader_buffer.unordered_views());
                let buffers = binding.buffer.offset(self.shader_buffer.buffers);
                Some((
                    item(memory, views, self.frame, WHAT)?,
                    item(memory, buffers, self.frame, WHAT)?,
                ))
            } else if !binding.texture.is_null()
                && (binding.texture != kept.texture || kept.sampler != Some(level))
            {
                let shown = texture(memory, binding.texture)?;
                if level >= u32::from(shown.mip_count) {
                    return Err(Missing("a mip level that exists", binding.texture));
                }
                let view = item(memory, shown.unordered_views, level as usize, WHAT)?;
                Some((view, shown.texture))
            } else {
                None
            };
            *kept = Kept {
                buffer: binding.buffer,
                texture: binding.texture,
                sampler: Some(level),
            };
            in_use |= 1 << slot;
            if let Some((view, owner)) = new.filter(|(view, _)| !view.is_null()) {
                self.bound.unordered[slot] = view;
                self.unordered_owners[slot] = owner;
                self.unbind_input(owner);
            }
        }
        for slot in 0..UNORDERED_SLOTS {
            if !in_use & self.unordered_in_use & 1 << slot != 0 {
                self.unordered[slot] = Kept::ZERO;
                self.bound.unordered[slot] = Address(0);
                self.unordered_owners[slot] = Address(0);
            }
        }
        self.unordered_in_use = in_use;
        Ok(())
    }

    fn clear<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        clear: &Clear,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        let has = |flag: u32| clear.flags & flag != 0;
        if !clear.region.is_null() || clear.stencil_mask != 0xFF {
            return self.clear_with_draw(memory, clear, renderer);
        }
        let targets = self.targets;
        if has(Clear::COLOR) {
            for color in targets.colors.into_iter().filter(|color| !color.is_null()) {
                let (view, _) = target_view(memory, color, targets.level, targets.slice)?;
                renderer.clear_color(view, clear.color)?;
            }
        }
        if (has(Clear::DEPTH) || has(Clear::STENCIL)) && !targets.depth.is_null() {
            let (view, _) = target_view(
                memory,
                targets.depth,
                targets.depth_level,
                targets.depth_slice,
            )?;
            let depth = has(Clear::DEPTH).then_some(clear.depth);
            let stencil = has(Clear::STENCIL).then_some(clear.stencil);
            renderer.clear_depth(view, depth, stencil)?;
        }
        Ok(())
    }

    /// Clears a region, or some bits of the stencil, with a triangle that covers everything.
    fn clear_with_draw<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        clear: &Clear,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        let scissor = self.bound.scissor;
        if !clear.region.is_null() {
            self.bound.scissor = get(memory, clear.region, "a region")?;
        }
        const COLOR_CHANNELS: u32 = 0x0780_0000;
        let blend = if clear.flags & Clear::COLOR != 0 {
            defaults::BLEND
        } else {
            defaults::BLEND & !COLOR_CHANNELS
        };
        let depth = if clear.flags & Clear::DEPTH != 0 {
            defaults::WRITES_DEPTH
        } else {
            defaults::DEPTH
        };
        self.helper_shaders(memory, 0, 0, Data::Nothing)?;
        self.bind_resources_of_helper(memory, 0, None)?;
        self.set_blend([blend; TARGETS], false);
        self.set_depth_state(depth, clear_stencil_state(clear));
        // Without culling.
        self.set_rasterizer(defaults::RASTERIZER & !0x04);

        let [red, green, blue, alpha] = clear.color;
        for (vertex, [x, y]) in [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
            .into_iter()
            .enumerate()
        {
            self.bound.own[vertex * 8..][..8].copy_from_slice(&[
                x,
                y,
                clear.depth,
                1.0,
                red,
                green,
                blue,
                alpha,
            ]);
        }
        self.helper_vertices(memory, 0)?;
        self.bound.streams[0] = Stream {
            data: Data::Own,
            stride: 32,
            offset: 0,
        };
        self.bound.topology = TRIANGLES;
        renderer.draw(&self.bound, THREE_VERTICES)?;
        self.bound.scissor = scissor;
        Ok(())
    }

    /// Sets the shaders for a draw of the engine's own, by their numbers among the helpers.
    fn helper_shaders(
        &mut self,
        memory: &impl Memory,
        vertex: usize,
        pixel: usize,
        constants: Data,
    ) -> Result<(), Missing> {
        const WHAT: &str = "the immediate context";
        let vertex: Address = get(
            memory,
            self.engine.offset(HELPER_VERTEX_SHADERS[vertex]),
            WHAT,
        )?;
        let pixel: Address = get(
            memory,
            self.engine.offset(HELPER_PIXEL_SHADERS[pixel]),
            WHAT,
        )?;
        for (stage, shader, object) in [
            (Stage::Vertex, vertex, offset_of!(VertexShader, object)),
            (Stage::Pixel, pixel, SHADER_OBJECT),
        ] {
            let bound = &mut self.bound.stages[stage as usize];
            bound.shader = get(memory, shader.offset(object), "a shader")?;
            bound.constants = [Constants::default(); CONSTANT_SLOTS];
        }
        if constants != Data::Nothing {
            self.bound.stages[Stage::Vertex as usize].constants[0] = Constants {
                data: constants,
                size: 32,
                offset: 0,
            };
        }
        for stage in [Stage::Geometry, Stage::Hull, Stage::Domain] {
            self.bound.stages[stage as usize].shader = Address(0);
        }
        Ok(())
    }

    /// Binds the resources of the helper shaders, which is one texture at most.
    fn bind_resources_of_helper(
        &mut self,
        memory: &impl Memory,
        pixel: usize,
        source: Option<(Address, u32)>,
    ) -> Result<(), Missing> {
        const WHAT: &str = "the immediate context";
        let shader: Address = get(
            memory,
            self.engine.offset(HELPER_PIXEL_SHADERS[pixel]),
            WHAT,
        )?;
        let shader: Shader = get(memory, shader, "a shader")?;
        self.slots[Stage::Vertex as usize].kept_in_use = 0;
        self.bind_resources(Stage::Vertex, 0);
        let slots = &mut self.slots[Stage::Pixel as usize];
        if let Some((texture, sampler)) = source {
            let shown = shown_texture(memory, texture)?;
            for index in 0..shader.resource_count as usize {
                let parameter: ShaderParameter =
                    item(memory, shader.resources, index, "a shader parameter")?;
                let slot = usize::from(parameter.slot);
                if slot >= SAMPLER_SLOTS {
                    return Err(Missing("a slot that exists", shader.resources));
                }
                slots.kept[slot] = Kept {
                    buffer: Address(0),
                    texture,
                    sampler: Some(sampler),
                };
                slots.views[slot] = shown;
                slots.samplers[slot] = Some(sampler);
                slots.changed_views |= 1 << slot;
                slots.changed_samplers |= 1 << slot;
            }
        }
        slots.kept_in_use = shader.resource_slots;
        self.bind_resources(Stage::Pixel, shader.resource_slots);
        Ok(())
    }

    /// Binds the vertices of a helper, by its number among the declarations.
    fn helper_vertices(&mut self, memory: &impl Memory, helper: usize) -> Result<(), Missing> {
        const WHAT: &str = "the immediate context";
        let at = |offset: usize| get::<Address>(memory, self.engine.offset(offset), WHAT);
        let declaration = at(HELPER_DECLARATIONS[helper])?;
        let shader = at(HELPER_VERTEX_SHADERS[helper])?;
        let buffer = at(HELPER_BUFFERS[helper])?;
        /// Two numbers with 32 bits and two more, from the start.
        const STRIDE: u64 = 16;
        let stream = VertexStream {
            buffer,
            packed: STRIDE,
        };
        self.set_vertex_buffers(memory, declaration, shader, &[stream], false)
    }

    fn copy_region<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        payload: Address,
        copy: &CopySubresourceRegion,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        let destination = texture(memory, copy.destination)?;
        let source = texture(memory, copy.source)?;
        if destination.flags & Texture::DEPTH_STENCIL != 0 {
            return Ok(());
        }
        let part = copy.destination_subresource & !CopySubresourceRegion::OTHER_SHADER;
        if !copy.uses_shader(destination.format == source.format) {
            return renderer.copy_part(CopyPart {
                destination: destination.texture,
                destination_part: part,
                at: [copy.destination_x, copy.destination_y],
                source: source.texture,
                source_part: copy.source_subresource,
                region: (!copy.source_region.is_null()).then_some(copy.source_box),
            });
        }

        let from = copy.source_subresource;
        let from_region = if copy.source_region.is_null() {
            used_region(&source, from)
        } else {
            get(memory, copy.source_region, "a region")?
        };
        let [width, height, left, top] = span(from_region);
        let [across, down] = reciprocals(destination.used_width, destination.used_height, part);
        let [from_across, from_down] =
            reciprocals(source.allocated_width, source.allocated_height, from);
        self.bound.own[..8].copy_from_slice(&[
            width * across,
            height * down,
            (copy.destination_x as f32 - VIEWPORT_OFFSET) * across,
            (copy.destination_y as f32 - VIEWPORT_OFFSET) * down,
            width * from_across,
            height * from_down,
            left * from_across,
            top * from_down,
        ]);
        let stencil = if copy.depth.is_null() {
            defaults::STENCIL
        } else {
            let at = payload.offset(CopySubresourceRegion::STENCIL_STATE);
            get(memory, at, "a stencil state")?
        };
        let pixel = if copy.destination_subresource & CopySubresourceRegion::OTHER_SHADER != 0 {
            2
        } else {
            1
        };
        let targets = Targets {
            colors: [
                copy.destination,
                Address(0),
                Address(0),
                Address(0),
                Address(0),
            ],
            depth: copy.depth,
            level: part as u16,
            depth_level: part as u16,
            slice: 0,
            depth_slice: 0,
        };
        let helper = HelperCopy {
            targets,
            color_count: 1,
            region: used_region(&destination, part),
            offset: VIEWPORT_OFFSET,
            depth_state: defaults::DEPTH,
            stencil_state: stencil,
            pixel,
            source: copy.source,
            sampler: copy_sampler(from, false),
        };
        self.copy_with_draw(memory, &helper, renderer)?;
        self.use_whole_target(memory)?;
        Ok(())
    }

    fn copy_texture<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        copy: &CopyTexture,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        let destination = texture(memory, copy.destination)?;
        let source = texture(memory, copy.source)?;
        let is_depth = destination.flags & source.flags & Texture::DEPTH_STENCIL != 0;
        if !is_depth && destination.flags & Texture::RENDER_TARGET == 0 {
            return Ok(());
        }
        let part = copy.destination_level & CopyTexture::LEVEL;
        let from = copy.source_level;
        let region = |address: Address, whole: Rectangle| -> Result<Rectangle, Missing> {
            if address.is_null() {
                Ok(whole)
            } else {
                get(memory, address, "a region")
            }
        };
        let whole = used_region(&destination, part);
        let [width, height, left, top] = span(region(copy.destination_region, whole)?);
        let [from_width, from_height, from_left, from_top] = span(region(
            copy.source_region,
            used_region(&source, from & 0x1F),
        )?);
        let to = |size: u32| least_one(level(size, part & 0x1F)) as f32;
        let of = |size: u32| least_one(level(size, from & 0x1F)) as f32;
        let [to_width, to_height] = [to(destination.used_width), to(destination.used_height)];
        let [of_width, of_height] = [of(source.allocated_width), of(source.allocated_height)];
        // The engine divides for depth, and multiplies with the reciprocal for colour. That rounds differently.
        let part_of = |value: f32, size: f32| {
            if is_depth {
                value / size
            } else {
                value * (1.0 / size)
            }
        };
        self.bound.own[..8].copy_from_slice(&[
            part_of(width, to_width),
            part_of(height, to_height),
            part_of(left, to_width),
            part_of(top, to_height),
            part_of(from_width, of_width),
            part_of(from_height, of_height),
            part_of(from_left, of_width),
            part_of(from_top, of_height),
        ]);
        let sampler = copy_sampler(from, from & CopyTexture::FILTERS != 0);
        let mut targets = Targets {
            level: part as u16,
            depth_level: part as u16,
            ..Targets::default()
        };
        let helper = if is_depth {
            targets.depth = copy.destination;
            HelperCopy {
                targets,
                color_count: 0,
                region: whole,
                offset: 0.0,
                depth_state: defaults::WRITES_DEPTH,
                stencil_state: if copy.destination_level & CopyTexture::STENCIL != 0 {
                    defaults::WRITES_STENCIL
                } else {
                    defaults::STENCIL
                },
                pixel: 3,
                source: copy.source,
                sampler,
            }
        } else {
            targets.colors[0] = copy.destination;
            HelperCopy {
                targets,
                color_count: 1,
                region: whole,
                offset: 0.0,
                depth_state: defaults::DEPTH,
                stencil_state: defaults::STENCIL,
                pixel: if copy.destination_level & CopyTexture::OTHER_SHADER != 0 {
                    2
                } else {
                    1
                },
                source: copy.source,
                sampler,
            }
        };
        self.copy_with_draw(memory, &helper, renderer)?;
        if !self.targets.colors[0].is_null() {
            self.use_whole_target(memory)?;
        }
        Ok(())
    }

    /// Draws a texture into another one. The constants are in [`Bound::own`]. After it, the engine's targets are back.
    fn copy_with_draw<R: Renderer>(
        &mut self,
        memory: &impl Memory,
        copy: &HelperCopy,
        renderer: &mut R,
    ) -> Result<(), R::Error> {
        for (stage, first) in [(Stage::Vertex, 0), (Stage::Pixel, 1)] {
            for kept in &mut self.slots[stage as usize].kept[first..] {
                kept.buffer = Address(0);
                kept.texture = Address(0);
            }
            self.bind_resources(stage, 0);
        }
        let targets = std::mem::replace(&mut self.targets, copy.targets);
        self.bind_targets(memory, copy.color_count)?;
        self.set_viewport(copy.region, copy.offset, [0.0, 1.0]);
        self.announce_targets(renderer)?;
        self.set_rasterizer(defaults::NO_CULLING);
        self.set_depth_state(copy.depth_state, copy.stencil_state);
        self.set_blend([defaults::BLEND; TARGETS], false);
        self.helper_shaders(memory, 1, copy.pixel, Data::Own)?;
        self.bind_resources_of_helper(memory, copy.pixel, Some((copy.source, copy.sampler)))?;
        self.helper_vertices(memory, 1)?;
        self.bound.topology = TRIANGLE_STRIP;
        renderer.draw(&self.bound, THREE_VERTICES)?;

        let slots = &mut self.slots[Stage::Pixel as usize];
        slots.kept[0].buffer = Address(0);
        slots.kept[0].texture = Address(0);
        slots.kept_in_use = 0;
        self.slots[Stage::Vertex as usize].kept_in_use = 0;
        self.bind_resources(Stage::Pixel, 0);
        self.targets = targets;
        self.bind_targets(memory, targets.color_count())?;
        Ok(())
    }
}

/// A copy that the engine draws.
struct HelperCopy {
    targets: Targets,
    color_count: usize,
    region: Rectangle,
    /// Of the viewport.
    offset: f32,
    depth_state: u32,
    stencil_state: u64,
    /// The number of the pixel shader among the helpers.
    pixel: usize,
    source: Address,
    sampler: u32,
}

const THREE_VERTICES: Draw = Draw {
    indexed: false,
    count: 3,
    instances: 1,
    first: 0,
    base_vertex: 0,
};

impl Targets {
    /// The engine stops counting at the first one that is missing.
    fn color_count(&self) -> usize {
        let missing = self.colors.iter().position(|color| color.is_null());
        missing.unwrap_or(TARGETS)
    }
}

/// All bits from the first to the last that is set.
fn range_of(bits: u32) -> std::ops::Range<usize> {
    if bits == 0 {
        0..0
    } else {
        bits.trailing_zeros() as usize..32 - bits.leading_zeros() as usize
    }
}

fn viewport(region: Rectangle, offset: f32, [nearest, farthest]: [f32; 2]) -> [f32; 6] {
    let [width, height, left, top] = span(region);
    [
        left + offset,
        top + offset,
        width,
        height,
        nearest,
        farthest,
    ]
}

fn texture(memory: &impl Memory, address: Address) -> Result<Texture, Missing> {
    get(memory, address, "a texture")
}

/// The view of a whole texture for shaders.
fn shown_texture(memory: &impl Memory, texture: Address) -> Result<Owned, Missing> {
    // One is right after the other.
    const _: () = assert!(offset_of!(Texture, resource_view) == offset_of!(Texture, texture) + 8);
    let at = texture.offset(offset_of!(Texture, texture));
    let [resource, view]: [Address; 2] = get(memory, at, "a texture")?;
    Ok((view, resource))
}

/// The render target or depth stencil view of a texture. Null has none.
fn target_view(
    memory: &impl Memory,
    address: Address,
    level: u16,
    slice: u16,
) -> Result<Owned, Missing> {
    if address.is_null() {
        return Ok(NO_VIEW);
    }
    let texture = texture(memory, address)?;
    let layers = u16::from(texture.layer_count).max(1);
    if level >= u16::from(texture.mip_count) || slice >= layers {
        return Err(Missing("a part of a target that exists", address));
    }
    let index = usize::from(layers) * usize::from(level) + usize::from(slice);
    let view = item(memory, texture.target_views, index, "a view of a target")?;
    Ok((view, texture.texture))
}

const fn least_one(size: u32) -> u32 {
    if size == 0 { 1 } else { size }
}

/// The part of a mip level that the engine uses.
fn used_region(texture: &Texture, mip: u32) -> Rectangle {
    let size = |size| least_one(level(size, mip & 0x1F)) as i32;
    [0, 0, size(texture.used_width), size(texture.used_height)]
}

fn reciprocals(width: u32, height: u32, mip: u32) -> [f32; 2] {
    [width, height].map(|size| 1.0 / least_one(level(size, mip & 0x1F)) as f32)
}

/// Clamps to the edges, and reads one mip level.
const fn copy_sampler(mip: u32, filters: bool) -> u32 {
    const CLAMPS: u32 = 0x2A;
    const FILTERS: u32 = 0x240;
    (mip & 0xF) << 20 | CLAMPS | if filters { FILTERS } else { 0 }
}

/// The stencil state with which a draw clears the stencil bits in the command's mask, or leaves all of them alone.
fn clear_stencil_state(clear: &Clear) -> u64 {
    const ENABLED: u32 = 1 << 25;
    const COMPARISON: u32 = 7 << 26;
    let (mut low, mut high) = (defaults::STENCIL as u32, (defaults::STENCIL >> 32) as u32);
    let mask = u32::from(clear.stencil_mask);
    if clear.flags & Clear::STENCIL != 0 {
        low |= ENABLED;
        if mask == 0xFF {
            low |= COMPARISON;
        } else {
            low = low & 0x03FF_FFFF | 5 << 26;
            high = high & 0xFF00_FFFF | mask << 16;
        }
        high = high & 0xFFFF_004B | u32::from(clear.stencil) << 8 | 0xFF00_0048;
    } else if mask != 0xFF {
        low = low & 0x1DFF_FFFF | ENABLED;
        high &= 0xFFFF_0003;
        if mask == 0 {
            low = low & !COMPARISON | 2 << 26;
            high |= 0x00FF_0000;
        } else {
            low = low & !(1 << 27) | 5 << 26;
            high = high & 0xFF00_FFFF | mask << 16;
        }
        high &= 0x00FF_FFFF;
    }
    u64::from(high) << 32 | u64::from(low)
}
