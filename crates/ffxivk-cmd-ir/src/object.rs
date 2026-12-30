//! The engine objects that commands point to. Only what a backend reads is listed.
//!
//! Offsets are read from the decompilation of the build before 2026.11.25.0000.0000. CONFIRMED for the installed build
//! are those in [`Shader`] up to `unordered_count`, the D3D11 objects in shaders, and [`VertexBuffer`]'s buffers.

use crate::{Address, layout};
use bytemuck::{Pod, Zeroable};

/// Buffered frames, and so D3D11 objects per dynamic buffer. A static buffer has the same object in every place.
pub const BUFFERED: usize = 3;

/// How many bytes to keep of any engine object: more than the largest one here.
pub const OBJECT_SIZE: usize = 0x100;

/// The part that shaders of all stages share.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Shader {
    pub _unknown_00: [u64; 5],
    /// `constant_count` [`ShaderParameter`]s, sorted by slot.
    pub constants: Address,
    /// `resource_count` [`ShaderParameter`]s.
    pub resources: Address,
    /// `unordered_count` [`ShaderParameter`]s.
    pub unordered: Address,
    pub constant_count: u32,
    pub resource_count: u32,
    /// When this is zero, each of the resources is a texture or buffer together with its sampler. Otherwise the list has
    /// samplers first, and then this many textures and buffers.
    pub separate_count: u32,
    pub unordered_count: u32,
    /// Bit per resource slot in use.
    pub resource_slots: u32,
    pub _unknown_54: u32,
    /// Bytes of the shader's code in its file.
    pub code_size: u32,
    pub _pad_5c: u32,
}

layout!(Shader, size 0x60, {
    constants @ 0x28, resources @ 0x30, unordered @ 0x38, constant_count @ 0x40, resource_count @ 0x44,
    separate_count @ 0x48, unordered_count @ 0x4C, resource_slots @ 0x50, code_size @ 0x58,
});

/// Where a shader has its D3D11 object, unless it is a [`VertexShader`].
pub const SHADER_OBJECT: usize = 0x60;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VertexShader {
    pub shader: Shader,
    /// Bit per input semantic, those declared and those used.
    pub declared_inputs: u32,
    pub used_inputs: u32,
    /// `shader.code_size` bytes of DXBC.
    pub code: Address,
    pub object: Address,
}

layout!(VertexShader, size 0x78, { declared_inputs @ 0x60, used_inputs @ 0x64, code @ 0x68, object @ 0x70 });

/// A register that a shader reads.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShaderParameter {
    pub slot: u8,
    pub _unknown_01: u8,
    /// Of a constant buffer, in registers of 16 bytes.
    pub size: u16,
    pub id: u32,
}

layout!(ShaderParameter, size 0x08, { size @ 0x02, id @ 0x04 });

/// One constant buffer of a draw or dispatch, in the order of [`Shader::constants`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ConstantBinding {
    /// The numbers themselves, or an `ID3D11Buffer` that already holds them. The engine tells them apart by comparing
    /// the first 8 bytes with the buffers' vtable; see [`CONSTANT_POOL`].
    pub source: Address,
    /// How much of the source to read, in registers of 16 bytes.
    pub size: u32,
    pub _unknown_0c: u32,
}

layout!(ConstantBinding, size 0x10, { size @ 0x08 });

/// The most registers that a constant buffer can have.
pub const MOST_REGISTERS: u32 = 4096;

/// In the immediate context: the pool of small constant buffers.
pub const CONSTANT_POOL: usize = 0x17C0;
/// In that pool: the vtable of `ID3D11Buffer`.
pub const BUFFER_VTABLE: usize = 0x10;
pub const CONSTANT_POOL_SIZE: usize = 0x1300;
pub const IMMEDIATE_CONTEXT_SIZE: usize = 0x1858;
/// In the immediate context: a byte that says whether the last depth target was one that the engine reverses depth for.
pub const REVERSES_DEPTH: usize = 0x17B2;
/// The most elements that a [`VertexDeclaration`] can have: D3D11 has no more.
pub const MOST_ELEMENTS: u32 = 32;

/// In the immediate context: what the engine draws with when a command needs a draw of its own. The first group clears
/// with one triangle, the second copies.
pub const HELPER_VERTEX_SHADERS: [usize; 3] = [0x700, 0x1808, 0x1820];
pub const HELPER_PIXEL_SHADERS: [usize; 4] = [0x708, 0x1810, 0x1818, 0x1828];
pub const HELPER_BUFFERS: [usize; 2] = [0x710, 0x1838];
/// Of the helper vertex shaders, in the same order.
pub const HELPER_DECLARATIONS: [usize; 3] = [0x718, 0x1830, 0x1830];

/// The buffer of a [`VertexStream`](crate::state::VertexStream).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VertexBuffer {
    pub _unknown_00: [u64; 8],
    pub buffers: [Address; BUFFERED],
    /// Contents still to be uploaded, or null. `PreprocessCommands` uploads and frees them.
    pub pending: Address,
}

layout!(VertexBuffer, size 0x60, { buffers @ 0x40, pending @ 0x58 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IndexBuffer {
    pub _unknown_00: [u32; 15],
    /// [`Self::WIDE`] for indices of 32 bits, otherwise they have 16.
    pub kind: u32,
    pub _unknown_40: u64,
    pub buffers: [Address; BUFFERED],
    pub pending: Address,
}

impl IndexBuffer {
    /// In [`Self::kind`].
    pub const WIDE: u32 = 2;
}

layout!(IndexBuffer, size 0x68, { kind @ 0x3C, buffers @ 0x48, pending @ 0x60 });

/// The buffer of a [`ResourceBinding`](crate::state::ResourceBinding), and of indirect arguments. It has three arrays, one
/// after the other, each with an item for every buffered frame. Where they start differs between versions of the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderBuffer {
    /// The offset of the first array, with the `ID3D11Buffer`s.
    pub buffers: usize,
}

impl ShaderBuffer {
    /// In the version of the game that was recorded (2026.11.25). The Evercold benchmark has `0x48`.
    pub const RECORDED: Self = Self { buffers: 0x40 };

    /// The offset of the array with the views for reading.
    pub const fn resource_views(self) -> usize {
        self.buffers + BUFFERED * size_of::<Address>()
    }

    /// The offset of the array with the views for writing.
    pub const fn unordered_views(self) -> usize {
        self.resource_views() + BUFFERED * size_of::<Address>()
    }
}

/// `Client::Graphics::Kernel::Texture`
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Texture {
    pub _unknown_00: [u64; 7],
    pub width: u32,
    pub height: u32,
    pub allocated_width: u32,
    pub allocated_height: u32,
    /// The part that the engine draws to and copies.
    pub used_width: u32,
    pub used_height: u32,
    pub depth: u32,
    pub mip_count: u8,
    pub _unknown_55: [u8; 3],
    /// `TextureFormat` in FFXIVClientStructs.
    pub format: u32,
    /// `TextureFlags` in FFXIVClientStructs.
    pub flags: u32,
    /// Faces of a cube count as layers.
    pub layer_count: u8,
    pub _unknown_61: [u8; 7],
    pub texture: Address,
    pub resource_view: Address,
    /// `mip_count` views.
    pub unordered_views: Address,
    /// `mip_count` × `layer_count` render target or depth stencil views, all layers of the first mip level first.
    pub target_views: Address,
    /// Null, or textures that the CPU can read.
    pub readable: [Address; BUFFERED],
    /// Contents still to be uploaded, or null.
    pub pending: Address,
}

layout!(Texture, size 0xA8, {
    width @ 0x38, allocated_width @ 0x40, used_width @ 0x48, depth @ 0x50, mip_count @ 0x54, format @ 0x58, flags @ 0x5C, layer_count @ 0x60, texture @ 0x68,
    resource_view @ 0x70, unordered_views @ 0x78, target_views @ 0x80, readable @ 0x88, pending @ 0xA0,
});

/// `Client::Graphics::Kernel::SwapChain`
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SwapChain {
    pub _unknown_00: [u64; 7],
    pub width: u32,
    pub height: u32,
    pub _unknown_40: [u64; 3],
    /// A [`Texture`].
    pub back_buffer: Address,
}

impl SwapChain {
    /// `*IDXGISwapChain`. Nothing that draws needs it.
    pub const DXGI: usize = 0x68;
}

layout!(SwapChain, size 0x60, { width @ 0x38, height @ 0x3C, back_buffer @ 0x58 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VertexDeclaration {
    pub _unknown_00: [u64; 4],
    /// `element_count` [`VertexElement`]s.
    pub elements: Address,
    pub element_count: u32,
    pub _unknown_2c: u32,
    /// Bit per stream that the declaration reads. The engine binds the others as null.
    pub used_streams: u32,
    /// Bit per input semantic that the declaration has.
    pub inputs: u32,
}

layout!(VertexDeclaration, size 0x38, {
    elements @ 0x20, element_count @ 0x28, used_streams @ 0x30, inputs @ 0x34,
});

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VertexElement {
    pub stream: u8,
    pub offset: u8,
    /// The engine's own code, which it turns into a `DXGI_FORMAT` through a table.
    pub format: u8,
    /// Which input semantic this is.
    pub semantic: u8,
}

layout!(VertexElement, size 0x04, { offset @ 0x01, format @ 0x02, semantic @ 0x03 });

impl Texture {
    /// In [`Self::flags`].
    pub const RENDER_TARGET: u32 = 1 << 20;
    pub const DEPTH_STENCIL: u32 = 1 << 21;
}

impl VertexElement {
    /// The `DXGI_FORMAT`, from the engine's table.
    pub const fn dxgi_format(self) -> Option<u32> {
        const BLEND_WEIGHT: u8 = 1;
        Some(match self.format {
            0x0A => 37,
            0x0C => 13,
            0x11 => 41,
            0x12 => 16,
            0x13 => 6,
            0x14 => 2,
            0x1A => 34,
            0x1C => 10,
            0x24 if self.semantic == BLEND_WEIGHT => 30,
            0x24 => 28,
            0x2A => 38,
            0x2C => 14,
            0x3C => 30,
            0x42 => 36,
            0x44 => 12,
            0x4C => 31,
            // Only since version 8.0 of the game.
            0x54 => 3,
            _ => return None,
        })
    }
}

/// `DXGI_FORMAT_R32G32B32A32_FLOAT`: what the engine reads at the start of stream 0 for each of the first 16 inputs that
/// a shader declares and the vertex declaration lacks.
pub const MISSING_INPUT_FORMAT: u32 = 2;

/// Name and index of each input semantic, by its number.
pub const SEMANTICS: [(&str, u32); 17] = [
    ("POSITION", 0),
    ("BLENDWEIGHT", 0),
    ("NORMAL", 0),
    ("COLOR", 0),
    ("COLOR", 1),
    ("FOG", 0),
    ("PSIZE", 0),
    ("BLENDINDICES", 0),
    ("TEXCOORD", 0),
    ("TEXCOORD", 1),
    ("TEXCOORD", 2),
    ("TEXCOORD", 3),
    ("TEXCOORD", 4),
    ("TEXCOORD", 5),
    ("TANGENT", 0),
    ("BINORMAL", 0),
    ("DEPTH", 0),
];
