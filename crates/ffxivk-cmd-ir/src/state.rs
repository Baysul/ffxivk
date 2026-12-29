//! Pipeline state and bindings carried by every draw.

use crate::{Address, layout};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Stage {
    Vertex,
    Hull,
    Domain,
    Geometry,
    Pixel,
    Compute,
}

impl Stage {
    pub const COUNT: usize = 6;
    /// In the order of their numbers.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Vertex,
        Self::Hull,
        Self::Domain,
        Self::Geometry,
        Self::Pixel,
        Self::Compute,
    ];
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawState {
    /// Bits 0..5 are the depth state; [`Self::STENCIL_MASK`] selects the stencil state.
    pub depth_stencil: u64,
    /// One packed blend state per render target. Only the first is used unless `independent_blend` is set.
    pub blend: [u32; 5],
    pub rasterizer: u32,
    pub vertex_shader: Address,
    pub pixel_shader: Address,
    pub index_buffer: Address,
    pub vertex_declaration: Address,
    /// The engine tracks changes to this pair but always sets a null predicate, so it never affects a draw.
    pub predicate: Address,
    pub predicate_flag: u8,
    pub independent_blend: u8,
    pub _pad_4a: [u8; 6],
    pub vertex_stream_count: u32,
    pub _pad_54: u32,
    /// `vertex_stream_count` [`VertexStream`]s.
    pub vertex_streams: Address,
    pub vertex_constants: Address,
    pub vertex_resources: Address,
    pub pixel_constants: Address,
    pub pixel_resources: Address,
    /// Null, or a [`GeometryStage`].
    pub geometry: Address,
    /// Null, or a [`TessellationStage`].
    pub tessellation: Address,
}

impl DrawState {
    pub const DEPTH_MASK: u64 = 0x1F;
    pub const STENCIL_MASK: u64 = 0xFFFF_FFFE_FFFF_E000;

    /// Blend states in effect for the five possible render targets.
    pub fn blend_states(&self) -> [u32; 5] {
        if self.independent_blend != 0 {
            self.blend
        } else {
            [self.blend[0]; 5]
        }
    }
}

layout!(DrawState, size 0x90, {
    blend @ 0x08, rasterizer @ 0x1C, vertex_shader @ 0x20, pixel_shader @ 0x28, index_buffer @ 0x30,
    vertex_declaration @ 0x38, predicate @ 0x40, predicate_flag @ 0x48, independent_blend @ 0x49,
    vertex_stream_count @ 0x50, vertex_streams @ 0x58, vertex_constants @ 0x60, vertex_resources @ 0x68,
    pixel_constants @ 0x70, pixel_resources @ 0x78, geometry @ 0x80, tessellation @ 0x88,
});

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GeometryStage {
    pub shader: Address,
    pub constants: Address,
    pub resources: Address,
}

layout!(GeometryStage, size 0x18, { constants @ 0x08, resources @ 0x10 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TessellationStage {
    pub hull_shader: Address,
    pub domain_shader: Address,
    pub hull_constants: Address,
    pub domain_constants: Address,
    pub hull_resources: Address,
    pub domain_resources: Address,
}

layout!(TessellationStage, size 0x30, {
    domain_shader @ 0x08, hull_constants @ 0x10, domain_constants @ 0x18, hull_resources @ 0x20,
    domain_resources @ 0x28,
});

/// One shader resource slot, as the compute path reads it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ResourceBinding {
    /// Takes precedence over `texture` when its slot changes.
    pub buffer: Address,
    pub texture: Address,
    pub sampler: u32,
    pub _pad_14: u32,
}

layout!(ResourceBinding, size 0x18, { texture @ 0x08, sampler @ 0x10 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VertexStream {
    pub buffer: Address,
    /// Stride in bits 0..8, byte offset in bits 8..32, and in bit 32 whether it steps once per instance.
    pub packed: u64,
}

impl VertexStream {
    pub const NONE: Self = Self {
        buffer: Address(0),
        packed: 0,
    };

    pub const fn stride(&self) -> u32 {
        (self.packed & 0xFF) as u32
    }

    pub const fn offset(&self) -> u32 {
        (self.packed >> 8 & 0xFF_FFFF) as u32
    }

    /// Only in an instanced draw.
    pub const fn steps_per_instance(&self) -> bool {
        self.packed >> 32 & 1 != 0
    }
}

layout!(VertexStream, size 0x10, { packed @ 0x08 });
