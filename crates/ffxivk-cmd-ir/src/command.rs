//! The queue entries and the payload of each command.

use crate::{Address, layout, state::DrawState};
use bytemuck::{Pod, Zeroable};

/// Index of the list `ProcessCommands` runs. [`ExecuteSubCommandList`] runs the others in place.
pub const MAIN_LIST: u32 = 0x1E;
/// Command lists per buffered frame.
pub const LIST_COUNT: usize = 0x57;

/// A queue record. Lists run in ascending `sort_key` order.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CommandEntry {
    pub sort_key: u32,
    pub _pad_04: u32,
    /// The payload, which starts with its [`CommandType`]. Null entries are skipped.
    pub command: Address,
}

layout!(CommandEntry, size 0x10, { command @ 0x08 });

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandType {
    SetTarget = 0,
    Viewport = 1,
    MultiViewport = 2,
    ScissorRect = 3,
    Clear = 4,
    Draw = 5,
    DrawIndexed = 6,
    DrawIndexedInstanced = 7,
    Dispatch = 8,
    DispatchIndirect = 9,
    None = 10,
    CopySubresourceRegion = 11,
    CopyTexture = 12,
    CopyResource = 13,
    Callback = 14,
    Query = 15,
    None2 = 16,
    SaveTextureToFile = 17,
    SetSaveTextureFilePath = 18,
    ExecuteSubCommandList = 19,
    SaveRenderTargets = 20,
    RestoreRenderTargets = 21,
}

impl CommandType {
    pub const COUNT: usize = 22;

    pub const ALL: [Self; Self::COUNT] = [
        Self::SetTarget,
        Self::Viewport,
        Self::MultiViewport,
        Self::ScissorRect,
        Self::Clear,
        Self::Draw,
        Self::DrawIndexed,
        Self::DrawIndexedInstanced,
        Self::Dispatch,
        Self::DispatchIndirect,
        Self::None,
        Self::CopySubresourceRegion,
        Self::CopyTexture,
        Self::CopyResource,
        Self::Callback,
        Self::Query,
        Self::None2,
        Self::SaveTextureToFile,
        Self::SetSaveTextureFilePath,
        Self::ExecuteSubCommandList,
        Self::SaveRenderTargets,
        Self::RestoreRenderTargets,
    ];

    /// `None` for a tag this build does not know, which the backend must treat as a reason to fall back.
    pub fn from_tag(tag: i32) -> Option<Self> {
        Self::ALL.get(usize::try_from(tag).ok()?).copied()
    }

    /// Draws, dispatches and callbacks: what the engine drops while the device's skip threshold is set.
    pub const fn is_skippable(self) -> bool {
        (1u32 << self as u32) & 0x43E0 != 0
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SetTarget {
    pub tag: i32,
    pub target_count: u32,
    pub targets: [Address; 5],
    pub depth: Address,
    pub target_mip: u16,
    pub depth_mip: u16,
    pub target_slice: u16,
    pub depth_slice: u16,
}

layout!(SetTarget, size 0x40, {
    target_count @ 0x04, targets @ 0x08, depth @ 0x30, target_mip @ 0x38, depth_mip @ 0x3A,
    target_slice @ 0x3C, depth_slice @ 0x3E,
});

/// Left, top, right, bottom, in pixels.
pub type Rectangle = [i32; 4];

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Viewport {
    pub tag: i32,
    pub region: Rectangle,
    pub nearest: f32,
    pub farthest: f32,
}

layout!(Viewport, size 0x1C, { region @ 0x04, nearest @ 0x14, farthest @ 0x18 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MultiViewport {
    pub tag: i32,
    pub regions: [Rectangle; 5],
    pub nearest: [f32; 5],
    pub farthest: [f32; 5],
    pub count: u32,
}

layout!(MultiViewport, size 0x80, { regions @ 0x04, nearest @ 0x54, farthest @ 0x68, count @ 0x7C });

/// The engine cuts the region off at the edges of the first render target.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScissorRect {
    pub tag: i32,
    pub region: Rectangle,
}

layout!(ScissorRect, size 0x14, { region @ 0x04 });

/// Clears the bound render targets. It becomes a draw when there is a region or `stencil_mask` is not 0xFF.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Clear {
    pub tag: i32,
    /// Bit 0 clears color, bit 1 depth and bit 2 stencil.
    pub flags: u32,
    pub color: [f32; 4],
    pub depth: f32,
    pub stencil: u8,
    pub stencil_mask: u8,
    pub _pad_1e: [u8; 2],
    /// Null, or a [`Rectangle`].
    pub region: Address,
}

layout!(Clear, size 0x28, {
    flags @ 0x04, color @ 0x08, depth @ 0x18, stencil @ 0x1C, stencil_mask @ 0x1D, region @ 0x20,
});

/// Non-indexed draw. Skipped by the engine unless both shaders are set, like the indexed ones.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Draw {
    pub tag: i32,
    /// Index into the engine's topology table, offset by 8 when tessellation is bound.
    pub topology: i32,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub state: DrawState,
}

layout!(Draw, size 0xA0, { topology @ 0x04, first_vertex @ 0x08, vertex_count @ 0x0C, state @ 0x10 });

/// Payload of `DrawIndexed` and `DrawIndexedInstanced`. The first ignores `instance_count`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawIndexed {
    pub tag: i32,
    pub topology: i32,
    pub base_vertex: i32,
    pub _unknown_0c: [u32; 2],
    pub first_index: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub state: DrawState,
}

layout!(DrawIndexed, size 0xB0, {
    topology @ 0x04, base_vertex @ 0x08, first_index @ 0x14, index_count @ 0x18, instance_count @ 0x1C,
    state @ 0x20,
});

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Dispatch {
    pub tag: i32,
    pub _pad_04: u32,
    pub shader: Address,
    pub constants: Address,
    pub resources: Address,
    pub unordered_access: Address,
    pub groups_x: u32,
    pub groups_y: u32,
    /// Bit 31 is a flag, not part of the count. See [`Self::group_count`].
    pub groups_z: u32,
    pub _pad_34: u32,
}

impl Dispatch {
    pub const fn group_count(&self) -> [u32; 3] {
        [self.groups_x, self.groups_y, self.groups_z & 0x7FFF_FFFF]
    }
}

layout!(Dispatch, size 0x38, {
    shader @ 0x08, constants @ 0x10, resources @ 0x18, unordered_access @ 0x20, groups_x @ 0x28,
    groups_y @ 0x2C, groups_z @ 0x30,
});

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DispatchIndirect {
    pub tag: i32,
    pub _pad_04: u32,
    pub shader: Address,
    pub constants: Address,
    pub resources: Address,
    pub unordered_access: Address,
    pub arguments: Address,
    pub arguments_offset: u32,
    pub _pad_34: u32,
}

layout!(DispatchIndirect, size 0x38, { arguments @ 0x28, arguments_offset @ 0x30 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CopySubresourceRegion {
    pub tag: i32,
    pub _pad_04: u32,
    pub destination: Address,
    /// Bit 31 forces the shader path. See [`Self::uses_shader`].
    pub destination_subresource: u32,
    pub destination_x: u32,
    pub destination_y: u32,
    pub _pad_1c: u32,
    pub source: Address,
    pub source_subresource: u32,
    pub _pad_2c: u32,
    /// Non-zero when `source_box` applies.
    pub has_source_box: u64,
    /// Left, top, right, bottom.
    pub source_box: [u32; 4],
    /// Non-zero forces the shader path. Role unresolved.
    pub shader_path_48: u64,
}

impl CopySubresourceRegion {
    /// The engine also draws the copy with a shader when the two texture formats differ.
    pub const fn uses_shader(&self, formats_match: bool) -> bool {
        !formats_match || self.destination_subresource >> 31 != 0 || self.shader_path_48 != 0
    }
}

layout!(CopySubresourceRegion, size 0x50, {
    destination @ 0x08, destination_subresource @ 0x10, destination_x @ 0x14, destination_y @ 0x18,
    source @ 0x20, source_subresource @ 0x28, has_source_box @ 0x30, source_box @ 0x38,
    shader_path_48 @ 0x48,
});

/// Copies with a shader. Most fields are not known yet.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CopyTexture {
    pub tag: i32,
    pub _pad_04: u32,
    pub destination: Address,
    pub _unknown_10: [u64; 2],
    pub source: Address,
    pub _unknown_28: [u64; 10],
}

layout!(CopyTexture, size 0x78, { destination @ 0x08, source @ 0x20 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Callback {
    pub tag: i32,
    pub _pad_04: u32,
    pub function: Address,
    pub argument: Address,
    /// Bit 0 resets the device state before and after the call.
    pub flags: u32,
    pub _pad_1c: u32,
}

layout!(Callback, size 0x20, { function @ 0x08, argument @ 0x10, flags @ 0x18 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Query {
    pub tag: i32,
    pub _pad_04: u32,
    pub query: Address,
    /// 2 begins the query, anything else ends it.
    pub action: u32,
    pub _pad_14: u32,
}

layout!(Query, size 0x18, { query @ 0x08, action @ 0x10 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SetSaveTextureFilePath {
    pub tag: i32,
    pub _pad_04: u32,
    /// Null-terminated UTF-16.
    pub path: Address,
}

layout!(SetSaveTextureFilePath, size 0x10, { path @ 0x08 });

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ExecuteSubCommandList {
    pub tag: i32,
    pub list: u32,
}

layout!(ExecuteSubCommandList, size 0x08, { list @ 0x04 });
