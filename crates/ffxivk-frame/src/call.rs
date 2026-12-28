//! The calls on `ID3D11DeviceContext` that a recording keeps. Objects are addresses, and zero is null.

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

/// Left, top, front, right, bottom, back.
pub type Region = [u32; 6];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Call {
    ClearState,
    SetShader {
        stage: Stage,
        shader: u64,
    },
    SetConstantBuffers {
        stage: Stage,
        first: u32,
        buffers: Vec<u64>,
    },
    SetShaderResources {
        stage: Stage,
        first: u32,
        views: Vec<u64>,
    },
    SetSamplers {
        stage: Stage,
        first: u32,
        samplers: Vec<u64>,
    },
    /// Of the compute stage.
    SetUnorderedAccessViews {
        first: u32,
        views: Vec<u64>,
        /// Empty when the game passed none.
        initial_counts: Vec<u32>,
    },
    SetInputLayout {
        layout: u64,
    },
    SetVertexBuffers {
        first: u32,
        buffers: Vec<u64>,
        strides: Vec<u32>,
        offsets: Vec<u32>,
    },
    SetIndexBuffer {
        buffer: u64,
        format: u32,
        offset: u32,
    },
    SetTopology {
        topology: u32,
    },
    SetRenderTargets {
        targets: Vec<u64>,
        depth: u64,
    },
    SetBlendState {
        state: u64,
        factor: [f32; 4],
        sample_mask: u32,
    },
    SetDepthStencilState {
        state: u64,
        reference: u32,
    },
    SetRasterizerState {
        state: u64,
    },
    /// Left, top, width, height, nearest and farthest depth.
    SetViewports {
        viewports: Vec<[f32; 6]>,
    },
    /// Left, top, right, bottom.
    SetScissors {
        scissors: Vec<[i32; 4]>,
    },
    Draw {
        vertices: u32,
        first_vertex: u32,
    },
    DrawIndexed {
        indices: u32,
        first_index: u32,
        base_vertex: i32,
    },
    DrawInstanced {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexedInstanced {
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    Dispatch {
        groups: [u32; 3],
    },
    DispatchIndirect {
        arguments: u64,
        offset: u32,
    },
    ClearRenderTarget {
        view: u64,
        color: [f32; 4],
    },
    ClearDepthStencil {
        view: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
    },
    ClearUnorderedAccessUint {
        view: u64,
        values: [u32; 4],
    },
    ClearUnorderedAccessFloat {
        view: u64,
        values: [f32; 4],
    },
    CopyResource {
        destination: u64,
        source: u64,
    },
    CopyRegion {
        destination: u64,
        destination_part: u32,
        at: [u32; 3],
        source: u64,
        source_part: u32,
        region: Option<Region>,
    },
    /// `UpdateSubresource`. The data starts with the first row, with the pitches the game gave.
    Update {
        resource: u64,
        part: u32,
        region: Option<Region>,
        row_pitch: u32,
        depth_pitch: u32,
    },
    /// `Map` and `Unmap`, kept as what the resource held by the end of it. The data is the whole part.
    Write {
        resource: u64,
        part: u32,
        /// `D3D11_MAP`
        kind: u32,
        row_pitch: u32,
        depth_pitch: u32,
    },
    GenerateMips {
        view: u64,
    },
}
