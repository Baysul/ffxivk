//! The parts of the FidelityFX API (SDK 2.4.0) that `ffxivk` calls, for its Vulkan backend on Windows.
//!
//! Layouts and constants follow the API headers, which carry this notice:
//!
//! Copyright (C) 2026 Advanced Micro Devices, Inc.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//! documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//! the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//! to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//! the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//! THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//! CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
//! IN THE SOFTWARE.

use ash::vk;
use std::{
    ffi::{c_char, c_void},
    ptr,
};

pub const OK: u32 = 0;

pub const CREATE_UPSCALE: u64 = 0x0001_0000;
pub const DISPATCH_UPSCALE: u64 = 0x0001_0001;
pub const QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
pub const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
pub const QUERY_RESOURCE_REQUIREMENTS: u64 = 0x0001_000A;
pub const CREATE_UPSCALE_VERSION: u64 = 0x0001_000B;
pub const CREATE_FRAME_GENERATION: u64 = 0x0002_0001;
pub const CONFIGURE_FRAME_GENERATION: u64 = 0x0002_0002;
pub const DISPATCH_FRAME_GENERATION: u64 = 0x0002_0003;
pub const DISPATCH_FRAME_GENERATION_PREPARE: u64 = 0x0002_000C;
pub const CREATE_FRAME_GENERATION_VERSION: u64 = 0x0002_000E;
pub const CREATE_BACKEND_VK: u64 = 0x0100_0003;
pub const QUERY_VERSIONS: u64 = 4;
pub const OVERRIDE_VERSION: u64 = 5;
pub const QUERY_PROVIDER_VERSION: u64 = 6;

/// The API version these bindings were written against: 4.1.2.
pub const UPSCALER_VERSION: u32 = 4 << 22 | 1 << 12 | 2;
/// 4.0.2
pub const FRAME_GENERATION_VERSION: u32 = 4 << 22 | 2;

pub mod create_flags {
    pub const HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
    pub const DISPLAY_RESOLUTION_MOTION: u32 = 1 << 1;
    pub const JITTERED_MOTION: u32 = 1 << 2;
    pub const DEPTH_INVERTED: u32 = 1 << 3;
    pub const DEPTH_INFINITE: u32 = 1 << 4;
    pub const AUTO_EXPOSURE: u32 = 1 << 5;
    pub const DYNAMIC_RESOLUTION: u32 = 1 << 6;
    pub const DEBUG_CHECKING: u32 = 1 << 7;
    /// The colours are not proportional to light.
    pub const NON_LINEAR_COLOR: u32 = 1 << 8;
    pub const DEBUG_VIEW: u32 = 1 << 9;
}

pub mod dispatch_flags {
    /// Draws the inputs over the result. Needs [`DEBUG_VIEW`](super::create_flags::DEBUG_VIEW).
    pub const DEBUG_VIEW: u32 = 1 << 0;
    /// With [`NON_LINEAR_COLOR`](super::create_flags::NON_LINEAR_COLOR): the colours are sRGB.
    pub const SRGB: u32 = 1 << 1;
}

/// For [`CreateFrameGeneration`].
pub mod generation_flags {
    pub const DISPLAY_RESOLUTION_MOTION: u32 = 1 << 1;
    pub const JITTERED_MOTION: u32 = 1 << 2;
    pub const DEPTH_INVERTED: u32 = 1 << 3;
    pub const DEPTH_INFINITE: u32 = 1 << 4;
    pub const DEBUG_CHECKING: u32 = 1 << 6;

    /// For the dispatches: the library leaves the swap chain alone.
    pub const NO_SWAP_CHAIN: u32 = 1 << 3;
}

pub mod state {
    pub const UNORDERED_ACCESS: u32 = 1 << 1;
    pub const COMPUTE_READ: u32 = 1 << 2;
}

pub mod format {
    use ash::vk::Format;

    pub const R16G16B16A16_FLOAT: u32 = 4;
    pub const R8G8B8A8_UNORM: u32 = 10;
    pub const R16G16_FLOAT: u32 = 18;
    pub const R32_FLOAT: u32 = 28;

    /// The library's name for a format. Depth counts as what shaders read from it.
    pub const fn of(format: Format) -> Option<u32> {
        Some(match format {
            Format::R32G32B32A32_SFLOAT => 3,
            Format::R16G16B16A16_SFLOAT => R16G16B16A16_FLOAT,
            Format::R32G32_SFLOAT => 6,
            Format::R8G8B8A8_UNORM => R8G8B8A8_UNORM,
            Format::R8G8B8A8_SRGB => 12,
            Format::B8G8R8A8_UNORM => 14,
            Format::B8G8R8A8_SRGB => 15,
            Format::B10G11R11_UFLOAT_PACK32 => 16,
            Format::A2B10G10R10_UNORM_PACK32 => 17,
            Format::R16G16_SFLOAT => R16G16_FLOAT,
            Format::R16_SFLOAT => 21,
            Format::R16_UNORM | Format::D16_UNORM => 23,
            Format::R8_UNORM => 25,
            Format::R32_SFLOAT | Format::D32_SFLOAT | Format::D32_SFLOAT_S8_UINT => R32_FLOAT,
            _ => return None,
        })
    }
}

pub mod usage {
    pub const READ_ONLY: u32 = 0;
    pub const UNORDERED_ACCESS: u32 = 1 << 1;
    pub const DEPTH_TARGET: u32 = 1 << 2;
    pub const STENCIL_TARGET: u32 = 1 << 5;
}

const RESOURCE_TEXTURE_2D: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub kind: u64,
    pub next: *mut Header,
}

impl Header {
    pub const fn new(kind: u64) -> Self {
        Self {
            kind,
            next: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Dimensions {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Coords {
    pub x: f32,
    pub y: f32,
}

/// Messages are null-terminated UTF-16.
pub type Message = unsafe extern "C" fn(kind: u32, text: *const u16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceContext {
    pub device: vk::Device,
    pub physical_device: vk::PhysicalDevice,
    pub get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
pub struct CreateBackendVk {
    pub header: Header,
    pub context: DeviceContext,
}

#[repr(C)]
pub struct CreateUpscale {
    pub header: Header,
    pub flags: u32,
    pub max_render_size: Dimensions,
    pub max_upscale_size: Dimensions,
    pub message: Option<Message>,
}

#[repr(C)]
pub struct CreateUpscaleVersion {
    pub header: Header,
    pub version: u32,
}

#[repr(C)]
pub struct OverrideVersion {
    pub header: Header,
    pub version_id: u64,
}

#[repr(C)]
pub struct QueryVersions {
    pub header: Header,
    pub create_kind: u64,
    /// A [`DeviceContext`].
    pub device: *const c_void,
    pub count: *mut u64,
    pub ids: *mut u64,
    pub names: *mut *const c_char,
}

#[repr(C)]
pub struct QueryProviderVersion {
    pub header: Header,
    pub version_id: u64,
    pub name: *const c_char,
}

/// Bits of what an upscaler reads.
pub mod inputs {
    pub const REACTIVE: u64 = 1 << 4;
    pub const TRANSPARENCY_AND_COMPOSITION: u64 = 1 << 5;
}

#[repr(C)]
pub struct QueryResourceRequirements {
    pub header: Header,
    /// Both of [`inputs`]
    pub required: u64,
    pub optional: u64,
}

#[repr(C)]
pub struct QueryJitterPhaseCount {
    pub header: Header,
    pub render_width: u32,
    pub display_width: u32,
    pub count: *mut i32,
}

#[repr(C)]
pub struct QueryJitterOffset {
    pub header: Header,
    pub index: i32,
    pub phase_count: i32,
    pub x: *mut f32,
    pub y: *mut f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Resource {
    pub handle: *mut c_void,
    pub kind: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_count: u32,
    pub flags: u32,
    pub usage: u32,
    pub state: u32,
}

impl Resource {
    pub const NONE: Self = Self {
        handle: ptr::null_mut(),
        kind: 0,
        format: 0,
        width: 0,
        height: 0,
        depth: 0,
        mip_count: 0,
        flags: 0,
        usage: 0,
        state: 0,
    };

    pub fn image(image: vk::Image, format: u32, size: Dimensions, usage: u32, state: u32) -> Self {
        Self {
            handle: vk::Handle::as_raw(image) as *mut c_void,
            kind: RESOURCE_TEXTURE_2D,
            format,
            width: size.width,
            height: size.height,
            depth: 1,
            mip_count: 1,
            flags: 0,
            usage,
            state,
        }
    }
}

#[repr(C)]
pub struct DispatchUpscale {
    pub header: Header,
    pub command_buffer: vk::CommandBuffer,
    pub color: Resource,
    pub depth: Resource,
    pub motion_vectors: Resource,
    pub exposure: Resource,
    pub reactive: Resource,
    pub transparency_and_composition: Resource,
    pub output: Resource,
    pub jitter: Coords,
    pub motion_vector_scale: Coords,
    pub render_size: Dimensions,
    pub upscale_size: Dimensions,
    pub enable_sharpening: bool,
    pub sharpness: f32,
    /// Milliseconds.
    pub frame_time_delta: f32,
    pub pre_exposure: f32,
    pub reset: bool,
    pub camera_near: f32,
    pub camera_far: f32,
    /// Radians.
    pub camera_fov_vertical: f32,
    pub view_space_to_meters: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

#[repr(C)]
pub struct CreateFrameGeneration {
    pub header: Header,
    /// [`generation_flags`]
    pub flags: u32,
    pub display_size: Dimensions,
    pub max_render_size: Dimensions,
    /// [`format`]
    pub format: u32,
}

#[repr(C)]
pub struct CreateFrameGenerationVersion {
    pub header: Header,
    pub version: u32,
}

/// For every frame, before the dispatches for it.
#[repr(C)]
pub struct ConfigureFrameGeneration {
    pub header: Header,
    pub swap_chain: *mut c_void,
    pub present_callback: *const c_void,
    pub present_argument: *mut c_void,
    pub generation_callback: *const c_void,
    pub generation_argument: *mut c_void,
    pub is_on: bool,
    pub is_async: bool,
    /// The finished picture without the UI. Where it differs from the one with it, there is UI.
    pub without_ui: Resource,
    pub flags: u32,
    pub only_generated: bool,
    pub area: Rect,
    /// One more for each frame. Anything else starts without a history.
    pub frame: u64,
}

/// Has the depth and the motion of a frame.
#[repr(C)]
pub struct DispatchFrameGenerationPrepare {
    pub header: Header,
    pub frame: u64,
    pub flags: u32,
    pub command_buffer: vk::CommandBuffer,
    pub render_size: Dimensions,
    pub jitter: Coords,
    pub motion_vector_scale: Coords,
    /// Milliseconds.
    pub frame_time_delta: f32,
    pub reset: bool,
    pub camera_near: f32,
    pub camera_far: f32,
    /// Radians.
    pub camera_fov_vertical: f32,
    pub view_space_to_meters: f32,
    pub depth: Resource,
    pub motion_vectors: Resource,
    pub camera_position: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_forward: [f32; 3],
}

/// Makes the frame between the last one and this one.
#[repr(C)]
pub struct DispatchFrameGeneration {
    pub header: Header,
    pub command_buffer: vk::CommandBuffer,
    pub color: Resource,
    pub outputs: [Resource; 4],
    pub count: u32,
    pub reset: bool,
    /// 0 is sRGB.
    pub transfer: u32,
    pub luminance: [f32; 2],
    pub area: Rect,
    pub frame: u64,
}

const _: () = {
    assert!(size_of::<CreateFrameGeneration>() == 40);
    assert!(core::mem::offset_of!(ConfigureFrameGeneration, without_ui) == 64);
    assert!(core::mem::offset_of!(ConfigureFrameGeneration, area) == 120);
    assert!(size_of::<ConfigureFrameGeneration>() == 144);
    assert!(core::mem::offset_of!(DispatchFrameGenerationPrepare, depth) == 88);
    assert!(size_of::<DispatchFrameGenerationPrepare>() == 232);
    assert!(core::mem::offset_of!(DispatchFrameGeneration, count) == 264);
    assert!(size_of::<DispatchFrameGeneration>() == 312);
};

const _: () = {
    assert!(size_of::<Resource>() == 48);
    assert!(size_of::<CreateUpscale>() == 48);
    assert!(size_of::<CreateBackendVk>() == 40);
    assert!(core::mem::offset_of!(DispatchUpscale, color) == 24);
    assert!(core::mem::offset_of!(DispatchUpscale, jitter) == 360);
    assert!(core::mem::offset_of!(DispatchUpscale, flags) == 428);
};

pub type Context = *mut c_void;
pub type CreateContext = unsafe extern "C" fn(*mut Context, *mut Header, *const c_void) -> u32;
pub type DestroyContext = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;
pub type Configure = unsafe extern "C" fn(*mut Context, *const Header) -> u32;
pub type Query = unsafe extern "C" fn(*mut Context, *mut Header) -> u32;
pub type Dispatch = unsafe extern "C" fn(*mut Context, *const Header) -> u32;
