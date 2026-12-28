//! `DXGI_FORMAT`s in Vulkan.

use ash::vk::{ComponentMapping, ComponentSwizzle, Format, ImageAspectFlags};

/// What an image view of a DXGI format needs.
#[derive(Debug, Clone, Copy)]
pub struct ViewFormat {
    pub format: Format,
    pub aspect: ImageAspectFlags,
    pub components: ComponentMapping,
}

const fn color(format: Format) -> ViewFormat {
    ViewFormat {
        format,
        aspect: ImageAspectFlags::COLOR,
        components: ComponentMapping {
            r: ComponentSwizzle::IDENTITY,
            g: ComponentSwizzle::IDENTITY,
            b: ComponentSwizzle::IDENTITY,
            a: ComponentSwizzle::IDENTITY,
        },
    }
}

const fn with_aspect(format: Format, aspect: ImageAspectFlags) -> ViewFormat {
    ViewFormat {
        aspect,
        ..color(format)
    }
}

/// RADV has no 24-bit depth, so the game's `D24_UNORM_S8_UINT` becomes this. **It is not what D3D11 asks for**, which rounds
/// each depth to 24 bits before it compares and stores it. What that changes is in docs/research/frame-replay.md.
pub const DEPTH_STENCIL: Format = Format::D32_SFLOAT_S8_UINT;

/// The format of an image with this DXGI format. Depth formats are the typeless ones, as the game makes its depth
/// textures. `is_depth` says whether the game renders depth to it.
pub const fn image(dxgi: u32, is_depth: bool) -> Option<Format> {
    Some(match dxgi {
        44 | 45 => DEPTH_STENCIL,
        53 | 55 if is_depth => Format::D16_UNORM,
        53 => Format::R16_UNORM,
        _ => match view(dxgi, is_depth) {
            Some(view) => view.format,
            None => return None,
        },
    })
}

/// How a view with this DXGI format shows an image. `is_depth` is as for [`image`].
pub const fn view(dxgi: u32, is_depth: bool) -> Option<ViewFormat> {
    const ALPHA_IS_ONE: ComponentMapping = ComponentMapping {
        r: ComponentSwizzle::IDENTITY,
        g: ComponentSwizzle::IDENTITY,
        b: ComponentSwizzle::IDENTITY,
        a: ComponentSwizzle::ONE,
    };
    Some(match dxgi {
        // The depth and the stencil part of a texture with both, and the two as a render target.
        46 => with_aspect(DEPTH_STENCIL, ImageAspectFlags::DEPTH),
        47 => with_aspect(DEPTH_STENCIL, ImageAspectFlags::STENCIL),
        45 => with_aspect(
            DEPTH_STENCIL,
            ImageAspectFlags::from_raw(
                ImageAspectFlags::DEPTH.as_raw() | ImageAspectFlags::STENCIL.as_raw(),
            ),
        ),
        55 | 56 if is_depth => with_aspect(Format::D16_UNORM, ImageAspectFlags::DEPTH),
        88 => ViewFormat {
            components: ALPHA_IS_ONE,
            ..color(Format::B8G8R8A8_UNORM)
        },
        _ => match plain(dxgi) {
            Some(format) => color(format),
            None => return None,
        },
    })
}

/// The formats that mean the same in both. Vertex attributes use them, too.
pub const fn plain(dxgi: u32) -> Option<Format> {
    Some(match dxgi {
        2 => Format::R32G32B32A32_SFLOAT,
        3 => Format::R32G32B32A32_UINT,
        6 => Format::R32G32B32_SFLOAT,
        10 => Format::R16G16B16A16_SFLOAT,
        11 => Format::R16G16B16A16_UNORM,
        12 => Format::R16G16B16A16_UINT,
        13 => Format::R16G16B16A16_SNORM,
        14 => Format::R16G16B16A16_SINT,
        16 => Format::R32G32_SFLOAT,
        24 => Format::A2B10G10R10_UNORM_PACK32,
        26 => Format::B10G11R11_UFLOAT_PACK32,
        28 => Format::R8G8B8A8_UNORM,
        29 => Format::R8G8B8A8_SRGB,
        30 => Format::R8G8B8A8_UINT,
        31 => Format::R8G8B8A8_SNORM,
        34 => Format::R16G16_SFLOAT,
        35 => Format::R16G16_UNORM,
        36 => Format::R16G16_UINT,
        37 => Format::R16G16_SNORM,
        38 => Format::R16G16_SINT,
        41 => Format::R32_SFLOAT,
        42 => Format::R32_UINT,
        49 => Format::R8G8_UNORM,
        54 => Format::R16_SFLOAT,
        56 => Format::R16_UNORM,
        57 => Format::R16_UINT,
        61 => Format::R8_UNORM,
        62 => Format::R8_UINT,
        65 => Format::A8_UNORM_KHR,
        71 => Format::BC1_RGBA_UNORM_BLOCK,
        74 => Format::BC2_UNORM_BLOCK,
        77 => Format::BC3_UNORM_BLOCK,
        80 => Format::BC4_UNORM_BLOCK,
        83 => Format::BC5_UNORM_BLOCK,
        87 => Format::B8G8R8A8_UNORM,
        95 => Format::BC6H_UFLOAT_BLOCK,
        98 => Format::BC7_UNORM_BLOCK,
        _ => return None,
    })
}
