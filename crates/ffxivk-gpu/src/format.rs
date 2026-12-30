//! `DXGI_FORMAT`s in Vulkan.

use ash::vk::{ClearColorValue, ComponentMapping, ComponentSwizzle, Format, ImageAspectFlags};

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

/// The format of an image with this DXGI format. `is_depth` says whether depth is rendered to it.
pub const fn image(dxgi: u32, is_depth: bool) -> Option<Format> {
    Some(match dxgi {
        44 | 45 => DEPTH_STENCIL,
        39 | 40 if is_depth => Format::D32_SFLOAT,
        53 | 55 if is_depth => Format::D16_UNORM,
        _ if !family(dxgi).is_empty() => family(dxgi)[0],
        _ => match view(dxgi, is_depth) {
            Some(view) => view.format,
            None => return None,
        },
    })
}

/// The formats of a picture of 8 bits for each color, with and without sRGB. Empty for others.
pub const fn with_srgb(dxgi: u32) -> &'static [Format] {
    match dxgi {
        28 => &[Format::R8G8B8A8_UNORM, Format::R8G8B8A8_SRGB],
        87 => &[Format::B8G8R8A8_UNORM, Format::B8G8R8A8_SRGB],
        _ => &[],
    }
}

/// The formats in which views can show an image with a typeless DXGI format that is not for depth. Empty for others.
pub const fn family(dxgi: u32) -> &'static [Format] {
    match dxgi {
        1 => &[
            Format::R32G32B32A32_SFLOAT,
            Format::R32G32B32A32_UINT,
            Format::R32G32B32A32_SINT,
        ],
        5 => &[
            Format::R32G32B32_SFLOAT,
            Format::R32G32B32_UINT,
            Format::R32G32B32_SINT,
        ],
        9 => &[
            Format::R16G16B16A16_SFLOAT,
            Format::R16G16B16A16_UNORM,
            Format::R16G16B16A16_UINT,
            Format::R16G16B16A16_SNORM,
            Format::R16G16B16A16_SINT,
        ],
        15 => &[
            Format::R32G32_SFLOAT,
            Format::R32G32_UINT,
            Format::R32G32_SINT,
        ],
        23 => &[
            Format::A2B10G10R10_UNORM_PACK32,
            Format::A2B10G10R10_UINT_PACK32,
        ],
        27 => &[
            Format::R8G8B8A8_UNORM,
            Format::R8G8B8A8_SRGB,
            Format::R8G8B8A8_UINT,
            Format::R8G8B8A8_SNORM,
            Format::R8G8B8A8_SINT,
        ],
        33 => &[
            Format::R16G16_SFLOAT,
            Format::R16G16_UNORM,
            Format::R16G16_UINT,
            Format::R16G16_SNORM,
            Format::R16G16_SINT,
        ],
        39 => &[Format::R32_SFLOAT, Format::R32_UINT, Format::R32_SINT],
        48 => &[
            Format::R8G8_UNORM,
            Format::R8G8_UINT,
            Format::R8G8_SNORM,
            Format::R8G8_SINT,
        ],
        53 => &[
            Format::R16_UNORM,
            Format::R16_SFLOAT,
            Format::R16_UINT,
            Format::R16_SNORM,
            Format::R16_SINT,
        ],
        60 => &[
            Format::R8_UNORM,
            Format::R8_UINT,
            Format::R8_SNORM,
            Format::R8_SINT,
        ],
        70 => &[Format::BC1_RGBA_UNORM_BLOCK, Format::BC1_RGBA_SRGB_BLOCK],
        73 => &[Format::BC2_UNORM_BLOCK, Format::BC2_SRGB_BLOCK],
        76 => &[Format::BC3_UNORM_BLOCK, Format::BC3_SRGB_BLOCK],
        79 => &[Format::BC4_UNORM_BLOCK, Format::BC4_SNORM_BLOCK],
        82 => &[Format::BC5_UNORM_BLOCK, Format::BC5_SNORM_BLOCK],
        90 => &[Format::B8G8R8A8_UNORM, Format::B8G8R8A8_SRGB],
        94 => &[Format::BC6H_UFLOAT_BLOCK, Format::BC6H_SFLOAT_BLOCK],
        97 => &[Format::BC7_UNORM_BLOCK, Format::BC7_SRGB_BLOCK],
        _ => &[],
    }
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
        40 | 41 if is_depth => with_aspect(Format::D32_SFLOAT, ImageAspectFlags::DEPTH),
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

/// What a target of this format holds after it was cleared to these numbers. D3D11 takes floats for every target, cuts off
/// what integers cannot hold, and Vulkan takes the kind of number that is in the format.
pub fn clear_value(format: Format, color: [f32; 4]) -> ClearColorValue {
    // The conversions in Rust stop at the ends of the range, too, and make zero of what is not a number.
    let unsigned = |most: [u32; 4]| ClearColorValue {
        uint32: std::array::from_fn(|part| (color[part] as u32).min(most[part])),
    };
    let signed = |least: i32, most: i32| ClearColorValue {
        int32: color.map(|part| (part as i32).clamp(least, most)),
    };
    match format {
        Format::R32G32B32A32_UINT
        | Format::R32G32B32_UINT
        | Format::R32G32_UINT
        | Format::R32_UINT => unsigned([u32::MAX; 4]),
        Format::R16G16B16A16_UINT | Format::R16G16_UINT | Format::R16_UINT => {
            unsigned([u16::MAX.into(); 4])
        }
        Format::R8G8B8A8_UINT | Format::R8G8_UINT | Format::R8_UINT => {
            unsigned([u8::MAX.into(); 4])
        }
        Format::A2B10G10R10_UINT_PACK32 => unsigned([1023, 1023, 1023, 3]),
        Format::R32G32B32A32_SINT
        | Format::R32G32B32_SINT
        | Format::R32G32_SINT
        | Format::R32_SINT => signed(i32::MIN, i32::MAX),
        Format::R16G16B16A16_SINT | Format::R16G16_SINT | Format::R16_SINT => {
            signed(i16::MIN.into(), i16::MAX.into())
        }
        Format::R8G8B8A8_SINT | Format::R8G8_SINT | Format::R8_SINT => {
            signed(i8::MIN.into(), i8::MAX.into())
        }
        _ => ClearColorValue { float32: color },
    }
}

/// What a texture of this format holds after `ClearUnorderedAccessViewUint`, which takes the bits of each channel. `None`
/// for formats whose bits this does not know, unless all are zero.
pub fn clear_bits(format: Format, bits: [u32; 4]) -> Option<ClearColorValue> {
    let floats = |channel: fn(u32) -> f32| {
        Some(ClearColorValue {
            float32: bits.map(channel),
        })
    };
    let whole = |channel_bits: u32| {
        let mask = u32::MAX >> (32 - channel_bits);
        Some(ClearColorValue {
            uint32: bits.map(|bits| bits & mask),
        })
    };
    match format {
        _ if bits == [0; 4] => Some(ClearColorValue::default()),
        Format::R32G32B32A32_SFLOAT | Format::R32G32_SFLOAT | Format::R32_SFLOAT => {
            floats(f32::from_bits)
        }
        Format::R8G8B8A8_UNORM | Format::R8G8_UNORM | Format::R8_UNORM => {
            floats(|bits| (bits & 0xFF) as f32 / 255.0)
        }
        Format::R16G16B16A16_UNORM | Format::R16G16_UNORM | Format::R16_UNORM => {
            floats(|bits| (bits & 0xFFFF) as f32 / 65535.0)
        }
        // Vulkan has the numbers of both kinds at the same place.
        Format::R32G32B32A32_UINT
        | Format::R32G32_UINT
        | Format::R32_UINT
        | Format::R32G32B32A32_SINT
        | Format::R32G32_SINT
        | Format::R32_SINT => whole(32),
        Format::R16G16B16A16_UINT | Format::R16G16_UINT | Format::R16_UINT => whole(16),
        Format::R8G8B8A8_UINT | Format::R8G8_UINT | Format::R8_UINT => whole(8),
        _ => None,
    }
}

/// D3D11 stops at the ends of the range, and makes zero of what is not a number.
pub const fn clear_depth(depth: f32) -> f32 {
    depth.max(0.0).min(1.0)
}

/// The formats that mean the same in both. Vertex attributes use them, too.
pub const fn plain(dxgi: u32) -> Option<Format> {
    Some(match dxgi {
        2 => Format::R32G32B32A32_SFLOAT,
        3 => Format::R32G32B32A32_UINT,
        4 => Format::R32G32B32A32_SINT,
        6 => Format::R32G32B32_SFLOAT,
        7 => Format::R32G32B32_UINT,
        8 => Format::R32G32B32_SINT,
        10 => Format::R16G16B16A16_SFLOAT,
        11 => Format::R16G16B16A16_UNORM,
        12 => Format::R16G16B16A16_UINT,
        13 => Format::R16G16B16A16_SNORM,
        14 => Format::R16G16B16A16_SINT,
        16 => Format::R32G32_SFLOAT,
        17 => Format::R32G32_UINT,
        18 => Format::R32G32_SINT,
        24 => Format::A2B10G10R10_UNORM_PACK32,
        25 => Format::A2B10G10R10_UINT_PACK32,
        26 => Format::B10G11R11_UFLOAT_PACK32,
        28 => Format::R8G8B8A8_UNORM,
        29 => Format::R8G8B8A8_SRGB,
        30 => Format::R8G8B8A8_UINT,
        31 => Format::R8G8B8A8_SNORM,
        32 => Format::R8G8B8A8_SINT,
        34 => Format::R16G16_SFLOAT,
        35 => Format::R16G16_UNORM,
        36 => Format::R16G16_UINT,
        37 => Format::R16G16_SNORM,
        38 => Format::R16G16_SINT,
        41 => Format::R32_SFLOAT,
        42 => Format::R32_UINT,
        43 => Format::R32_SINT,
        49 => Format::R8G8_UNORM,
        50 => Format::R8G8_UINT,
        51 => Format::R8G8_SNORM,
        52 => Format::R8G8_SINT,
        54 => Format::R16_SFLOAT,
        56 => Format::R16_UNORM,
        57 => Format::R16_UINT,
        58 => Format::R16_SNORM,
        59 => Format::R16_SINT,
        61 => Format::R8_UNORM,
        62 => Format::R8_UINT,
        63 => Format::R8_SNORM,
        64 => Format::R8_SINT,
        65 => Format::A8_UNORM_KHR,
        67 => Format::E5B9G9R9_UFLOAT_PACK32,
        71 => Format::BC1_RGBA_UNORM_BLOCK,
        72 => Format::BC1_RGBA_SRGB_BLOCK,
        74 => Format::BC2_UNORM_BLOCK,
        75 => Format::BC2_SRGB_BLOCK,
        77 => Format::BC3_UNORM_BLOCK,
        78 => Format::BC3_SRGB_BLOCK,
        80 => Format::BC4_UNORM_BLOCK,
        81 => Format::BC4_SNORM_BLOCK,
        83 => Format::BC5_UNORM_BLOCK,
        84 => Format::BC5_SNORM_BLOCK,
        // Vulkan names packed formats from the highest bit on, and DXGI from the lowest.
        85 => Format::R5G6B5_UNORM_PACK16,
        86 => Format::A1R5G5B5_UNORM_PACK16,
        87 => Format::B8G8R8A8_UNORM,
        91 => Format::B8G8R8A8_SRGB,
        95 => Format::BC6H_UFLOAT_BLOCK,
        96 => Format::BC6H_SFLOAT_BLOCK,
        98 => Format::BC7_UNORM_BLOCK,
        99 => Format::BC7_SRGB_BLOCK,
        115 => Format::A4R4G4B4_UNORM_PACK16,
        _ => return None,
    })
}
