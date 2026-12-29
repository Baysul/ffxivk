//! D3D11's descriptions of state objects, turned into Vulkan's. A description is read as 32-bit words, in the order of
//! the structure in d3d11.h. What the backend does not do is an error, so that it cannot go unnoticed.

use crate::Result;
use ash::vk;
use ffxivk_cmd_ir::description;
use ffxivk_gpu::heap::Sampler;

/// What a [`description::Blend`] does with one of the targets.
pub fn blend(
    words: &description::Blend,
    target: usize,
) -> Result<vk::PipelineColorBlendAttachmentState> {
    const TARGET: usize = 8;
    if words[0] != 0 {
        return Err("alpha to coverage".into());
    }
    let independent = words[1] != 0;
    let at = 2 + if independent { target * TARGET } else { 0 };
    let [
        enabled,
        source,
        destination,
        operation,
        source_alpha,
        destination_alpha,
        operation_alpha,
        mask,
    ] = words[at..at + TARGET]
    else {
        unreachable!("the slice has {TARGET} words");
    };
    Ok(vk::PipelineColorBlendAttachmentState {
        blend_enable: enabled,
        src_color_blend_factor: factor(source, vk::BlendFactor::CONSTANT_COLOR)?,
        dst_color_blend_factor: factor(destination, vk::BlendFactor::CONSTANT_COLOR)?,
        color_blend_op: blend_operation(operation)?,
        src_alpha_blend_factor: factor(source_alpha, vk::BlendFactor::CONSTANT_ALPHA)?,
        dst_alpha_blend_factor: factor(destination_alpha, vk::BlendFactor::CONSTANT_ALPHA)?,
        alpha_blend_op: blend_operation(operation_alpha)?,
        // The last byte is followed by padding.
        color_write_mask: vk::ColorComponentFlags::from_raw(mask & 0xF),
    })
}

/// `D3D11_BLEND`. `constant` is what the constant factor is for these channels.
fn factor(d3d: u32, constant: vk::BlendFactor) -> Result<vk::BlendFactor> {
    Ok(match d3d {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => constant,
        // The reverse of a constant is the next number after it.
        15 => vk::BlendFactor::from_raw(constant.as_raw() + 1),
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => return Err(format!("blend factor {d3d}").into()),
    })
}

/// The number of something that D3D11 counts from 1 and Vulkan from 0, in the same order.
fn from_one(d3d: u32, count: u32, what: &str) -> Result<i32> {
    if (1..=count).contains(&d3d) {
        Ok(d3d as i32 - 1)
    } else {
        Err(format!("{what} {d3d}").into())
    }
}

/// `D3D11_BLEND_OP`
fn blend_operation(d3d: u32) -> Result<vk::BlendOp> {
    from_one(d3d, 5, "blend operation").map(vk::BlendOp::from_raw)
}

/// `D3D11_COMPARISON_FUNC`
fn compare(d3d: u32) -> Result<vk::CompareOp> {
    from_one(d3d, 8, "comparison").map(vk::CompareOp::from_raw)
}

/// `D3D11_STENCIL_OP`
fn stencil_operation(d3d: u32) -> Result<vk::StencilOp> {
    from_one(d3d, 8, "stencil operation").map(vk::StencilOp::from_raw)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
}

impl StencilFace {
    fn new(words: &[u32]) -> Result<Self> {
        Ok(Self {
            fail: stencil_operation(words[0])?,
            depth_fail: stencil_operation(words[1])?,
            pass: stencil_operation(words[2])?,
            compare: compare(words[3])?,
        })
    }
}

/// The state of a draw that is not compiled into its pipeline, apart from the viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fixed {
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    /// Constant bias, the bits of the slope factor and those of the clamp.
    pub bias: [u32; 3],
    /// Whether the depth target has whole numbers in D3D11, whose smallest step is then the unit of the bias.
    pub bias_in_steps: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub stencil: Option<[StencilFace; 2]>,
    pub stencil_read: u32,
    pub stencil_write: u32,
    pub stencil_reference: u32,
}

impl Fixed {
    /// `target` is the DXGI format of the depth target, if there is one.
    pub fn new(
        raster: &description::Rasterizer,
        depth: &description::DepthStencil,
        reference: u32,
        target: Option<u32>,
    ) -> Result<Self> {
        const D24_S8: u32 = 45;
        const D16: u32 = 55;
        if raster[9] != 0 {
            return Err("smooth lines".into());
        }
        let depth_test = depth[0] != 0 && target.is_some();
        Ok(Self {
            cull: match raster[1] {
                2 => vk::CullModeFlags::FRONT,
                3 => vk::CullModeFlags::BACK,
                _ => vk::CullModeFlags::NONE,
            },
            front: if raster[2] == 0 {
                vk::FrontFace::CLOCKWISE
            } else {
                vk::FrontFace::COUNTER_CLOCKWISE
            },
            bias: [raster[3], raster[5], raster[4]],
            bias_in_steps: matches!(target, Some(D24_S8 | D16)),
            depth_test,
            depth_write: depth_test && depth[1] != 0,
            // Without a test, the rest of the description does not have to make sense.
            depth_compare: if depth_test {
                compare(depth[2])?
            } else {
                vk::CompareOp::ALWAYS
            },
            stencil: if depth[3] != 0 && target == Some(D24_S8) {
                Some([
                    StencilFace::new(&depth[5..])?,
                    StencilFace::new(&depth[9..])?,
                ])
            } else {
                None
            },
            stencil_read: depth[4] & 0xFF,
            stencil_write: depth[4] >> 8 & 0xFF,
            stencil_reference: reference,
        })
    }

    pub fn has_bias(&self) -> bool {
        self.bias[0] != 0 || f32::from_bits(self.bias[1]) != 0.0
    }
}

/// Whether it clips at the near and far planes.
pub const fn clips(raster: &description::Rasterizer) -> bool {
    raster[6] != 0
}

/// How it fills triangles.
pub fn polygon_mode(raster: &description::Rasterizer) -> vk::PolygonMode {
    const WIREFRAME: u32 = 2;
    if raster[0] == WIREFRAME {
        vk::PolygonMode::LINE
    } else {
        vk::PolygonMode::FILL
    }
}

/// Whether it uses the scissor rectangle.
pub const fn scissors(raster: &description::Rasterizer) -> bool {
    raster[7] != 0
}

/// `D3D11_TEXTURE_ADDRESS_BORDER`
const BORDER: u32 = 4;
/// Samplers that compare, among the bits of `D3D11_FILTER`.
const REDUCTION: u32 = 0x180;
const COMPARES: u32 = 0x80;
const ANISOTROPIC: u32 = 0x40;

/// The same sampler, in which everything that has no effect has one value, and nothing is outside of what Vulkan allows.
pub fn plain_sampler(words: &description::Sampler) -> description::Sampler {
    /// Comparison, anisotropy, and how each of the three filters works.
    const FILTER: u32 = 0x1D5;
    let mut plain = *words;
    let filter = words[0] & FILTER;
    plain[0] = filter;
    for address in &mut plain[1..4] {
        if !matches!(address, 1..=3 | 5) {
            *address = BORDER;
        }
    }
    // Zero has two signs, and what is not a number counts as zero.
    let float = |at: usize| Some(f32::from_bits(words[at])).filter(|it| !it.is_nan() && *it != 0.0);
    let float = |at: usize| float(at).unwrap_or_default();
    plain[4] = float(4).clamp(-16.0, 15.99).to_bits();
    plain[5] = if filter & ANISOTROPIC == 0 {
        1
    } else {
        words[5].clamp(1, 16)
    };
    if filter & REDUCTION != COMPARES {
        plain[6] = 0;
    }
    let shows_border = plain[1..4].contains(&BORDER);
    for (at, word) in plain.iter_mut().enumerate().skip(7).take(4) {
        *word = if shows_border { float(at).to_bits() } else { 0 };
    }
    // The least level wins if it is above the highest one. No level is below zero.
    let least = float(11).max(0.0);
    let most = float(12).max(least).min(vk::LOD_CLAMP_NONE);
    plain[11] = least.min(most).to_bits();
    plain[12] = most.to_bits();
    plain
}

/// What D3D11 uses for an empty slot: linear, clamps, every mip level.
pub const SAMPLER: description::Sampler = [
    0x15,
    3,
    3,
    3,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    f32::MIN.to_bits(),
    f32::MAX.to_bits(),
];

pub fn sampler(words: &description::Sampler) -> Result<Sampler> {
    let words = &plain_sampler(words);
    let filter = words[0];
    let has = |bit: u32| filter & bit != 0;
    let color = [7, 8, 9, 10].map(|at: usize| f32::from_bits(words[at]));
    let named = match color {
        [0.0, 0.0, 0.0, 0.0] => Some(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
        [0.0, 0.0, 0.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_BLACK),
        [1.0, 1.0, 1.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_WHITE),
        _ => None,
    };
    let shows_border = words[1..4].contains(&BORDER);
    let reduction = match filter & REDUCTION {
        0x100 => vk::SamplerReductionMode::MIN,
        0x180 => vk::SamplerReductionMode::MAX,
        _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
    };
    let linear = |bit| {
        if has(bit) {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let address = |word: u32| match word {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    };
    let float = |at: usize| f32::from_bits(words[at]);
    let is_comparison = filter & REDUCTION == COMPARES;
    let info = vk::SamplerCreateInfo::default()
        .min_filter(linear(0x10))
        .mag_filter(linear(0x04))
        .mipmap_mode(if has(0x01) {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        })
        .address_mode_u(address(words[1]))
        .address_mode_v(address(words[2]))
        .address_mode_w(address(words[3]))
        .mip_lod_bias(float(4))
        .anisotropy_enable(has(ANISOTROPIC))
        .max_anisotropy(words[5] as f32)
        .compare_enable(is_comparison)
        .compare_op(if is_comparison {
            compare(words[6])?
        } else {
            vk::CompareOp::NEVER
        })
        .border_color(named.unwrap_or_default())
        .min_lod(float(11))
        .max_lod(float(12));
    Ok(Sampler {
        info,
        border: (shows_border && named.is_none()).then_some(color),
        reduction,
    })
}

/// `D3D_PRIMITIVE_TOPOLOGY`, and the control points of a patch.
pub fn topology(d3d: u32) -> Option<(vk::PrimitiveTopology, u32)> {
    Some(match d3d {
        1 => (vk::PrimitiveTopology::POINT_LIST, 0),
        2 => (vk::PrimitiveTopology::LINE_LIST, 0),
        3 => (vk::PrimitiveTopology::LINE_STRIP, 0),
        4 => (vk::PrimitiveTopology::TRIANGLE_LIST, 0),
        5 => (vk::PrimitiveTopology::TRIANGLE_STRIP, 0),
        10 => (vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY, 0),
        11 => (vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY, 0),
        12 => (vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY, 0),
        13 => (vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY, 0),
        33..=64 => (vk::PrimitiveTopology::PATCH_LIST, d3d - 32),
        _ => return None,
    })
}
