//! D3D11's descriptions of state objects, turned into Vulkan's. A description is read as 32-bit words, in the order of
//! the structure in d3d11.h. What the replay does not do is an error, so that it cannot go unnoticed.

use crate::Result;
use ash::vk;

/// Whether a `D3D11_BLEND_DESC` turns alpha into coverage. That also changes draws without a colour target.
pub fn covers_by_alpha(blend: Option<&[u32]>) -> bool {
    blend.is_some_and(|words| words[0] != 0)
}

/// `D3D11_BLEND_DESC`, or null.
pub fn blend(
    words: Option<&[u32]>,
    target: usize,
) -> Result<vk::PipelineColorBlendAttachmentState> {
    const TARGET: usize = 8;
    let Some(words) = words else {
        return Ok(vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA));
    };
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
        src_color_blend_factor: factor(source)?,
        dst_color_blend_factor: factor(destination)?,
        color_blend_op: vk::BlendOp::from_raw(operation as i32 - 1),
        src_alpha_blend_factor: factor(source_alpha)?,
        dst_alpha_blend_factor: factor(destination_alpha)?,
        alpha_blend_op: vk::BlendOp::from_raw(operation_alpha as i32 - 1),
        // The last byte is followed by padding.
        color_write_mask: vk::ColorComponentFlags::from_raw(mask & 0xF),
    })
}

/// `D3D11_BLEND`, without the constant factors.
fn factor(d3d: u32) -> Result<vk::BlendFactor> {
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
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => return Err(format!("blend factor {d3d}").into()),
    })
}

/// `D3D11_COMPARISON_FUNC` counts from 1, and Vulkan from 0. The order is the same.
const fn compare(d3d: u32) -> vk::CompareOp {
    vk::CompareOp::from_raw(d3d as i32 - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
}

impl StencilFace {
    fn new(words: &[u32]) -> Self {
        // `D3D11_STENCIL_OP` counts from 1, and is in the same order, too.
        let operation = |word: u32| vk::StencilOp::from_raw(word as i32 - 1);
        Self {
            fail: operation(words[0]),
            depth_fail: operation(words[1]),
            pass: operation(words[2]),
            compare: compare(words[3]),
        }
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
    /// `raster` is a `D3D11_RASTERIZER_DESC` and `depth` a `D3D11_DEPTH_STENCIL_DESC`, or null. `target` is the DXGI
    /// format of the depth target, if there is one.
    pub fn new(
        raster: Option<&[u32]>,
        depth: Option<&[u32]>,
        reference: u32,
        target: Option<u32>,
    ) -> Result<Self> {
        /// Solid, culls the back, front faces are clockwise, clips.
        const RASTER: [u32; 10] = [3, 3, 0, 0, 0, 0, 1, 0, 0, 0];
        /// Tests with "less" and writes, no stencil.
        const DEPTH: [u32; 13] = [1, 1, 2, 0, 0xFFFF, 1, 1, 1, 8, 1, 1, 1, 8];
        const D24_S8: u32 = 45;
        const D16: u32 = 55;
        const SOLID: u32 = 3;
        let raster = raster.unwrap_or(&RASTER);
        let depth = depth.unwrap_or(&DEPTH);
        if raster[0] != SOLID {
            return Err("wireframe".into());
        }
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
            depth_compare: compare(depth[2]),
            stencil: (depth[3] != 0 && target == Some(D24_S8))
                .then(|| [StencilFace::new(&depth[5..]), StencilFace::new(&depth[9..])]),
            stencil_read: depth[4] & 0xFF,
            stencil_write: depth[4] >> 8 & 0xFF,
            stencil_reference: reference,
        })
    }

    pub fn has_bias(&self) -> bool {
        self.bias[0] != 0 || f32::from_bits(self.bias[1]) != 0.0
    }
}

/// Whether a `D3D11_RASTERIZER_DESC` clips at the near and far planes.
pub fn clips(raster: Option<&[u32]>) -> bool {
    raster.is_none_or(|words| words[6] != 0)
}

/// Whether a `D3D11_RASTERIZER_DESC` uses the scissor rectangle.
pub fn scissors(raster: Option<&[u32]>) -> bool {
    raster.is_some_and(|words| words[7] != 0)
}

/// What D3D11 uses for an empty slot: linear, clamps, every mip level.
pub const SAMPLER: [u32; 13] = [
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

/// `D3D11_SAMPLER_DESC`
pub fn sampler(words: &[u32]) -> Result<vk::SamplerCreateInfo<'static>> {
    const BORDER: u32 = 4;
    let filter = words[0];
    let has = |bit: u32| filter & bit != 0;
    if has(0x100) {
        return Err("a filter that takes the least or the greatest".into());
    }
    if words[1..4].contains(&BORDER) && words[7..11].iter().any(|part| f32::from_bits(*part) != 0.0)
    {
        return Err("a border colour".into());
    }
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
    let is_comparison = has(0x80);
    Ok(vk::SamplerCreateInfo::default()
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
        .anisotropy_enable(has(0x40))
        .max_anisotropy(words[5] as f32)
        .compare_enable(is_comparison)
        .compare_op(if is_comparison {
            compare(words[6])
        } else {
            vk::CompareOp::NEVER
        })
        .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
        .min_lod(float(11))
        // The least level wins if it is above the highest one.
        .max_lod(float(12).max(float(11)).min(vk::LOD_CLAMP_NONE)))
}

/// `D3D_PRIMITIVE_TOPOLOGY`, and the control points of a patch.
pub fn topology(d3d: u32) -> Option<(vk::PrimitiveTopology, u32)> {
    Some(match d3d {
        1 => (vk::PrimitiveTopology::POINT_LIST, 0),
        2 => (vk::PrimitiveTopology::LINE_LIST, 0),
        3 => (vk::PrimitiveTopology::LINE_STRIP, 0),
        4 => (vk::PrimitiveTopology::TRIANGLE_LIST, 0),
        5 => (vk::PrimitiveTopology::TRIANGLE_STRIP, 0),
        33..=64 => (vk::PrimitiveTopology::PATCH_LIST, d3d - 32),
        _ => return None,
    })
}
