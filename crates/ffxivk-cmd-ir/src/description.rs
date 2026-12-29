//! The D3D11 descriptions of the states that the engine packs into a few bits. Each is the structure of that name in
//! d3d11.h, as 32-bit words. Fields that have no effect get the value that D3D11 gives them, so that equal states have equal
//! descriptions.
//!
//! CONFIRMED for the installed build by the state objects of a recorded frame, except for [`reverse_depth_state`] and
//! [`reverse_rasterizer`], which are only read from the disassembly.

/// `D3D11_BLEND_DESC`
pub type Blend = [u32; 66];
/// `D3D11_DEPTH_STENCIL_DESC`. The two masks of a byte each share the word at [`STENCIL_MASKS`].
pub type DepthStencil = [u32; 13];
/// `D3D11_RASTERIZER_DESC`
pub type Rasterizer = [u32; 10];
/// `D3D11_SAMPLER_DESC`
pub type Sampler = [u32; 13];

pub const STENCIL_MASKS: usize = 4;

const TARGETS: usize = 8;

const fn bits(value: u32, first: u32, count: u32) -> u32 {
    value >> first & ((1 << count) - 1)
}

/// `D3D11_RENDER_TARGET_BLEND_DESC`
const fn target_blend(packed: u32) -> [u32; 8] {
    // Red, green and blue, then alpha.
    let channels = bits(packed, 24, 3) | bits(packed, 23, 1) << 3;
    if bits(packed, 0, 1) == 0 {
        // One, zero and add.
        return [0, 2, 1, 1, 2, 1, 1, channels];
    }
    [
        bits(packed, 0, 1),
        bits(packed, 4, 4) + 1,
        bits(packed, 8, 4) + 1,
        bits(packed, 1, 3) + 1,
        bits(packed, 15, 4) + 1,
        bits(packed, 19, 4) + 1,
        bits(packed, 12, 3) + 1,
        channels,
    ]
}

/// The blend states of the first five targets. Without `independent`, the first is for all of them.
pub fn blend(packed: &[u32; 5], independent: bool) -> Blend {
    let mut words = [0; 66];
    words[1] = u32::from(independent);
    let (targets, _) = words[2..].as_chunks_mut::<8>();
    for (index, target) in targets.iter_mut().enumerate().take(TARGETS) {
        // The engine does not write to more than five.
        let packed = packed.get(if independent { index } else { 0 });
        *target = target_blend(packed.copied().unwrap_or(0));
    }
    words
}

/// `depth` is in the bits of [`DrawState::DEPTH_MASK`](crate::state::DrawState::DEPTH_MASK) and `stencil` in those of
/// [`DrawState::STENCIL_MASK`](crate::state::DrawState::STENCIL_MASK). The stencil reference is separate.
pub const fn depth_stencil(depth: u32, stencil: u64) -> (DepthStencil, u32) {
    let (low, high) = (stencil as u32, (stencil >> 32) as u32);
    // In the order of the structure: what to do on failure, on depth failure and on success, and the comparison.
    let front = [
        bits(low, 29, 3) + 1,
        bits(high, 2, 3) + 1,
        bits(high, 5, 3) + 1,
        bits(low, 26, 3) + 1,
    ];
    let back = if bits(high, 1, 1) != 0 {
        [
            bits(low, 16, 3) + 1,
            bits(low, 19, 3) + 1,
            bits(low, 22, 3) + 1,
            bits(low, 13, 3) + 1,
        ]
    } else {
        front
    };
    let [writes, compare] = if bits(depth, 0, 1) == 0 {
        [1, 2]
    } else {
        [bits(depth, 1, 1), bits(depth, 2, 3) + 1]
    };
    // Keeps everything, always.
    const NO_STENCIL: [u32; 4] = [1, 1, 1, 8];
    let has_stencil = bits(low, 25, 1) != 0;
    let (masks, front, back) = if has_stencil {
        (bits(high, 16, 16), front, back)
    } else {
        (0xFFFF, NO_STENCIL, NO_STENCIL)
    };
    let description = [
        bits(depth, 0, 1),
        writes,
        compare,
        has_stencil as u32,
        masks,
        front[0],
        front[1],
        front[2],
        front[3],
        back[0],
        back[1],
        back[2],
        back[3],
    ];
    (description, bits(high, 8, 8))
}

/// The depth state that the engine uses instead when the depth target is a [`REVERSED_DEPTH`] texture: "less" and
/// "greater" trade places.
pub const fn reverse_depth_state(depth: u32) -> u32 {
    /// Whether "less" is part of the comparison, and whether "greater" is.
    const LESS: u32 = 0x04;
    const GREATER: u32 = 0x10;
    const BOTH: u32 = LESS | GREATER;
    match depth & BOTH {
        LESS => depth + 0x0C,
        GREATER => depth - 0x0C,
        _ => depth,
    }
}

/// The engine's format of depth textures for which it reverses depth: 32-bit floats.
pub const REVERSED_DEPTH: u32 = 0x8250;

pub fn rasterizer(packed: u32) -> Rasterizer {
    /// How the engine writes down the slope and the constant bias.
    const SLOPE_STEPS: f32 = 32.0;
    const BIAS_STEPS: f32 = 65536.0;
    let cull = if bits(packed, 2, 1) == 0 {
        1
    } else {
        3 - bits(packed, 3, 1)
    };
    let bias = half(bits(packed, 5, 16) as u16) * BIAS_STEPS;
    // Ten bits with a sign.
    let slope = ((packed << 1) as i32 >> 22) as f32 / SLOPE_STEPS;
    [
        bits(packed, 0, 2),
        cull,
        1,
        truncate(bias) as u32,
        BIAS_CLAMP.to_bits(),
        slope.to_bits(),
        1,
        bits(packed, 4, 1),
        0,
        0,
    ]
}

/// Cuts off what is behind the point, as the engine's instruction does: what does not fit becomes the least number.
fn truncate(value: f32) -> i32 {
    /// 2^31
    const LIMIT: f32 = 2_147_483_648.0;
    if (-LIMIT..LIMIT).contains(&value) {
        value as i32
    } else {
        i32::MIN
    }
}

/// The largest depth bias that the engine allows.
const BIAS_CLAMP: f32 = 100.0;

/// The rasterizer state that goes with [`reverse_depth_state`]: both parts of the depth bias change their sign.
pub const fn reverse_rasterizer(packed: u32) -> u32 {
    const BIAS_SIGN: u32 = 0x0010_0000;
    const SLOPE: u32 = 0x7FE0_0000;
    const SLOPE_STEP: u32 = 0x0020_0000;
    let packed = packed ^ BIAS_SIGN;
    packed & !SLOPE | (!packed).wrapping_add(SLOPE_STEP) & SLOPE
}

pub fn sampler(packed: u32) -> Sampler {
    const ANISOTROPIC: u32 = 0x55;
    const COMPARES: u32 = 0x80;
    const MOST_ANISOTROPY: [u32; 8] = [1, 2, 4, 6, 8, 10, 12, 16];
    const BIAS_STEPS: f32 = 32.0;
    let compare = bits(packed, 28, 4);
    let filter = if bits(packed, 6, 4) == 0xF {
        ANISOTROPIC
    } else {
        let [min, mip, mag] = [6, 8, 9].map(|bit| bits(packed, bit, 1));
        min << 4 | mag << 2 | mip | if compare == 0 { 0 } else { COMPARES }
    };
    // Ten bits with a sign.
    let bias = ((packed << 12) as i32 >> 22) as f32 / BIAS_STEPS;
    let least = bits(packed, 20, 4) as f32;
    // Without a mip filter, only one level is used.
    let most = if bits(packed, 7, 2) == 0 {
        least
    } else {
        f32::MAX
    };
    [
        filter,
        bits(packed, 0, 2) + 1,
        bits(packed, 2, 2) + 1,
        bits(packed, 4, 2) + 1,
        bias.to_bits(),
        if filter == ANISOTROPIC {
            MOST_ANISOTROPY[bits(packed, 24, 3) as usize]
        } else {
            0
        },
        if filter & COMPARES != 0 {
            compare + 1
        } else {
            1
        },
        0,
        0,
        0,
        0,
        least.to_bits(),
        most.to_bits(),
    ]
}

/// The value of a 16-bit float. The engine turns numbers below 2^-14 into a fraction, too.
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, mantissa) = (i32::from(bits >> 10 & 0x1F), f32::from(bits & 0x3FF));
    sign * match exponent {
        0 => mantissa * power(-24),
        0x1F if mantissa == 0.0 => f32::INFINITY,
        0x1F => f32::NAN,
        _ => (mantissa / 1024.0 + 1.0) * power(exponent - 15),
    }
}

/// 2 to the power of something from -126 to 127. This runs for each draw, where `powi` takes too long.
const fn power(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}
