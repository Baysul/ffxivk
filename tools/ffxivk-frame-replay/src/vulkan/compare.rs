//! Says how far apart two contents of a resource are.

use ffxivk_frame::format::Shape;
use half::f16;
use std::fmt;

/// The numbers of a texel, and whether they are floating point.
fn decode(dxgi: u32, texel: &[u8]) -> Option<[f32; 4]> {
    let u16_at = |at: usize| u16::from_le_bytes([texel[at * 2], texel[at * 2 + 1]]);
    let half = |at| f16::from_bits(u16_at(at)).to_f32();
    let byte = |at: usize| f32::from(texel[at]) / 255.0;
    let word = || u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
    /// A float without a sign, with 5 bits of exponent and `mantissa` bits after it.
    fn small_float(bits: u32, mantissa: u32) -> f32 {
        f16::from_bits((bits << (10 - mantissa)) as u16).to_f32()
    }
    Some(match dxgi {
        10 => [half(0), half(1), half(2), half(3)],
        26 => [
            small_float(word() & 0x7FF, 6),
            small_float(word() >> 11 & 0x7FF, 6),
            small_float(word() >> 22, 5),
            0.0,
        ],
        28 | 87 | 88 => [byte(0), byte(1), byte(2), byte(3)],
        34 => [half(0), half(1), 0.0, 0.0],
        41 => [f32::from_bits(word()), 0.0, 0.0, 0.0],
        44 => [
            (word() & 0xFF_FFFF) as f32 / 0xFF_FFFF as f32,
            (word() >> 24) as f32,
            0.0,
            0.0,
        ],
        53 | 56 => [f32::from(u16_at(0)) / 65535.0, 0.0, 0.0, 0.0],
        54 => [half(0), 0.0, 0.0, 0.0],
        61 | 65 => [byte(0), 0.0, 0.0, 0.0],
        62 => [f32::from(texel[0]), 0.0, 0.0, 0.0],
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Difference {
    pub texels: usize,
    pub different: usize,
    /// The largest difference in any channel, for textures.
    pub largest: f32,
    /// How many texels differ by more than [`CLOSE`] of their brightest channel.
    pub far: usize,
    /// Where the texel with the largest difference is.
    pub at: [usize; 2],
}

/// Differences from rounding alone stay below this part of a value.
const CLOSE: f32 = 1.0 / 128.0;
/// The same for values near zero.
const CLOSE_TO_ZERO: f32 = 1.0 / 1024.0;

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} of {} differ, {} by more than rounding, most at {:?} by {}",
            self.different, self.texels, self.far, self.at, self.largest
        )
    }
}

/// `None` when they are the same.
pub fn compare(shape: Shape, expected: &[u8], found: &[u8]) -> Option<Difference> {
    if expected == found {
        return None;
    }
    let (unit, dxgi, width) = match shape {
        Shape::Buffer { .. } => (4, 0, usize::MAX),
        Shape::Texture {
            block,
            format,
            size,
            ..
        } => (block.bytes as usize, format, size[0] as usize),
    };
    let mut difference = Difference::default();
    for (index, (a, b)) in expected
        .chunks_exact(unit)
        .zip(found.chunks_exact(unit))
        .enumerate()
    {
        difference.texels += 1;
        if a == b {
            continue;
        }
        difference.different += 1;
        let (Some(a), Some(b)) = (decode(dxgi, a), decode(dxgi, b)) else {
            continue;
        };
        let apart = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, |most, apart| {
                if apart.is_nan() {
                    f32::INFINITY
                } else {
                    most.max(apart)
                }
            });
        let brightest = a.iter().fold(0.0_f32, |most, value| most.max(value.abs()));
        if apart > (brightest * CLOSE).max(CLOSE_TO_ZERO) {
            difference.far += 1;
        }
        if apart > difference.largest {
            difference.largest = apart;
            difference.at = [index % width, index / width];
        }
    }
    Some(difference)
}
