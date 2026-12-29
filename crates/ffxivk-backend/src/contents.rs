//! What textures hold, as D3D11 lays it out: all parts in order and without padding. It only differs from what Vulkan
//! copies where D3D11 packs 24 bits of depth and 8 of stencil into one number.

use crate::resource::Texture;
use ash::vk;
use ffxivk_cmd_ir::shape::{Shape, mip};

/// Bytes of a texel of the depth part in copies.
const DEPTH_BYTES: u32 = 4;
/// The largest 24-bit number, which stands for a depth of 1.
const FARTHEST: f32 = 0xFF_FFFF as f32;

/// How to turn a depth of 32 bits into one of 24.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth24 {
    /// To the nearest, as D3D11 does it (3.2.3.6 in the specification).
    Rounded,
    /// Cuts the rest off, as DXVK does it when the depth has 32 bits.
    CutOff,
}

impl Depth24 {
    fn code(self, depth: [u8; 4]) -> u32 {
        let depth = f32::from_le_bytes(depth).clamp(0.0, 1.0);
        match self {
            Self::CutOff => (depth * FARTHEST) as u32,
            Self::Rounded => (f64::from(depth) * f64::from(FARTHEST)).round() as u32,
        }
    }
}

/// Packs depths and stencils, which are `texels` each and as the GPU copies them, into the numbers that D3D11 has.
pub(crate) fn pack(
    texels: usize,
    data: &[u8],
    depth: Depth24,
) -> impl Iterator<Item = [u8; 4]> + '_ {
    let (depths, stencils) = data.split_at(texels * DEPTH_BYTES as usize);
    let depths = depths.as_chunks().0.iter();
    depths
        .zip(stencils)
        .map(move |(texel, stencil)| (depth.code(*texel) | u32::from(*stencil) << 24).to_le_bytes())
}

impl Texture {
    /// Width, height and depth of each part, with its mip level and layer, and its bytes in D3D11.
    fn parts(&self) -> impl Iterator<Item = (vk::ImageSubresourceLayers, vk::Extent3D, u32)> {
        let Shape::Texture { size, mips, .. } = self.shape else {
            unreachable!("only textures become images");
        };
        (0..self.shape.parts()).map(move |part| {
            let level = part % mips;
            let [width, height, depth] = mip(size, level);
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: self.aspects(),
                mip_level: level,
                base_array_layer: part / mips,
                layer_count: 1,
            };
            let extent = vk::Extent3D {
                width,
                height,
                depth,
            };
            let bytes = self.shape.extent(part, None).iter().product::<usize>();
            (layers, extent, bytes as u32)
        })
    }

    /// Bytes of all parts in the form that [`Self::copies`] describes.
    pub fn copy_size(&self) -> u64 {
        self.parts()
            .map(|(_, extent, bytes)| {
                if self.is_packed() {
                    let texels = extent.width * extent.height;
                    u64::from(texels * DEPTH_BYTES + texels.next_multiple_of(4))
                } else {
                    u64::from(bytes.next_multiple_of(4))
                }
            })
            .sum()
    }

    /// The copies between the image and a buffer, from this offset on. Where D3D11 packs depth and stencil, the buffer has
    /// the depth of a part and then its stencil.
    pub fn copies(&self, mut offset: u64) -> Vec<vk::BufferImageCopy2<'static>> {
        let mut copies = Vec::new();
        let mut add = |aspect, layers: vk::ImageSubresourceLayers, extent, bytes: u32| {
            copies.push(
                vk::BufferImageCopy2::default()
                    .buffer_offset(offset)
                    .image_subresource(layers.aspect_mask(aspect))
                    .image_extent(extent),
            );
            offset += u64::from(bytes.next_multiple_of(4));
        };
        for (layers, extent, bytes) in self.parts() {
            if self.is_packed() {
                let texels = extent.width * extent.height;
                let depth = vk::ImageAspectFlags::DEPTH;
                add(depth, layers, extent, texels * DEPTH_BYTES);
                add(vk::ImageAspectFlags::STENCIL, layers, extent, texels);
            } else {
                add(self.aspects(), layers, extent, bytes);
            }
        }
        copies
    }

    /// The contents as D3D11 has them, in the form that [`Self::copies`] describes. Depth is divided and not multiplied
    /// with the reciprocal, which is too coarse: every third depth would then be closer to its neighbour.
    pub fn to_vulkan(&self, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.copy_size() as usize);
        let mut rest = data;
        for (_, _, bytes) in self.parts() {
            let (part, after) = rest.split_at(bytes as usize);
            rest = after;
            if self.is_packed() {
                let texels = || part.as_chunks().0.iter().map(|t| u32::from_le_bytes(*t));
                out.extend(
                    texels()
                        .flat_map(|texel| ((texel & 0xFF_FFFF) as f32 / FARTHEST).to_le_bytes()),
                );
                out.extend(texels().map(|texel| (texel >> 24) as u8));
            } else {
                out.extend_from_slice(part);
            }
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out
    }

    /// The reverse of [`Self::to_vulkan`].
    pub fn to_d3d11(&self, data: &[u8], depth: Depth24) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len());
        let mut rest = data;
        let mut take = |bytes: usize| {
            let (taken, after) = rest.split_at(bytes.next_multiple_of(4));
            rest = after;
            &taken[..bytes]
        };
        for (_, extent, bytes) in self.parts() {
            if self.is_packed() {
                let texels = (extent.width * extent.height) as usize;
                let data = take(texels * DEPTH_BYTES as usize + texels);
                out.extend(pack(texels, data, depth).flatten());
            } else {
                out.extend_from_slice(take(bytes as usize));
            }
        }
        out
    }

    /// Puts the depths of `held` into `data` where both are the same in 24 bits, or one step apart from rounding. Both are
    /// in the form that [`Self::copies`] describes. `depth` is how `data` came to its 24 bits.
    pub fn keep_depth(&self, data: &mut [u8], held: &[u8], depth: Depth24) {
        let mut start = 0;
        for (_, extent, _) in self.parts() {
            let texels = (extent.width * extent.height) as usize;
            let depths = start..start + texels * DEPTH_BYTES as usize;
            start = depths.end + texels.next_multiple_of(4);
            let (data, _) = data[depths.clone()].as_chunks_mut();
            let (held, _) = held[depths].as_chunks();
            for (new, held) in data.iter_mut().zip(held) {
                if Depth24::Rounded.code(*new).abs_diff(depth.code(*held)) <= 1 {
                    *new = *held;
                }
            }
        }
    }
}
