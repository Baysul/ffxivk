//! How large the data of buffers and textures is.

use crate::{ObjectKind, call::Region};

/// Width and height of a block of texels, and its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub size: u32,
    pub bytes: u32,
}

impl Block {
    /// `None` for formats that the game does not use.
    pub const fn of(format: u32) -> Option<Self> {
        let (size, bytes) = match format {
            1..=4 => (1, 16),
            5..=8 => (1, 12),
            9..=22 => (1, 8),
            23..=47 | 67 | 87..=93 => (1, 4),
            48..=59 | 85 | 86 | 115 => (1, 2),
            60..=65 => (1, 1),
            70..=72 | 79..=81 => (4, 8),
            73..=78 | 82..=84 | 94..=99 => (4, 16),
            _ => return None,
        };
        Some(Self { size, bytes })
    }

    /// Bytes in a row of `width` texels without padding.
    pub const fn row_bytes(self, width: u32) -> u32 {
        width.div_ceil(self.size) * self.bytes
    }

    /// Rows of blocks in `height` texels.
    pub const fn rows(self, height: u32) -> u32 {
        height.div_ceil(self.size)
    }
}

/// Width, height and depth of a mip level.
pub const fn mip(size: [u32; 3], level: u32) -> [u32; 3] {
    const fn half(size: u32, level: u32) -> u32 {
        let size = size >> level;
        if size == 0 { 1 } else { size }
    }
    [
        half(size[0], level),
        half(size[1], level),
        half(size[2], level),
    ]
}

/// How the data of a resource is divided into subresources, here called parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Buffer {
        bytes: u32,
    },
    Texture {
        size: [u32; 3],
        mips: u32,
        /// Faces of a cube count as layers.
        layers: u32,
        /// A `DXGI_FORMAT`.
        format: u32,
        block: Block,
    },
}

impl Shape {
    /// Reads the structure that `GetDesc` gives. `None` for what the format does not cover, such as multisampling.
    pub fn of(kind: ObjectKind, description: &[u8]) -> Option<Self> {
        let words: Vec<u32> = description
            .as_chunks()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let (size, mips, layers, format) = match (kind, &words[..]) {
            (ObjectKind::Buffer, [bytes, ..]) => return Some(Self::Buffer { bytes: *bytes }),
            (ObjectKind::Texture1D, [width, mips, layers, format, ..]) => {
                ([*width, 1, 1], *mips, *layers, *format)
            }
            (ObjectKind::Texture2D, [width, height, mips, layers, format, 1, ..]) => {
                ([*width, *height, 1], *mips, *layers, *format)
            }
            (ObjectKind::Texture3D, [width, height, depth, mips, format, ..]) => {
                ([*width, *height, *depth], *mips, 1, *format)
            }
            _ => return None,
        };
        Some(Self::Texture {
            size,
            mips,
            layers,
            format,
            block: Block::of(format)?,
        })
    }

    pub const fn parts(self) -> u32 {
        match self {
            Self::Buffer { .. } => 1,
            Self::Texture { mips, layers, .. } => mips * layers,
        }
    }

    /// Bytes in a row, rows and slices of a part, or of a region in it.
    pub fn extent(self, part: u32, region: Option<Region>) -> [usize; 3] {
        let across = |region: Region| {
            [0, 1, 2].map(|axis: usize| region[axis + 3].saturating_sub(region[axis]))
        };
        let [row, rows, slices] = match self {
            Self::Buffer { bytes } => [region.map_or(bytes, |region| across(region)[0]), 1, 1],
            Self::Texture {
                size, mips, block, ..
            } => {
                let [width, height, depth] = region.map_or(mip(size, part % mips), across);
                [block.row_bytes(width), block.rows(height), depth]
            }
        };
        [row as usize, rows as usize, slices as usize]
    }

    /// Bytes from the start of a part, or of a region in it, to the end of its last row.
    pub fn data_size(
        self,
        part: u32,
        region: Option<Region>,
        row_pitch: u32,
        depth_pitch: u32,
    ) -> usize {
        let [row, rows, slices] = self.extent(part, region);
        if row == 0 || rows == 0 || slices == 0 {
            return 0;
        }
        (slices - 1) * depth_pitch as usize + (rows - 1) * row_pitch as usize + row
    }

    /// A part without the padding between rows and slices.
    pub fn tight(self, part: u32, data: &[u8], row_pitch: u32, depth_pitch: u32) -> Vec<u8> {
        let [row, rows, slices] = self.extent(part, None);
        let mut out = Vec::with_capacity(row * rows * slices);
        for slice in 0..slices {
            for line in 0..rows {
                let from = slice * depth_pitch as usize + line * row_pitch as usize;
                out.extend_from_slice(&data[from..from + row]);
            }
        }
        out
    }

    /// Bytes of all parts without padding.
    pub fn bytes(self) -> u64 {
        (0..self.parts())
            .map(|part| self.extent(part, None).iter().product::<usize>() as u64)
            .sum()
    }
}
