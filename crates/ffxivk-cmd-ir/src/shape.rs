//! How large the data of buffers and textures is.

/// Left, top, front, right, bottom and back.
pub type Region = [u32; 6];

/// Whether nothing is in it, because an end is not after its start.
pub fn is_empty(region: &Region) -> bool {
    (0..3).any(|axis| region[axis] >= region[axis + 3])
}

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
        match size.checked_shr(level) {
            Some(0) | None => 1,
            Some(size) => size,
        }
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
    /// `D3D11_TEXTURE1D_DESC`, as 32-bit words. `None` for formats that the game does not use.
    pub fn texture_1d(words: &[u32]) -> Option<Self> {
        let [width, mips, layers, format, ..] = *words else {
            return None;
        };
        Self::texture([width, 1, 1], mips, layers, format)
    }

    /// `D3D11_TEXTURE2D_DESC`. `None` for multisampling, too.
    pub fn texture_2d(words: &[u32]) -> Option<Self> {
        let [width, height, mips, layers, format, 1, ..] = *words else {
            return None;
        };
        Self::texture([width, height, 1], mips, layers, format)
    }

    /// `D3D11_TEXTURE3D_DESC`
    pub fn texture_3d(words: &[u32]) -> Option<Self> {
        let [width, height, depth, mips, format, ..] = *words else {
            return None;
        };
        Self::texture([width, height, depth], mips, 1, format)
    }

    /// As for `CreateTexture2D`, zero `mips` are all down to a single texel. `None` when D3D11 would refuse the numbers.
    fn texture(size: [u32; 3], mips: u32, layers: u32, format: u32) -> Option<Self> {
        const LARGEST: u32 = 16384;
        const MOST_LAYERS: u32 = 2048;
        let all = size.into_iter().max()?.checked_ilog2()? + 1;
        let is_possible = size.iter().all(|size| (1..=LARGEST).contains(size))
            && (1..=MOST_LAYERS).contains(&layers)
            && mips <= all;
        is_possible.then_some(())?;
        Some(Self::Texture {
            size,
            mips: if mips == 0 { all } else { mips },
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

    /// Width, height and depth of a part in texels. `None` for buffers.
    pub const fn size_of(self, part: u32) -> Option<[u32; 3]> {
        match self {
            Self::Buffer { .. } => None,
            Self::Texture { size, mips, .. } => Some(mip(size, part % mips)),
        }
    }

    /// Whether there is such a part, and such a region in it, up to the end of the last blocks.
    pub fn has(self, part: u32, region: Option<Region>) -> bool {
        let (size, step) = match self {
            Self::Buffer { bytes } => ([bytes, 1, 1], 1),
            Self::Texture {
                size, mips, block, ..
            } => (mip(size, part % mips), block.size),
        };
        let ends = [
            size[0].next_multiple_of(step),
            size[1].next_multiple_of(step),
            size[2],
        ];
        part < self.parts()
            && region.is_none_or(|region| {
                !is_empty(&region) && (0..3).all(|axis| region[axis + 3] <= ends[axis])
            })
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

    /// How many texels are in a row with this pitch, and the byte in the first slice where the texel at `at` starts. `None`
    /// if it is not the first of its block.
    pub fn texels(self, row_pitch: u32, at: [u32; 2]) -> Option<(u32, u64)> {
        let Self::Texture { block, .. } = self else {
            return None;
        };
        if at.into_iter().any(|at| !at.is_multiple_of(block.size)) {
            return None;
        }
        let [column, line] = at.map(|at| u64::from(at / block.size));
        let start = line * u64::from(row_pitch) + column * u64::from(block.bytes);
        Some((row_pitch / block.bytes * block.size, start))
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
