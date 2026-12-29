//! D3D11's resources and views, on the Vulkan device. [`Device`] makes them.

use crate::{
    Device, Result,
    contents::{Depth24, pack},
    device::{Garbage, Home, ImageSpec, Lodging, lock},
    sync::Uses,
    turn::{Held, Turn},
};
use ash::vk::{self, Handle as _};
use ffxivk_cmd_ir::shape::{Shape, mip};
use ffxivk_gpu::{
    format,
    memory::Slice,
    pool::{BufferPiece, Image},
};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicI8, AtomicU32, AtomicU64, Ordering},
    },
};

/// Checks whether the first four `[x, y, u, v]` vertices form a triangle strip covering `[0, 1] x [0, 1]` with identical
/// position and texture coordinates. Returns `-1` for counter-clockwise, `1` for clockwise (in top-down screen space), or
/// `0` otherwise.
pub(crate) fn unit_quad_winding(data: &[u8]) -> i8 {
    let Some(bytes) = data.get(..64) else {
        return 0;
    };
    let (chunks, _) = bytes.as_chunks::<16>();
    let mut v = [[0.0_f32; 2]; 4];
    for (slot, chunk) in v.iter_mut().zip(chunks) {
        let f = |at: usize| f32::from_le_bytes(chunk[at..at + 4].try_into().unwrap());
        let [x, y, u, t] = [f(0), f(4), f(8), f(12)];
        if x != u || y != t || !matches!(x, 0.0 | 1.0) || !matches!(y, 0.0 | 1.0) {
            return 0;
        }
        *slot = [x, y];
    }
    let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let a = cross(v[0], v[1], v[2]);
    let b = cross(v[2], v[1], v[3]);
    if a == 1.0 && b == 1.0 {
        1
    } else if a == -1.0 && b == -1.0 {
        -1
    } else {
        0
    }
}

/// `ID3D11Buffer`. What every draw with it reads comes first and shares a cache line, because most of the time of a draw goes
/// into waiting for memory.
#[repr(C, align(64))]
pub struct Buffer {
    /// Whether the GPU writes to it, so that it has to stay where it is, and draws that read it have to wait. It is so from
    /// the start if shaders can write to it, and otherwise from the first copy to it on.
    pub(crate) is_written: Held<bool>,
    /// The descriptor that shows all of it as constants.
    pub(crate) constants: Held<Option<Shown>>,
    /// The slice of `place`.
    pub(crate) slice: Held<Slice>,
    pub(crate) device: &'static Device,
    pub(crate) home: Home,
    pub size: u32,
    /// Bytes of an element, for structured buffers.
    pub(crate) stride: u32,
    /// Whether shaders can write to it.
    pub(crate) is_unordered: bool,
    /// Whether only the CPU uses it, and copies (`D3D11_USAGE_STAGING`). It stays where it is, too.
    pub is_staging: bool,
    /// The last frame in which the GPU uses it, if it is a staging buffer. The CPU has to wait for that.
    pub used: Held<u64>,
    /// Where its contents are now. They get a new place each time the CPU replaces them, because the GPU can still be
    /// reading the old ones.
    pub(crate) place: Held<Option<BufferPiece>>,
    /// Earlier places with the last frame that can use them, the oldest first. Buffers that change in each frame go around in
    /// them.
    pub(crate) spent: Held<VecDeque<(u64, BufferPiece)>>,
    /// How many places it had that can be somebody else's by now.
    pub(crate) left: Held<u32>,
    /// What `constants` was in the other places.
    pub(crate) former: Held<Former>,
    pub(crate) uses: Held<Uses>,
    /// Non-zero if this immutable buffer starts with a `[0, 1] x [0, 1]` quad strip (`[x, y, u, v]`): `-1` CCW, `1` CW.
    pub(crate) unit_quad: AtomicI8,
}

/// The descriptor of a part of a buffer.
#[derive(Clone, Copy)]
pub struct Shown {
    /// Where the buffer was when this was written.
    address: vk::DeviceAddress,
    number: u32,
}

/// The descriptors for the other places that a buffer goes around in. It gets new contents in every frame, and mostly gets back
/// to a place that it had, so this saves writing a new descriptor each time.
#[derive(Default)]
pub(crate) struct Former {
    shown: Vec<Shown>,
    /// [`Buffer::left`] when these were in use. All of the places are still the buffer's if it is the same now.
    left: u32,
}

impl Former {
    /// The descriptor for `range`, which is a part of a buffer that is at `address` now. It takes the place of `last`, which is
    /// for another address.
    fn swap(
        &mut self,
        device: &Device,
        last: &mut Option<Shown>,
        left: u32,
        address: vk::DeviceAddress,
        (range, kind): (vk::DeviceAddressRangeEXT, vk::DescriptorType),
    ) -> Result<u32> {
        if self.left != left {
            self.left = left;
            self.shown.extend(last.take());
            device.discard(self.garbage());
        }
        let known = self.shown.iter().position(|shown| shown.address == address);
        let new = match known {
            Some(at) => self.shown.swap_remove(at),
            None => Shown {
                address,
                // SAFETY: the range is a part of the buffer, whose memory allows every use. It stays until the GPU is done with
                // every frame that this descriptor is used in, because that is only while the buffer is there.
                number: unsafe { device.heaps.buffer(range, kind) }?,
            },
        };
        self.shown.extend(last.replace(new));
        Ok(new.number)
    }

    fn garbage(&mut self) -> impl Iterator<Item = Garbage> {
        self.shown
            .drain(..)
            .map(|shown| Garbage::Descriptor(shown.number))
    }
}

impl Buffer {
    pub fn slice(&self, turn: &Turn) -> Slice {
        *self.slice.get(turn)
    }

    /// Non-zero if this buffer still holds its initial `[0, 1] x [0, 1]` quad strip (`-1` CCW, `1` CW in screen space).
    pub fn unit_quad(&self) -> i8 {
        self.unit_quad.load(Ordering::Relaxed)
    }

    /// Gives it a new place, for new contents. What was recorded before still sees the old ones.
    pub fn renew(&self, turn: &mut Turn) -> Result<Slice> {
        if self.is_unordered || self.is_staging {
            return Err("new contents for a buffer that has to stay where it is".into());
        }
        self.unit_quad.store(0, Ordering::Relaxed);
        /// Enough for one change in each of the frames that the GPU can be working on.
        const MOST: usize = 4;
        let spent = self.spent.get_mut(turn);
        let used = spent.pop_front_if(|(frame, _)| self.device.is_finished(*frame));
        let piece = match used {
            Some((_, piece)) => piece,
            None => self.device.pool(self.home).take(u64::from(self.size))?,
        };
        let slice = piece.slice;
        *self.slice.get_mut(turn) = slice;
        let old = self.place.get_mut(turn).replace(piece);
        // If there was a copy to it, that went to the old place.
        *self.is_written.get_mut(turn) = false;
        if let Some(old) = old {
            let spent = self.spent.get_mut(turn);
            if self.home.changes() && spent.len() < MOST {
                spent.push_back((self.device.current(), old));
            } else {
                self.device.discard([Garbage::Buffer(self.home, old)]);
                let left = self.left.get_mut(turn);
                *left = left.wrapping_add(1);
            }
        }
        Ok(slice)
    }

    /// Replaces the contents.
    pub fn replace(&self, turn: &mut Turn, data: &[u8]) -> Result<()> {
        if data.len() != self.size as usize {
            return Err(format!("{} bytes for a buffer of {}", data.len(), self.size).into());
        }
        // SAFETY: the place is new.
        unsafe { self.renew(turn)?.write(data) };
        if self.home == Home::Lasting && !self.is_unordered {
            self.unit_quad
                .store(unit_quad_winding(data), Ordering::Relaxed);
        }
        Ok(())
    }

    /// Replaces a part of the contents. The rest comes from where they were, which is slow.
    pub(crate) fn replace_part(&self, turn: &mut Turn, start: u32, data: &[u8]) -> Result<()> {
        let old = self.slice(turn);
        let new = self.renew(turn)?;
        // SAFETY: the GPU never wrote to the old place, which stays until the GPU is done with this frame. The new one is
        // new, distinct, and of the same size.
        unsafe {
            new.copy_from(old);
            new.after(start.into()).write(data);
        }
        Ok(())
    }

    /// From now on, the GPU writes to it. Nobody noted who has been reading it so far, so it moves to a new place.
    pub(crate) fn let_gpu_write(&self, turn: &mut Turn, keeps_contents: bool) -> Result<()> {
        self.unit_quad.store(0, Ordering::Relaxed);
        if *self.is_written.get(turn) || self.is_staging {
            return Ok(());
        }
        if keeps_contents {
            self.replace_part(turn, 0, &[])?;
        } else {
            self.renew(turn)?;
        }
        *self.is_written.get_mut(turn) = true;
        Ok(())
    }

    /// The number of the descriptor that shows it as constants.
    pub(crate) fn constants(&self, turn: &mut Turn) -> Result<u32> {
        let slice = self.slice(turn);
        let mut last = *self.constants.get(turn);
        if let Some(shown) = last.filter(|shown| shown.address == slice.address) {
            return Ok(shown.number);
        }
        let whole = vk::DeviceAddressRangeEXT {
            address: slice.address,
            size: slice.size,
        };
        let left = *self.left.get(turn);
        let number = self.former.get_mut(turn).swap(
            self.device,
            &mut last,
            left,
            slice.address,
            (whole, vk::DescriptorType::UNIFORM_BUFFER),
        );
        *self.constants.get_mut(turn) = last;
        number
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let shown = std::mem::take(&mut self.constants).into_inner();
        let place = std::mem::take(&mut self.place).into_inner();
        self.device
            .discard(shown.map(|shown| Garbage::Descriptor(shown.number)));
        self.device.discard(self.former.alone().garbage());
        let spent = std::mem::take(&mut self.spent).into_inner();
        let pieces = place
            .into_iter()
            .chain(spent.into_iter().map(|(_, piece)| piece));
        self.device
            .discard(pieces.map(|piece| Garbage::Buffer(self.home, piece)));
    }
}

/// A texture that only the CPU uses, and copies (`D3D11_USAGE_STAGING`).
pub struct Staging {
    pub(crate) device: &'static Device,
    pub shape: Shape,
    pub parts: Vec<Part>,
    pub slice: Slice,
    /// `None` when it is about to go.
    pub(crate) piece: Option<BufferPiece>,
    pub(crate) uses: Held<Uses>,
    /// The last frame in which the GPU uses it. The CPU has to wait for that.
    pub used: Held<u64>,
    /// Where the GPU copies 24-bit depth to, whose two parts D3D11 packs into one number.
    pub(crate) unpacked: Option<BufferPiece>,
    /// Whether there is something new.
    pub(crate) is_unpacked: Held<bool>,
}

/// Where a part of a [`Staging`] texture is.
#[derive(Debug, Clone, Copy)]
pub struct Part {
    pub offset: u64,
    pub row_pitch: u32,
    pub depth_pitch: u32,
}

/// Enough for every format.
const PART_ALIGNMENT: u64 = 16;

impl Staging {
    /// Finishes what the GPU copied, if it was depth. The GPU has to be done with it.
    pub fn pack(&self, turn: &mut Turn) {
        if !std::mem::take(self.is_unpacked.get_mut(turn)) {
            return;
        }
        if let Some(unpacked) = &self.unpacked {
            // There is only one part, whose rows have no padding. The slice can be longer.
            let texels = self.parts[0].depth_pitch as usize / 4;
            // SAFETY: the GPU is done with both, and both have room for that many texels.
            unsafe {
                let to = std::slice::from_raw_parts_mut(self.slice.mapped, texels * 4);
                let packed = pack(texels, unpacked.slice.read(), Depth24::Rounded);
                for (to, packed) in to.as_chunks_mut().0.iter_mut().zip(packed) {
                    *to = packed;
                }
            }
        }
    }

    /// All parts one after the other, and their bytes together.
    pub(crate) fn lay_out(shape: Shape) -> Result<(Vec<Part>, u64)> {
        let mut size = 0_u64;
        let parts = (0..shape.parts()).map(|part| {
            let [row, rows, slices] = shape.extent(part, None);
            let offset = size;
            let bytes = (row * rows * slices) as u64;
            size = (offset + bytes).next_multiple_of(PART_ALIGNMENT);
            Ok(Part {
                offset,
                row_pitch: row.try_into()?,
                depth_pitch: (row * rows).try_into()?,
            })
        });
        let parts = parts.collect::<Result<_>>()?;
        Ok((parts, size))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let pieces = [self.piece.take(), self.unpacked.take()].into_iter();
        let garbage = |piece| Garbage::Buffer(Home::LastingCached, piece);
        self.device.discard(pieces.flatten().map(garbage));
    }
}

/// `ID3D11Texture1D`, `ID3D11Texture2D` or `ID3D11Texture3D`. What every draw with it reads comes first, as for [`Buffer`].
#[repr(C, align(64))]
pub struct Texture {
    /// Counts how often it [moved](crate::residency) to another image. Descriptors from before show the old one.
    pub(crate) generation: AtomicU32,
    pub(crate) uses: Held<Uses>,
    pub(crate) device: &'static Device,
    /// `None` when it is about to go. This and the two above it change together, in the holder's turn. Whoever has no turn needs
    /// the lock to read them.
    pub(crate) held: Mutex<Option<(Lodging, Image)>>,
    /// A `vk::Image`.
    pub(crate) image: AtomicU64,
    pub(crate) spec: ImageSpec,
    pub shape: Shape,
    pub(crate) format: vk::Format,
    /// Other formats that views can have, if D3D11 left the format open.
    pub(crate) family: &'static [vk::Format],
    pub(crate) kind: vk::ImageType,
    /// Whether each six layers can be a cube.
    pub(crate) has_cubes: bool,
    /// Whether the game draws depth to it.
    pub(crate) is_depth: bool,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) rounds: Rounding,
}

/// Where the image of a texture is.
pub(crate) struct Place {
    pub lodging: Lodging,
    pub size: u64,
    pub needs: vk::MemoryRequirements,
    /// Whether nothing else is in its block of memory.
    pub is_alone: bool,
    /// Whether that block is to be given back.
    pub is_closing: bool,
}

/// What a texture has for [rounded copies](ffxivk_gpu::depth_copy) of 24-bit depth.
pub(crate) enum Rounding {
    /// It does not hold 24-bit depth, or in more than one part.
    Nothing,
    /// The descriptors of the depth and the stencil part, for copies from it.
    From([u32; 2]),
    /// The same, and a view for copies to it: the game cannot draw to it, so nothing can be tested against it.
    To([u32; 2], vk::ImageView),
}

impl Texture {
    /// It can be another one in the next frame.
    pub fn image(&self) -> vk::Image {
        vk::Image::from_raw(self.image.load(Ordering::Relaxed))
    }

    /// `can_close` is whether any block of memory can be one that is to be given back.
    pub(crate) fn place(&self, can_close: bool) -> Option<Place> {
        let held = lock(&self.held);
        let (lodging, image) = held.as_ref()?;
        Some(Place {
            lodging: *lodging,
            size: image.size(),
            needs: image.needs(),
            is_alone: image.is_alone(),
            is_closing: can_close
                && *lodging == Lodging::Local
                && self.device.images(*lodging).is_closing(image),
        })
    }

    /// Puts another image with the same contents in the place of the one that it has, and returns that. This is only for the
    /// holder of the turn.
    pub(crate) fn replace_image(&self, lodging: Lodging, image: Image) -> Option<(Lodging, Image)> {
        let mut held = lock(&self.held);
        self.image.store(image.image.as_raw(), Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Relaxed);
        held.replace((lodging, image))
    }

    pub const fn format(&self) -> vk::Format {
        self.format
    }

    /// Whether a view can have this format and this use. Without this check, the driver would make one that is wrong.
    pub(crate) fn can_be_seen_as(&self, format: vk::Format, usage: vk::ImageUsageFlags) -> bool {
        (format == self.format || self.family.contains(&format))
            && self.usage.contains(usage)
            && self.device.allows(format, usage)
    }

    /// The size of a texture that is flat and has nothing but one picture.
    pub fn flat_size(&self) -> Option<[u32; 2]> {
        match self.shape {
            Shape::Texture {
                size: [width, height, 1],
                mips: 1,
                layers: 1,
                ..
            } if self.kind == vk::ImageType::TYPE_2D => Some([width, height]),
            _ => None,
        }
    }

    /// Whether somebody else's compute shaders can read it, or write to it, as a flat image.
    pub fn is_for_compute(&self, writes: bool) -> bool {
        let usage = if writes {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::SAMPLED
        };
        self.kind == vk::ImageType::TYPE_2D && self.can_be_seen_as(self.format, usage)
    }

    /// Whether D3D11 packs depth and stencil into one number of 32 bits, unlike Vulkan.
    pub fn is_packed(&self) -> bool {
        self.format == format::DEPTH_STENCIL
    }

    pub fn aspects(&self) -> vk::ImageAspectFlags {
        if self.is_packed() {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        } else if self.is_depth {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        }
    }
}

/// Which mip levels and layers of a texture a view shows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shows {
    pub level: u32,
    pub levels: u32,
    pub layer: u32,
    pub layers: u32,
}

impl Shows {
    /// All that are left, in D3D11.
    pub const REST: u32 = u32::MAX;

    /// Whether both show some part. They have no [`Self::REST`] in them.
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.level < other.level + other.levels
            && other.level < self.level + self.levels
            && self.layer < other.layer + other.layers
            && other.layer < self.layer + self.layers
    }

    /// The numbers of one mip level, and of one layer.
    pub const fn part(level: u32, layer: u32) -> Self {
        Self {
            level,
            levels: 1,
            layer,
            layers: 1,
        }
    }
}

impl Texture {
    /// With numbers in the place of [`Shows::REST`]. The slices of a mip level count as layers of a texture with depth, if
    /// `counts_slices`. An error if the texture does not have all of it.
    pub(crate) fn shown(&self, shows: Shows, counts_slices: bool) -> Result<Shows> {
        let Shape::Texture {
            size, mips, layers, ..
        } = self.shape
        else {
            return Err("not a texture".into());
        };
        let of_level = if counts_slices {
            mip(size, shows.level)[2]
        } else {
            layers
        };
        let resolve = |first: u32, count: u32, all: u32| -> Result<u32> {
            let rest = all.checked_sub(first).filter(|rest| *rest > 0);
            let rest = rest.ok_or("a view of a part that does not exist")?;
            let count = if count == Shows::REST { rest } else { count };
            if count == 0 || count > rest {
                return Err("a view of more parts than there are".into());
            }
            Ok(count)
        };
        Ok(Shows {
            levels: resolve(shows.level, shows.levels, mips)?,
            layers: resolve(shows.layer, shows.layers, of_level)?,
            ..shows
        })
    }
}

impl Drop for Texture {
    fn drop(&mut self) {
        let (parts, view) = match self.rounds {
            Rounding::Nothing => (None, None),
            Rounding::From(parts) => (Some(parts), None),
            Rounding::To(parts, view) => (Some(parts), Some(view)),
        };
        // A view goes before what it shows.
        self.device.discard(view.map(Garbage::View));
        self.device
            .discard(parts.into_iter().flatten().map(Garbage::Descriptor));
        let image = lock(&self.held).take();
        let image = image.map(|(lodging, image)| Garbage::Image(lodging, image));
        self.device.discard(image);
    }
}

/// `ID3D11ShaderResourceView` or `ID3D11UnorderedAccessView`
pub enum View {
    Texture(TextureView),
    Buffer(BufferView),
}

/// A descriptor of a texture, and the generation of the texture that it shows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Numbered {
    pub number: u32,
    pub generation: u32,
}

pub struct TextureView {
    pub(crate) texture: Arc<Texture>,
    pub(crate) shown: Held<Numbered>,
    /// The DXGI format of the view.
    pub(crate) dxgi: u32,
    /// What the descriptor is.
    pub(crate) kind: vk::DescriptorType,
    pub(crate) view: vk::ImageViewType,
    pub(crate) format: vk::Format,
    pub(crate) shows: Shows,
}

impl Target {
    pub const fn texture(&self) -> &Arc<Texture> {
        &self.texture
    }

    pub const fn format(&self) -> vk::Format {
        self.attachment.format
    }

    pub const fn extent(&self) -> [u32; 2] {
        [self.attachment.extent.width, self.attachment.extent.height]
    }
}

impl View {
    /// The texture that it shows a part of.
    pub fn texture(&self) -> Option<&Arc<Texture>> {
        match self {
            Self::Texture(view) => Some(&view.texture),
            Self::Buffer(_) => None,
        }
    }

    /// The format that a texture view exposes.
    pub const fn format(&self) -> Option<vk::Format> {
        match self {
            Self::Texture(view) => Some(view.format),
            Self::Buffer(_) => None,
        }
    }

    /// The buffer that it shows a part of.
    pub fn buffer(&self) -> Option<&Arc<Buffer>> {
        match self {
            Self::Buffer(view) => Some(&view.buffer),
            Self::Texture(_) => None,
        }
    }
}

impl TextureView {
    /// The number of the descriptor. If the texture moved since the last time, it is a new one.
    pub(crate) fn number(&self, turn: &mut Turn) -> Result<u32> {
        let generation = self.texture.generation.load(Ordering::Relaxed);
        let shown = self.shown.get_mut(turn);
        if shown.generation != generation {
            let device = self.texture.device;
            let new =
                device.descriptor(&self.texture, self.dxgi, self.view, self.shows, self.kind)?;
            let old = std::mem::replace(shown, new);
            device.discard([Garbage::Descriptor(old.number)]);
        }
        Ok(shown.number)
    }
}

impl Drop for TextureView {
    fn drop(&mut self) {
        let device = self.texture.device;
        let number = self.shown.alone().number;
        device.discard([Garbage::Descriptor(number)]);
    }
}

pub struct BufferView {
    pub(crate) buffer: Arc<Buffer>,
    /// The first byte and the number of bytes that show.
    pub(crate) first: u64,
    pub(crate) size: u64,
    pub(crate) shown: Held<Option<Shown>>,
    /// What `shown` was in the other places of the buffer.
    pub(crate) former: Held<Former>,
}

impl BufferView {
    /// The number of the descriptor.
    pub(crate) fn number(&self, turn: &mut Turn) -> Result<u32> {
        let slice = self.buffer.slice(turn);
        let kind = vk::DescriptorType::STORAGE_BUFFER;
        let size = self.size.min(slice.size.saturating_sub(self.first));
        if size == 0 {
            return self.buffer.device.heaps.empty(kind);
        }
        let mut last = *self.shown.get(turn);
        if let Some(shown) = last.filter(|shown| shown.address == slice.address) {
            return Ok(shown.number);
        }
        let part = vk::DeviceAddressRangeEXT {
            address: slice.address + self.first,
            size,
        };
        let left = *self.buffer.left.get(turn);
        let number = self.former.get_mut(turn).swap(
            self.buffer.device,
            &mut last,
            left,
            slice.address,
            (part, kind),
        );
        *self.shown.get_mut(turn) = last;
        number
    }
}

impl Drop for BufferView {
    fn drop(&mut self) {
        let shown = std::mem::take(&mut self.shown).into_inner();
        let device = self.buffer.device;
        device.discard(shown.map(|shown| Garbage::Descriptor(shown.number)));
        device.discard(self.former.alone().garbage());
    }
}

/// `ID3D11RenderTargetView` or `ID3D11DepthStencilView`
pub struct Target {
    pub(crate) texture: Arc<Texture>,
    pub(crate) attachment: Attachment,
    pub(crate) shows: Shows,
    /// The DXGI format of the view.
    pub(crate) dxgi: u32,
}

/// What the GPU needs to know of a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attachment {
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// Draws go to the first one, unless a shader picks another one. Clears are for all.
    pub layers: u32,
}

impl Drop for Target {
    fn drop(&mut self) {
        let device = self.texture.device;
        device.discard([Garbage::View(self.attachment.view)]);
    }
}
