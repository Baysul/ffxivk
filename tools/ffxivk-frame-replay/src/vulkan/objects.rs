//! The buffers, textures, views and shaders of a recording, on the Vulkan device.

use super::Result;
use ash::vk;
use ffxivk_backend::{
    Device,
    builder::Objects,
    contents::Depth24,
    device::Dimension,
    resource::{Buffer, Target, Texture, View},
    shader::Shader,
    turn::Turn,
};
use ffxivk_cmd_ir::Address;
use ffxivk_frame::{Moment, Object, ObjectKind, format::Shape, recording::Recording};
use ffxivk_gpu::{
    gpu::{LAYOUT, Memory},
    memory::{Buffers, Slice},
};
use rustc_hash::FxHashMap;
use std::{collections::BTreeMap, sync::Arc};

/// Uploads go in batches of about this many bytes.
const BATCH: usize = 256 << 20;
/// Enough for copies of any format.
const ALIGNMENT: u64 = 256;

/// What takes the place of D3D11's objects, by their address in the game.
#[derive(Default)]
pub struct Table {
    pub buffers: FxHashMap<u64, Arc<Buffer>>,
    pub textures: FxHashMap<u64, Arc<Texture>>,
    views: FxHashMap<u64, View>,
    targets: FxHashMap<u64, Target>,
    shaders: FxHashMap<u64, &'static Shader>,
}

impl Objects for Table {
    fn buffer(&self, object: Address) -> Option<&Arc<Buffer>> {
        self.buffers.get(&object.0)
    }

    fn texture(&self, object: Address) -> Option<&Arc<Texture>> {
        self.textures.get(&object.0)
    }

    fn view(&self, object: Address) -> Option<&View> {
        self.views.get(&object.0)
    }

    fn target(&self, object: Address) -> Option<&Target> {
        self.targets.get(&object.0)
    }

    fn shader(&self, object: Address) -> Option<&'static Shader> {
        self.shaders.get(&object.0).copied()
    }
}

/// What a resource held before the frame, all parts in order and without padding.
pub fn before(recording: &Recording, address: u64, shape: Shape) -> Result<Vec<u8>> {
    let contents = recording.contents(address, Moment::Before);
    let contents = contents.ok_or("the contents are missing")?;
    Ok(contents
        .iter()
        .zip(0..)
        .flat_map(|((part, data), index)| {
            shape.tight(index, data, part.row_pitch, part.depth_pitch)
        })
        .collect())
}

fn fixed<const N: usize>(words: &[u32]) -> Result<&[u32; N]> {
    Ok(words.first_chunk().ok_or("a description is cut short")?)
}

impl Table {
    pub fn load(device: &'static Device, recording: &Recording) -> Result<Self> {
        let mut table = Self::default();
        let mut size = 0;
        for object in &recording.objects {
            size += table
                .add(device, recording, object)
                .map_err(|error| format!("{:?} {:#x}: {error}", object.kind, object.address))?;
            if size > BATCH {
                flush(device)?;
                size = 0;
            }
        }
        flush(device)?;
        Ok(table)
    }

    /// Returns how many bytes of a texture have to be uploaded.
    fn add(
        &mut self,
        device: &'static Device,
        recording: &Recording,
        object: &Object,
    ) -> Result<usize> {
        let (address, resource) = (object.address, object.resource);
        let (words, _) = object.description.as_chunks();
        let words: Vec<_> = words.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let mut uploaded = 0;
        let mut add_texture = |dimension| -> Result<()> {
            let texture = device.create_texture(dimension, &words)?;
            let tight = before(recording, address, texture.shape)?;
            device.fill(&texture, &tight)?;
            uploaded = tight.len();
            self.textures.insert(address, Arc::new(texture));
            Ok(())
        };
        match object.kind {
            ObjectKind::Buffer => {
                let contents = recording.contents(address, Moment::Before);
                let contents = contents.ok_or("the contents are missing")?;
                let (_, data) = contents.first().ok_or("no contents")?;
                let buffer = device.create_buffer(fixed(&words)?, Some(data))?;
                self.buffers.insert(address, Arc::new(buffer));
            }
            ObjectKind::Texture1D => add_texture(Dimension::One)?,
            ObjectKind::Texture2D => add_texture(Dimension::Two)?,
            ObjectKind::Texture3D => add_texture(Dimension::Three)?,
            ObjectKind::ShaderResourceView | ObjectKind::UnorderedAccessView => {
                let view = if let Some(buffer) = self.buffers.get(&resource) {
                    if object.kind == ObjectKind::ShaderResourceView {
                        device.create_buffer_view(buffer, &words)?
                    } else {
                        device.create_unordered_buffer_view(buffer, fixed(&words)?)?
                    }
                } else {
                    let texture = self.textures.get(&resource);
                    let texture = texture.ok_or("the resource is missing")?;
                    if object.kind == ObjectKind::ShaderResourceView {
                        device.create_resource_view(texture, fixed(&words)?)?
                    } else {
                        device.create_unordered_view(texture, fixed(&words)?)?
                    }
                };
                self.views.insert(address, view);
            }
            ObjectKind::RenderTargetView | ObjectKind::DepthStencilView => {
                let texture = self.textures.get(&resource);
                let texture = texture.ok_or("the texture is missing")?;
                let target = if object.kind == ObjectKind::RenderTargetView {
                    device.create_target(texture, &words)?
                } else {
                    device.create_depth_target(texture, &words)?
                };
                self.targets.insert(address, target);
            }
            ObjectKind::Shader(stage) => {
                let shader = recording.shaders.get(&address).ok_or("no code")?;
                let shader = device.create_shader(stage, &shader.dxbc)?;
                self.shaders.insert(address, shader);
            }
            // The queue has the states itself, and what input layouts are made from.
            ObjectKind::Sampler
            | ObjectKind::BlendState
            | ObjectKind::DepthStencilState
            | ObjectKind::RasterizerState
            | ObjectKind::InputLayout => {}
        }
        Ok(uploaded)
    }
}

/// Uploads what was filled, and waits for it.
fn flush(device: &Device) -> Result<()> {
    let mut frame = 0;
    device.gpu.run(|commands| {
        // SAFETY: the command buffer is new, and nothing else was recorded yet.
        frame = unsafe { device.end_frame(commands) };
        Ok(())
    })?;
    // SAFETY: `Gpu::run` waits for the GPU.
    unsafe { device.finished(frame) };
    Ok(())
}

/// Reads and replaces what resources hold, while the GPU does nothing. That is all in the form of D3D11: all parts of a
/// resource in order and without padding.
pub struct Access<'a> {
    device: &'static Device,
    table: &'a Table,
    /// Where the buffers are does not change any more.
    turn: &'a Turn,
    /// How 24-bit depth is read.
    depth: Depth24,
    staging: Buffers<'static>,
    readback: Buffers<'static>,
}

type Contents = BTreeMap<u64, Vec<u8>>;

impl<'a> Access<'a> {
    pub fn new(device: &'static Device, table: &'a Table, turn: &'a Turn, depth: Depth24) -> Self {
        Self {
            device,
            table,
            turn,
            depth,
            staging: Buffers::new(device.gpu, Memory::Upload),
            readback: Buffers::new(device.gpu, Memory::Cached),
        }
    }

    fn buffer(&self, address: u64) -> Result<Option<Slice>> {
        let buffer = self.table.buffers.get(&address);
        buffer.map(|buffer| buffer.slice(self.turn)).transpose()
    }

    fn texture(&self, address: u64) -> Result<&'a Texture> {
        let texture = self.table.textures.get(&address);
        Ok(texture.ok_or("a resource is missing")?)
    }

    pub fn write(&mut self, contents: &Contents) -> Result<()> {
        self.replace(contents, &BTreeMap::new())
    }

    /// The same, but depth that is right already stays. D3D11 shows 24 bits of it and the GPU holds more, which a later
    /// draw needs when it tests for equal depth.
    pub fn correct(&mut self, contents: &Contents) -> Result<()> {
        let packed = |address: &&u64| {
            let texture = self.table.textures.get(address);
            texture.is_some_and(|texture| texture.is_packed())
        };
        let packed: Vec<_> = contents.keys().filter(packed).copied().collect();
        let held = self.read_as_held(packed.into_iter())?;
        self.replace(contents, &held)
    }

    /// `held` has what [`Self::correct`] wants to keep, in the form that [`Texture::copies`] describes.
    fn replace(&mut self, contents: &Contents, held: &Contents) -> Result<()> {
        // SAFETY: every upload is over when this function returns.
        unsafe { self.staging.reset() };
        let mut copies = Vec::new();
        for (address, data) in contents {
            if let Some(slice) = self.buffer(*address)? {
                if data.len() as u64 != slice.size {
                    return Err("contents of another size".into());
                }
                // SAFETY: the GPU has nothing to do now.
                unsafe { slice.write(data) };
                continue;
            }
            let texture = self.texture(*address)?;
            let mut data = texture.to_vulkan(data);
            if let Some(held) = held.get(address) {
                texture.keep_depth(&mut data, held, self.depth);
            }
            let slice = self.staging.take(data.len() as u64, ALIGNMENT)?;
            // SAFETY: as above.
            unsafe { slice.write(&data) };
            copies.push((texture.image, slice, texture.copies(slice.offset)));
        }
        if copies.is_empty() {
            return Ok(());
        }
        self.device.gpu.run(|commands| {
            for (image, slice, regions) in &copies {
                let info = vk::CopyBufferToImageInfo2::default()
                    .src_buffer(slice.buffer)
                    .dst_image(*image)
                    .dst_image_layout(LAYOUT)
                    .regions(regions);
                // SAFETY: the slice holds the data for every region.
                unsafe {
                    let device = self.device.gpu.device();
                    device.cmd_copy_buffer_to_image2(commands, &info);
                    self.device.gpu.full_barrier(commands);
                }
            }
            Ok(())
        })
    }

    pub fn read(&mut self, addresses: impl Iterator<Item = u64>) -> Result<Contents> {
        let mut contents = self.read_as_held(addresses)?;
        for (address, data) in &mut contents {
            if let Some(texture) = self.table.textures.get(address) {
                *data = texture.to_d3d11(data, self.depth);
            }
        }
        Ok(contents)
    }

    /// The same, with textures in the form that [`Texture::copies`] describes.
    fn read_as_held(&mut self, addresses: impl Iterator<Item = u64>) -> Result<Contents> {
        // SAFETY: what was read before was copied.
        unsafe { self.readback.reset() };
        let mut copies = Vec::new();
        for address in addresses {
            let buffer = self.buffer(address)?;
            let (size, texture) = match &buffer {
                Some(slice) => (slice.size, None),
                None => {
                    let texture = self.texture(address)?;
                    (texture.copy_size(), Some(texture))
                }
            };
            let to = self.readback.take(size, ALIGNMENT)?;
            copies.push((address, to, buffer, texture));
        }
        let gpu = self.device.gpu;
        gpu.run(|commands| {
            // SAFETY: each slice has room for its resource.
            unsafe {
                gpu.full_barrier(commands);
                for (_, to, buffer, texture) in &copies {
                    if let Some(texture) = texture {
                        let regions = texture.copies(to.offset);
                        let info = vk::CopyImageToBufferInfo2::default()
                            .src_image(texture.image)
                            .src_image_layout(LAYOUT)
                            .dst_buffer(to.buffer)
                            .regions(&regions);
                        gpu.device().cmd_copy_image_to_buffer2(commands, &info);
                    }
                    if let Some(from) = buffer {
                        let region = vk::BufferCopy::default()
                            .src_offset(from.offset)
                            .dst_offset(to.offset)
                            .size(to.size);
                        let device = gpu.device();
                        device.cmd_copy_buffer(commands, from.buffer, to.buffer, &[region]);
                    }
                }
                gpu.full_barrier(commands);
            }
            Ok(())
        })?;
        Ok(copies
            .into_iter()
            .map(|(address, slice, ..)| {
                // SAFETY: the copies are done.
                (address, unsafe { slice.read() }.to_vec())
            })
            .collect())
    }
}
