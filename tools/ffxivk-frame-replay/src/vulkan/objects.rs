//! The buffers, textures and views of a recording, on the Vulkan device.

use super::{Result, state};
use ash::vk;
use ffxivk_frame::{
    Moment, Object, ObjectKind,
    format::{Shape, mip},
    recording::Recording,
};
use ffxivk_gpu::{
    depth_copy::{DepthCopier, DepthCopy},
    format,
    gpu::{Gpu, LAYOUT, Memory},
    heap::Heaps,
    memory::{Buffers, Images, Slice},
    pipeline::Slot,
};
use std::collections::{BTreeMap, HashMap};

/// Uploads go in batches of about this many bytes.
const BATCH: u64 = 256 << 20;
/// Enough for constants, vertices, indices, storage and copies of any format.
const BUFFER_ALIGNMENT: u64 = 256;

const BIND_SHADER_RESOURCE: u32 = 0x08;
const BIND_RENDER_TARGET: u32 = 0x20;
const BIND_DEPTH_STENCIL: u32 = 0x40;
/// The alpha of such a target would have to count as 1 when it is blended with.
const B8G8R8X8: u32 = 88;
const BIND_UNORDERED_ACCESS: u32 = 0x80;
/// The DXGI formats of views of the two parts of a texture with 24-bit depth.
const DEPTH_PART: u32 = 46;
const STENCIL_PART: u32 = 47;
const MISC_TEXTURE_CUBE: u32 = 0x04;

pub struct Texture {
    pub image: vk::Image,
    pub shape: Shape,
    format: vk::Format,
    is_depth: bool,
    /// For 24-bit depth that the game cannot draw to: where rounded copies go.
    copy_target: Option<vk::ImageView>,
}

pub struct Buffer {
    pub size: u32,
    /// Where its contents are now. The CPU gives it a new place each time it replaces them.
    pub slice: Slice,
    /// Whether shaders can write to it, so that it has to stay where it is.
    pub is_written: bool,
    /// Bytes of an element, for structured buffers.
    stride: u32,
}

/// A render target or depth stencil view.
#[derive(Clone, Copy)]
pub struct Attachment {
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub dxgi: u32,
    pub extent: vk::Extent2D,
}

/// A view for shaders.
#[derive(Clone, Copy)]
enum View {
    /// The number of the descriptor, and what it is.
    Image(u32, vk::DescriptorType, vk::ImageViewType),
    /// The buffer, and the first byte and number of bytes that show.
    Buffer(u64, u64, u64),
}

/// Where the contents of a slice came from.
#[derive(Debug, Clone, Copy)]
pub enum Origin {
    /// What this buffer held before the frame.
    Before(u64),
    /// The data of this call.
    Call(usize),
}

pub struct Objects<'gpu> {
    gpu: &'gpu Gpu,
    /// See [`super::Options`].
    like_dxvk: bool,
    pub depth_copier: DepthCopier<'gpu>,
    /// Every slice that buffers have been in.
    pub placed: Vec<(Origin, Slice)>,
    pub heaps: Heaps<'gpu>,
    pub textures: HashMap<u64, Texture>,
    pub buffers: HashMap<u64, Buffer>,
    pub attachments: HashMap<u64, Attachment>,
    views: HashMap<u64, View>,
    samplers: HashMap<u64, u32>,
    /// How often a shader expects another kind of view than the one that is bound.
    pub mismatches: usize,
    /// Descriptors of buffers.
    ranges: HashMap<(vk::DeviceAddressRangeEXT, vk::DescriptorType), u32>,
    states: HashMap<u64, Vec<u32>>,
    images: Images<'gpu>,
    uploads: Buffers<'gpu>,
    staging: Buffers<'gpu>,
    readback: Buffers<'gpu>,
}

pub fn words(description: &[u8]) -> Vec<u32> {
    let (words, _) = description.as_chunks();
    words.iter().map(|word| u32::from_le_bytes(*word)).collect()
}

/// Copies and views go by the size that a buffer was made with, so its contents have to be as long.
pub fn check_size(contents: &[u8], size: u32) -> Result<()> {
    if contents.len() != size as usize {
        return Err(format!("{} bytes for a buffer of {size}", contents.len()).into());
    }
    Ok(())
}

impl<'gpu> Objects<'gpu> {
    pub fn new(gpu: &'gpu Gpu, recording: &Recording, like_dxvk: bool) -> Result<Self> {
        let heaps = Heaps::new(gpu)?;
        let mut objects = Self {
            gpu,
            like_dxvk,
            depth_copier: DepthCopier::new(gpu, heaps.strides())?,
            placed: Vec::new(),
            heaps,
            textures: HashMap::new(),
            buffers: HashMap::new(),
            attachments: HashMap::new(),
            views: HashMap::new(),
            samplers: HashMap::new(),
            mismatches: 0,
            ranges: HashMap::new(),
            states: HashMap::new(),
            images: Images::new(gpu),
            uploads: Buffers::new(gpu, Memory::Upload),
            staging: Buffers::new(gpu, Memory::Upload),
            readback: Buffers::new(gpu, Memory::Readback),
        };
        // SAFETY: the info points to nothing.
        let default = unsafe { objects.heaps.sampler(&state::sampler(&state::SAMPLER)?) }?;
        objects.samplers.insert(0, default);
        for object in &recording.objects {
            objects
                .add(recording, object)
                .map_err(|error| format!("{:?} {:#x}: {error}", object.kind, object.address))?;
        }
        objects.fill_textures(recording)?;
        Ok(objects)
    }

    /// The description of a state object, or `None` for null.
    pub fn state(&self, address: u64) -> Option<&[u32]> {
        self.states.get(&address).map(Vec::as_slice)
    }

    pub fn upload(&mut self, origin: Origin, data: &[u8]) -> Result<Slice> {
        let slice = self.uploads.take(data.len() as u64, BUFFER_ALIGNMENT)?;
        // SAFETY: the slice is new.
        unsafe { slice.write(data) };
        self.placed.push((origin, slice));
        Ok(slice)
    }

    fn add(&mut self, recording: &Recording, object: &Object) -> Result<()> {
        let words = words(&object.description);
        match object.kind {
            ObjectKind::Buffer => {
                let contents = recording
                    .contents(object.address, Moment::Before)
                    .ok_or("the contents are missing")?;
                check_size(contents[0].1, words[0])?;
                let slice = self.upload(Origin::Before(object.address), contents[0].1)?;
                self.buffers.insert(
                    object.address,
                    Buffer {
                        size: words[0],
                        slice,
                        is_written: words[2] & BIND_UNORDERED_ACCESS != 0,
                        stride: words[5],
                    },
                );
            }
            ObjectKind::Texture1D | ObjectKind::Texture2D | ObjectKind::Texture3D => {
                self.add_texture(object, &words)?;
            }
            ObjectKind::ShaderResourceView => {
                let view = self.resource_view(object.resource, &words)?;
                self.views.insert(object.address, view);
            }
            ObjectKind::UnorderedAccessView => {
                let view = self.unordered_view(object.resource, &words)?;
                self.views.insert(object.address, view);
            }
            ObjectKind::RenderTargetView | ObjectKind::DepthStencilView => {
                let attachment = self.attachment(object, &words)?;
                self.attachments.insert(object.address, attachment);
            }
            ObjectKind::Sampler => {
                // SAFETY: the info points to nothing.
                let sampler = unsafe { self.heaps.sampler(&state::sampler(&words)?) }?;
                self.samplers.insert(object.address, sampler);
            }
            ObjectKind::BlendState
            | ObjectKind::DepthStencilState
            | ObjectKind::RasterizerState => {
                self.states.insert(object.address, words);
            }
            ObjectKind::InputLayout | ObjectKind::Shader(_) => {}
        }
        Ok(())
    }

    fn add_texture(&mut self, object: &Object, words: &[u32]) -> Result<()> {
        let shape =
            Shape::of(object.kind, &object.description).ok_or("an unusual kind of texture")?;
        let Shape::Texture {
            size: [width, height, depth],
            mips,
            layers,
            format: dxgi,
            ..
        } = shape
        else {
            return Err("not a texture".into());
        };
        let (kind, bind, misc) = match object.kind {
            ObjectKind::Texture1D => (vk::ImageType::TYPE_1D, words[5], words[7]),
            ObjectKind::Texture2D => (vk::ImageType::TYPE_2D, words[8], words[10]),
            _ => (vk::ImageType::TYPE_3D, words[6], words[8]),
        };
        let is_depth = bind & BIND_DEPTH_STENCIL != 0;
        let format = format::image(dxgi, is_depth).ok_or(format!("DXGI format {dxgi}"))?;
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (flag, wanted) in [
            (BIND_SHADER_RESOURCE, vk::ImageUsageFlags::SAMPLED),
            (BIND_RENDER_TARGET, vk::ImageUsageFlags::COLOR_ATTACHMENT),
            (
                BIND_DEPTH_STENCIL,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ),
            (BIND_UNORDERED_ACCESS, vk::ImageUsageFlags::STORAGE),
        ] {
            if bind & flag != 0 {
                usage |= wanted;
            }
        }
        let is_copy_target = format == format::DEPTH_STENCIL && !is_depth && !self.like_dxvk;
        if is_copy_target {
            if kind != vk::ImageType::TYPE_2D || shape.parts() != 1 {
                return Err("24-bit depth in an unusual kind of texture".into());
            }
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        // Rounded copies read the texture that they come from in a shader.
        if format == format::DEPTH_STENCIL {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        let flags = if misc & MISC_TEXTURE_CUBE != 0 {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let image = self.images.create(
            &vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(kind)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth,
                })
                .mip_levels(mips)
                .array_layers(layers)
                .samples(vk::SampleCountFlagBits::TYPE_1)
                .usage(usage),
        )?;
        let mut texture = Texture {
            image,
            shape,
            format,
            is_depth,
            copy_target: None,
        };
        if is_copy_target {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: texture.aspects(),
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: the image is alive.
            texture.copy_target =
                Some(unsafe { self.gpu.device().create_image_view(&info, None) }?);
        }
        self.textures.insert(object.address, texture);
        Ok(())
    }

    /// The rounded copy that takes the place of a plain one if `to` holds 24-bit depth and the game cannot draw to it.
    /// Nothing can be tested against such a texture. What it holds could still get back into a depth target: by a copy,
    /// which is an error here, or by a shader that reads it and writes depth, which nothing notices.
    pub fn depth_copy(&mut self, from: u64, to: u64) -> Result<Option<DepthCopy>> {
        let texture = |address| {
            let texture = self.textures.get(&address);
            texture.ok_or("only textures are copied so far")
        };
        let (source, target) = (texture(from)?, texture(to)?);
        let Some(view) = target.copy_target else {
            if source.copy_target.is_some() {
                return Err("a copy of rounded depth to where it could be tested against".into());
            }
            return Ok(None);
        };
        let Shape::Texture {
            size: [width, height, _],
            ..
        } = target.shape
        else {
            return Err("not a texture".into());
        };
        if source.shape != target.shape || from == to {
            return Err("a copy between depth textures that do not match".into());
        }
        let mut part = |dxgi| {
            let (kind, range) = (vk::DescriptorType::SAMPLED_IMAGE, [0, 1, 0, 1]);
            match self.image_view(from, dxgi, vk::ImageViewType::TYPE_2D, range, kind)? {
                View::Image(index, ..) => Ok::<_, Box<dyn std::error::Error>>(index),
                View::Buffer(..) => Err("a buffer instead of depth".into()),
            }
        };
        Ok(Some(DepthCopy {
            from: [part(DEPTH_PART)?, part(STENCIL_PART)?],
            to: view,
            extent: vk::Extent2D { width, height },
        }))
    }

    fn image_view(
        &mut self,
        texture: u64,
        dxgi: u32,
        view_type: vk::ImageViewType,
        [first_mip, mips, first_layer, layers]: [u32; 4],
        kind: vk::DescriptorType,
    ) -> Result<View> {
        let texture = self
            .textures
            .get(&texture)
            .ok_or("the texture is missing")?;
        let view =
            format::view(dxgi, texture.is_depth).ok_or(format!("a view of DXGI format {dxgi}"))?;
        if view.format != texture.format {
            return Err("a view in another format than its texture".into());
        }
        let info = vk::ImageViewCreateInfo::default()
            .image(texture.image)
            .view_type(view_type)
            .format(view.format)
            .components(view.components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: view.aspect,
                base_mip_level: first_mip,
                level_count: mips,
                base_array_layer: first_layer,
                layer_count: layers,
            });
        // SAFETY: the image lives as long as the heaps, and the callers name an image of the kind that they are for.
        let index = unsafe { self.heaps.image(&info, kind) }?;
        Ok(View::Image(index, kind, view_type))
    }

    fn buffer_view(&self, buffer: u64, first: u32, count: u32, raw: bool) -> Result<View> {
        let stride = self
            .buffers
            .get(&buffer)
            .ok_or("the buffer is missing")?
            .stride;
        let stride = u64::from(if raw { 4 } else { stride });
        if stride == 0 {
            return Err("a view of a buffer that is neither structured nor raw".into());
        }
        Ok(View::Buffer(
            buffer,
            u64::from(first) * stride,
            u64::from(count) * stride,
        ))
    }

    /// `D3D11_SHADER_RESOURCE_VIEW_DESC`
    fn resource_view(&mut self, resource: u64, words: &[u32]) -> Result<View> {
        const ALL: u32 = vk::REMAINING_ARRAY_LAYERS;
        let kind = vk::DescriptorType::SAMPLED_IMAGE;
        // All remaining mips are -1 in both.
        let (view, range) = match (words[1], &words[2..]) {
            (1, [first, count, ..]) => {
                return self.buffer_view(resource, *first, *count, false);
            }
            (11, [first, count, flags, ..]) => {
                return self.buffer_view(resource, *first, *count, flags & 1 != 0);
            }
            (4, [mip, mips, ..]) => (vk::ImageViewType::TYPE_2D, [*mip, *mips, 0, 1]),
            (5, [mip, mips, layer, layers]) => (
                vk::ImageViewType::TYPE_2D_ARRAY,
                [*mip, *mips, *layer, *layers],
            ),
            (8, [mip, mips, ..]) => (vk::ImageViewType::TYPE_3D, [*mip, *mips, 0, 1]),
            (9, [mip, mips, ..]) => (vk::ImageViewType::CUBE, [*mip, *mips, 0, 6]),
            (10, [mip, mips, face, cubes]) => (
                vk::ImageViewType::CUBE_ARRAY,
                [
                    *mip,
                    *mips,
                    *face,
                    if *cubes == ALL { ALL } else { cubes * 6 },
                ],
            ),
            (dimension, _) => return Err(format!("dimension {dimension}").into()),
        };
        self.image_view(resource, words[0], view, range, kind)
    }

    /// `D3D11_UNORDERED_ACCESS_VIEW_DESC`
    fn unordered_view(&mut self, resource: u64, words: &[u32]) -> Result<View> {
        let kind = vk::DescriptorType::STORAGE_IMAGE;
        match (words[1], &words[2..]) {
            (1, [first, count, flags]) => {
                if flags & !1 != 0 {
                    return Err("a buffer with a hidden counter".into());
                }
                self.buffer_view(resource, *first, *count, flags & 1 != 0)
            }
            (4, [mip, ..]) => self.image_view(
                resource,
                words[0],
                vk::ImageViewType::TYPE_2D,
                [*mip, 1, 0, 1],
                kind,
            ),
            (8, [mip, ..]) => self.image_view(
                resource,
                words[0],
                vk::ImageViewType::TYPE_3D,
                [*mip, 1, 0, 1],
                kind,
            ),
            (dimension, _) => Err(format!("dimension {dimension}").into()),
        }
    }

    /// `D3D11_RENDER_TARGET_VIEW_DESC` or `D3D11_DEPTH_STENCIL_VIEW_DESC`
    fn attachment(&mut self, object: &Object, words: &[u32]) -> Result<Attachment> {
        // The dimension `TEXTURE2D` is 4 in one and 3 in the other, which has flags before the mip level.
        let level = match (object.kind, words[1]) {
            (ObjectKind::RenderTargetView, 4) => words[2],
            (ObjectKind::DepthStencilView, 3) => words[3],
            (_, dimension) => return Err(format!("dimension {dimension}").into()),
        };
        if object.kind == ObjectKind::DepthStencilView && words[2] != 0 {
            return Err("a view of depth that forbids writing".into());
        }
        if object.kind == ObjectKind::RenderTargetView && words[0] == B8G8R8X8 {
            return Err("a target without alpha".into());
        }
        let texture = self
            .textures
            .get(&object.resource)
            .ok_or("the texture is missing")?;
        let view = format::view(words[0], texture.is_depth)
            .filter(|view| view.format == texture.format)
            .ok_or(format!("a view of DXGI format {}", words[0]))?;
        let Shape::Texture { size, .. } = texture.shape else {
            return Err("not a texture".into());
        };
        let [width, height, _] = mip(size, level);
        let info = vk::ImageViewCreateInfo::default()
            .image(texture.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(view.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: view.aspect,
                base_mip_level: level,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        Ok(Attachment {
            // SAFETY: the image is alive.
            view: unsafe { self.gpu.device().create_image_view(&info, None) }?,
            format: view.format,
            dxgi: words[0],
            extent: vk::Extent2D { width, height },
        })
    }

    /// The number of the descriptor for a view, where its buffer is now. Zero is an empty slot. A view that is not what
    /// the shader expects counts as empty, too: the GPU would take one kind of descriptor for the other, and read from an
    /// address that is none.
    pub fn descriptor(&mut self, view: u64, slot: &Slot) -> Result<u32> {
        if view == 0 {
            return self.heaps.empty(slot.kind);
        }
        match *self.views.get(&view).ok_or("a view is missing")? {
            View::Image(index, kind, view_type)
                if kind == slot.kind && slot.image.is_some_and(|image| image.view == view_type) =>
            {
                Ok(index)
            }
            View::Buffer(buffer, first, size)
                if slot.kind == vk::DescriptorType::STORAGE_BUFFER =>
            {
                let slice = self.buffers[&buffer].slice;
                let size = size.min(slice.size.saturating_sub(first));
                if size == 0 {
                    return self.heaps.empty(slot.kind);
                }
                let address = slice.address + first;
                self.range(vk::DeviceAddressRangeEXT { address, size }, slot.kind)
            }
            _ => {
                self.mismatches += 1;
                self.heaps.empty(slot.kind)
            }
        }
    }

    /// The number of the descriptor for a whole constant buffer, where it is now. Zero is an empty slot.
    pub fn constants(&mut self, buffer: u64) -> Result<u32> {
        let kind = vk::DescriptorType::UNIFORM_BUFFER;
        if buffer == 0 {
            return self.heaps.empty(kind);
        }
        let buffer = self.buffers.get(&buffer);
        let slice = buffer.ok_or("a constant buffer is missing")?.slice;
        let range = vk::DeviceAddressRangeEXT {
            address: slice.address,
            size: slice.size,
        };
        self.range(range, kind)
    }

    fn range(&mut self, range: vk::DeviceAddressRangeEXT, kind: vk::DescriptorType) -> Result<u32> {
        if let Some(index) = self.ranges.get(&(range, kind)) {
            return Ok(*index);
        }
        // SAFETY: the callers take the range from a slice of `uploads`, which lives as long as the heaps.
        let index = unsafe { self.heaps.buffer(range, kind) }?;
        self.ranges.insert((range, kind), index);
        Ok(index)
    }

    /// The number of the descriptor for a sampler. Zero is an empty slot, for which D3D11 has a default.
    pub fn sampler(&self, sampler: u64) -> Result<u32> {
        let index = self.samplers.get(&sampler).copied();
        index.ok_or_else(|| "a sampler is missing".into())
    }

    fn fill_textures(&mut self, recording: &Recording) -> Result<()> {
        let barriers: Vec<_> = self
            .textures
            .values()
            .map(|texture| {
                vk::ImageMemoryBarrier2::default()
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .new_layout(LAYOUT)
                    .image(texture.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: texture.aspects(),
                        base_mip_level: 0,
                        level_count: vk::REMAINING_MIP_LEVELS,
                        base_array_layer: 0,
                        layer_count: vk::REMAINING_ARRAY_LAYERS,
                    })
            })
            .collect();
        self.gpu.run(|commands| {
            let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            // SAFETY: the images are new, and nothing uses them yet.
            unsafe { self.gpu.device().cmd_pipeline_barrier2(commands, &info) };
            Ok(())
        })?;

        let mut addresses: Vec<_> = self.textures.keys().copied().collect();
        addresses.sort_unstable();
        let mut batch = BTreeMap::new();
        let mut size = 0;
        for address in addresses {
            let shape = self.textures[&address].shape;
            let contents = recording
                .contents(address, Moment::Before)
                .ok_or("the contents of a texture are missing")?;
            let tight: Vec<u8> = contents
                .iter()
                .zip(0..)
                .flat_map(|((part, data), index)| {
                    shape.tight(index, data, part.row_pitch, part.depth_pitch)
                })
                .collect();
            size += tight.len() as u64;
            batch.insert(address, tight);
            if size > BATCH {
                self.write(&batch)?;
                batch.clear();
                size = 0;
            }
        }
        self.write(&batch)
    }

    /// Replaces what resources hold, all parts in order and without padding, as D3D11 lays them out.
    pub fn write(&mut self, contents: &BTreeMap<u64, Vec<u8>>) -> Result<()> {
        self.replace(contents, &BTreeMap::new())
    }

    /// The same, but depth that is right already stays. D3D11 shows 24 bits of it and the GPU holds more, which a later
    /// draw needs when it tests for equal depth.
    pub fn correct(&mut self, contents: &BTreeMap<u64, Vec<u8>>) -> Result<()> {
        let packed = |address: &&u64| self.textures.get(address).is_some_and(Texture::is_packed);
        let packed: Vec<_> = contents.keys().filter(packed).copied().collect();
        let held = self.read_as_held(packed.into_iter())?;
        self.replace(contents, &held)
    }

    /// `held` has what [`Self::correct`] wants to keep, in the form that [`Texture::copies`] describes.
    fn replace(
        &mut self,
        contents: &BTreeMap<u64, Vec<u8>>,
        held: &BTreeMap<u64, Vec<u8>>,
    ) -> Result<()> {
        // SAFETY: every upload is over when this function returns.
        unsafe { self.staging.reset() };
        let mut copies = Vec::new();
        for (address, data) in contents {
            if let Some(buffer) = self.buffers.get(address) {
                check_size(data, buffer.size)?;
                // SAFETY: the GPU has nothing to do now.
                unsafe { buffer.slice.write(data) };
                continue;
            }
            let texture = self.textures.get(address).ok_or("a resource is missing")?;
            let mut data = texture.to_vulkan(data);
            if let Some(held) = held.get(address) {
                texture.keep_depth(&mut data, held, self.like_dxvk);
            }
            let slice = self.staging.take(data.len() as u64, BUFFER_ALIGNMENT)?;
            // SAFETY: as above.
            unsafe { slice.write(&data) };
            copies.push((texture.image, slice, texture.copies(slice.offset)));
        }
        if copies.is_empty() {
            return Ok(());
        }
        self.gpu.run(|commands| {
            for (image, slice, regions) in &copies {
                let info = vk::CopyBufferToImageInfo2::default()
                    .src_buffer(slice.buffer)
                    .dst_image(*image)
                    .dst_image_layout(LAYOUT)
                    .regions(regions);
                // SAFETY: the slice holds the data for every region.
                unsafe { self.gpu.device().cmd_copy_buffer_to_image2(commands, &info) };
            }
            Ok(())
        })
    }

    /// What resources hold now, in the same form as for [`Self::write`].
    pub fn read(&mut self, addresses: impl Iterator<Item = u64>) -> Result<BTreeMap<u64, Vec<u8>>> {
        let mut contents = self.read_as_held(addresses)?;
        for (address, data) in &mut contents {
            if let Some(texture) = self.textures.get(address) {
                *data = texture.to_d3d11(data, self.like_dxvk);
            }
        }
        Ok(contents)
    }

    /// What resources hold now, with textures in the form that [`Texture::copies`] describes.
    fn read_as_held(
        &mut self,
        addresses: impl Iterator<Item = u64>,
    ) -> Result<BTreeMap<u64, Vec<u8>>> {
        // SAFETY: what was read before was copied.
        unsafe { self.readback.reset() };
        let mut copies = Vec::new();
        for address in addresses {
            if let Some(buffer) = self.buffers.get(&address) {
                let slice = self
                    .readback
                    .take(u64::from(buffer.size), BUFFER_ALIGNMENT)?;
                copies.push((address, slice, None));
            } else {
                let texture = self.textures.get(&address).ok_or("a resource is missing")?;
                let slice = self.readback.take(texture.size(), BUFFER_ALIGNMENT)?;
                copies.push((address, slice, Some(texture)));
            }
        }
        let device = &self.gpu.device();
        self.gpu.run(|commands| {
            // SAFETY: each slice has room for its resource.
            unsafe {
                self.gpu.full_barrier(commands);
                for (address, slice, texture) in &copies {
                    if let Some(texture) = texture {
                        let regions = texture.copies(slice.offset);
                        let info = vk::CopyImageToBufferInfo2::default()
                            .src_image(texture.image)
                            .src_image_layout(LAYOUT)
                            .dst_buffer(slice.buffer)
                            .regions(&regions);
                        device.cmd_copy_image_to_buffer2(commands, &info);
                    } else {
                        let from = &self.buffers[address].slice;
                        let region = vk::BufferCopy::default()
                            .src_offset(from.offset)
                            .dst_offset(slice.offset)
                            .size(slice.size);
                        device.cmd_copy_buffer(commands, from.buffer, slice.buffer, &[region]);
                    }
                }
                self.gpu.full_barrier(commands);
            }
            Ok(())
        })?;
        Ok(copies
            .into_iter()
            .map(|(address, slice, _)| {
                // SAFETY: the copies are done.
                (address, unsafe { slice.read() }.to_vec())
            })
            .collect())
    }
}

impl Drop for Objects<'_> {
    fn drop(&mut self) {
        let attachments = self.attachments.values().map(|attachment| attachment.view);
        let copies = self
            .textures
            .values()
            .filter_map(|texture| texture.copy_target);
        for view in attachments.chain(copies) {
            // SAFETY: `Gpu::run` waits for the GPU, so nothing uses the view any more.
            unsafe { self.gpu.device().destroy_image_view(view, None) };
        }
    }
}

/// Bytes of a texel of the depth part, and of a row of the stencil part as it is stored for copies.
const DEPTH_BYTES: u32 = 4;

impl Texture {
    /// Whether D3D11 packs depth and stencil into one number of 32 bits, unlike Vulkan.
    fn is_packed(&self) -> bool {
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

    /// Width and height of each part, with its mip level and layer.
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
    fn size(&self) -> u64 {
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

    /// The copies between the image and a buffer. Where D3D11 packs depth and stencil, the buffer has the depth of a part
    /// and then its stencil.
    fn copies(&self, mut offset: u64) -> Vec<vk::BufferImageCopy2<'static>> {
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
                add(
                    vk::ImageAspectFlags::DEPTH,
                    layers,
                    extent,
                    texels * DEPTH_BYTES,
                );
                add(vk::ImageAspectFlags::STENCIL, layers, extent, texels);
            } else {
                add(self.aspects(), layers, extent, bytes);
            }
        }
        copies
    }

    /// The largest 24-bit number, which stands for a depth of 1.
    const FARTHEST: f32 = 0xFF_FFFF as f32;

    /// The contents as D3D11 has them, in the form that [`Self::copies`] describes. Depth is divided and not multiplied
    /// with the reciprocal, which is too coarse: every third depth would then be closer to its neighbour.
    fn to_vulkan(&self, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size() as usize);
        let mut rest = data;
        for (_, _, bytes) in self.parts() {
            let (part, after) = rest.split_at(bytes as usize);
            rest = after;
            if self.is_packed() {
                let texels = || part.as_chunks().0.iter().map(|t| u32::from_le_bytes(*t));
                out.extend(
                    texels().flat_map(|texel| {
                        ((texel & 0xFF_FFFF) as f32 / Self::FARTHEST).to_le_bytes()
                    }),
                );
                out.extend(texels().map(|texel| (texel >> 24) as u8));
            } else {
                out.extend_from_slice(part);
            }
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out
    }

    /// Puts the depths of `held` into `data` where both are the same in 24 bits, or one step apart from rounding. Both are
    /// in the form that [`Self::copies`] describes.
    fn keep_depth(&self, data: &mut [u8], held: &[u8], like_dxvk: bool) {
        let mut start = 0;
        for (_, extent, _) in self.parts() {
            let texels = (extent.width * extent.height) as usize;
            let depths = start..start + texels * DEPTH_BYTES as usize;
            start = depths.end + texels.next_multiple_of(4);
            let (data, _) = data[depths.clone()].as_chunks_mut();
            let (held, _) = held[depths].as_chunks();
            for (depth, held) in data.iter_mut().zip(held) {
                if Self::code(*depth, false).abs_diff(Self::code(*held, like_dxvk)) <= 1 {
                    *depth = *held;
                }
            }
        }
    }

    /// The 24 bits of a depth. D3D11 rounds to the nearest (3.2.3.6 in the specification), and DXVK cuts the rest off when
    /// the depth has 32 bits.
    fn code(depth: [u8; 4], like_dxvk: bool) -> u32 {
        let depth = f32::from_le_bytes(depth).clamp(0.0, 1.0);
        if like_dxvk {
            (depth * Self::FARTHEST) as u32
        } else {
            (f64::from(depth) * f64::from(Self::FARTHEST)).round() as u32
        }
    }

    /// The reverse of [`Self::to_vulkan`].
    fn to_d3d11(&self, data: &[u8], like_dxvk: bool) -> Vec<u8> {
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
                let depths = take(texels * DEPTH_BYTES as usize).as_chunks().0;
                let stencils = take(texels);
                out.extend(depths.iter().zip(stencils).flat_map(|(depth, stencil)| {
                    (Self::code(*depth, like_dxvk) | u32::from(*stencil) << 24).to_le_bytes()
                }));
            } else {
                out.extend_from_slice(take(bytes as usize));
            }
        }
        out
    }
}
