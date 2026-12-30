//! Makes D3D11's objects on the Vulkan device, from the descriptions in d3d11.h. They are read as 32-bit words. Every
//! thread can make objects at any time.

use crate::{
    Result,
    frame::{Frame, Spare},
    gpu_times::GpuTimes,
    own::{Kept, Layout},
    pipelines::Pipelines,
    query,
    residency::{Budget, NEW_BLOCK},
    resource::{
        Attachment, Buffer, BufferView, Numbered, Rounding, Shows, Staging, Target, Texture,
        TextureView, View, unit_quad_winding,
    },
    shader::{Checksum, Shader},
    state,
    sync::Uses,
    turn::Held,
    workers::Workers,
};
use ash::vk::{self, Handle as _, TaggedStructure as _};
use ffxivk_cmd_ir::{
    description,
    shape::{Shape, mip},
};
use ffxivk_gpu::{
    depth_copy::DepthCopier,
    format::{self, ViewFormat},
    gpu::{Gpu, LAYOUT, Memory},
    group_counts::GroupCounts,
    heap::Heaps,
    light::Converter,
    memory::Slice,
    pool::{BufferPiece, BufferPool, Image, ImagePool},
    triangles,
};
use ffxivk_shaders::Compiler;
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    any::Any,
    borrow::Cow,
    collections::VecDeque,
    iter,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicI8, AtomicU32, AtomicU64, Ordering},
        mpsc::{Receiver, Sender, SyncSender, channel, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

/// How many frames the GPU can have to work on while the next one is made.
pub const FRAMES: u32 = 3;

/// How much of the GPU's memory the CPU has to reach. Without what the makers call Resizable BAR, it is 256 MB.
const LEAST_REACHED: vk::DeviceSize = 1 << 30;

const USAGE_DYNAMIC: u32 = 2;
const USAGE_STAGING: u32 = 3;
/// Vertices and indices.
const BIND_GEOMETRY: u32 = 0x03;
const BIND_SHADER_RESOURCE: u32 = 0x08;
const BIND_RENDER_TARGET: u32 = 0x20;
const BIND_DEPTH_STENCIL: u32 = 0x40;
const BIND_UNORDERED_ACCESS: u32 = 0x80;
const MISC_TEXTURE_CUBE: u32 = 0x04;
/// The alpha of such a target would have to count as 1 when it is blended with.
const B8G8R8X8: u32 = 88;
/// The DXGI formats of views of the two parts of a texture with 24-bit depth.
const DEPTH_PART: u32 = 46;
const STENCIL_PART: u32 = 47;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    One,
    Two,
    Three,
}

/// Buffers that share blocks of memory. A block only goes when nothing is left in it, so those that stay for hours are apart
/// from those that come and go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Home {
    /// In the GPU's memory, for as long as D3D11's buffer exists.
    Lasting,
    /// There as well, until the CPU writes the next contents.
    Changing,
    /// The same two in the CPU's memory.
    LastingCached,
    ChangingCached,
    /// In the GPU's memory, until it is copied to a texture.
    Filling,
}

/// Where images are. Each has its own blocks of memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lodging {
    /// In the GPU's memory, for textures that [can move](crate::residency).
    Local,
    /// In the CPU's memory, for the same ones when there is no room.
    Remote,
    /// In the GPU's memory, for those that something draws or writes to. They come and go when the window changes its size.
    Fixed,
}

impl Lodging {
    const ALL: [Self; 3] = [Self::Local, Self::Remote, Self::Fixed];

    const fn memory(self) -> Memory {
        match self {
            Self::Local | Self::Fixed => Memory::Device,
            Self::Remote => Memory::Remote,
        }
    }
}

/// What an image is made from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImageSpec {
    flags: vk::ImageCreateFlags,
    kind: vk::ImageType,
    format: vk::Format,
    /// Other formats that views can have.
    family: &'static [vk::Format],
    extent: vk::Extent3D,
    mips: u32,
    layers: u32,
    usage: vk::ImageUsageFlags,
}

impl ImageSpec {
    pub fn with_info<T>(&self, run: impl FnOnce(&vk::ImageCreateInfo<'_>) -> T) -> T {
        let mut formats = vk::ImageFormatListCreateInfo::default().view_formats(self.family);
        let mut info = vk::ImageCreateInfo::default();
        if !self.family.is_empty() {
            info = info.push(&mut formats);
        }
        run(&info
            .flags(self.flags)
            .image_type(self.kind)
            .format(self.format)
            .extent(self.extent)
            .mip_levels(self.mips)
            .array_layers(self.layers)
            .samples(vk::SampleCountFlagBits::TYPE_1)
            .usage(self.usage))
    }

    /// Whether only shaders read it, and copies.
    const fn can_move(&self) -> bool {
        let still = vk::ImageUsageFlags::SAMPLED.as_raw()
            | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
            | vk::ImageUsageFlags::TRANSFER_DST.as_raw();
        self.usage.as_raw() & !still == 0
    }
}

impl Home {
    const ALL: [Self; 5] = [
        Self::Lasting,
        Self::Changing,
        Self::LastingCached,
        Self::ChangingCached,
        Self::Filling,
    ];

    /// Whether the CPU writes new contents all the time.
    pub const fn changes(self) -> bool {
        matches!(self, Self::Changing | Self::ChangingCached)
    }

    const fn memory(self) -> Memory {
        match self {
            // Textures come and go all the time, and the CPU's memory takes long to get. The game would have to wait for it.
            Self::Lasting | Self::Changing | Self::Filling => Memory::Upload,
            Self::LastingCached | Self::ChangingCached => Memory::Cached,
        }
    }
}

/// Something that the GPU may still be using.
pub(crate) enum Garbage {
    Buffer(Home, BufferPiece),
    Image(Lodging, Image),
    /// One that moved away, and had its memory in [`Lodging::Local`] for itself. It counts in [`Device::leaving`].
    Leaving(Image),
    View(vk::ImageView),
    Descriptor(u32),
    /// Of a [`Query`](crate::query::Query).
    Answer(query::Kind, u32),
    /// Whatever goes when this does.
    Other(#[expect(dead_code)] Box<dyn Any + Send>),
}

/// What the device has to do before the next frame.
#[derive(Default)]
struct Pending {
    /// Images that have no layout yet.
    images: Vec<(vk::Image, vk::ImageAspectFlags)>,
    copies: Vec<(
        vk::Image,
        Home,
        BufferPiece,
        Vec<vk::BufferImageCopy2<'static>>,
    )>,
}

/// How the shaders of a pipeline come together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Linking {
    /// The driver compiles them as a whole, which takes longer and draws faster.
    #[default]
    Optimized,
    /// The driver only puts them together.
    Fast,
    /// Fast, so that nobody has to wait for long, and optimized as soon as there is time for it. The two can round
    /// differently.
    FastFirst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Options {
    pub linking: Linking,
    /// Copies of 24-bit depth keep the 32 bits that the GPU has, which is not what D3D11 asks for. DXVK does it on RADV, so
    /// this is for comparing with DXVK.
    pub keeps_depth_bits: bool,
    /// About how many bytes of the GPU's memory to use at most. `None` for as much as there is.
    pub most_memory: Option<u64>,
    /// Pictures of 8 bits for each color that something is drawn to can also be drawn to in sRGB. D3D11 only allows that for the
    /// images of a window, but effects of others want it for all.
    pub has_srgb_targets: bool,
}

pub struct Device {
    pub gpu: &'static Gpu,
    pub(crate) heaps: Heaps,
    /// By [`Home`].
    buffers: [BufferPool; Home::ALL.len()],
    /// By [`Lodging`].
    images: [ImagePool; Lodging::ALL.len()],
    pub(crate) budget: Budget,
    /// The bytes of the GPU's memory that go once the GPU is done with the textures that moved away.
    pub(crate) leaving: AtomicU64,
    /// The size of a texture that found no room in [`Lodging::Remote`], for [`Self::clean`]. Zero if there was none.
    pub(crate) unlodged: AtomicU64,
    /// The bytes that moved to the CPU's memory and to the GPU's, since somebody asked.
    pub(crate) moved: [AtomicU64; 2],
    /// Textures that can move, and that [`residency`](crate::residency) does not know yet.
    pub(crate) arrivals: Mutex<Vec<Weak<Texture>>>,
    pub(crate) depth_copier: DepthCopier,
    pub(crate) group_counts: GroupCounts,
    pub(crate) light: Converter,
    /// All group counts that were checked count as one resource.
    pub(crate) checked_groups: Held<Uses>,
    pub(crate) pipelines: Pipelines,
    pub(crate) compiler: Box<dyn Compiler + Send>,
    pub(crate) workers: Workers,
    pub(crate) options: Options,
    /// All that were made, by the checksum in their code. They stay, because a game that loads one again wants it at once.
    pub(crate) shaders: Mutex<FxHashMap<Checksum, &'static Shader>>,
    /// By a description in which everything without an effect has one value.
    pub(crate) samplers: Mutex<FxHashMap<description::Sampler, u32>>,
    pub(crate) queries: query::Pools,
    pub gpu_times: GpuTimes,
    pub(crate) spare: Spare,
    pub(crate) blend_states: Kept<description::Blend>,
    pub(crate) layouts: Kept<Layout>,
    /// What D3D11 has in an empty slot.
    default_sampler: u32,
    pending: Mutex<Pending>,
    /// The number of the frame that is being made. The first is 1.
    frame: AtomicU64,
    /// The last frame that the GPU is done with.
    finished: AtomicU64,
    /// With the frame in which it was thrown away. The oldest is first.
    garbage: Mutex<VecDeque<(u64, Garbage)>>,
    /// Where [`Self::clean`] gets what the GPU is done with.
    done: OnceLock<Sender<Vec<Garbage>>>,
}

pub(crate) fn subresources(
    aspect_mask: vk::ImageAspectFlags,
    shows: Shows,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: shows.level,
        level_count: shows.levels,
        base_array_layer: shows.layer,
        layer_count: shows.layers,
    }
}

/// Nothing here is left half done by a panic.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Device {
    /// It stays until the process ends, as D3D11's device does for the game.
    pub fn new(
        gpu: &'static Gpu,
        compiler: Box<dyn Compiler + Send>,
        options: Options,
    ) -> Result<&'static Self> {
        if gpu.memory_size(Memory::Upload)? < LEAST_REACHED {
            return Err("the CPU only reaches a small part of the GPU's memory".into());
        }
        let heaps = Heaps::new(gpu, FRAMES)?;
        let default_sampler = heaps.sampler(&state::sampler(&state::SAMPLER)?)?;
        let device = Self {
            gpu,
            depth_copier: DepthCopier::new(gpu, heaps.strides())?,
            group_counts: GroupCounts::new(gpu, heaps.strides())?,
            light: Converter::new(gpu, heaps.strides())?,
            checked_groups: Held::default(),
            heaps,
            buffers: Home::ALL.map(|home| BufferPool::new(gpu, home.memory())),
            images: Lodging::ALL.map(|lodging| ImagePool::new(gpu, lodging.memory())),
            budget: Budget::new(gpu, options.most_memory)?,
            leaving: AtomicU64::new(0),
            unlodged: AtomicU64::new(0),
            moved: Default::default(),
            arrivals: Mutex::default(),
            pipelines: Pipelines::default(),
            compiler,
            workers: Workers::new(),
            options,
            shaders: Mutex::new(FxHashMap::default()),
            samplers: Mutex::new(FxHashMap::default()),
            queries: query::Pools::new(gpu)?,
            gpu_times: GpuTimes::default(),
            spare: Spare::default(),
            finished: AtomicU64::new(0),
            blend_states: Kept::default(),
            layouts: Kept::default(),
            default_sampler,
            pending: Mutex::new(Pending::default()),
            frame: AtomicU64::new(1),
            garbage: Mutex::default(),
            done: OnceLock::new(),
        };
        let device: &'static Self = Box::leak(Box::new(device));
        device.workers.start(device)?;
        let (done, received) = channel();
        let (wanted, asked) = sync_channel(1);
        thread::Builder::new()
            .name("ffxivk-clean".into())
            .spawn(move || device.clean(&received, &wanted))?;
        thread::Builder::new()
            .name("ffxivk-reserve".into())
            .spawn(move || {
                for (size, bytes) in asked {
                    // Without it, textures stay where they are.
                    _ = device.images(Lodging::Remote).reserve(size, bytes);
                }
            })?;
        // Nobody else sets it.
        _ = device.done.set(done);
        Ok(device)
    }

    /// Frees what the GPU is done with, and keeps an eye on how much memory is left. Both take a while, and the thread that
    /// finds out that the GPU is done is the one that the game waits for.
    ///
    /// `wanted` has another thread find memory of the CPU, for a texture of this size and for this many bytes in all. That can
    /// take so long that nothing should wait for it.
    fn clean(&self, done: &Receiver<Vec<Garbage>>, wanted: &SyncSender<(u64, u64)>) {
        /// The kernel has to be asked for it.
        const EVERY: Duration = Duration::from_millis(10);
        /// As much as moves in two frames when there is too little memory.
        const MUCH: u64 = 128 << 20;
        let mut asked = Instant::now();
        while let Ok(first) = done.recv() {
            for garbage in iter::once(first).chain(done.try_iter()).flatten() {
                // SAFETY: `finished` only sends what the GPU is done with, in the order in which it was thrown away.
                unsafe { self.free(garbage) };
            }
            if asked.elapsed() < EVERY {
                continue;
            }
            self.budget.ask(self.gpu);
            let size = self.unlodged.swap(0, Ordering::Relaxed);
            let is_short = self.budget.missing() > 0;
            let has_remote = self.images(Lodging::Remote).has_images();
            if size != 0 || self.budget.is_tight() || has_remote {
                let bytes = if is_short { MUCH } else { 1 };
                if wanted.try_send((size.max(1), bytes)).is_err() {
                    // It is still busy.
                    self.unlodged.fetch_max(size, Ordering::Relaxed);
                }
            }
            asked = Instant::now();
        }
    }

    pub(crate) const fn pool(&self, home: Home) -> &BufferPool {
        &self.buffers[home as usize]
    }

    pub(crate) const fn images(&self, lodging: Lodging) -> &ImagePool {
        &self.images[lodging as usize]
    }

    /// A new image where there is room for it.
    fn image(&self, spec: &ImageSpec, bytes: u64) -> Result<(Lodging, Image)> {
        let create = |lodging| {
            let image = spec.with_info(|info| self.images(lodging).create(info))?;
            Ok((lodging, image))
        };
        if !spec.can_move() {
            return create(Lodging::Fixed);
        }
        let local = self.images(Lodging::Local);
        if let Some(image) = spec.with_info(|info| local.create_in_place(info))? {
            return Ok((Lodging::Local, image));
        }
        let new = bytes.max(NEW_BLOCK);
        if !self.budget.has_room(new)
            && let Ok(remote) = create(Lodging::Remote)
        {
            return Ok(remote);
        }
        self.budget.took(new);
        create(Lodging::Local)
    }

    /// Lets others use a texture that is complete. From now on, it can move to where there is room for it.
    pub fn share(&self, texture: Texture) -> Arc<Texture> {
        let texture = Arc::new(texture);
        if texture.spec.can_move() {
            lock(&self.arrivals).push(Arc::downgrade(&texture));
        }
        texture
    }

    /// Has an image get its layout in front of the current frame.
    pub(crate) fn expect(&self, image: vk::Image, aspects: vk::ImageAspectFlags) {
        lock(&self.pending).images.push((image, aspects));
    }

    /// Waits until every shader and pipeline that was asked for is compiled.
    pub fn finish_compiling(&self) {
        self.workers.finish();
    }

    pub(crate) fn discard(&self, garbage: impl IntoIterator<Item = Garbage>) {
        let mut garbage = garbage.into_iter().peekable();
        if garbage.peek().is_some() {
            let mut all = lock(&self.garbage);
            // With the lock, so that they are in order.
            let frame = self.current();
            all.extend(garbage.map(|garbage| (frame, garbage)));
        }
    }

    /// Drops something once the GPU is done with the frame that is being made.
    pub fn discard_later(&self, thing: impl Any + Send) {
        self.discard([Garbage::Other(Box::new(thing))]);
    }

    /// Draws flat triangles to pictures in this format, with a texture that [`Building::number`] names. Whoever has it drops it
    /// with [`Self::discard_later`].
    ///
    /// [`Building::number`]: crate::builder::Building::number
    pub fn painter(&self, format: vk::Format) -> Result<triangles::Painter> {
        triangles::Painter::new(self.gpu, self.heaps.strides(), format)
    }

    /// How many bytes there are for buffers and textures in the GPU's memory, and for buffers in the CPU's.
    pub fn memory(&self) -> [u64; 3] {
        let buffers = |memory| {
            let homes = Home::ALL.into_iter().filter(|home| home.memory() == memory);
            homes.map(|home| self.pool(home).size()).sum()
        };
        let images = self.images(Lodging::Local).size() + self.images(Lodging::Fixed).size();
        [buffers(Memory::Upload), images, buffers(Memory::Cached)]
    }

    /// How many bytes there are for textures that the GPU reads over the bus, and how many of the GPU's memory are free, if
    /// the driver says that.
    pub fn overflow(&self) -> (u64, Option<u64>) {
        let free = Some(self.budget.free()).filter(|free| *free != u64::MAX);
        (self.images(Lodging::Remote).size(), free)
    }

    /// How many bytes of textures moved out of the GPU's memory and into it since the last time.
    pub fn take_moved(&self) -> [u64; 2] {
        self.moved
            .each_ref()
            .map(|moved| moved.swap(0, Ordering::Relaxed))
    }

    /// Whether the GPU is done with everything that this frame used.
    pub(crate) fn is_finished(&self, frame: u64) -> bool {
        frame <= self.finished.load(Ordering::Acquire)
    }

    /// Somebody recorded this frame, and needs it no more.
    pub fn recycle(&self, frame: Frame) {
        self.spare.give_back(frame);
    }

    /// The number of the frame that is being made.
    pub fn current(&self) -> u64 {
        self.frame.load(Ordering::Acquire)
    }

    /// Frees what was thrown away up to this frame.
    ///
    /// # Safety
    /// The GPU is done with this frame and all before it.
    pub unsafe fn finished(&self, frame: u64) {
        self.finished.fetch_max(frame, Ordering::AcqRel);
        let done: Vec<_> = {
            let mut garbage = lock(&self.garbage);
            let done = garbage.iter().take_while(|(since, _)| *since <= frame);
            let count = done.count();
            garbage.drain(..count).map(|(_, garbage)| garbage).collect()
        };
        // What the others are can depend on the thread that lets go of them. They can throw away more, so nothing is locked.
        let (others, done): (Vec<_>, Vec<_>) = done
            .into_iter()
            .partition(|garbage| matches!(garbage, Garbage::Other(_)));
        drop(others);
        let sent = match self.done.get() {
            Some(cleaner) => cleaner.send(done).map_err(|unsent| unsent.0),
            None => Err(done),
        };
        for garbage in sent.err().into_iter().flatten() {
            // SAFETY: the caller guarantees that the GPU is done with it. Whatever used it was thrown away before it, or at
            // the same time.
            unsafe { self.free(garbage) };
        }
    }

    /// # Safety
    /// The GPU is done with it, and with whatever used it.
    unsafe fn free(&self, garbage: Garbage) {
        // SAFETY: the caller guarantees it, and each thing came from where it goes back to.
        unsafe {
            match garbage {
                Garbage::Buffer(home, piece) => self.pool(home).give_back(piece),
                Garbage::Image(lodging, image) => {
                    let gone = self.images(lodging).destroy(image);
                    if lodging != Lodging::Remote {
                        self.budget.gave_back(gone);
                    }
                }
                Garbage::Leaving(image) => {
                    let size = image.size();
                    self.budget
                        .gave_back(self.images(Lodging::Local).destroy(image));
                    self.leaving.fetch_sub(size, Ordering::Relaxed);
                }
                Garbage::View(view) => self.gpu.device().destroy_image_view(view, None),
                Garbage::Descriptor(number) => self.heaps.give_back(number),
                Garbage::Answer(kind, number) => self.queries.give_back(kind, number),
                Garbage::Other(_) => {}
            }
        }
    }

    /// Ends the frame that is being made, and returns its number. Records what has to happen in front of it: new images get
    /// their layout, and textures their contents.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering. It runs right before the frame's own commands.
    pub unsafe fn end_frame(&self, commands: vk::CommandBuffer) -> u64 {
        // With the lock, nothing can be made in the old frame and get its layout in the new one. It could be gone by then.
        let mut pending = lock(&self.pending);
        let Pending { images, copies } = std::mem::take(&mut *pending);
        let mut garbage = lock(&self.garbage);
        let frame = self.frame.fetch_add(1, Ordering::AcqRel);
        let copies: Vec<_> = copies
            .into_iter()
            .map(|(image, home, piece, regions)| {
                let slice = piece.slice;
                garbage.push_back((frame, Garbage::Buffer(home, piece)));
                (image, slice, regions)
            })
            .collect();
        drop(garbage);
        drop(pending);
        let barriers: Vec<_> = images
            .iter()
            .map(|(image, aspects)| {
                vk::ImageMemoryBarrier2::default()
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                    .new_layout(LAYOUT)
                    .image(*image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: *aspects,
                        base_mip_level: 0,
                        level_count: vk::REMAINING_MIP_LEVELS,
                        base_array_layer: 0,
                        layer_count: vk::REMAINING_ARRAY_LAYERS,
                    })
            })
            .collect();
        // SAFETY: the caller guarantees the command buffer. The images are alive, because throwing one away takes until the
        // GPU is done with the current frame. Each slice has the data for its copies.
        unsafe {
            if !barriers.is_empty() {
                let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                self.gpu.device().cmd_pipeline_barrier2(commands, &info);
            }
            let mut untouched: FxHashSet<_> = images.iter().map(|(image, _)| *image).collect();
            for (image, slice, regions) in &copies {
                if !untouched.remove(image) {
                    self.gpu.full_barrier(commands);
                }
                let info = vk::CopyBufferToImageInfo2::default()
                    .src_buffer(slice.buffer)
                    .dst_image(*image)
                    .dst_image_layout(LAYOUT)
                    .regions(regions);
                self.gpu.device().cmd_copy_buffer_to_image2(commands, &info);
            }
            if !copies.is_empty() {
                self.gpu.full_barrier(commands);
            }
        }
        frame
    }

    /// Replaces the contents of a texture before the next frame. `data` is as D3D11 lays it out, all parts in order and
    /// without padding.
    pub fn fill(&self, texture: &Texture, data: &[u8]) -> Result<()> {
        if data.len() as u64 != texture.shape.bytes() {
            return Err(format!("{} bytes for {:?}", data.len(), texture.shape).into());
        }
        if !texture.is_packed() && texture.copy_size() == data.len() as u64 {
            return self.fill_with(texture, data);
        }
        self.fill_with(texture, &texture.to_vulkan(data))
    }

    /// Upload separate D3D11 subresources without first joining them into a temporary texture.
    /// Each part has tight rows. The buffer offsets already account for alignment between parts.
    pub fn fill_parts(&self, texture: &Texture, parts: &[Cow<'_, [u8]>]) -> Result<()> {
        if parts.len() != texture.shape.parts() as usize {
            return Err("wrong number of texture parts".into());
        }
        for (index, part) in (0..).zip(parts) {
            let bytes: usize = texture.shape.extent(index, None).iter().product();
            if part.len() != bytes || bytes > (u32::MAX - 3) as usize {
                return Err(format!(
                    "{} bytes for part {index} of {:?}",
                    part.len(),
                    texture.shape
                )
                .into());
            }
        }
        if texture.is_packed() {
            return self.fill(texture, &parts.concat());
        }
        self.upload(texture, texture.copy_size(), |slice, copies| {
            for (part, copy) in parts.iter().zip(copies) {
                let to = slice.after(copy.buffer_offset - slice.offset);
                // SAFETY: the piece is new and each part fits its own copy region.
                unsafe { to.write(part) };
            }
        })
    }

    /// The same, with data in the form that [`Texture::copies`] describes.
    pub fn fill_with(&self, texture: &Texture, data: &[u8]) -> Result<()> {
        self.upload(texture, data.len() as u64, |slice, _| {
            // SAFETY: the piece is new.
            unsafe { slice.write(data) };
        })
    }

    fn upload(
        &self,
        texture: &Texture,
        size: u64,
        write: impl FnOnce(Slice, &[vk::BufferImageCopy2<'_>]),
    ) -> Result<()> {
        // When there is little of the GPU's memory left, it is better used for the texture itself.
        let homes = if self.budget.has_room(NEW_BLOCK.max(size)) {
            [Home::Filling, Home::ChangingCached]
        } else {
            [Home::ChangingCached, Home::Filling]
        };
        let take = |home| Ok::<_, Box<dyn std::error::Error>>((home, self.pool(home).take(size)?));
        let (home, piece) = take(homes[0]).or_else(|_| take(homes[1]))?;
        let slice = piece.slice;
        let regions = texture.copies(slice.offset);
        write(slice, &regions);
        let copy = (texture.image(), home, piece, regions);
        lock(&self.pending).copies.push(copy);
        Ok(())
    }

    /// `D3D11_TEXTURE2D_DESC` and the like, for a texture that only the CPU uses.
    pub fn create_staging(&'static self, shape: Shape, data: Option<&[u8]>) -> Result<Staging> {
        let (parts, size) = Staging::lay_out(shape)?;
        if data.is_some_and(|data| (data.len() as u64) < shape.bytes()) {
            return Err("not enough data".into());
        }
        let pool = self.pool(Home::LastingCached);
        // 32 bits of depth and 8 of stencil for each texel.
        let unpacked = match shape {
            Shape::Texture {
                format: 44..=47, ..
            } if parts.len() == 1 => Some(pool.take(size / 4 * 5)?),
            _ => None,
        };
        let piece = pool.take(size);
        if piece.is_err() {
            self.discard(unpacked.map(|piece| Garbage::Buffer(Home::LastingCached, piece)));
            return Err("no memory for a texture that the CPU uses".into());
        }
        let piece = piece?;
        if let Some(data) = data {
            let mut rest = data;
            for (index, part) in (0..).zip(&parts) {
                let bytes = shape.extent(index, None).iter().product();
                let (data, after) = rest.split_at_checked(bytes).ok_or("not enough data")?;
                rest = after;
                // SAFETY: the piece is new.
                unsafe { piece.slice.after(part.offset).write(data) };
            }
        }
        Ok(Staging {
            device: self,
            unpacked,
            is_unpacked: Held::default(),
            shape,
            parts,
            slice: piece.slice,
            piece: Some(piece),
            uses: Held::default(),
            used: Held::default(),
        })
    }

    /// `D3D11_BUFFER_DESC`
    pub fn create_buffer(&'static self, words: &[u32; 6], data: Option<&[u8]>) -> Result<Buffer> {
        let [size, usage, bind, _, _, stride] = *words;
        // The game reads some of the vertices and indices that it writes, which takes too long over the bus.
        let home = match usage {
            USAGE_STAGING => Home::LastingCached,
            USAGE_DYNAMIC if bind & BIND_GEOMETRY != 0 => Home::ChangingCached,
            USAGE_DYNAMIC => Home::Changing,
            _ => Home::Lasting,
        };
        let is_unordered = bind & BIND_UNORDERED_ACCESS != 0;
        if is_unordered && matches!(usage, USAGE_DYNAMIC | USAGE_STAGING) {
            return Err("a buffer that both shaders and the CPU write to".into());
        }
        if let Some(data) = data
            && data.len() != size as usize
        {
            return Err(format!("{} bytes for a buffer of {size}", data.len()).into());
        }
        let piece = self.pool(home).take(u64::from(size))?;
        if let Some(data) = data {
            // SAFETY: the piece is new.
            unsafe { piece.slice.write(data) };
        }
        let unit_quad = if home == Home::Lasting && !is_unordered {
            data.map_or(0, unit_quad_winding)
        } else {
            0
        };
        Ok(Buffer {
            device: self,
            home,
            size,
            stride,
            is_written: Held::new(is_unordered),
            is_unordered,
            is_staging: usage == USAGE_STAGING,
            used: Held::default(),
            slice: Held::new(piece.slice),
            place: Held::new(Some(piece)),
            spent: Held::default(),
            left: Held::default(),
            former: Held::default(),
            constants: Held::default(),
            uses: Held::default(),
            unit_quad: AtomicI8::new(unit_quad),
        })
    }

    /// `D3D11_TEXTURE1D_DESC`, `D3D11_TEXTURE2D_DESC` or `D3D11_TEXTURE3D_DESC`
    pub fn create_texture(&'static self, dimension: Dimension, words: &[u32]) -> Result<Texture> {
        self.make_texture(dimension, words, |spec, bytes| {
            let (lodging, image) = self.image(spec, bytes)?;
            Ok((lodging, image, true))
        })
    }

    /// Opens a texture that DXVK made in another process, with that process's `D3D11_TEXTURE2D_DESC` and the system's number for
    /// the memory. It never moves.
    ///
    /// # Safety
    /// This is what the texture was made with.
    pub unsafe fn open_texture(&'static self, words: &[u32], number: u32) -> Result<Arc<Texture>> {
        let texture = self.make_texture(Dimension::Two, words, |spec, _| {
            // Vulkan only promises that both see the same picture if both images are made alike.
            let family = words
                .get(4)
                .map_or(&[][..], |dxgi| format::with_srgb(*dxgi));
            if family.is_empty() {
                return Err("a shared texture in an unusual format".into());
            }
            let flags = spec.flags & !vk::ImageCreateFlags::EXTENDED_USAGE;
            let spec = ImageSpec {
                family,
                flags: flags | vk::ImageCreateFlags::MUTABLE_FORMAT,
                ..*spec
            };
            let images = self.images(Lodging::Fixed);
            // SAFETY: the caller guarantees it.
            let image = spec.with_info(|info| unsafe { images.adopt(info, number) })?;
            // It is the other process's memory, but this one is given back when the texture goes away.
            self.budget.took(image.size());
            // It has its layout, and a picture in it.
            Ok((Lodging::Fixed, image, false))
        })?;
        Ok(Arc::new(texture))
    }

    /// `image` makes the image, and says whether it is a new one.
    fn make_texture(
        &'static self,
        dimension: Dimension,
        words: &[u32],
        image: impl FnOnce(&ImageSpec, u64) -> Result<(Lodging, Image, bool)>,
    ) -> Result<Texture> {
        let (shape, kind, flags) = match dimension {
            Dimension::One => (
                Shape::texture_1d(words),
                vk::ImageType::TYPE_1D,
                words.get(5).zip(words.get(7)),
            ),
            Dimension::Two => (
                Shape::texture_2d(words),
                vk::ImageType::TYPE_2D,
                words.get(8).zip(words.get(10)),
            ),
            Dimension::Three => (
                Shape::texture_3d(words),
                vk::ImageType::TYPE_3D,
                words.get(6).zip(words.get(8)),
            ),
        };
        let shape = shape.ok_or("an unusual kind of texture")?;
        let (bind, misc) = flags.ok_or("a description that is cut short")?;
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
        let is_depth = bind & BIND_DEPTH_STENCIL != 0;
        let format = format::image(dxgi, is_depth).ok_or_else(|| format!("DXGI format {dxgi}"))?;
        let family = if is_depth {
            &[]
        } else if self.options.has_srgb_targets && bind & BIND_RENDER_TARGET != 0 {
            match format::with_srgb(dxgi) {
                [] => format::family(dxgi),
                both => both,
            }
        } else {
            format::family(dxgi)
        };
        let is_packed = format == format::DEPTH_STENCIL;
        // Copies of a part of it are not possible in D3D11, and the game has no such texture with more than one part.
        let can_round = is_packed && kind == vk::ImageType::TYPE_2D && shape.parts() == 1;
        let is_copy_target = is_packed && !is_depth && !self.options.keeps_depth_bits;
        if is_copy_target && !can_round {
            return Err("24-bit depth in an unusual kind of texture".into());
        }
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (is_wanted, wanted) in [
            // Rounded copies read the texture that they come from in a shader.
            (
                bind & BIND_SHADER_RESOURCE != 0 || is_packed,
                vk::ImageUsageFlags::SAMPLED,
            ),
            (
                bind & BIND_RENDER_TARGET != 0,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ),
            (
                is_depth || is_copy_target,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ),
            (
                bind & BIND_UNORDERED_ACCESS != 0,
                vk::ImageUsageFlags::STORAGE,
            ),
        ] {
            if is_wanted {
                usage |= wanted;
            }
        }
        let has_cubes = misc & MISC_TEXTURE_CUBE != 0;
        let mut flags = vk::ImageCreateFlags::empty();
        if has_cubes {
            if width != height || !layers.is_multiple_of(6) {
                return Err("a cube without six equal sides".into());
            }
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if kind == vk::ImageType::TYPE_3D && bind & BIND_RENDER_TARGET != 0 {
            // Targets show slices of it.
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        if !family.is_empty() {
            // Not every one of the formats has to allow every use.
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        let spec = ImageSpec {
            flags,
            kind,
            format,
            family,
            extent: vk::Extent3D {
                width,
                height,
                depth,
            },
            mips,
            layers,
            usage,
        };
        let (lodging, image, is_new) = image(&spec, shape.bytes())?;
        let mut texture = Texture {
            generation: AtomicU32::new(0),
            uses: Held::default(),
            device: self,
            image: AtomicU64::new(image.image.as_raw()),
            held: Mutex::new(Some((lodging, image))),
            spec,
            shape,
            format,
            family,
            kind,
            has_cubes,
            is_depth,
            usage,
            rounds: Rounding::Nothing,
        };
        if is_new {
            self.expect(texture.image(), texture.aspects());
        }
        if can_round && !self.options.keeps_depth_bits {
            let part = |dxgi| {
                let kind = vk::DescriptorType::SAMPLED_IMAGE;
                let view = vk::ImageViewType::TYPE_2D;
                let shown = self.descriptor(&texture, dxgi, view, Shows::part(0, 0), kind);
                shown.map(|shown| shown.number)
            };
            let depth = part(DEPTH_PART)?;
            let stencil = part(STENCIL_PART);
            let stencil = stencil.inspect_err(|_| self.discard([Garbage::Descriptor(depth)]))?;
            let parts = [depth, stencil];
            // From here on, they go when the texture does.
            texture.rounds = Rounding::From(parts);
            if is_copy_target {
                let view = self.view(&texture, format, texture.aspects(), Shows::part(0, 0))?;
                texture.rounds = Rounding::To(parts, view);
            }
        }
        Ok(texture)
    }

    /// Whether textures of this format can have all of these uses.
    pub fn allows(&self, format: vk::Format, usage: vk::ImageUsageFlags) -> bool {
        use vk::{FormatFeatureFlags2 as Can, ImageUsageFlags as Usage};
        let needed = [
            (Usage::SAMPLED, Can::SAMPLED_IMAGE),
            (Usage::STORAGE, Can::STORAGE_IMAGE),
            (Usage::COLOR_ATTACHMENT, Can::COLOR_ATTACHMENT),
            (
                Usage::DEPTH_STENCIL_ATTACHMENT,
                Can::DEPTH_STENCIL_ATTACHMENT,
            ),
        ];
        let needed = needed.into_iter().filter(|(one, _)| usage.contains(*one));
        self.gpu
            .supports(format, needed.fold(Can::empty(), |all, (_, can)| all | can))
    }

    /// Whether draws can blend with textures of this format.
    pub fn can_blend(&self, format: vk::Format) -> bool {
        self.gpu
            .supports(format, vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND)
    }

    /// Whether the GPU can average texels of this format.
    pub(crate) fn can_scale(&self, format: vk::Format) -> bool {
        use vk::FormatFeatureFlags2 as Can;
        let needed = Can::BLIT_SRC | Can::BLIT_DST | Can::SAMPLED_IMAGE_FILTER_LINEAR;
        self.gpu.supports(format, needed)
    }

    /// A view for rendering to it. The parts have to exist.
    fn view(
        &self,
        texture: &Texture,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        shows: Shows,
    ) -> Result<vk::ImageView> {
        let usage = if aspect == vk::ImageAspectFlags::COLOR {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        } else {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        };
        if !texture.can_be_seen_as(format, usage) {
            return Err(format!("a target of {format:?} on {:?}", texture.format).into());
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .push(&mut usage)
            .image(texture.image())
            .view_type(if shows.layers == 1 {
                vk::ImageViewType::TYPE_2D
            } else {
                vk::ImageViewType::TYPE_2D_ARRAY
            })
            .format(format)
            .subresource_range(subresources(aspect, shows));
        // SAFETY: the image is alive.
        Ok(unsafe { self.gpu.device().create_image_view(&info, None) }?)
    }

    pub(crate) fn descriptor(
        &self,
        texture: &Texture,
        dxgi: u32,
        view_type: vk::ImageViewType,
        shows: Shows,
        kind: vk::DescriptorType,
    ) -> Result<Numbered> {
        use vk::ImageViewType as Shown;
        let shows = texture.shown(shows, false)?;
        let fits = match view_type {
            Shown::TYPE_1D | Shown::TYPE_1D_ARRAY => texture.kind == vk::ImageType::TYPE_1D,
            Shown::TYPE_3D => texture.kind == vk::ImageType::TYPE_3D,
            Shown::CUBE | Shown::CUBE_ARRAY => texture.has_cubes && shows.layers.is_multiple_of(6),
            _ => texture.kind == vk::ImageType::TYPE_2D,
        };
        if !fits {
            return Err("a view of another kind of texture".into());
        }
        let view = format::view(dxgi, texture.is_depth)
            .ok_or_else(|| format!("a view of DXGI format {dxgi}"))?;
        if view.aspect.as_raw().count_ones() != 1 {
            return Err("a view of depth and stencil at once".into());
        }
        let usage = if kind == vk::DescriptorType::STORAGE_IMAGE {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::SAMPLED
        };
        if !texture.can_be_seen_as(view.format, usage) {
            return Err(format!("a view of {:?} for {usage:?}", texture.format).into());
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        // Until the descriptor is there, the texture must not move.
        let _held = lock(&texture.held);
        let info = vk::ImageViewCreateInfo::default()
            .push(&mut usage)
            .image(texture.image())
            .view_type(view_type)
            .format(view.format)
            .components(view.components)
            .subresource_range(subresources(view.aspect, shows));
        // SAFETY: views hold on to their texture, so the image lives as long as the descriptor. If the texture moves, nobody
        // uses the descriptor any more. The callers name a kind that is for images.
        let number = unsafe { self.heaps.image(&info, kind) }?;
        Ok(Numbered {
            number,
            generation: texture.generation.load(Ordering::Relaxed),
        })
    }

    fn texture_view(
        &self,
        texture: &Arc<Texture>,
        dxgi: u32,
        view: vk::ImageViewType,
        shows: Shows,
        kind: vk::DescriptorType,
    ) -> Result<View> {
        Ok(View::Texture(TextureView {
            shown: Held::new(self.descriptor(texture, dxgi, view, shows, kind)?),
            dxgi,
            shows: texture.shown(shows, false)?,
            texture: texture.clone(),
            kind,
            view,
            format: format::view(dxgi, texture.is_depth).map_or(texture.format, |view| view.format),
        }))
    }

    /// `D3D11_SHADER_RESOURCE_VIEW_DESC` of a texture
    pub fn create_resource_view(&self, texture: &Arc<Texture>, words: &[u32; 6]) -> Result<View> {
        let [dxgi, dimension, level, levels, layer, layers] = *words;
        // The faces of so many cubes are more than any texture has.
        let faces = layers.saturating_mul(6);
        let (view, layer, layers) = match dimension {
            2 => (vk::ImageViewType::TYPE_1D, 0, 1),
            3 => (vk::ImageViewType::TYPE_1D_ARRAY, layer, layers),
            4 => (vk::ImageViewType::TYPE_2D, 0, 1),
            5 => (vk::ImageViewType::TYPE_2D_ARRAY, layer, layers),
            8 => (vk::ImageViewType::TYPE_3D, 0, 1),
            9 => (vk::ImageViewType::CUBE, 0, 6),
            10 => (vk::ImageViewType::CUBE_ARRAY, layer, faces),
            _ => return Err(format!("dimension {dimension}").into()),
        };
        let shows = Shows {
            level,
            levels,
            layer,
            layers,
        };
        let kind = vk::DescriptorType::SAMPLED_IMAGE;
        self.texture_view(texture, dxgi, view, shows, kind)
    }

    /// `D3D11_UNORDERED_ACCESS_VIEW_DESC` of a texture
    pub fn create_unordered_view(&self, texture: &Arc<Texture>, words: &[u32; 5]) -> Result<View> {
        let [dxgi, dimension, level, first, count] = *words;
        let (view, layer, layers) = match dimension {
            2 => (vk::ImageViewType::TYPE_1D, 0, 1),
            3 => (vk::ImageViewType::TYPE_1D_ARRAY, first, count),
            4 => (vk::ImageViewType::TYPE_2D, 0, 1),
            5 => (vk::ImageViewType::TYPE_2D_ARRAY, first, count),
            8 => {
                let Shape::Texture { size, .. } = texture.shape else {
                    return Err("not a texture".into());
                };
                if first != 0 || count < mip(size, level)[2] {
                    return Err("a view of some slices".into());
                }
                (vk::ImageViewType::TYPE_3D, 0, 1)
            }
            _ => return Err(format!("dimension {dimension}").into()),
        };
        let shows = Shows {
            level,
            levels: 1,
            layer,
            layers,
        };
        let kind = vk::DescriptorType::STORAGE_IMAGE;
        self.texture_view(texture, dxgi, view, shows, kind)
    }

    /// `D3D11_UNORDERED_ACCESS_VIEW_DESC` of a buffer
    pub fn create_unordered_buffer_view(
        &self,
        buffer: &Arc<Buffer>,
        words: &[u32; 5],
    ) -> Result<View> {
        if !buffer.is_unordered {
            return Err("a view for shaders to write to a buffer that they can only read".into());
        }
        self.create_buffer_view(buffer, words)
    }

    /// A view of a buffer for shaders to read. The numbers after the dimension are the first element, the count and flags.
    pub fn create_buffer_view(&self, buffer: &Arc<Buffer>, words: &[u32]) -> Result<View> {
        const RAW: u32 = 1;
        let (first, count, flags) = match *words {
            // `D3D11_SRV_DIMENSION_BUFFER` has no flags, and `D3D11_SRV_DIMENSION_BUFFEREX` does.
            [_, 1, first, count, _, _] => (first, count, 0),
            [_, 11, first, count, flags, _] | [_, 1, first, count, flags] => (first, count, flags),
            _ => return Err("a view of a buffer in an unusual dimension".into()),
        };
        if flags & !RAW != 0 {
            return Err("a buffer with a hidden counter".into());
        }
        let stride = u64::from(if flags & RAW != 0 { 4 } else { buffer.stride });
        if stride == 0 {
            return Err("a view of a buffer that is neither structured nor raw".into());
        }
        let first = u64::from(first) * stride;
        if !first.is_multiple_of(self.gpu.storage_alignment()) {
            return Err("a view that starts where the GPU cannot".into());
        }
        Ok(View::Buffer(BufferView {
            buffer: buffer.clone(),
            first,
            size: u64::from(count) * stride,
            shown: Held::default(),
            former: Held::default(),
        }))
    }

    /// `D3D11_RENDER_TARGET_VIEW_DESC`
    pub fn create_target(&self, texture: &Arc<Texture>, words: &[u32]) -> Result<Target> {
        let (dxgi, level, layer, layers) = match *words {
            [B8G8R8X8, ..] => return Err("a target without alpha".into()),
            [dxgi, 4, level, ..] => (dxgi, level, 0, 1),
            // Layers, or the slices of a texture with depth.
            [dxgi, 5 | 8, level, layer, layers] => (dxgi, level, layer, layers),
            _ => return Err("a target in an unusual dimension".into()),
        };
        let shows = Shows {
            level,
            levels: 1,
            layer,
            layers,
        };
        if texture.is_depth {
            return Err("a target for colours on a texture for depth".into());
        }
        self.target(texture, dxgi, shows)
    }

    /// `D3D11_DEPTH_STENCIL_VIEW_DESC`
    pub fn create_depth_target(&self, texture: &Arc<Texture>, words: &[u32]) -> Result<Target> {
        let (dxgi, level, layer, layers) = match *words {
            [dxgi, 3, 0, level, ..] => (dxgi, level, 0, 1),
            [dxgi, 4, 0, level, layer, layers] => (dxgi, level, layer, layers),
            [_, 3 | 4, ..] => return Err("a view of depth that forbids writing".into()),
            _ => return Err("a depth target in an unusual dimension".into()),
        };
        let shows = Shows {
            level,
            levels: 1,
            layer,
            layers,
        };
        if !texture.is_depth {
            return Err("a depth target on a texture for colours".into());
        }
        self.target(texture, dxgi, shows)
    }

    fn target(&self, texture: &Arc<Texture>, dxgi: u32, shows: Shows) -> Result<Target> {
        let fits = |view: &ViewFormat| {
            let is_color = view.aspect == vk::ImageAspectFlags::COLOR;
            // Of depth and stencil, only the two together are a target.
            is_color != texture.is_depth && view.aspect == texture.aspects()
        };
        let view = format::view(dxgi, texture.is_depth)
            .filter(fits)
            .ok_or_else(|| format!("a target of DXGI format {dxgi}"))?;
        let Shape::Texture { size, .. } = texture.shape else {
            return Err("not a texture".into());
        };
        let shows = texture.shown(shows, texture.kind == vk::ImageType::TYPE_3D)?;
        let [width, height, _] = mip(size, shows.level);
        Ok(Target {
            attachment: Attachment {
                view: self.view(texture, view.format, view.aspect, shows)?,
                format: view.format,
                extent: vk::Extent2D { width, height },
                layers: shows.layers,
            },
            texture: texture.clone(),
            shows,
            dxgi,
        })
    }

    /// The number of the descriptor for a sampler that the engine packed, or for an empty slot.
    pub(crate) fn sampler(&self, packed: Option<u32>) -> Result<u32> {
        let Some(packed) = packed else {
            return Ok(self.default_sampler);
        };
        Ok(self.create_sampler(&description::sampler(packed))?.0)
    }
}
