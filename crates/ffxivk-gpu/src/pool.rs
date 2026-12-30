//! Memory that is handed out and taken back piece by piece, from any thread.

use crate::{
    gpu::{Gpu, Memory, Result},
    memory::{self, Slice},
};
use ash::{TaggedStructure as _, vk};
use offset_allocator::{Allocation, Allocator};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Pieces are counted in this many bytes, which is enough for constants, vertices, indices, storage and copies of any
/// format.
const UNIT: vk::DeviceSize = 256;
/// As much as drivers ask for with images of any kind.
const IMAGE_ALIGNMENT: vk::DeviceSize = 256 << 10;
/// How a pool gets its memory.
#[derive(Clone, Copy)]
struct Habit {
    /// The size of a block with room for many pieces. One small piece that stays keeps a whole block, so blocks are not larger
    /// than they have to be.
    block: vk::DeviceSize,
    /// What is larger than this gets a block of its own.
    large: vk::DeviceSize,
    /// How many empty blocks stay for what comes next.
    spare: usize,
    /// The most pieces of a block, counting the gaps. The allocator takes 32 bytes of the CPU's memory for each in advance.
    pieces: u32,
}

const OF_GPU: Habit = Habit {
    block: 64 << 20,
    large: 16 << 20,
    spare: 1,
    pieces: 1 << 17,
};
/// Images take at least some kilobytes, and there can be hundreds of these blocks.
const IMAGES_OF_GPU: Habit = Habit {
    pieces: 1 << 14,
    ..OF_GPU
};
/// Linux takes long to find memory of the CPU for the GPU, and lets nobody give work to the GPU in the meantime. On a machine
/// that had been running for a while, that was up to 400 ms for 64 MB, and 137 ms for 3.5 MB. So this asks rarely.
const OF_CPU: Habit = Habit {
    block: 32 << 20,
    large: 16 << 20,
    spare: 2,
    pieces: 1 << 17,
};
/// For textures that the GPU's memory has no room for. No block is for one piece alone, so that there can be memory for each
/// before somebody needs it.
const OVER_THE_BUS: Habit = Habit {
    block: 32 << 20,
    large: vk::DeviceSize::MAX,
    spare: 2,
    pieces: 1 << 14,
};

/// Where a piece is, for giving it back.
#[derive(Clone, Copy)]
struct Place {
    block: usize,
    /// `None` when it has the block for itself.
    allocation: Option<Allocation>,
    size: vk::DeviceSize,
}

/// Memory with room for many pieces, or for one large one.
struct Shared<T> {
    block: T,
    size: vk::DeviceSize,
    /// `None` when it was made for one piece.
    allocator: Option<Allocator>,
    pieces: usize,
    /// How much the pieces take together.
    used: vk::DeviceSize,
    /// It gets nothing new, and goes when it is empty.
    is_closing: bool,
}

/// Blocks of memory of one kind.
struct Blocks<T> {
    habit: Habit,
    blocks: Vec<Option<Shared<T>>>,
}

impl<T: Copy> Blocks<T> {
    const fn new(habit: Habit) -> Self {
        Self {
            habit,
            blocks: Vec::new(),
        }
    }

    /// How many units a piece takes. The allocator does not know alignment, so the piece is large enough to move its start.
    fn units(size: vk::DeviceSize, alignment: vk::DeviceSize) -> Result<u32> {
        let spare = alignment.div_ceil(UNIT).saturating_sub(1);
        Ok(u32::try_from(size.div_ceil(UNIT) + spare)?)
    }

    fn offset(allocation: Allocation, alignment: vk::DeviceSize) -> vk::DeviceSize {
        (vk::DeviceSize::from(allocation.offset) * UNIT).next_multiple_of(alignment)
    }

    /// A piece of a block that is there already and that `fits` accepts, with the block and the offset of the piece in it.
    /// `None` if there is no room.
    fn take_in_place(
        &mut self,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
        fits: impl Fn(&T) -> bool,
    ) -> Result<Option<(T, vk::DeviceSize, Place)>> {
        if size == 0 {
            return Err("nothing to make room for".into());
        }
        if size > self.habit.large {
            return Ok(None);
        }
        let units = Self::units(size, alignment)?;
        let (needed, _) = self.block_for(size, alignment)?;
        // Empty blocks are for what fits nowhere else, and large ones for what is large.
        let mut empty: Option<(vk::DeviceSize, usize)> = None;
        for index in 0..self.blocks.len() {
            let Some(shared) = &mut self.blocks[index] else {
                continue;
            };
            let Some(allocator) = &mut shared.allocator else {
                continue;
            };
            if shared.is_closing || !fits(&shared.block) {
                continue;
            }
            if shared.pieces == 0 {
                let found = (shared.size, index);
                if found.0 >= needed && empty.is_none_or(|empty| found < empty) {
                    empty = Some(found);
                }
            } else if let Some(allocation) = allocator.allocate(units) {
                return Ok(self.place(index, allocation, size, alignment));
            }
        }
        let Some((_, index)) = empty else {
            return Ok(None);
        };
        let shared = self.blocks[index].as_mut();
        let allocator = shared.and_then(|shared| shared.allocator.as_mut());
        let allocation = allocator.and_then(|allocator| allocator.allocate(units));
        Ok(allocation.and_then(|allocation| self.place(index, allocation, size, alignment)))
    }

    /// Notes a piece in a block that is there, and says where it is.
    fn place(
        &mut self,
        index: usize,
        allocation: Allocation,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
    ) -> Option<(T, vk::DeviceSize, Place)> {
        let shared = self.blocks[index].as_mut()?;
        shared.pieces += 1;
        shared.used += size;
        let place = Place {
            block: index,
            allocation: Some(allocation),
            size,
        };
        Some((shared.block, Self::offset(allocation, alignment), place))
    }

    /// The size of a new block for such a piece, and whether others can share it.
    fn block_for(
        &self,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
    ) -> Result<(vk::DeviceSize, bool)> {
        if size > self.habit.large {
            return Ok((size, false));
        }
        let needs = vk::DeviceSize::from(Self::units(size, alignment)?) * UNIT;
        // The allocator knows sizes only to an eighth, and does not find room that could be too small.
        let blocks = (needs + needs / 8).div_ceil(self.habit.block);
        Ok((blocks * self.habit.block, true))
    }

    /// The first piece of a new block of this size, as [`Self::block_for`] says.
    fn take_new(
        &mut self,
        block: T,
        (of_block, is_shared): (vk::DeviceSize, bool),
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
    ) -> Result<(vk::DeviceSize, Place)> {
        let mut shared = Shared {
            block,
            size: of_block,
            allocator: is_shared.then(|| self.allocator(of_block)),
            pieces: 1,
            used: size,
            is_closing: false,
        };
        let allocation = match &mut shared.allocator {
            Some(allocator) => {
                let allocation = allocator.allocate(Self::units(size, alignment)?);
                Some(allocation.ok_or("a piece that is larger than a block")?)
            }
            None => None,
        };
        let place = Place {
            block: self.add(shared),
            allocation,
            size,
        };
        let offset = allocation.map_or(0, |allocation| Self::offset(allocation, alignment));
        Ok((offset, place))
    }

    fn allocator(&self, of_block: vk::DeviceSize) -> Allocator {
        Allocator::with_max_allocs((of_block / UNIT) as u32, self.habit.pieces)
    }

    /// The size of the largest block with nothing in it, and of all of them together.
    fn empty(&self) -> [vk::DeviceSize; 2] {
        let blocks = self.blocks.iter().flatten();
        let empty = blocks.filter(|shared| shared.pieces == 0 && !shared.is_closing);
        empty.fold([0; 2], |[largest, all], shared| {
            [largest.max(shared.size), all + shared.size]
        })
    }

    /// Adds a block with nothing in it.
    fn add_empty(&mut self, block: T, of_block: vk::DeviceSize) {
        let allocator = Some(self.allocator(of_block));
        self.add(Shared {
            block,
            size: of_block,
            allocator,
            pieces: 0,
            used: 0,
            is_closing: false,
        });
    }

    /// Has shared blocks close until those that do have this many bytes together, and starts with those that have the least in
    /// them. Returns the ones that were empty, which are gone, and the bytes of the others and of these.
    fn close(&mut self, bytes: vk::DeviceSize) -> (Vec<T>, Closed) {
        let blocks = self.blocks.iter().flatten();
        let mut closed = Closed {
            closing: blocks
                .filter(|shared| shared.is_closing)
                .map(|shared| shared.size)
                .sum(),
            gone: 0,
        };
        let mut empty = Vec::new();
        while closed.closing + closed.gone < bytes {
            let shared = self.blocks.iter().enumerate();
            let open = shared.filter_map(|(index, shared)| {
                let shared = shared.as_ref()?;
                (shared.allocator.is_some() && !shared.is_closing).then_some((shared.used, index))
            });
            let Some((_, index)) = open.min() else { break };
            let slot = &mut self.blocks[index];
            match slot {
                Some(shared) if shared.pieces != 0 => {
                    shared.is_closing = true;
                    closed.closing += shared.size;
                }
                _ => {
                    let shared = slot.take();
                    closed.gone += shared.as_ref().map_or(0, |shared| shared.size);
                    empty.extend(shared.map(|shared| shared.block));
                }
            }
        }
        (empty, closed)
    }

    fn reopen(&mut self) {
        for shared in self.blocks.iter_mut().flatten() {
            shared.is_closing = false;
        }
    }

    /// Returns the number of the new block.
    fn add(&mut self, shared: Shared<T>) -> usize {
        let free = self.blocks.iter().position(Option::is_none);
        let index = free.unwrap_or(self.blocks.len());
        if free.is_none() {
            self.blocks.push(None);
        }
        self.blocks[index] = Some(shared);
        index
    }

    /// Returns the block and its size if nothing is left in it, and enough others are empty.
    fn give_back(&mut self, place: Place) -> Option<(T, vk::DeviceSize)> {
        let shared = self.blocks[place.block].as_mut()?;
        shared.pieces -= 1;
        shared.used -= place.size;
        if let (Some(allocator), Some(allocation)) = (&mut shared.allocator, place.allocation) {
            allocator.free(allocation);
            if shared.is_closing {
                let is_over = shared.pieces == 0;
                return is_over.then(|| self.remove(place.block)).flatten();
            }
            let is_empty = |shared: &Shared<T>| shared.allocator.is_some() && shared.pieces == 0;
            if self
                .blocks
                .iter()
                .flatten()
                .filter(|shared| is_empty(shared))
                .count()
                <= self.habit.spare
            {
                return None;
            }
            if !self.blocks[place.block].as_ref().is_some_and(is_empty) {
                return None;
            }
        }
        self.remove(place.block)
    }

    fn remove(&mut self, index: usize) -> Option<(T, vk::DeviceSize)> {
        let shared = self.blocks[index].take();
        shared.map(|shared| (shared.block, shared.size))
    }

    /// The size of all blocks together.
    fn size(&self) -> vk::DeviceSize {
        self.blocks.iter().flatten().map(|shared| shared.size).sum()
    }
}

/// What came of [`ImagePool::close`], in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Closed {
    /// Of all blocks that go once nothing is left in them.
    pub closing: vk::DeviceSize,
    /// Of those that went right away.
    pub gone: vk::DeviceSize,
}

/// A piece with its block and its offset in that. `make` makes a new block of the given size if there is no room, and `free`
/// frees it again.
fn take<T: Copy>(
    blocks: &Mutex<Blocks<T>>,
    (size, alignment): (vk::DeviceSize, vk::DeviceSize),
    fits: impl Fn(&T) -> bool,
    make: impl FnOnce(vk::DeviceSize) -> Result<T>,
    free: impl FnOnce(T),
) -> Result<(T, vk::DeviceSize, Place)> {
    let new = {
        let mut blocks = lock(blocks);
        if let Some(taken) = blocks.take_in_place(size, alignment, fits)? {
            return Ok(taken);
        }
        blocks.block_for(size, alignment)?
    };
    // Without the lock, because it can take long, and there can be room for what others need. Two threads can both make one.
    let block = make(new.0)?;
    let taken = lock(blocks).take_new(block, new, size, alignment);
    if taken.is_err() {
        free(block);
    }
    let (offset, place) = taken?;
    Ok((block, offset, place))
}

/// Nothing here is left half done by a panic.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A part of a buffer that [`BufferPool`] gave out.
pub struct BufferPiece {
    pub slice: Slice,
    place: Place,
}

/// Parts of buffers in one kind of memory.
pub struct BufferPool {
    gpu: &'static Gpu,
    memory: Memory,
    blocks: Mutex<Blocks<memory::Block>>,
}

impl BufferPool {
    pub const fn new(gpu: &'static Gpu, memory: Memory) -> Self {
        let habit = match memory {
            Memory::Cached => OF_CPU,
            Memory::Device | Memory::Upload => OF_GPU,
            Memory::Remote => OVER_THE_BUS,
        };
        Self {
            gpu,
            memory,
            blocks: Mutex::new(Blocks::new(habit)),
        }
    }

    /// It starts at a multiple of 256 bytes.
    pub fn take(&self, size: vk::DeviceSize) -> Result<BufferPiece> {
        let make = |size| memory::Block::new(self.gpu, size, self.memory, memory::BUFFER_USAGE);
        // SAFETY: nobody has seen the block.
        let free = |block: memory::Block| unsafe { block.free(self.gpu) };
        let taken = take(&self.blocks, (size, UNIT), |_| true, make, free);
        let (block, offset, place) = taken?;
        Ok(BufferPiece {
            slice: block.slice(offset, size),
            place,
        })
    }

    /// How much memory it has, in bytes.
    pub fn size(&self) -> vk::DeviceSize {
        lock(&self.blocks).size()
    }

    /// # Safety
    /// The GPU is done with the piece, and it came from this pool.
    pub unsafe fn give_back(&self, piece: BufferPiece) {
        // As in `ImagePool::destroy`.
        let block = lock(&self.blocks).give_back(piece.place);
        if let Some((block, _)) = block {
            // SAFETY: nothing else was in the block.
            unsafe { block.free(self.gpu) };
        }
    }
}

#[derive(Clone, Copy)]
struct ImageBlock {
    memory: vk::DeviceMemory,
    kind: u32,
}

/// An image with its memory.
pub struct Image {
    pub image: vk::Image,
    needs: vk::MemoryRequirements,
    place: Place,
}

impl Image {
    /// How much memory it takes, in bytes.
    pub const fn size(&self) -> vk::DeviceSize {
        self.place.size
    }

    /// The memory that it asked for. Vulkan promises the same for every image that is made like it.
    pub const fn needs(&self) -> vk::MemoryRequirements {
        self.needs
    }

    /// Whether nothing else is in its block of memory, so that the block goes when the image does.
    pub const fn is_alone(&self) -> bool {
        self.place.allocation.is_none()
    }
}

/// Images in one kind of memory that the CPU does not use.
pub struct ImagePool {
    gpu: &'static Gpu,
    memory: Memory,
    blocks: Mutex<Blocks<ImageBlock>>,
}

impl ImagePool {
    pub const fn new(gpu: &'static Gpu, memory: Memory) -> Self {
        let habit = match memory {
            Memory::Remote => OVER_THE_BUS,
            _ => IMAGES_OF_GPU,
        };
        Self {
            gpu,
            memory,
            blocks: Mutex::new(Blocks::new(habit)),
        }
    }

    fn allocate(&self, bits: u32, size: vk::DeviceSize) -> Result<ImageBlock> {
        let kind = self.gpu.memory_type(bits, self.memory)?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(kind);
        // SAFETY: the info is complete.
        let memory = unsafe { self.gpu.device().allocate_memory(&info, None) }?;
        Ok(ImageBlock { memory, kind })
    }

    /// A new image, for which there can be new memory.
    pub fn create(&self, info: &vk::ImageCreateInfo<'_>) -> Result<Image> {
        let image = self.create_with(info, true)?;
        image.ok_or_else(|| "no memory for an image".into())
    }

    /// An image in memory that another process made for one like it. `number` is what the system calls that memory.
    ///
    /// # Safety
    /// The other image was made with the same info. Its contents stay as they are.
    pub unsafe fn adopt(&self, info: &vk::ImageCreateInfo<'_>, number: u32) -> Result<Image> {
        const KIND: vk::ExternalMemoryHandleTypeFlags =
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT;
        if !self.gpu.can_adopt() {
            return Err("the driver cannot open memory of other processes".into());
        }
        let device = self.gpu.device();
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(KIND);
        let info = (*info).push(&mut external);
        // SAFETY: the infos are complete, and the caller guarantees that the memory is made for such an image.
        unsafe {
            let image = device.create_image(&info, None)?;
            let needs = device.get_image_memory_requirements(image);
            let bind = || -> Result<ImageBlock> {
                let kind = self.gpu.memory_type(needs.memory_type_bits, self.memory)?;
                let mut alone = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let mut adopted = vk::ImportMemoryWin32HandleInfoKHR::default()
                    .handle_type(vk::ExternalMemoryHandleTypeFlagBits::OPAQUE_WIN32_KMT)
                    .handle(number as vk::HANDLE);
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(kind)
                    .push(&mut alone)
                    .push(&mut adopted);
                let memory = device.allocate_memory(&info, None)?;
                let bound = device.bind_image_memory(image, memory, 0);
                bound.inspect_err(|_| device.free_memory(memory, None))?;
                Ok(ImageBlock { memory, kind })
            };
            let block = bind().inspect_err(|_| device.destroy_image(image, None))?;
            let place = Place {
                block: lock(&self.blocks).add(Shared {
                    block,
                    size: needs.size,
                    allocator: None,
                    pieces: 1,
                    used: needs.size,
                    is_closing: false,
                }),
                allocation: None,
                size: needs.size,
            };
            Ok(Image {
                image,
                needs,
                place,
            })
        }
    }

    /// The same without new memory. `None` if there is no room.
    pub fn create_in_place(&self, info: &vk::ImageCreateInfo<'_>) -> Result<Option<Image>> {
        self.create_with(info, false)
    }

    /// The same for an image like one that is there already and has these needs. It is quick to find out that there is no room.
    pub fn create_like(
        &self,
        info: &vk::ImageCreateInfo<'_>,
        needs: vk::MemoryRequirements,
    ) -> Result<Option<Image>> {
        let device = self.gpu.device();
        let fits = |block: &ImageBlock| needs.memory_type_bits >> block.kind & 1 != 0;
        let taken = lock(&self.blocks).take_in_place(needs.size, needs.alignment, fits)?;
        let Some((block, offset, place)) = taken else {
            return Ok(None);
        };
        // SAFETY: the image gets memory of the size, alignment and type that it asks for, which nothing else has.
        let made = unsafe {
            device.create_image(info, None).and_then(|image| {
                let asks = device.get_image_memory_requirements(image);
                let is_same = asks.size <= needs.size
                    && needs.alignment.is_multiple_of(asks.alignment)
                    && asks.memory_type_bits >> block.kind & 1 != 0;
                let bound = if is_same {
                    device.bind_image_memory(image, block.memory, offset)
                } else {
                    Err(vk::Result::ERROR_UNKNOWN)
                };
                bound
                    .inspect_err(|_| device.destroy_image(image, None))
                    .map(|()| image)
            })
        };
        if made.is_err() {
            // Not in one statement, or the lock stays until the memory is free.
            let block = lock(&self.blocks).give_back(place);
            if let Some((block, _)) = block {
                // SAFETY: nothing is in the block.
                unsafe { device.free_memory(block.memory, None) };
            }
        }
        Ok(Some(Image {
            image: made?,
            needs,
            place,
        }))
    }

    fn create_with(&self, info: &vk::ImageCreateInfo<'_>, grows: bool) -> Result<Option<Image>> {
        let device = self.gpu.device();
        // SAFETY: the image gets memory of the size, alignment and type that it asks for, which nothing else has.
        unsafe {
            let image = device.create_image(info, None)?;
            let needs = device.get_image_memory_requirements(image);
            let bits = needs.memory_type_bits;
            let fits = |block: &ImageBlock| bits >> block.kind & 1 != 0;
            let taken = if grows {
                let make = |size| self.allocate(bits, size);
                let free = |block: ImageBlock| device.free_memory(block.memory, None);
                let needs = (needs.size, needs.alignment);
                take(&self.blocks, needs, fits, make, free).map(Some)
            } else {
                lock(&self.blocks).take_in_place(needs.size, needs.alignment, fits)
            };
            let bound = taken.and_then(|taken| {
                let Some((block, offset, place)) = taken else {
                    return Ok(None);
                };
                let bound = device.bind_image_memory(image, block.memory, offset);
                if bound.is_err() {
                    let block = lock(&self.blocks).give_back(place);
                    if let Some((block, _)) = block {
                        device.free_memory(block.memory, None);
                    }
                }
                bound?;
                Ok(Some(Image {
                    image,
                    needs,
                    place,
                }))
            });
            if !matches!(bound, Ok(Some(_))) {
                device.destroy_image(image, None);
            }
            bound
        }
    }

    /// Makes sure that there is a block with nothing in it that has room for an image of this size, and that all such blocks have
    /// so many bytes together. That can take long, but nobody who creates an image has to wait for it.
    pub fn reserve(&self, size: vk::DeviceSize, bytes: vk::DeviceSize) -> Result<()> {
        loop {
            let of_block = {
                let blocks = lock(&self.blocks);
                let (of_block, is_shared) = blocks.block_for(size, IMAGE_ALIGNMENT)?;
                let [largest, all] = blocks.empty();
                if !is_shared || largest >= of_block && all >= bytes {
                    return Ok(());
                }
                of_block
            };
            let block = self.allocate(u32::MAX, of_block)?;
            lock(&self.blocks).add_empty(block, of_block);
        }
    }

    /// Whether images of this size share blocks, so that one can go where others were.
    pub fn shares(&self, size: vk::DeviceSize) -> bool {
        size <= lock(&self.blocks).habit.large
    }

    /// Hands out nothing more from the blocks with the least in them, so that at least this many bytes come back, if there are
    /// as many. A block goes when the last image in it does.
    pub fn close(&self, bytes: vk::DeviceSize) -> Closed {
        let (empty, closed) = lock(&self.blocks).close(bytes);
        for block in empty {
            // SAFETY: nothing was in the block.
            unsafe { self.gpu.device().free_memory(block.memory, None) };
        }
        closed
    }

    /// Hands out room in all blocks again.
    pub fn reopen(&self) {
        lock(&self.blocks).reopen();
    }

    /// Whether the image is in a block that goes once it is empty.
    pub fn is_closing(&self, image: &Image) -> bool {
        let blocks = lock(&self.blocks);
        let shared = blocks.blocks[image.place.block].as_ref();
        shared.is_some_and(|shared| shared.is_closing)
    }

    /// Whether any image is left.
    pub fn has_images(&self) -> bool {
        let blocks = lock(&self.blocks);
        blocks
            .blocks
            .iter()
            .flatten()
            .any(|shared| shared.pieces != 0)
    }

    /// How much memory it has, in bytes.
    pub fn size(&self) -> vk::DeviceSize {
        lock(&self.blocks).size()
    }

    /// Returns how many bytes of memory went with it.
    ///
    /// # Safety
    /// The GPU is done with the image, no view of it is left, and it came from this pool.
    pub unsafe fn destroy(&self, image: Image) -> vk::DeviceSize {
        // SAFETY: the caller guarantees it, and nothing else is in a block that comes back.
        unsafe {
            self.gpu.device().destroy_image(image.image, None);
            // Without the lock, because giving memory back can take long.
            let block = lock(&self.blocks).give_back(image.place);
            let Some((block, size)) = block else { return 0 };
            self.gpu.device().free_memory(block.memory, None);
            size
        }
    }
}
