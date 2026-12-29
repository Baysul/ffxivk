//! Memory that is handed out and taken back piece by piece, from any thread.

use crate::{
    gpu::{Gpu, Memory, Result},
    memory::{self, Slice},
};
use ash::vk;
use offset_allocator::{Allocation, Allocator};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Pieces are counted in this many bytes, which is enough for constants, vertices, indices, storage and copies of any
/// format.
const UNIT: vk::DeviceSize = 256;
/// One small piece that stays keeps a whole block, so blocks are not larger than they have to be.
const BLOCK: vk::DeviceSize = 64 << 20;
/// What is larger than this gets a block of its own.
const LARGE: vk::DeviceSize = 16 << 20;

/// Where a piece is, for giving it back.
#[derive(Clone, Copy)]
struct Place {
    block: usize,
    /// `None` when it has the block for itself.
    allocation: Option<Allocation>,
}

/// Memory with room for many pieces, or for one large one.
struct Shared<T> {
    block: T,
    size: vk::DeviceSize,
    /// `None` when it was made for one piece.
    allocator: Option<Allocator>,
    pieces: usize,
}

/// Blocks of memory of one kind.
struct Blocks<T> {
    blocks: Vec<Option<Shared<T>>>,
}

impl<T: Copy> Blocks<T> {
    const fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    /// A piece of a block that `fits` accepts, with the block and the offset of the piece in it. `make` makes a new block
    /// of the given size.
    fn take(
        &mut self,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
        fits: impl Fn(&T) -> bool,
        make: impl FnOnce(vk::DeviceSize) -> Result<T>,
    ) -> Result<(T, vk::DeviceSize, Place)> {
        if size == 0 {
            return Err("nothing to make room for".into());
        }
        if size > LARGE {
            let block = make(size)?;
            let place = Place {
                block: self.add(Shared {
                    block,
                    size,
                    allocator: None,
                    pieces: 1,
                }),
                allocation: None,
            };
            return Ok((block, 0, place));
        }
        // The allocator does not know alignment, so the piece is large enough to move its start.
        let spare = alignment.div_ceil(UNIT).saturating_sub(1);
        let units = u32::try_from(size.div_ceil(UNIT) + spare)?;
        let offset_of = |allocation: Allocation| {
            (vk::DeviceSize::from(allocation.offset) * UNIT).next_multiple_of(alignment)
        };
        for (index, shared) in self.blocks.iter_mut().enumerate() {
            if let Some(shared) = shared
                && let Some(allocator) = &mut shared.allocator
                && fits(&shared.block)
                && let Some(allocation) = allocator.allocate(units)
            {
                shared.pieces += 1;
                let place = Place {
                    block: index,
                    allocation: Some(allocation),
                };
                return Ok((shared.block, offset_of(allocation), place));
            }
        }
        let mut allocator = Allocator::new((BLOCK / UNIT) as u32);
        let allocation = allocator.allocate(units);
        let allocation = allocation.ok_or("a piece that is larger than a block")?;
        let block = make(BLOCK)?;
        let place = Place {
            block: self.add(Shared {
                block,
                size: BLOCK,
                allocator: Some(allocator),
                pieces: 1,
            }),
            allocation: Some(allocation),
        };
        Ok((block, offset_of(allocation), place))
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

    /// Returns the block if nothing is left in it. One empty block stays for what comes next.
    fn give_back(&mut self, place: Place) -> Option<T> {
        let shared = self.blocks[place.block].as_mut()?;
        shared.pieces -= 1;
        if let (Some(allocator), Some(allocation)) = (&mut shared.allocator, place.allocation) {
            allocator.free(allocation);
            let is_empty = |shared: &Shared<T>| shared.allocator.is_some() && shared.pieces == 0;
            if self
                .blocks
                .iter()
                .flatten()
                .filter(|shared| is_empty(shared))
                .count()
                < 2
            {
                return None;
            }
            if !self.blocks[place.block].as_ref().is_some_and(is_empty) {
                return None;
            }
        }
        self.blocks[place.block].take().map(|shared| shared.block)
    }

    /// The size of all blocks together.
    fn size(&self) -> vk::DeviceSize {
        self.blocks.iter().flatten().map(|shared| shared.size).sum()
    }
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
        Self {
            gpu,
            memory,
            blocks: Mutex::new(Blocks::new()),
        }
    }

    /// It starts at a multiple of 256 bytes.
    pub fn take(&self, size: vk::DeviceSize) -> Result<BufferPiece> {
        let make = |size| memory::Block::new(self.gpu, size, self.memory, memory::BUFFER_USAGE);
        let (block, offset, place) = lock(&self.blocks).take(size, UNIT, |_| true, make)?;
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
        if let Some(block) = lock(&self.blocks).give_back(piece.place) {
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
    place: Place,
}

/// Images in the GPU's own memory.
pub struct ImagePool {
    gpu: &'static Gpu,
    blocks: Mutex<Blocks<ImageBlock>>,
}

impl ImagePool {
    pub const fn new(gpu: &'static Gpu) -> Self {
        Self {
            gpu,
            blocks: Mutex::new(Blocks::new()),
        }
    }

    pub fn create(&self, info: &vk::ImageCreateInfo<'_>) -> Result<Image> {
        let device = self.gpu.device();
        // SAFETY: the image gets memory of the size, alignment and type that it asks for, which nothing else has.
        unsafe {
            let image = device.create_image(info, None)?;
            let needs = device.get_image_memory_requirements(image);
            let mut blocks = lock(&self.blocks);
            let made = blocks.take(
                needs.size,
                needs.alignment,
                |block| needs.memory_type_bits >> block.kind & 1 != 0,
                |size| {
                    let kind = self
                        .gpu
                        .memory_type(needs.memory_type_bits, Memory::Device)?;
                    let info = vk::MemoryAllocateInfo::default()
                        .allocation_size(size)
                        .memory_type_index(kind);
                    let memory = device.allocate_memory(&info, None)?;
                    Ok(ImageBlock { memory, kind })
                },
            );
            let bound = made.and_then(|(block, offset, place)| {
                let bound = device.bind_image_memory(image, block.memory, offset);
                if bound.is_err()
                    && let Some(block) = blocks.give_back(place)
                {
                    device.free_memory(block.memory, None);
                }
                bound?;
                Ok(Image { image, place })
            });
            if bound.is_err() {
                device.destroy_image(image, None);
            }
            bound
        }
    }

    /// How much memory it has, in bytes.
    pub fn size(&self) -> vk::DeviceSize {
        lock(&self.blocks).size()
    }

    /// # Safety
    /// The GPU is done with the image, no view of it is left, and it came from this pool.
    pub unsafe fn destroy(&self, image: Image) {
        // SAFETY: the caller guarantees it, and nothing else is in a block that comes back.
        unsafe {
            self.gpu.device().destroy_image(image.image, None);
            if let Some(block) = lock(&self.blocks).give_back(image.place) {
                self.gpu.device().free_memory(block.memory, None);
            }
        }
    }
}
