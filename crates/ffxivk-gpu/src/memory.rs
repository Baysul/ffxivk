//! Buffers with their memory, handed out in order and given back all at once.

use crate::gpu::{Gpu, Memory, Result};
use ash::{TaggedStructure as _, vk};

const BLOCK: vk::DeviceSize = 32 << 20;

/// Every use that a buffer of the game can have, so that all of them can share blocks.
pub(crate) const BUFFER_USAGE: vk::BufferUsageFlags2KHR = vk::BufferUsageFlags2KHR::from_raw(
    vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags2KHR::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags2KHR::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags2KHR::UNIFORM_BUFFER.as_raw()
        | vk::BufferUsageFlags2KHR::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags2KHR::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags2KHR::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags2KHR::INDIRECT_BUFFER.as_raw(),
);

/// A part of a buffer.
#[derive(Debug, Clone, Copy)]
pub struct Slice {
    pub buffer: vk::Buffer,
    pub offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
    pub address: vk::DeviceAddress,
    /// Null in memory that the CPU cannot reach.
    pub mapped: *mut u8,
}

impl Slice {
    /// No memory, for places where Vulkan takes a null buffer.
    pub const NOTHING: Self = Self {
        buffer: vk::Buffer::null(),
        offset: 0,
        size: 0,
        address: 0,
        mapped: std::ptr::null_mut(),
    };

    /// What is left from `offset` on. That can be nothing.
    pub fn after(self, offset: vk::DeviceSize) -> Self {
        let offset = offset.min(self.size);
        Self {
            offset: self.offset + offset,
            size: self.size - offset,
            address: self.address + offset,
            mapped: self.mapped.wrapping_add(offset as usize),
            ..self
        }
    }

    /// # Safety
    /// The GPU is not using this part, and it is in memory that the CPU can reach.
    pub unsafe fn write(&self, data: &[u8]) {
        assert!(data.len() as u64 <= self.size && !self.mapped.is_null());
        // SAFETY: the slice is mapped and large enough.
        unsafe {
            self.mapped
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
    }

    /// Copies bytes from another slice without creating a Rust slice reference to memory that may be uninitialised.
    ///
    /// # Safety
    /// Neither slice is in use by the GPU for writing, they do not overlap, both are mapped, and `source.size <= self.size`.
    pub unsafe fn copy_from(&self, source: Self) {
        assert!(source.size <= self.size && !self.mapped.is_null() && !source.mapped.is_null());
        // SAFETY: the caller guarantees both slices are mapped, non-overlapping, and ready.
        unsafe {
            self.mapped
                .copy_from_nonoverlapping(source.mapped, source.size as usize);
        }
    }

    /// # Safety
    /// The GPU is not writing to this part, and it is in [`Memory::Cached`], or in [`Memory::Upload`], where this is
    /// slow.
    pub unsafe fn read(&self) -> &[u8] {
        assert!(!self.mapped.is_null());
        // SAFETY: the slice is mapped for this many bytes.
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }
}

// SAFETY: a slice is only a place. Whoever reads or writes there promises that nothing else does; see `Slice::write`.
unsafe impl Send for Slice {}
// SAFETY: as above.
unsafe impl Sync for Slice {}

/// A buffer with its memory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Block {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    address: vk::DeviceAddress,
    mapped: *mut u8,
}

// SAFETY: as for `Slice`.
unsafe impl Send for Block {}
// SAFETY: as for `Slice`.
unsafe impl Sync for Block {}

impl Block {
    pub(crate) fn new(
        gpu: &Gpu,
        size: vk::DeviceSize,
        memory: Memory,
        usage: vk::BufferUsageFlags2KHR,
    ) -> Result<Self> {
        let device = gpu.device();
        let mut usage = vk::BufferUsageFlags2CreateInfoKHR::default().usage(usage);
        // SAFETY: the buffer and its memory belong together, and the size is that of the buffer.
        unsafe {
            let info = vk::BufferCreateInfo::default().size(size).push(&mut usage);
            let buffer = device.create_buffer(&info, None)?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let is_mapped = memory != Memory::Device;
            let allocated = gpu
                .memory_type(needs.memory_type_bits, memory)
                .and_then(|kind| {
                    let info = vk::MemoryAllocateInfo::default()
                        .allocation_size(needs.size)
                        .memory_type_index(kind)
                        .push(&mut flags);
                    Ok(device.allocate_memory(&info, None)?)
                });
            // The memory can run out while the game goes on.
            let memory = allocated.inspect_err(|_| device.destroy_buffer(buffer, None))?;
            let placed = device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                if !is_mapped {
                    return Ok(std::ptr::null_mut());
                }
                device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            });
            let mapped = placed.inspect_err(|_| {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            })?;
            let mapped = mapped.cast();
            let address = device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(Self {
                buffer,
                memory,
                size,
                address,
                mapped,
            })
        }
    }

    /// The part of `size` bytes from `offset` on.
    pub(crate) fn slice(&self, offset: vk::DeviceSize, size: vk::DeviceSize) -> Slice {
        assert!(offset + size <= self.size);
        Slice {
            buffer: self.buffer,
            offset,
            size,
            address: self.address + offset,
            mapped: if self.mapped.is_null() {
                self.mapped
            } else {
                // SAFETY: the offset is inside of the mapped block.
                unsafe { self.mapped.add(offset as usize) }
            },
        }
    }

    /// # Safety
    /// The GPU is done with it, and no slice of it is used any more.
    pub(crate) unsafe fn free(self, gpu: &Gpu) {
        // SAFETY: the caller guarantees it.
        unsafe {
            gpu.device().destroy_buffer(self.buffer, None);
            gpu.device().free_memory(self.memory, None);
        }
    }
}

/// Parts of buffers that are all given back at once.
pub struct Buffers<'gpu> {
    gpu: &'gpu Gpu,
    memory: Memory,
    usage: vk::BufferUsageFlags2KHR,
    blocks: Vec<Block>,
    /// How much of the last block is taken.
    taken: vk::DeviceSize,
    /// The least size of a new block.
    block_size: vk::DeviceSize,
    /// The most that was taken between two calls of [`Self::reset`], in the last [`Self::idle`] of them.
    most: vk::DeviceSize,
    /// How often that was since the size was last looked at.
    idle: u32,
}

/// So often in a row, a small part of the memory has to be enough before the rest goes.
const PATIENCE: u32 = 600;

impl<'gpu> Buffers<'gpu> {
    pub fn new(gpu: &'gpu Gpu, memory: Memory) -> Self {
        Self::with_usage(gpu, memory, BUFFER_USAGE)
    }

    pub fn with_usage(gpu: &'gpu Gpu, memory: Memory, usage: vk::BufferUsageFlags2KHR) -> Self {
        Self {
            gpu,
            memory,
            usage: usage | vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS,
            blocks: Vec::new(),
            taken: 0,
            block_size: BLOCK,
            most: 0,
            idle: 0,
        }
    }

    pub fn take(&mut self, size: vk::DeviceSize, alignment: vk::DeviceSize) -> Result<Slice> {
        if size == 0 {
            return Err("nothing to make room for".into());
        }
        let mut offset = self.taken.next_multiple_of(alignment);
        if self
            .blocks
            .last()
            .is_none_or(|block| offset + size > block.size)
        {
            self.add_block(size.max(self.block_size))?;
            offset = 0;
        }
        let block = self.blocks.last().ok_or("no block")?;
        self.taken = offset + size;
        Ok(block.slice(offset, size))
    }

    /// Hands all of it out again.
    ///
    /// # Safety
    /// Neither the GPU nor anything else still uses a slice from here.
    pub unsafe fn reset(&mut self) {
        let size: vk::DeviceSize = self.blocks.iter().map(|block| block.size).sum();
        self.most = self.most.max(if self.blocks.len() > 1 {
            size
        } else {
            self.taken
        });
        self.idle += 1;
        self.taken = 0;
        if self.blocks.len() > 1 {
            // Next time, one block has room for as much as all of these.
            self.block_size = size;
            self.free();
            (self.most, self.idle) = (0, 0);
        } else if self.idle >= PATIENCE {
            // What one frame needed, such as the first one of a scene, would stay forever.
            if size.max(self.block_size) > BLOCK && self.most < size.max(self.block_size) / 4 {
                self.block_size = BLOCK.max(self.most * 2);
                self.free();
            }
            (self.most, self.idle) = (0, 0);
        }
    }

    fn free(&mut self) {
        for block in self.blocks.drain(..) {
            // SAFETY: the GPU is done with the memory; see `reset` and `drop`.
            unsafe { block.free(self.gpu) };
        }
    }

    fn add_block(&mut self, size: vk::DeviceSize) -> Result<()> {
        let block = Block::new(self.gpu, size, self.memory, self.usage)?;
        self.blocks.push(block);
        Ok(())
    }
}

impl Drop for Buffers<'_> {
    /// The owner waits for the GPU before it lets go of the memory.
    fn drop(&mut self) {
        self.free();
    }
}
