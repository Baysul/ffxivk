//! Memory that is handed out in order and freed all at once.

use crate::gpu::{Gpu, Memory, Result};
use ash::vk;

const BLOCK: vk::DeviceSize = 256 << 20;

/// Every use that a buffer of the game can have, so that all of them can share blocks.
const BUFFER_USAGE: vk::BufferUsageFlags2KHR = vk::BufferUsageFlags2KHR::from_raw(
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
    /// # Safety
    /// The GPU is not using this part, and it is in [`Memory::Upload`].
    pub unsafe fn write(&self, data: &[u8]) {
        assert!(data.len() as u64 <= self.size && !self.mapped.is_null());
        // SAFETY: the slice is mapped and large enough.
        unsafe {
            self.mapped
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
    }

    /// # Safety
    /// The GPU is not writing to this part, and it is in [`Memory::Readback`].
    pub unsafe fn read(&self) -> &[u8] {
        assert!(!self.mapped.is_null());
        // SAFETY: the slice is mapped for this many bytes.
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }
}

struct Block {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    address: vk::DeviceAddress,
    mapped: *mut u8,
}

pub struct Buffers<'gpu> {
    gpu: &'gpu Gpu,
    memory: Memory,
    usage: vk::BufferUsageFlags2KHR,
    blocks: Vec<Block>,
    /// How much of the last block is taken.
    taken: vk::DeviceSize,
    /// The least size of a new block.
    block_size: vk::DeviceSize,
}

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
        Ok(Slice {
            buffer: block.buffer,
            offset,
            size,
            address: block.address + offset,
            mapped: if block.mapped.is_null() {
                block.mapped
            } else {
                // SAFETY: the offset is inside of the mapped block.
                unsafe { block.mapped.add(offset as usize) }
            },
        })
    }

    /// Hands all of it out again.
    ///
    /// # Safety
    /// Neither the GPU nor anything else still uses a slice from here.
    pub unsafe fn reset(&mut self) {
        self.taken = 0;
        if self.blocks.len() > 1 {
            // Next time, one block has room for as much as all of these.
            self.block_size = self.blocks.iter().map(|block| block.size).sum();
            self.free();
        }
    }

    fn free(&mut self) {
        for block in self.blocks.drain(..) {
            // SAFETY: the GPU is done with the memory; see `reset` and `drop`.
            unsafe {
                self.gpu.device.destroy_buffer(block.buffer, None);
                self.gpu.device.free_memory(block.memory, None);
            }
        }
    }

    fn add_block(&mut self, size: vk::DeviceSize) -> Result<()> {
        let device = &self.gpu.device;
        let mut usage = vk::BufferUsageFlags2CreateInfoKHR::default().usage(self.usage);
        // SAFETY: the buffer and its memory belong together, and the size is that of the buffer.
        unsafe {
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .push_next(&mut usage);
            let buffer = device.create_buffer(&info, None)?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(self.gpu.memory_type(needs.memory_type_bits, self.memory)?)
                .push_next(&mut flags);
            let memory = device.allocate_memory(&info, None)?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            let mapped = if self.memory == Memory::Device {
                std::ptr::null_mut()
            } else {
                device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                    .cast()
            };
            let address = device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            self.blocks.push(Block {
                buffer,
                memory,
                size,
                address,
                mapped,
            });
        }
        Ok(())
    }
}

impl Drop for Buffers<'_> {
    /// The owner waits for the GPU before it lets go of the memory.
    fn drop(&mut self) {
        self.free();
    }
}

/// Images in the GPU's own memory.
pub struct Images<'gpu> {
    gpu: &'gpu Gpu,
    images: Vec<vk::Image>,
    blocks: Vec<vk::DeviceMemory>,
    /// Bytes taken of the last block, its size and its type of memory.
    taken: vk::DeviceSize,
    size: vk::DeviceSize,
    kind: u32,
}

impl<'gpu> Images<'gpu> {
    pub fn new(gpu: &'gpu Gpu) -> Self {
        Self {
            gpu,
            images: Vec::new(),
            blocks: Vec::new(),
            taken: 0,
            size: 0,
            kind: 0,
        }
    }

    pub fn create(&mut self, info: &vk::ImageCreateInfo<'_>) -> Result<vk::Image> {
        let device = &self.gpu.device;
        // SAFETY: the image gets memory of the size and alignment that it asks for, which nothing else has.
        unsafe {
            let image = device.create_image(info, None)?;
            self.images.push(image);
            let needs = device.get_image_memory_requirements(image);
            let mut offset = self.taken.next_multiple_of(needs.alignment);
            let fits =
                needs.memory_type_bits >> self.kind & 1 != 0 && offset + needs.size <= self.size;
            if self.blocks.is_empty() || !fits {
                self.size = needs.size.max(BLOCK);
                self.kind = self
                    .gpu
                    .memory_type(needs.memory_type_bits, Memory::Device)?;
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(self.size)
                    .memory_type_index(self.kind);
                self.blocks.push(device.allocate_memory(&info, None)?);
                offset = 0;
            }
            self.taken = offset + needs.size;
            let block = self.blocks.last().ok_or("no block")?;
            device.bind_image_memory(image, *block, offset)?;
            Ok(image)
        }
    }
}

impl Drop for Images<'_> {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the GPU before it lets go of the images.
        unsafe {
            for image in &self.images {
                self.gpu.device.destroy_image(*image, None);
            }
            for block in &self.blocks {
                self.gpu.device.free_memory(*block, None);
            }
        }
    }
}
