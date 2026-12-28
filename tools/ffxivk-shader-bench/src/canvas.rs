//! Render targets and made-up resources to run any of the game's pixel shaders with, and the GPU time that takes.

use crate::gpu::{COLOR, DEPTH, Gpu, Pair};
use ash::vk;
use ffxivk_shaders::{Result, spirv::Descriptor};
use half::f16;
use std::{collections::HashMap, time::Duration};

const SIZE: vk::Extent2D = vk::Extent2D {
    width: 1920,
    height: 1080,
};
/// Width and height of the part that [`Canvas::picture`] draws.
const PICTURE: u32 = 256;
const PICTURE_BYTES: usize = (PICTURE * PICTURE * 8) as usize;
/// As many as D3D11 has.
const TARGETS: usize = 8;
/// The most time stamps in one submission.
const STAMPS: u32 = 256;
const TIMEOUT: u64 = 5_000_000_000;

/// Different contents for the buffers of a shader. Each is as large as the largest D3D11 constant buffer.
const BLOCKS: u32 = 16;
const BLOCK: u64 = 65536;
const TEXTURE: u32 = 256;
const LEVELS: u32 = TEXTURE.ilog2() + 1;
/// Enough for an array of two cubes.
const LAYERS: u32 = 12;
const VOLUME: u32 = 32;

const COLOR_TEXTURE: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// Both texture formats have four bytes.
const TEXEL: u32 = 4;

/// A pixel shader that is ready to be drawn.
pub struct Painting<'a> {
    pair: Pair<'a>,
    pipeline: vk::Pipeline,
}

pub struct Canvas<'a> {
    gpu: &'a Gpu,
    queue: vk::Queue,
    nanoseconds_per_tick: f64,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    stamps: vk::QueryPool,
    descriptors: vk::DescriptorPool,
    memory: Vec<vk::DeviceMemory>,
    numbers: vk::Buffer,
    number_views: Vec<vk::BufferView>,
    readback: vk::Buffer,
    pictures: *const f16,
    /// Color, depth and volume.
    textures: [vk::Image; 3],
    texture_views: HashMap<(vk::ImageViewType, bool, u32), vk::ImageView>,
    /// Without and with a depth comparison.
    samplers: [vk::Sampler; 2],
    targets: Vec<(vk::Image, vk::ImageView)>,
    depth: (vk::Image, vk::ImageView),
}

impl<'a> Painting<'a> {
    pub fn new(gpu: &'a Gpu, vertex: &[u32], pixel: &[u32]) -> Result<Self> {
        let pair = gpu.pair([vertex, pixel])?;
        let pipeline = pair.create(vk::PipelineCreateFlags::empty())?;
        Ok(Self { pair, pipeline })
    }

    /// The render targets it writes to. There can be gaps.
    fn targets(&self) -> impl Iterator<Item = usize> {
        self.pair.interfaces[1]
            .outputs
            .iter()
            .map(|output| output.number as usize)
    }
}

/// A small, seeded generator, so that every run draws the same.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 32) as u32
    }

    /// Between 0 and 1.
    fn share(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }
}

impl<'a> Canvas<'a> {
    pub fn new(gpu: &'a Gpu, seed: u64) -> Result<Self> {
        let device = &gpu.device;
        // SAFETY: every create info points to locals, the handles belong to this device, and the only submission is
        // waited for before its staging buffer goes away.
        unsafe {
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let sizes = [
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorType::SAMPLER,
            ]
            .map(|kind| {
                vk::DescriptorPoolSize::default()
                    .ty(kind)
                    .descriptor_count(1024)
            });
            let limits = gpu
                .instance
                .get_physical_device_properties(gpu.physical)
                .limits;
            let sampler = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .max_lod(vk::LOD_CLAMP_NONE);
            let mut canvas = Self {
                gpu,
                queue: device.get_device_queue(0, 0),
                nanoseconds_per_tick: f64::from(limits.timestamp_period),
                pool,
                commands: device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )?[0],
                fence: device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                stamps: device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(STAMPS),
                    None,
                )?,
                descriptors: device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(16)
                        .pool_sizes(&sizes),
                    None,
                )?,
                memory: Vec::new(),
                numbers: vk::Buffer::null(),
                number_views: Vec::new(),
                readback: vk::Buffer::null(),
                pictures: std::ptr::null(),
                textures: Default::default(),
                texture_views: HashMap::new(),
                samplers: [
                    device.create_sampler(&sampler, None)?,
                    device.create_sampler(
                        &sampler
                            .compare_enable(true)
                            .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                        None,
                    )?,
                ],
                targets: Vec::new(),
                depth: Default::default(),
            };
            canvas.make_resources(seed)?;
            Ok(canvas)
        }
    }

    /// # Safety
    /// Call it once, on a new canvas.
    unsafe fn make_resources(&mut self, seed: u64) -> Result<()> {
        type Use = vk::BufferUsageFlags;
        let device = &self.gpu.device;
        let mut random = Random(seed);
        // SAFETY: mapped memory is written within the size of its buffer, and the copies stay within the images.
        unsafe {
            let (numbers, mapped) = self.buffer(
                u64::from(BLOCKS) * BLOCK,
                Use::UNIFORM_BUFFER | Use::STORAGE_BUFFER | Use::UNIFORM_TEXEL_BUFFER,
            )?;
            self.numbers = numbers;
            for index in 0..u64::from(BLOCKS) * BLOCK / 4 {
                // A quarter is negative, to take different sides of branches.
                let number = random.share()
                    * if random.next().is_multiple_of(4) {
                        -1.0
                    } else {
                        1.0
                    };
                mapped.cast::<f32>().add(index as usize).write(number);
            }
            for block in 0..u64::from(BLOCKS) {
                self.number_views.push(
                    device.create_buffer_view(
                        &vk::BufferViewCreateInfo::default()
                            .buffer(numbers)
                            .format(vk::Format::R32_UINT)
                            .offset(block * BLOCK)
                            .range(BLOCK),
                        None,
                    )?,
                );
            }
            let (readback, mapped) =
                self.buffer((TARGETS * PICTURE_BYTES) as u64, Use::TRANSFER_DST)?;
            self.readback = readback;
            self.pictures = mapped.cast();

            let flat = vk::ImageCreateInfo::default()
                .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                .image_type(vk::ImageType::TYPE_2D)
                .extent(vk::Extent3D {
                    width: TEXTURE,
                    height: TEXTURE,
                    depth: 1,
                })
                .array_layers(LAYERS)
                .samples(vk::SampleCountFlagBits::TYPE_1)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
            self.textures = [
                self.image(&flat.format(COLOR_TEXTURE).mip_levels(LEVELS))?,
                self.image(&flat.format(DEPTH).mip_levels(1))?,
                self.image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_3D)
                        .format(COLOR_TEXTURE)
                        .extent(vk::Extent3D {
                            width: VOLUME,
                            height: VOLUME,
                            depth: VOLUME,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlagBits::TYPE_1)
                        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
                )?,
            ];
            let target = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .extent(SIZE.into())
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlagBits::TYPE_1);
            for _ in 0..TARGETS {
                let image = self.image(&target.format(COLOR).usage(
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                ))?;
                let view = self.view(image, vk::ImageViewType::TYPE_2D, COLOR, 0, 1)?;
                self.targets.push((image, view));
            }
            let image = self.image(
                &target
                    .format(DEPTH)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
            )?;
            self.depth = (
                image,
                self.view(image, vk::ImageViewType::TYPE_2D, DEPTH, 0, 1)?,
            );

            // One staging buffer holds the noise for all textures. Alpha stays high, or most pixels would be discarded.
            let copy = |aspect, level: u32, layers, depth, offset| {
                let size = if depth > 1 { VOLUME } else { TEXTURE >> level };
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(aspect)
                            .mip_level(level)
                            .layer_count(layers),
                    )
                    .image_extent(vk::Extent3D {
                        width: size,
                        height: size,
                        depth,
                    });
                (
                    copy,
                    offset + u64::from(size * size * depth * layers * TEXEL),
                )
            };
            let mut end = 0;
            let mut colors = Vec::new();
            for level in 0..LEVELS {
                let (region, next) = copy(vk::ImageAspectFlags::COLOR, level, LAYERS, 1, end);
                colors.push(region);
                end = next;
            }
            let (volume, first_depth) = copy(vk::ImageAspectFlags::COLOR, 0, 1, VOLUME, end);
            let (depth, end) = copy(vk::ImageAspectFlags::DEPTH, 0, LAYERS, 1, first_depth);
            let (staging, mapped) = self.buffer(end, Use::TRANSFER_SRC)?;
            for offset in (0..end).step_by(TEXEL as usize) {
                let texel = if offset < first_depth {
                    random.next() | 0xC000_0000
                } else {
                    random.share().to_bits()
                };
                mapped.add(offset as usize).cast::<u32>().write(texel);
            }

            self.begin()?;
            let whole = [
                (self.textures[0], vk::ImageAspectFlags::COLOR),
                (self.textures[1], vk::ImageAspectFlags::DEPTH),
                (self.textures[2], vk::ImageAspectFlags::COLOR),
            ];
            type Layout = vk::ImageLayout;
            for (image, aspect) in whole {
                self.transition(
                    image,
                    aspect,
                    [Layout::UNDEFINED, Layout::TRANSFER_DST_OPTIMAL],
                );
            }
            for (image, regions) in [
                (self.textures[0], &colors[..]),
                (self.textures[1], &[depth]),
                (self.textures[2], &[volume]),
            ] {
                device.cmd_copy_buffer_to_image(
                    self.commands,
                    staging,
                    image,
                    Layout::TRANSFER_DST_OPTIMAL,
                    regions,
                );
            }
            for (image, aspect) in whole {
                self.transition(
                    image,
                    aspect,
                    [
                        Layout::TRANSFER_DST_OPTIMAL,
                        Layout::SHADER_READ_ONLY_OPTIMAL,
                    ],
                );
            }
            for (image, _) in &self.targets {
                self.transition(
                    *image,
                    vk::ImageAspectFlags::COLOR,
                    [Layout::UNDEFINED, Layout::COLOR_ATTACHMENT_OPTIMAL],
                );
            }
            self.transition(
                self.depth.0,
                vk::ImageAspectFlags::DEPTH,
                [Layout::UNDEFINED, Layout::DEPTH_ATTACHMENT_OPTIMAL],
            );
            self.submit()?;
            device.destroy_buffer(staging, None);
            device.free_memory(self.memory.pop().ok_or("no staging memory")?, None);
        }
        Ok(())
    }

    /// Allocates memory of the first of `kinds` that `needs` allows, and maps it if it can be.
    ///
    /// # Safety
    /// The caller binds the memory to what `needs` is about.
    unsafe fn allocate(
        &mut self,
        needs: vk::MemoryRequirements,
        kinds: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory> {
        // SAFETY: the physical device is alive, and the memory type exists.
        unsafe {
            let types = self
                .gpu
                .instance
                .get_physical_device_memory_properties(self.gpu.physical);
            let index = (0..types.memory_type_count)
                .find(|index| {
                    needs.memory_type_bits & 1 << index != 0
                        && types.memory_types[*index as usize]
                            .property_flags
                            .contains(kinds)
                })
                .ok_or("no suitable memory type")?;
            let memory = self.gpu.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(index),
                None,
            )?;
            self.memory.push(memory);
            Ok(memory)
        }
    }

    /// Makes a buffer that the CPU can reach; one the GPU copies to is quick to read, any other is the GPU's own.
    fn buffer(&mut self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, *mut u8)> {
        type Kind = vk::MemoryPropertyFlags;
        let kind = if usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
            Kind::HOST_CACHED
        } else {
            Kind::DEVICE_LOCAL
        };
        // SAFETY: the memory is made for the buffer and stays mapped.
        unsafe {
            let device = &self.gpu.device;
            let buffer = device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let memory = self.allocate(needs, kind | Kind::HOST_VISIBLE | Kind::HOST_COHERENT)?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            let mapped =
                device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
            Ok((buffer, mapped.cast()))
        }
    }

    fn image(&mut self, info: &vk::ImageCreateInfo) -> Result<vk::Image> {
        // SAFETY: the memory is made for the image.
        unsafe {
            let device = &self.gpu.device;
            let image = device.create_image(info, None)?;
            let needs = device.get_image_memory_requirements(image);
            let memory = self.allocate(needs, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            device.bind_image_memory(image, memory, 0)?;
            Ok(image)
        }
    }

    fn view(
        &self,
        image: vk::Image,
        kind: vk::ImageViewType,
        format: vk::Format,
        layer: u32,
        layers: u32,
    ) -> Result<vk::ImageView> {
        let aspect = if format == DEPTH {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        // SAFETY: the image is alive and has these layers.
        Ok(unsafe {
            self.gpu.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(kind)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: vk::REMAINING_MIP_LEVELS,
                        base_array_layer: layer,
                        layer_count: layers,
                    }),
                None,
            )
        }?)
    }

    fn texture_view(&mut self, descriptor: &Descriptor) -> Result<vk::ImageView> {
        type Kind = vk::ImageViewType;
        let kind = descriptor.image.ok_or("an unusual image")?.view;
        let (choices, layers) = match kind {
            Kind::TYPE_2D => (LAYERS, 1),
            Kind::TYPE_2D_ARRAY | Kind::CUBE_ARRAY => (1, LAYERS),
            Kind::CUBE => (LAYERS / 6, 6),
            Kind::TYPE_3D => (1, 1),
            _ => return Err("an unusual image".into()),
        };
        let layer = descriptor.binding % choices * layers;
        let key = (kind, descriptor.compared, layer);
        if let Some(view) = self.texture_views.get(&key) {
            return Ok(*view);
        }
        let (image, format) = match (kind, descriptor.compared) {
            (Kind::TYPE_3D, _) => (self.textures[2], COLOR_TEXTURE),
            (_, true) => (self.textures[1], DEPTH),
            (_, false) => (self.textures[0], COLOR_TEXTURE),
        };
        let view = self.view(image, kind, format, layer, layers)?;
        self.texture_views.insert(key, view);
        Ok(view)
    }

    /// Fills a set with the resources of the painting's pixel shader. The same register always gets the same contents.
    fn describe(&mut self, painting: &Painting) -> Result<vk::DescriptorSet> {
        let interface = &painting.pair.interfaces[1];
        let mut buffers = Vec::new();
        let mut images = Vec::new();
        let mut views = Vec::new();
        for descriptor in &interface.descriptors {
            let block = descriptor.binding % BLOCKS;
            buffers.push([vk::DescriptorBufferInfo::default()
                .buffer(self.numbers)
                .offset(u64::from(block) * BLOCK)
                .range(BLOCK)]);
            views.push([self.number_views[block as usize]]);
            images.push([match descriptor.kind {
                vk::DescriptorType::SAMPLED_IMAGE => vk::DescriptorImageInfo::default()
                    .image_view(self.texture_view(descriptor)?)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                vk::DescriptorType::SAMPLER => vk::DescriptorImageInfo::default()
                    .sampler(self.samplers[usize::from(descriptor.compared)]),
                _ => vk::DescriptorImageInfo::default(),
            }]);
        }
        // SAFETY: the sets of the last shader are no longer in use, and everything written is alive.
        unsafe {
            let device = &self.gpu.device;
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptors)
                    .set_layouts(&painting.pair.set_layouts[1..]),
            )?[0];
            let mut writes = Vec::new();
            for (index, descriptor) in interface.descriptors.iter().enumerate() {
                type Kind = vk::DescriptorType;
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(descriptor.binding)
                    .descriptor_type(descriptor.kind);
                writes.push(match descriptor.kind {
                    Kind::UNIFORM_BUFFER | Kind::STORAGE_BUFFER => {
                        write.buffer_info(&buffers[index])
                    }
                    Kind::UNIFORM_TEXEL_BUFFER => write.texel_buffer_view(&views[index]),
                    Kind::SAMPLED_IMAGE | Kind::SAMPLER => write.image_info(&images[index]),
                    kind => return Err(format!("a descriptor of type {kind:?}").into()),
                });
            }
            device.update_descriptor_sets(&writes, &[]);
            Ok(set)
        }
    }

    /// The GPU time of one full-screen draw, `rounds` times for each painting. The paintings take turns, and each time
    /// is of enough draws to last about `target`.
    pub fn measure(
        &mut self,
        paintings: &[&Painting],
        rounds: usize,
        target: Duration,
    ) -> Result<Vec<Vec<Duration>>> {
        self.forget_sets()?;
        let sets: Vec<_> = paintings
            .iter()
            .map(|painting| self.describe(painting))
            .collect::<Result<_>>()?;
        // The clocks may still be rising, so go by the shortest time.
        let trial = self.measure_draws(paintings, &sets, 3, 1)?;
        let slowest = trial
            .iter()
            .filter_map(|times| times.iter().min())
            .max()
            .ok_or("nothing to measure")?;
        let draws = target.div_duration_f64(*slowest).ceil().clamp(1.0, 4096.0) as u32;
        let mut times = self.measure_draws(paintings, &sets, rounds, draws)?;
        for time in times.iter_mut().flatten() {
            *time /= draws;
        }
        Ok(times)
    }

    fn measure_draws(
        &self,
        paintings: &[&Painting],
        sets: &[vk::DescriptorSet],
        rounds: usize,
        draws: u32,
    ) -> Result<Vec<Vec<Duration>>> {
        let order: Vec<_> = (0..rounds)
            .flat_map(|round| {
                (0..paintings.len()).map(move |turn| (turn + round) % paintings.len())
            })
            .collect();
        let count = order.len() as u32 + 1;
        if count > STAMPS {
            return Err("too many rounds".into());
        }
        let mut ticks = vec![0_u64; count as usize];
        // SAFETY: the handles are alive, and the queries are read after the submission has finished.
        unsafe {
            let device = &self.gpu.device;
            self.begin()?;
            device.cmd_reset_query_pool(self.commands, self.stamps, 0, count);
            let stamp = |index| {
                device.cmd_write_timestamp2(
                    self.commands,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    self.stamps,
                    index,
                );
            };
            stamp(0);
            for (index, painting) in (1..).zip(&order) {
                let load = vk::AttachmentLoadOp::DONT_CARE;
                self.paint(paintings[*painting], sets[*painting], SIZE, load, draws);
                self.wait_for_all();
                stamp(index);
            }
            self.submit()?;
            device.get_query_pool_results(
                self.stamps,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        let mut times = vec![Vec::new(); paintings.len()];
        for (painting, span) in order.iter().zip(ticks.windows(2)) {
            let nanoseconds = (span[1] - span[0]) as f64 * self.nanoseconds_per_tick;
            times[*painting].push(Duration::from_nanos(nanoseconds as u64));
        }
        Ok(times)
    }

    /// What the painting looks like, one small image after another for each render target it writes to.
    pub fn picture(&mut self, painting: &Painting) -> Result<Vec<f16>> {
        type Layout = vk::ImageLayout;
        self.forget_sets()?;
        let set = self.describe(painting)?;
        let size = vk::Extent2D {
            width: PICTURE,
            height: PICTURE,
        };
        // SAFETY: the copies stay within the images and the buffer, which is read after the submission has finished.
        unsafe {
            self.begin()?;
            self.paint(painting, set, size, vk::AttachmentLoadOp::CLEAR, 1);
            let mut count = 0;
            for target in painting.targets() {
                let image = self.targets[target].0;
                let color = vk::ImageAspectFlags::COLOR;
                let layouts = [
                    Layout::COLOR_ATTACHMENT_OPTIMAL,
                    Layout::TRANSFER_SRC_OPTIMAL,
                ];
                self.transition(image, color, layouts);
                self.gpu.device.cmd_copy_image_to_buffer(
                    self.commands,
                    image,
                    layouts[1],
                    self.readback,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset((count * PICTURE_BYTES) as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(color)
                                .layer_count(1),
                        )
                        .image_extent(size.into())],
                );
                self.transition(image, color, [layouts[1], layouts[0]]);
                count += 1;
            }
            self.submit()?;
            Ok(std::slice::from_raw_parts(self.pictures, count * PICTURE_BYTES / 2).to_vec())
        }
    }

    fn forget_sets(&self) -> Result<()> {
        // SAFETY: every submission is waited for, so no set is in use.
        Ok(unsafe {
            self.gpu
                .device
                .reset_descriptor_pool(self.descriptors, vk::DescriptorPoolResetFlags::empty())
        }?)
    }

    /// # Safety
    /// The command buffer is recording, and the set fits the painting.
    unsafe fn paint(
        &self,
        painting: &Painting,
        set: vk::DescriptorSet,
        size: vk::Extent2D,
        load: vk::AttachmentLoadOp,
        draws: u32,
    ) {
        let mut colors = Vec::new();
        for target in painting.targets() {
            // Attachments without a view fill the gaps.
            colors.resize(target, vk::RenderingAttachmentInfo::default());
            colors.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(self.targets[target].1)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(load)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        let depth = vk::RenderingAttachmentInfo::default()
            .image_view(self.depth.1)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE);
        let rendering = vk::RenderingInfo::default()
            .render_area(size.into())
            .layer_count(1)
            .color_attachments(&colors)
            .depth_attachment(&depth);
        let viewport = vk::Viewport::default()
            .width(size.width as f32)
            .height(size.height as f32)
            .max_depth(1.0);
        // SAFETY: as the caller promises.
        unsafe {
            let device = &self.gpu.device;
            let graphics = vk::PipelineBindPoint::GRAPHICS;
            device.cmd_begin_rendering(self.commands, &rendering);
            device.cmd_bind_pipeline(self.commands, graphics, painting.pipeline);
            device.cmd_bind_descriptor_sets(
                self.commands,
                graphics,
                painting.pair.layout,
                1,
                &[set],
                &[],
            );
            device.cmd_set_viewport(self.commands, 0, &[viewport]);
            device.cmd_set_scissor(self.commands, 0, &[size.into()]);
            device.cmd_draw(self.commands, 3, draws, 0, 0);
            device.cmd_end_rendering(self.commands);
        }
    }

    /// # Safety
    /// The last submission has finished.
    unsafe fn begin(&self) -> Result<()> {
        // SAFETY: the command buffer is not in use.
        Ok(unsafe {
            self.gpu.device.begin_command_buffer(
                self.commands,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }?)
    }

    /// Submits what was recorded and waits for it.
    ///
    /// # Safety
    /// The command buffer is recording.
    unsafe fn submit(&self) -> Result<()> {
        // SAFETY: the fence is not signalled between submissions.
        unsafe {
            let device = &self.gpu.device;
            device.end_command_buffer(self.commands)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(self.commands)];
            device.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                self.fence,
            )?;
            device.wait_for_fences(&[self.fence], true, TIMEOUT)?;
            Ok(device.reset_fences(&[self.fence])?)
        }
    }

    fn wait_for_all(&self) {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        // SAFETY: callers are recording the command buffer.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier2(
                self.commands,
                &vk::DependencyInfo::default().memory_barriers(&barrier),
            );
        }
    }

    fn transition(
        &self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        [from, to]: [vk::ImageLayout; 2],
    ) {
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(from)
            .new_layout(to)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            })];
        // SAFETY: callers are recording the command buffer.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier2(
                self.commands,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            );
        }
    }
}

impl Drop for Painting<'_> {
    fn drop(&mut self) {
        // SAFETY: a canvas waits for everything it submits.
        unsafe { self.pair.device().destroy_pipeline(self.pipeline, None) };
    }
}

impl Drop for Canvas<'_> {
    fn drop(&mut self) {
        // SAFETY: every submission was waited for, and each handle is destroyed once.
        unsafe {
            let device = &self.gpu.device;
            for view in self.texture_views.values() {
                device.destroy_image_view(*view, None);
            }
            for view in &self.number_views {
                device.destroy_buffer_view(*view, None);
            }
            for (image, view) in self.targets.iter().chain([&self.depth]) {
                device.destroy_image_view(*view, None);
                device.destroy_image(*image, None);
            }
            for image in self.textures {
                device.destroy_image(image, None);
            }
            device.destroy_buffer(self.numbers, None);
            device.destroy_buffer(self.readback, None);
            for memory in &self.memory {
                device.free_memory(*memory, None);
            }
            for sampler in self.samplers {
                device.destroy_sampler(sampler, None);
            }
            device.destroy_descriptor_pool(self.descriptors, None);
            device.destroy_query_pool(self.stamps, None);
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}
