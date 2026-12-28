//! Real shaders with made-up resources: every draw gets its own constants, textures and geometry, so that a draw which
//! sees another draw's state changes the image.

use crate::{
    gpu::{Buffer, Gpu, Image, Memory},
    screen::{self, Traits},
};
use ash::{TaggedStructure as _, vk};
use ffxivk_gpu::{
    descriptor_heap::{self, Mapping},
    gpu::HeapProperties,
};
use ffxivk_shaders::{
    Compiler, Result,
    corpus::{Package, spread},
    spirv::{self, Interface},
};
use std::{
    collections::{BTreeMap, HashMap},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

/// Width and height of the render targets.
pub const SIZE: u32 = 64;
pub const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
/// 32-bit words of push data on this GPU.
pub const PUSH_WORDS: usize = 64;
pub const STREAMS: usize = 2;
pub const COLOR_LAYERS: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: vk::REMAINING_ARRAY_LAYERS,
};

const THREADS: usize = 12;
const IMAGES_PER_KIND: u32 = 16;
const SAMPLERS: u32 = 8;
const CONSTANT_BLOCKS: u32 = 4096;
const CONSTANT_BLOCK: u32 = 2048;
/// The largest D3D11 constant buffer: how far past its start a shader can read.
const LARGEST_CONSTANTS: u32 = 65536;
const VERTICES: u32 = 65536;
/// Bytes of one vertex attribute: every one is four 32-bit numbers.
const ATTRIBUTE: u32 = 16;
const MOST_ATTRIBUTES: u32 = 32;
const INDICES: u32 = 65536;
/// Vertices that one draw's indices reach.
const VERTICES_PER_DRAW: u32 = 256;

/// The formats of the render targets, by location.
pub type Targets = Vec<vk::Format>;

/// A small, seeded generator, so that every run draws the same scene.
pub struct Random(u64);

impl Random {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    pub fn below(&mut self, limit: u32) -> u32 {
        self.next() % limit
    }

    /// Between -1 and 1.
    fn signed(&mut self) -> f32 {
        self.next() as f32 / (1_u32 << 30) as f32 - 1.0
    }
}

/// A vertex and pixel shader pair that is safe to run, with its place in the push data worked out.
pub struct Shaders {
    spirv: [Vec<u32>; 2],
    inputs: Vec<spirv::Location>,
    mappings: Vec<Mapping>,
    slots: Vec<Slot>,
    words: usize,
}

/// What goes into the push data, in order. The number selects one of the draw's resources of that kind.
#[derive(Clone, Copy)]
enum Slot {
    Buffer(u8),
    Image { first: u32, number: u8 },
    Sampler(u8),
}

pub struct Pipeline {
    pub handle: vk::Pipeline,
    slots: Vec<Slot>,
}

/// One draw as the game queues it: numbers that name resources, still to be turned into addresses.
pub struct Draw {
    pub pipeline: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub first_vertex: [u32; STREAMS],
    buffers: [u16; 32],
    images: [u8; 32],
    samplers: [u8; 16],
}

pub struct Scene {
    pub pipelines: Vec<Pipeline>,
    pub targets: Targets,
    /// The most words of push data that any pipeline uses.
    pub push_words: usize,
}

/// Resources that all scenes share.
pub struct Resources {
    constants: Buffer,
    constant_addresses: Vec<vk::DeviceAddress>,
    pub vertices: Buffer,
    pub indices: Buffer,
    resource_heap: Buffer,
    sampler_heap: Buffer,
    pub heaps: [vk::BindHeapInfoEXT<'static>; 2],
    images: Vec<Image>,
}

/// The kinds of image that shaders read, each with the number of its first descriptor.
pub type ImageKinds = HashMap<spirv::Image, u32>;

/// Every usable pair of the package by what it renders to.
pub fn usable_pairs(
    package: &Package,
    compiler: &dyn Compiler,
    kinds: &mut ImageKinds,
) -> BTreeMap<Vec<i32>, (Targets, Vec<Shaders>)> {
    type Compiled = std::result::Result<(Vec<u32>, Interface, Traits), &'static str>;
    let mut stage_of = vec![None; package.shaders.len()];
    for pair in &package.pairs {
        stage_of[pair[0]] = Some(0);
        stage_of[pair[1]] = Some(1);
    }
    let next = AtomicUsize::new(0);
    let mut compiled: Vec<(usize, Compiled)> = thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let shader = next.fetch_add(1, Ordering::Relaxed);
                        let Some(stage) = stage_of.get(shader) else {
                            return done;
                        };
                        let Some(stage) = stage else { continue };
                        let result = compiler
                            .compile(package.dxbc(shader), *stage)
                            .map_err(|_| "does not compile")
                            .and_then(|code| {
                                let traits = screen::examine(&code)?;
                                let interface =
                                    spirv::reflect(&code).map_err(|_| "unknown interface")?;
                                Ok((code, interface, traits))
                            });
                        done.push((shader, result));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a worker panicked"))
            .collect()
    });
    compiled.sort_by_key(|(shader, _)| *shader);
    let compiled: HashMap<usize, Compiled> = compiled.into_iter().collect();

    let mut groups: BTreeMap<Vec<i32>, (Targets, Vec<Shaders>)> = BTreeMap::new();
    let mut refused: BTreeMap<&str, usize> = BTreeMap::new();
    for pair in &package.pairs {
        let result = match (&compiled[&pair[0]], &compiled[&pair[1]]) {
            (Ok(vertex), Ok(pixel)) if !pixel.2.needs.is_subset(&vertex.2.gives) => {
                Err("buffer index from the vertex shader")
            }
            (Ok(vertex), Ok(pixel)) => lay_out([vertex, pixel], kinds).map(|shaders| {
                let targets = targets(&pixel.1);
                let key = targets.iter().map(|format| format.as_raw()).collect();
                groups
                    .entry(key)
                    .or_insert_with(|| (targets, Vec::new()))
                    .1
                    .push(shaders);
            }),
            (Err(reason), _) | (_, Err(reason)) => Err(*reason),
        };
        if let Err(reason) = result {
            *refused.entry(reason).or_default() += 1;
        }
    }
    println!(
        "{}: {} pairs, {} usable; refused: {refused:?}",
        package.name,
        package.pairs.len(),
        groups.values().map(|(_, pairs)| pairs.len()).sum::<usize>(),
    );
    groups
}

fn targets(pixel: &Interface) -> Targets {
    let count = pixel
        .outputs
        .last()
        .map_or(0, |last| last.number as usize + 1);
    let mut targets = vec![vk::Format::UNDEFINED; count];
    for output in &pixel.outputs {
        targets[output.number as usize] = match output.format {
            vk::Format::R32G32B32A32_SFLOAT => vk::Format::R16G16B16A16_SFLOAT,
            integer => integer,
        };
    }
    targets
}

/// Gives every resource of the pair a place in the push data, addresses first because they are 8 bytes.
fn lay_out(
    shaders: [&(Vec<u32>, Interface, Traits); 2],
    kinds: &mut ImageKinds,
) -> std::result::Result<Shaders, &'static str> {
    let mut mappings = Vec::new();
    let mut slots = Vec::new();
    let mut words = 0;
    let descriptors = || {
        shaders
            .iter()
            .flat_map(|(_, interface, _)| &interface.descriptors)
    };
    let is_buffer = |kind| {
        matches!(
            kind,
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER
        )
    };
    for (number, buffer) in (0..).zip(descriptors().filter(|d| is_buffer(d.kind))) {
        mappings.push(descriptor_heap::push_address(
            buffer.set,
            buffer.binding,
            words * 4,
        ));
        slots.push(Slot::Buffer(number));
        words += 2;
    }
    let (mut images, mut samplers) = (0, 0);
    for descriptor in descriptors().filter(|d| !is_buffer(d.kind)) {
        let stride = match (descriptor.kind, descriptor.image) {
            (vk::DescriptorType::SAMPLED_IMAGE, Some(image)) => {
                let kind = kinds.len() as u32;
                let kind = *kinds.entry(image).or_insert(kind);
                slots.push(Slot::Image {
                    first: kind * IMAGES_PER_KIND,
                    number: images,
                });
                images += 1;
                IMAGE_DESCRIPTOR
            }
            (vk::DescriptorType::SAMPLER, _) => {
                slots.push(Slot::Sampler(samplers));
                samplers += 1;
                SAMPLER_DESCRIPTOR
            }
            _ => return Err("other kind of resource"),
        };
        mappings.push(descriptor_heap::push_index(
            descriptor.set,
            descriptor.binding,
            words * 4,
            stride,
        ));
        words += 1;
    }
    if words as usize > PUSH_WORDS || images > 32 || samplers > 16 {
        return Err("too many resources for the push data");
    }
    if shaders[0].1.inputs.len() > MOST_ATTRIBUTES as usize {
        return Err("too many vertex attributes");
    }
    Ok(Shaders {
        spirv: shaders.map(|(code, ..)| code.clone()),
        inputs: shaders[0].1.inputs.clone(),
        mappings,
        slots,
        words: words as usize,
    })
}

/// Descriptor sizes that RADV reports. [`Resources::new`] checks them.
const IMAGE_DESCRIPTOR: u32 = 64;
const SAMPLER_DESCRIPTOR: u32 = 16;

impl Scene {
    pub fn new(gpu: &Gpu, targets: &Targets, pairs: &[Shaders], count: usize) -> Result<Self> {
        let chosen = spread(&pairs.iter().collect::<Vec<_>>(), count);
        let next = AtomicUsize::new(0);
        let made: Vec<_> = thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut done = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(shaders) = chosen.get(index) else {
                                return done;
                            };
                            let handle = shaders.pipeline(gpu, targets);
                            done.push((index, handle.map_err(|error| error.to_string())));
                        }
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().expect("a worker panicked"))
                .collect()
        });
        let mut pipelines: Vec<_> = made
            .into_iter()
            .map(|(index, handle)| {
                Ok((
                    index,
                    Pipeline {
                        handle: handle?,
                        slots: chosen[index].slots.clone(),
                    },
                ))
            })
            .collect::<Result<_>>()?;
        pipelines.sort_by_key(|(index, _)| *index);
        Ok(Self {
            pipelines: pipelines
                .into_iter()
                .map(|(_, pipeline)| pipeline)
                .collect(),
            targets: targets.clone(),
            push_words: chosen
                .iter()
                .map(|shaders| shaders.words)
                .max()
                .unwrap_or_default()
                .next_multiple_of(2),
        })
    }

    pub fn destroy(&self, gpu: &Gpu) {
        for pipeline in &self.pipelines {
            // SAFETY: the GPU is idle, and each pipeline is destroyed once.
            unsafe { gpu.device.destroy_pipeline(pipeline.handle, None) };
        }
    }
}

impl Shaders {
    fn pipeline(&self, gpu: &Gpu, targets: &Targets) -> Result<vk::Pipeline> {
        let modules = self
            .spirv
            .each_ref()
            .map(|code| vk::ShaderModuleCreateInfo::default().code(code));
        let mut mappings = [
            vk::ShaderDescriptorSetAndBindingMappingInfoEXT::default().mappings(&self.mappings),
            vk::ShaderDescriptorSetAndBindingMappingInfoEXT::default().mappings(&self.mappings),
        ];
        let [vertex_mappings, pixel_mappings] = &mut mappings;
        // SAFETY: the modules are destroyed after the pipeline is created, and all infos point to live locals.
        unsafe {
            let vertex = gpu.device.create_shader_module(&modules[0], None)?;
            let pixel = gpu.device.create_shader_module(&modules[1], None)?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlagBits::VERTEX)
                    .module(vertex)
                    .name(c"main")
                    .push(vertex_mappings),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlagBits::FRAGMENT)
                    .module(pixel)
                    .name(c"main")
                    .push(pixel_mappings),
            ];
            let streams = [0, 1].map(|binding| {
                vk::VertexInputBindingDescription::default()
                    .binding(binding)
                    .stride(STRIDES[binding as usize] as u32)
            });
            let attributes: Vec<_> = (0..)
                .zip(&self.inputs)
                .map(|(number, input)| {
                    vk::VertexInputAttributeDescription::default()
                        .location(input.number)
                        .binding(u32::from(number > 0))
                        .format(input.format)
                        .offset(if number > 0 {
                            (number - 1) * ATTRIBUTE
                        } else {
                            0
                        })
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&streams)
                .vertex_attribute_descriptions(&attributes);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlagBits::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
            let writes = vec![
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA);
                targets.len()
            ];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&writes);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
            ]);
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(targets)
                .depth_attachment_format(DEPTH);
            let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
                .flags(vk::PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .push(&mut rendering)
                .push(&mut flags);
            let made =
                gpu.device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            gpu.device.destroy_shader_module(vertex, None);
            gpu.device.destroy_shader_module(pixel, None);
            Ok(made.map_err(|(_, error)| error)?[0])
        }
    }
}

/// Bytes from one vertex to the next in each stream.
pub const STRIDES: [u64; STREAMS] = [ATTRIBUTE as u64, (ATTRIBUTE * (MOST_ATTRIBUTES - 1)) as u64];

impl Draw {
    pub fn new(random: &mut Random, pipeline: u32, index_count: u32, instance_count: u32) -> Self {
        Self {
            pipeline,
            index_count,
            instance_count,
            first_index: random.below(INDICES - index_count),
            first_vertex: [0; STREAMS].map(|_| random.below(VERTICES - VERTICES_PER_DRAW)),
            buffers: [0; 32].map(|_| random.below(CONSTANT_BLOCKS) as u16),
            images: [0; 32].map(|_| random.below(IMAGES_PER_KIND) as u8),
            samplers: [0; 16].map(|_| random.below(SAMPLERS) as u8),
        }
    }

    /// Byte offsets of the draw's first vertex in the vertex buffer, by stream.
    pub fn vertex_offsets(&self) -> [u64; STREAMS] {
        // Both streams read the same random numbers from different places.
        [0, 1].map(|stream| u64::from(self.first_vertex[stream]) * u64::from(ATTRIBUTE))
    }

    pub fn index_offset(&self) -> u64 {
        u64::from(self.first_index) * 2
    }
}

impl Resources {
    pub fn new(gpu: &Gpu, sizes: &HeapProperties, kinds: &ImageKinds) -> Result<Self> {
        type Usage = vk::BufferUsageFlags2KHR;
        if sizes.image_descriptor_size != u64::from(IMAGE_DESCRIPTOR)
            || sizes.sampler_descriptor_size != u64::from(SAMPLER_DESCRIPTOR)
            || sizes.min_resource_heap_reserved_range != 0
            || sizes.min_sampler_heap_reserved_range != 0
            || sizes.max_push_data_size < PUSH_WORDS as u64 * 4
        {
            return Err(format!("unexpected descriptor heap properties: {sizes:?}").into());
        }
        let mut random = Random::new(1);
        let constants = gpu.buffer(
            (CONSTANT_BLOCKS * CONSTANT_BLOCK + LARGEST_CONSTANTS) as usize,
            Usage::UNIFORM_BUFFER | Usage::STORAGE_BUFFER,
            Memory::Upload,
            !0,
        )?;
        let vertices = gpu.buffer(
            VERTICES as usize * ATTRIBUTE as usize
                + VERTICES_PER_DRAW as usize * STRIDES[1] as usize,
            Usage::VERTEX_BUFFER,
            Memory::Upload,
            !0,
        )?;
        for buffer in [&constants, &vertices] {
            for word in 0..buffer.size / 4 {
                // SAFETY: the word is inside the mapped buffer.
                unsafe { buffer.mapped.cast::<f32>().add(word).write(random.signed()) };
            }
        }
        let indices = gpu.buffer(
            INDICES as usize * 2,
            Usage::INDEX_BUFFER,
            Memory::Upload,
            !0,
        )?;
        for index in 0..INDICES as usize {
            let value = random.below(VERTICES_PER_DRAW) as u16;
            // SAFETY: the index is inside the mapped buffer.
            unsafe { indices.mapped.cast::<u16>().add(index).write(value) };
        }

        let count = kinds.len() as u32 * IMAGES_PER_KIND;
        let heap = |size: u32| {
            gpu.buffer(
                size.max(1) as usize,
                vk::BufferUsageFlags2::DESCRIPTOR_HEAP_EXT,
                Memory::Upload,
                !0,
            )
        };
        let mut resource_heap = heap(count * IMAGE_DESCRIPTOR)?;
        let mut sampler_heap = heap(SAMPLERS * SAMPLER_DESCRIPTOR)?;
        let images = make_images(gpu, kinds, &mut resource_heap, &mut random)?;
        for sampler in 0..SAMPLERS {
            let filter = |bit: u32| {
                if sampler & bit == 0 {
                    vk::Filter::NEAREST
                } else {
                    vk::Filter::LINEAR
                }
            };
            let address = if sampler & 4 == 0 {
                vk::SamplerAddressMode::REPEAT
            } else {
                vk::SamplerAddressMode::CLAMP_TO_EDGE
            };
            let info = vk::SamplerCreateInfo::default()
                .min_filter(filter(1))
                .mag_filter(filter(2))
                .address_mode_u(address)
                .address_mode_v(address)
                .address_mode_w(address);
            // SAFETY: the info points to nothing, and `new` checked the size of descriptors.
            unsafe {
                gpu.heaps.write_sampler(
                    &info,
                    descriptor(&mut sampler_heap, sampler, SAMPLER_DESCRIPTOR),
                )
            }?;
        }
        let bind = |buffer: &Buffer| {
            vk::BindHeapInfoEXT::default().heap_range(vk::DeviceAddressRangeEXT {
                address: buffer.address,
                size: buffer.size as u64,
            })
        };
        Ok(Self {
            constant_addresses: (0..CONSTANT_BLOCKS)
                .map(|block| constants.address + u64::from(block * CONSTANT_BLOCK))
                .collect(),
            constants,
            vertices,
            indices,
            heaps: [bind(&sampler_heap), bind(&resource_heap)],
            resource_heap,
            sampler_heap,
            images,
        })
    }

    /// Fills in the push data that the draw's pipeline reads and returns how many words that is.
    #[inline]
    pub fn push_data(&self, scene: &Scene, draw: &Draw, data: &mut [u32; PUSH_WORDS]) -> usize {
        let mut at = 0;
        for slot in &scene.pipelines[draw.pipeline as usize].slots {
            match *slot {
                Slot::Buffer(number) => {
                    let block = draw.buffers[usize::from(number) % 32];
                    let address = self.constant_addresses[usize::from(block)];
                    data[at] = address as u32;
                    data[at + 1] = (address >> 32) as u32;
                    at += 2;
                }
                Slot::Image { first, number } => {
                    data[at] = first + u32::from(draw.images[usize::from(number) % 32]);
                    at += 1;
                }
                Slot::Sampler(number) => {
                    data[at] = u32::from(draw.samplers[usize::from(number) % 16]);
                    at += 1;
                }
            }
        }
        at
    }

    pub fn destroy(&self, gpu: &Gpu) {
        for buffer in [
            &self.constants,
            &self.vertices,
            &self.indices,
            &self.resource_heap,
            &self.sampler_heap,
        ] {
            gpu.destroy_buffer(buffer);
        }
        for image in &self.images {
            gpu.destroy_image(image);
        }
    }
}

/// The bytes of one descriptor in a heap.
fn descriptor(heap: &mut Buffer, index: u32, size: u32) -> &mut [u8] {
    let (offset, size) = ((index * size) as usize, size as usize);
    assert!(offset + size <= heap.size);
    // SAFETY: the range is inside the mapped heap, and callers use one descriptor at a time.
    unsafe { std::slice::from_raw_parts_mut(heap.mapped.add(offset), size) }
}

/// Makes the images of every kind, each filled with a colour of its own, and writes their descriptors.
fn make_images(
    gpu: &Gpu,
    kinds: &ImageKinds,
    heap: &mut Buffer,
    random: &mut Random,
) -> Result<Vec<Image>> {
    use vk::ImageViewType as View;
    let pool = gpu.command_pool()?;
    let commands = gpu.command_buffer(pool, vk::CommandBufferLevel::PRIMARY)?;
    let mut images = Vec::new();
    // SAFETY: the command buffer records only here, and the pool is destroyed after the GPU has finished with it.
    unsafe {
        gpu.device
            .begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default())?;
        for (kind, first) in kinds {
            let (dimensions, extent, layers) = match kind.view {
                View::TYPE_1D => (vk::ImageType::TYPE_1D, [64, 1, 1], 1),
                View::TYPE_1D_ARRAY => (vk::ImageType::TYPE_1D, [64, 1, 1], 4),
                View::TYPE_3D => (vk::ImageType::TYPE_3D, [16, 16, 16], 1),
                View::TYPE_2D_ARRAY => (vk::ImageType::TYPE_2D, [64, 64, 1], 4),
                View::CUBE => (vk::ImageType::TYPE_2D, [64, 64, 1], 6),
                View::CUBE_ARRAY => (vk::ImageType::TYPE_2D, [64, 64, 1], 12),
                _ => (vk::ImageType::TYPE_2D, [64, 64, 1], 1),
            };
            let format = match kind.format {
                vk::Format::R32G32B32A32_UINT => vk::Format::R8G8B8A8_UINT,
                vk::Format::R32G32B32A32_SINT => vk::Format::R8G8B8A8_SINT,
                _ => vk::Format::R8G8B8A8_UNORM,
            };
            let flags = if matches!(kind.view, View::CUBE | View::CUBE_ARRAY) {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            };
            for number in 0..IMAGES_PER_KIND {
                let image = gpu.image(
                    &vk::ImageCreateInfo::default()
                        .flags(flags)
                        .image_type(dimensions)
                        .format(format)
                        .extent(vk::Extent3D {
                            width: extent[0],
                            height: extent[1],
                            depth: extent[2],
                        })
                        .mip_levels(1)
                        .array_layers(layers)
                        .samples(vk::SampleCountFlagBits::TYPE_1)
                        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
                )?;
                gpu.device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(&[transition(
                        image.handle,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )]),
                );
                let color = if format == vk::Format::R8G8B8A8_UNORM {
                    vk::ClearColorValue {
                        float32: [0; 4].map(|_| random.signed().abs()),
                    }
                } else {
                    vk::ClearColorValue {
                        uint32: [0; 4].map(|_| random.below(100)),
                    }
                };
                gpu.device.cmd_clear_color_image(
                    commands,
                    image.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &color,
                    &[COLOR_LAYERS],
                );
                gpu.device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(&[transition(
                        image.handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )]),
                );
                gpu.heaps.write_image(
                    &vk::ImageViewCreateInfo::default()
                        .image(image.handle)
                        .view_type(kind.view)
                        .format(format)
                        .subresource_range(COLOR_LAYERS),
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor(heap, first * IMAGES_PER_KIND + number, IMAGE_DESCRIPTOR),
                )?;
                images.push(image);
            }
        }
        gpu.device.end_command_buffer(commands)?;
        gpu.submit(&[commands])?;
        gpu.device.destroy_command_pool(pool, None);
    }
    Ok(images)
}

/// A barrier that waits for everything, for work that is not timed.
pub fn transition(
    image: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(COLOR_LAYERS)
}
