//! Gate 0c: is it faster to let the GPU generate its own draw commands, or to record them on several CPU threads?
//!
//! The pipelines are the game's own `bg.shpk` shaders, found through descriptor heaps without touching their SPIR-V. The
//! resources are made up. Every method draws the same scene, and the images have to match exactly.

mod gpu;
mod record;
mod scene;
mod screen;

use ash::vk;
use ffxivk_shaders::{Result, corpus, dxbc_spirv::DxbcSpirv};
use gpu::{Gpu, Image, Memory};
use record::{Frame, Method, Recorder, Shared, Workers};
use scene::{
    COLOR_LAYERS, DEPTH, Draw, ImageKinds, Random, Resources, SIZE, Scene, Targets, transition,
    usable_pairs,
};
use std::{
    collections::{HashSet, hash_map::DefaultHasher},
    env,
    hash::Hasher,
    path::PathBuf,
    thread,
    time::Duration,
};

const METHODS: [Method; 6] = [
    Method::Calls(1),
    Method::Calls(2),
    Method::Calls(4),
    Method::Calls(8),
    Method::Generated,
    Method::GeneratedInline,
];
const MOST_THREADS: usize = 8;

/// Indices of an average terrain or background draw in captures of the game.
const INDICES: u32 = 300;
/// The census: 1,216 of 5,608 indexed draws were instanced, with 9 to 11 instances on average.
const INSTANCED: f32 = 0.22;
const INSTANCES: u32 = 10;
/// The census: 2,711 of 5,699 draws changed the pipeline.
const PIPELINE_CHANGES: f32 = 0.476;

struct Case {
    name: &'static str,
    /// The shadow and depth passes write one target, and the opaque pass five.
    shadows: bool,
    draws: usize,
    pipelines: usize,
    order: Order,
}

#[derive(Clone, Copy)]
enum Order {
    /// Pipelines change as often as in the game's queue.
    AsQueued,
    /// Draws with the same pipeline come together.
    Sorted,
}

const CASES: [Case; 4] = [
    Case {
        name: "opaque, in the game's order",
        shadows: false,
        draws: 5700,
        pipelines: 500,
        order: Order::AsQueued,
    },
    Case {
        name: "opaque, sorted by pipeline",
        shadows: false,
        draws: 5700,
        pipelines: 500,
        order: Order::Sorted,
    },
    Case {
        name: "opaque, a single pipeline",
        shadows: false,
        draws: 5700,
        pipelines: 1,
        order: Order::Sorted,
    },
    Case {
        name: "shadow casters, sorted",
        shadows: true,
        draws: 3000,
        pipelines: 20,
        order: Order::Sorted,
    },
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Times full scenes.
    Time,
    /// Compares the images of many small scenes, in which few draws hide behind others.
    Check,
}

const CPU_WARM_UP: usize = 5;
const CPU_ROUNDS: usize = 35;
const GPU_WARM_UP: usize = 40;
const GPU_ROUNDS: usize = 40;
/// Pixels of made-up triangles would hide the cost of commands, so timed scenes draw only a corner of the image.
const TIMED_SIZE: u32 = 4;
const CHECK_SCENES: u64 = 20;
const CHECK_DRAWS: usize = 14;

fn main() -> Result<()> {
    let arguments: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let (shaders, library, mode) = match &arguments[..] {
        [shaders, library] => (shaders, library, Mode::Time),
        [shaders, library, mode] if mode.as_os_str() == "check" => (shaders, library, Mode::Check),
        _ => return Err("usage: <shader directory> <libffxivk_dxbc.so> [check]".into()),
    };
    let packages = corpus::load(shaders)?;
    let package = packages
        .iter()
        .find(|package| package.name == "bg")
        .ok_or("bg.shpk was not extracted")?;
    let mut kinds = ImageKinds::new();
    let groups = usable_pairs(package, &DxbcSpirv::load(library)?, &mut kinds);

    let gpu = Gpu::new()?;
    println!("{}", gpu.name);
    let resources = Resources::new(&gpu, &gpu.heap_properties(), &kinds)?;
    let shared = Shared::new(&gpu, MOST_THREADS)?;
    for case in &CASES {
        let (targets, pairs) = groups
            .values()
            .filter(|(targets, _)| (targets.len() == 1) == case.shadows)
            .max_by_key(|(_, pairs)| pairs.len())
            .ok_or("no usable shaders")?;
        let scene = Scene::new(&gpu, targets, pairs, case.pipelines)?;
        match mode {
            Mode::Time => time(&gpu, &resources, &shared, &scene, case)?,
            Mode::Check => check(&gpu, &resources, &shared, &scene, case)?,
        }
        scene.destroy(&gpu);
    }
    shared.destroy(&gpu);
    resources.destroy(&gpu);
    Ok(())
}

/// The case's draws, the same ones in every run of the program for the same seed.
fn make_draws(case: &Case, count: usize, pipelines: usize, seed: u64) -> Vec<Draw> {
    let mut random = Random::new(seed);
    let chance = |random: &mut Random, share: f32| (random.below(1000) as f32) < share * 1000.0;
    let mut pipeline = 0;
    (0..count)
        .map(|index| {
            match case.order {
                Order::Sorted => pipeline = index * pipelines / count,
                Order::AsQueued => {
                    if chance(&mut random, PIPELINE_CHANGES) {
                        pipeline = random.below(pipelines as u32) as usize;
                    }
                }
            }
            let instances = if chance(&mut random, INSTANCED) {
                INSTANCES
            } else {
                1
            };
            Draw::new(&mut random, pipeline as u32, INDICES, instances)
        })
        .collect()
}

/// Draws small scenes in every way and counts how often the images match.
fn check(
    gpu: &Gpu,
    resources: &Resources,
    shared: &Shared,
    scene: &Scene,
    case: &Case,
) -> Result<()> {
    let images = Attachments::new(gpu, &scene.targets)?;
    let colors = images.colors();
    let mut same = METHODS.map(|_| 0);
    let mut drawn = 0.0;
    let mut distinct = HashSet::new();
    for seed in 0..CHECK_SCENES {
        let draws = make_draws(case, CHECK_DRAWS, scene.pipelines.len(), seed);
        let recorder = Recorder::new(Frame {
            gpu,
            resources,
            scene,
            draws: &draws,
            colors: &colors,
            depth: (images.depth.0.handle, images.depth.1),
            drawn: SIZE,
        })?;
        let hashes = thread::scope(|scope| -> Result<Vec<_>> {
            let workers = Workers::start(scope, shared);
            METHODS
                .iter()
                .map(|method| {
                    recorder.record(*method, &workers)?;
                    recorder.run()?;
                    images.read(gpu)
                })
                .collect()
        })?;
        for (same, hash) in same.iter_mut().zip(&hashes) {
            *same += u32::from(hash.0 == hashes[0].0);
        }
        distinct.insert(hashes[0].0);
        drawn += hashes[0].1 / CHECK_SCENES as f64;
        recorder.destroy();
    }
    println!(
        "\n{}: {CHECK_SCENES} scenes of {CHECK_DRAWS} draws, {} different images, {:.0}% drawn on",
        case.name,
        distinct.len(),
        drawn * 100.0,
    );
    for (method, same) in METHODS.iter().zip(same) {
        println!("  {:<28} {same} the same", method.name());
    }
    images.destroy(gpu);
    Ok(())
}

fn time(
    gpu: &Gpu,
    resources: &Resources,
    shared: &Shared,
    scene: &Scene,
    case: &Case,
) -> Result<()> {
    let draws = make_draws(case, case.draws, scene.pipelines.len(), 0);
    let images = Attachments::new(gpu, &scene.targets)?;
    let colors = images.colors();
    let recorder = Recorder::new(Frame {
        gpu,
        resources,
        scene,
        draws: &draws,
        colors: &colors,
        depth: (images.depth.0.handle, images.depth.1),
        drawn: TIMED_SIZE,
    })?;
    println!(
        "\n{}: {} draws, {} pipelines, {} runs, {} bytes a record",
        case.name,
        draws.len(),
        scene.pipelines.len(),
        recorder.runs(),
        recorder.record_size(),
    );
    println!(
        "  {:<28} {:>9} {:>9} {:>11} {:>9} {:>9}  image",
        "median ms", "CPU", "all CPUs", "GPU prepare", "GPU draw", "GPU sum",
    );
    thread::scope(|scope| -> Result<()> {
        let workers = Workers::start(scope, shared);
        let mut cpu = METHODS.map(|_| Vec::new());
        for round in 0..CPU_WARM_UP + CPU_ROUNDS {
            // Every method runs in every round, so that changing clocks affect all of them alike.
            for (method, times) in METHODS.iter().zip(&mut cpu) {
                let time = recorder.record(*method, &workers)?;
                recorder.run()?;
                if round >= CPU_WARM_UP {
                    times.push(time);
                }
            }
        }
        let mut first = None;
        for (method, cpu) in METHODS.iter().zip(&cpu) {
            // The GPU slows down while the CPU records, so the same commands run until it is at full speed again.
            recorder.record(*method, &workers)?;
            for _ in 0..GPU_WARM_UP {
                recorder.run()?;
            }
            let gpu_times = (0..GPU_ROUNDS)
                .map(|_| recorder.run())
                .collect::<Result<Vec<_>>>()?;
            let hash = images.read(gpu)?.0;
            println!(
                "  {:<28} {:>9.3} {:>9.3} {:>11.3} {:>9.3} {:>9.3}  {}",
                method.name(),
                median(cpu, |time| time.record),
                median(cpu, |time| time.total),
                median(&gpu_times, |time| time.prepare),
                median(&gpu_times, |time| time.draw),
                median(&gpu_times, |time| time.prepare + time.draw),
                if hash == *first.get_or_insert(hash) {
                    "same"
                } else {
                    "DIFFERENT"
                },
            );
        }
        Ok(())
    })?;
    recorder.destroy();
    images.destroy(gpu);
    Ok(())
}

/// In milliseconds.
fn median<T>(times: &[T], pick: impl Fn(&T) -> Duration) -> f64 {
    let mut values: Vec<_> = times.iter().map(pick).collect();
    values.sort_unstable();
    values[values.len() / 2].as_secs_f64() * 1e3
}

/// The images that a scene renders to.
struct Attachments {
    colors: Vec<(Image, vk::ImageView, vk::Format)>,
    depth: (Image, vk::ImageView),
}

impl Attachments {
    fn new(gpu: &Gpu, targets: &Targets) -> Result<Self> {
        let make = |format, usage, aspect| -> Result<_> {
            let image = gpu.image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: SIZE,
                        height: SIZE,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlagBits::TYPE_1)
                    .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC),
            )?;
            // SAFETY: the image is alive, and the view is destroyed before it.
            let view = unsafe {
                gpu.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image.handle)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            ..COLOR_LAYERS
                        }),
                    None,
                )
            }?;
            Ok((image, view))
        };
        Ok(Self {
            colors: targets
                .iter()
                .map(|format| {
                    let (image, view) = make(
                        *format,
                        vk::ImageUsageFlags::COLOR_ATTACHMENT,
                        vk::ImageAspectFlags::COLOR,
                    )?;
                    Ok((image, view, *format))
                })
                .collect::<Result<_>>()?,
            depth: make(
                DEPTH,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            )?,
        })
    }

    fn colors(&self) -> Vec<(vk::Image, vk::ImageView)> {
        self.colors
            .iter()
            .map(|(image, view, _)| (image.handle, *view))
            .collect()
    }

    /// Returns a hash of every image, and the share of the depth image that is not clear any more.
    fn read(&self, gpu: &Gpu) -> Result<(u64, f64)> {
        let pixels = (SIZE * SIZE) as usize;
        let mut hasher = DefaultHasher::new();
        let mut drawn = 0.0;
        let colors = self.colors.iter().map(|(image, _, format)| {
            let bytes = if *format == vk::Format::R16G16B16A16_SFLOAT {
                8
            } else {
                16
            };
            (
                image.handle,
                bytes,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )
        });
        let depth = (
            self.depth.0.handle,
            4,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
        );
        for (image, bytes, aspect, layout) in colors.chain([depth]) {
            let buffer = gpu.buffer(
                pixels * bytes,
                vk::BufferUsageFlags2KHR::TRANSFER_DST,
                Memory::Readback,
                !0,
            )?;
            let pool = gpu.command_pool()?;
            let commands = gpu.command_buffer(pool, vk::CommandBufferLevel::PRIMARY)?;
            let mut barrier = transition(image, layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            barrier.subresource_range.aspect_mask = aspect;
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: SIZE,
                    height: SIZE,
                    depth: 1,
                });
            // SAFETY: the command buffer is used once and waited for, and the buffer holds the whole image.
            let data = unsafe {
                gpu.device
                    .begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default())?;
                gpu.device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(&[barrier]),
                );
                gpu.device.cmd_copy_image_to_buffer(
                    commands,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer.handle,
                    &[region],
                );
                gpu.device.end_command_buffer(commands)?;
                gpu.submit(&[commands])?;
                gpu.device.destroy_command_pool(pool, None);
                std::slice::from_raw_parts(buffer.mapped, buffer.size)
            };
            hasher.write(data);
            if aspect == vk::ImageAspectFlags::DEPTH {
                let covered = bytemuck::cast_slice::<u8, f32>(data)
                    .iter()
                    .filter(|depth| **depth != 0.0)
                    .count();
                drawn = covered as f64 / pixels as f64;
            }
            gpu.destroy_buffer(&buffer);
        }
        Ok((hasher.finish(), drawn))
    }

    fn destroy(&self, gpu: &Gpu) {
        let views = self
            .colors
            .iter()
            .map(|(image, view, _)| (image, view))
            .chain([(&self.depth.0, &self.depth.1)]);
        for (image, view) in views {
            // SAFETY: the GPU is idle.
            unsafe { gpu.device.destroy_image_view(*view, None) };
            gpu.destroy_image(image);
        }
    }
}
