//! Does the library make the right frame in between, and what does it cost?
//!
//! A pattern moves to the right by the same number of pixels each frame, behind a box that stands still like a UI. So the right
//! frame in between is known: half the way for the pattern, and the box where it was.

use crate::gpu::{Gpu, Image, Result};
use ash::vk;
use ffxivk_upscale::{
    ffx::{self, Coords, Dimensions, Resource, generation_flags},
    fsr::Library,
    generation::{Camera, Options, Pictures, Scene},
};
use half::f16;
use std::process::ExitCode;

/// In pixels of the display for each frame.
const SPEED: f32 = 8.0;
/// After as many frames, the same pictures come again. The pattern repeats by then, so it goes on without a jump.
const PICTURES: usize = 32;

/// The colour at a place of the pattern. It repeats after `SPEED * PICTURES` pixels.
fn pattern(x: f32, y: f32) -> [f32; 3] {
    let turn = std::f32::consts::TAU / (SPEED * PICTURES as f32);
    let wave = |t: f32| 0.5 + 0.2 * t.sin();
    let fine = 0.15 * (x * turn * 5.0 + (y * 0.043).sin() * 2.0).sin();
    [
        wave(x * turn + y * 0.021) + fine,
        wave(x * turn * 2.0 - y * 0.034) + fine,
        wave(x * turn * 3.0 + y * 0.013) + fine,
    ]
}

/// White and black stripes, as fine as letters.
fn box_at(x: u32, y: u32, size: Dimensions) -> Option<[f32; 3]> {
    let is_inside = (size.width / 4..size.width / 2).contains(&x)
        && (size.height / 4..size.height / 3).contains(&y);
    is_inside.then(|| {
        [if (x / 2 + y / 3).is_multiple_of(3) {
            1.0
        } else {
            0.05
        }; 3]
    })
}

fn picture(size: Dimensions, moved: f32, has_box: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((size.width * size.height * 4) as usize);
    for y in 0..size.height {
        for x in 0..size.width {
            let ui = has_box.then(|| box_at(x, y, size)).flatten();
            let color = ui.unwrap_or_else(|| pattern(x as f32 - moved, y as f32));
            bytes.extend(color.map(|value| (value * 255.0).round() as u8));
            bytes.push(255);
        }
    }
    bytes
}

/// The mean difference to another picture, in steps of 255, for the pattern and for the box. A strip at the edge does not count,
/// because what comes in there is not known.
fn differences(have: &[u8], want: &[u8], size: Dimensions) -> [f64; 2] {
    let (mut sums, mut counts) = ([0.0; 2], [0.0; 2]);
    for (index, (have, want)) in have
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0)
        .enumerate()
    {
        let (x, y) = (index as u32 % size.width, index as u32 / size.width);
        if !(32..size.width - 32).contains(&x) {
            continue;
        }
        let which = usize::from(box_at(x, y, size).is_some());
        for channel in 0..3 {
            sums[which] += f64::from(have[channel].abs_diff(want[channel]));
        }
        counts[which] += 3.0;
    }
    [sums[0] / counts[0], sums[1] / counts[1]]
}

pub fn run(library: &Library, gpu: &Gpu, frames: usize) -> Result<ExitCode> {
    // SAFETY: the device is alive.
    let versions = unsafe { library.versions(&gpu.context(), ffx::CREATE_FRAME_GENERATION) }?;
    let mut is_right = true;
    for version in &versions {
        println!("frame generation {}", version.name);
        for [width, height] in [[1920, 1080], [2560, 1440]] {
            let size = Dimensions { width, height };
            is_right &= case(library, gpu, version.id, size, frames)?;
        }
    }
    Ok(if is_right {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn case(
    library: &Library,
    gpu: &Gpu,
    version: u64,
    size: Dimensions,
    frames: usize,
) -> Result<bool> {
    let options = Options {
        version,
        flags: generation_flags::DEPTH_INVERTED
            | generation_flags::DEPTH_INFINITE
            | generation_flags::DEBUG_CHECKING,
        render: size,
        display: size,
        format: ffx::format::R8G8B8A8_UNORM,
    };
    // SAFETY: the device outlives this function, and has the extensions if the GPU does.
    let mut generator = unsafe { library.generator(gpu.context(), &options) }?;
    // The library copies the pictures to keep them for the next frame.
    let input = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let output = vk::ImageUsageFlags::STORAGE | input;
    let color = vk::Format::R8G8B8A8_UNORM;
    let pixels = (size.width * size.height) as usize;

    let depth = gpu.image(vk::Format::R32_SFLOAT, size, input)?;
    gpu.upload(&depth, &0.01f32.to_le_bytes().repeat(pixels))?;
    let motion = gpu.image(vk::Format::R16G16_SFLOAT, size, input)?;
    // To where it was in the last frame. The box does not say that it stands still, as the game's UI does not.
    let back = [f16::from_f32(-SPEED), f16::ZERO].map(f16::to_le_bytes);
    gpu.upload(&motion, &back.concat().repeat(pixels))?;
    let mut shown = Vec::new();
    for index in 0..PICTURES {
        let pair = [true, false].map(|has_box| -> Result<Image> {
            let image = gpu.image(color, size, input)?;
            gpu.upload(&image, &picture(size, SPEED * index as f32, has_box))?;
            Ok(image)
        });
        let [finished, without_ui] = pair;
        shown.push([finished?, without_ui?]);
    }
    let between = gpu.image(color, size, output)?;
    gpu.run(|commands| {
        let layout = vk::ImageLayout::GENERAL;
        gpu.transition(commands, &between, vk::ImageLayout::UNDEFINED, layout);
        Ok(())
    })?;

    let read = |image: &Image, format| {
        let state = ffx::state::COMPUTE_READ;
        Resource::image(image.handle, format, size, ffx::usage::READ_ONLY, state)
    };
    let mut times = Vec::new();
    let mut last = 0;
    for frame in 0..frames {
        last = frame % PICTURES;
        let [finished, without_ui] = &shown[last];
        let scene = Scene {
            depth: read(&depth, ffx::format::R32_FLOAT),
            motion: read(&motion, ffx::format::R16G16_FLOAT),
            size,
            jitter: Coords::default(),
            motion_scale: Coords { x: 1.0, y: 1.0 },
            milliseconds: 10.0,
            camera: Camera {
                position: [0.0; 3],
                up: [0.0, 1.0, 0.0],
                right: [1.0, 0.0, 0.0],
                forward: [0.0, 0.0, -1.0],
                near: f32::MAX,
                far: 0.1,
                fov_vertical: 0.78,
            },
            is_new: frame == 0,
        };
        let pictures = Pictures {
            finished: read(finished, ffx::format::R8G8B8A8_UNORM),
            without_ui: read(without_ui, ffx::format::R8G8B8A8_UNORM),
            between: Resource::image(
                between.handle,
                ffx::format::R8G8B8A8_UNORM,
                size,
                ffx::usage::UNORDERED_ACCESS,
                ffx::state::UNORDERED_ACCESS,
            ),
        };
        // SAFETY: the images are alive and in the states the descriptors give.
        times.push(gpu.run(|commands| unsafe { generator.record(commands, &scene, &pictures) })?);
    }
    let have = gpu.download(&between, 4)?;
    drop(generator);
    let at = SPEED * last as f32;
    let [made, box_made] = differences(&have, &picture(size, at - SPEED / 2.0, true), size);
    let [repeated, _] = differences(&have, &picture(size, at, true), size);
    let [as_before, _] = differences(&have, &picture(size, at - SPEED, true), size);
    times.drain(..frames / 4);
    times.sort_by(f64::total_cmp);
    println!(
        "  {}x{}: {:.3} ms on the GPU (95 % under {:.3}); off by {made:.2} of 255 from the frame in between, {repeated:.2} from this \
         one, {as_before:.2} from the last; the box by {box_made:.2}",
        size.width,
        size.height,
        times[times.len() / 2],
        times[times.len() * 95 / 100],
    );
    for image in shown.into_iter().flatten().chain([depth, motion, between]) {
        gpu.destroy(image);
    }
    Ok(made < 1.0 && box_made < 1.0)
}
