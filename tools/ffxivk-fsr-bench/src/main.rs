//! Gate 0b: does the installed FSR library run on this GPU, does it give a sane image, and what does it cost?
//!
//! The input is a still, smooth synthetic image, so the right output is known.

mod between;
mod gpu;

use ash::vk;
use ffxivk_upscale::{
    ffx::{self, Coords, Dimensions, Header, Resource},
    fsr::{Library, Options, Upscaler},
};
use gpu::{Gpu, Image, Result};
use half::f16;
use std::{env, process::ExitCode};

const WARM_UP: usize = 30;
const FRAMES: usize = 200;
/// Enough to judge the image, too few to time.
const CHECK_FRAMES: usize = 8;
/// Largest acceptable mean difference from the known image, whose values span 0.1 to 0.9.
const TOLERANCE: f64 = 0.02;

const CASES: &[(&str, Dimensions, Dimensions)] = &[
    ("1080p native AA", size(1920, 1080), size(1920, 1080)),
    ("1080p quality", size(1280, 720), size(1920, 1080)),
    ("1440p native AA", size(2560, 1440), size(2560, 1440)),
    ("1440p quality", size(1706, 960), size(2560, 1440)),
    ("1440p performance", size(1280, 720), size(2560, 1440)),
];

const fn size(width: u32, height: u32) -> Dimensions {
    Dimensions { width, height }
}

unsafe extern "C" fn message(kind: u32, text: *const u16) {
    // SAFETY: the library passes a null-terminated string.
    let text = unsafe {
        let length = (0..4096).take_while(|i| *text.add(*i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, length))
    };
    println!(
        "    [{}] {}",
        if kind == 0 { "error" } else { "warning" },
        text.trim_end()
    );
}

/// The still image, as a function of position in 0..1.
fn pattern(x: f32, y: f32) -> [f32; 3] {
    let wave = |t: f32| 0.5 + 0.4 * (t * std::f32::consts::TAU).sin();
    [wave(x), wave(y), wave(x + y)]
}

fn pattern_bytes(size: Dimensions) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((size.width * size.height * 8) as usize);
    for y in 0..size.height {
        for x in 0..size.width {
            let [r, g, b] = pattern(
                (x as f32 + 0.5) / size.width as f32,
                (y as f32 + 0.5) / size.height as f32,
            );
            for value in [r, g, b, 1.0] {
                bytes.extend(f16::from_f32(value).to_le_bytes());
            }
        }
    }
    bytes
}

fn mean_error(bytes: &[u8], size: Dimensions) -> f64 {
    let mut sum = 0.0;
    for (index, pixel) in bytes.as_chunks::<8>().0.iter().enumerate() {
        let (x, y) = (index as u32 % size.width, index as u32 / size.width);
        let want = pattern(
            (x as f32 + 0.5) / size.width as f32,
            (y as f32 + 0.5) / size.height as f32,
        );
        for (channel, want) in want.iter().enumerate() {
            let have = f16::from_le_bytes([pixel[channel * 2], pixel[channel * 2 + 1]]).to_f32();
            // A NaN must fail the comparison instead of vanishing in it.
            sum += if have.is_finite() {
                f64::from((have - want).abs())
            } else {
                f64::INFINITY
            };
        }
    }
    sum / (f64::from(size.width) * f64::from(size.height) * 3.0)
}

struct Timing {
    median: f64,
    p95: f64,
    error: f64,
}

struct Images {
    color: Image,
    depth: Image,
    motion: Image,
    output: Image,
}

fn images(gpu: &Gpu, render: Dimensions, display: Dimensions) -> Result<Images> {
    let input = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let output = vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let images = Images {
        color: gpu.image(vk::Format::R16G16B16A16_SFLOAT, render, input)?,
        depth: gpu.image(vk::Format::R32_SFLOAT, render, input)?,
        motion: gpu.image(vk::Format::R16G16_SFLOAT, render, input)?,
        output: gpu.image(vk::Format::R16G16B16A16_SFLOAT, display, output)?,
    };
    let pixels = (render.width * render.height) as usize;
    gpu.upload(&images.color, &pattern_bytes(render))?;
    gpu.upload(&images.depth, &0.01f32.to_le_bytes().repeat(pixels))?;
    gpu.upload(&images.motion, &vec![0; pixels * 4])?;
    gpu.run(|commands| {
        gpu.transition(
            commands,
            &images.output,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
        );
        Ok(())
    })?;
    Ok(images)
}

fn bench(
    library: &Library,
    gpu: &Gpu,
    version: u64,
    (render, display): (Dimensions, Dimensions),
    count: (usize, usize),
) -> Result<Timing> {
    let options = Options {
        version,
        flags: ffx::create_flags::HIGH_DYNAMIC_RANGE
            | ffx::create_flags::DEPTH_INVERTED
            | ffx::create_flags::DEPTH_INFINITE
            | ffx::create_flags::AUTO_EXPOSURE
            | ffx::create_flags::DEBUG_CHECKING,
        render,
        display,
        message: Some(message),
    };
    // SAFETY: the device outlives this function, and has the extensions if the GPU does.
    let mut upscaler = unsafe { library.upscaler(gpu.context(), &options) }?;
    match upscaler.inputs() {
        Ok((required, optional)) => {
            println!("    inputs: {required:#b} required, {optional:#b} optional");
        }
        Err(error) => println!("    inputs: {error}"),
    }
    let images = images(gpu, render, display)?;
    let result = frames(&mut upscaler, gpu, &images, count);
    // Every run has finished, so nothing uses it.
    drop(upscaler);
    for image in [images.color, images.depth, images.motion, images.output] {
        gpu.destroy(image);
    }
    result
}

fn frames(
    upscaler: &mut Upscaler<'_>,
    gpu: &Gpu,
    images: &Images,
    (warm_up, count): (usize, usize),
) -> Result<Timing> {
    let (render, display) = (images.color.size, images.output.size);
    upscaler.jitter_phases(render.width, display.width)?;
    let read = |image: &Image, format| {
        Resource::image(
            image.handle,
            format,
            image.size,
            ffx::usage::READ_ONLY,
            ffx::state::COMPUTE_READ,
        )
    };

    let mut times = Vec::with_capacity(count);
    for frame in 0..warm_up + count {
        let dispatch = ffx::DispatchUpscale {
            header: Header::new(ffx::DISPATCH_UPSCALE),
            command_buffer: vk::CommandBuffer::null(),
            color: read(&images.color, ffx::format::R16G16B16A16_FLOAT),
            depth: read(&images.depth, ffx::format::R32_FLOAT),
            motion_vectors: read(&images.motion, ffx::format::R16G16_FLOAT),
            exposure: Resource::NONE,
            reactive: Resource::NONE,
            transparency_and_composition: Resource::NONE,
            output: Resource::image(
                images.output.handle,
                ffx::format::R16G16B16A16_FLOAT,
                display,
                ffx::usage::UNORDERED_ACCESS,
                ffx::state::UNORDERED_ACCESS,
            ),
            // The image was not rendered with jitter, so none is reported.
            jitter: Coords::default(),
            motion_vector_scale: Coords {
                x: render.width as f32,
                y: render.height as f32,
            },
            render_size: render,
            upscale_size: display,
            enable_sharpening: false,
            sharpness: 0.0,
            frame_time_delta: 1000.0 / 60.0,
            pre_exposure: 1.0,
            reset: frame == 0,
            // Inverted and infinite: the planes swap, and the far one is at infinity.
            camera_near: f32::MAX,
            camera_far: 0.1,
            camera_fov_vertical: 0.78,
            view_space_to_meters: 1.0,
            flags: 0,
        };
        let time = gpu.run(|commands| {
            let dispatch = ffx::DispatchUpscale {
                command_buffer: commands,
                ..dispatch
            };
            // SAFETY: the images are alive and in the states the descriptor gives.
            unsafe { upscaler.record(&dispatch) }
        })?;
        if frame >= warm_up {
            times.push(time);
        }
    }
    times.sort_by(f64::total_cmp);
    let error = mean_error(&gpu.download(&images.output, 8)?, display);
    Ok(Timing {
        median: times[count / 2],
        p95: times[count * 95 / 100],
        error,
    })
}

fn main() -> Result<ExitCode> {
    let path = env::args_os().nth(1).ok_or(
        "usage: ffxivk-fsr-bench <amd_fidelityfx_upscaler_vk.dll> [list | check | between [frames] | case filter]",
    )?;
    let filter = env::args().nth(2).unwrap_or_default();
    // SAFETY: the user names a FidelityFX library.
    let library = unsafe { Library::load(&path) }?;
    let gpu = Gpu::new()?;
    println!("{}, optional extensions: {:?}", gpu.name, gpu.extensions);
    if filter == "list" {
        for (what, kind) in [
            ("upscaling", ffx::CREATE_UPSCALE),
            ("frame generation", ffx::CREATE_FRAME_GENERATION),
        ] {
            // SAFETY: the device is alive.
            match unsafe { library.versions(&gpu.context(), kind) } {
                Ok(versions) => println!("{what}: {versions:x?}"),
                Err(error) => println!("{what}: {error}"),
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    if filter == "between" {
        let frames = env::args().nth(3).and_then(|count| count.parse().ok());
        return between::run(&library, &gpu, frames.unwrap_or(FRAMES).max(2));
    }
    // SAFETY: the device is alive.
    let versions = unsafe { library.versions(&gpu.context(), ffx::CREATE_UPSCALE) }?;
    println!("providers: {versions:x?}");
    let (filter, warm_up, frames) = match filter.as_str() {
        "check" => ("", 0, CHECK_FRAMES),
        filter => (filter, WARM_UP, FRAMES),
    };

    let mut failed = false;
    for version in &versions {
        println!("FSR {}", version.name);
        for (case, render, display) in CASES.iter().filter(|(case, ..)| case.contains(filter)) {
            match bench(
                &library,
                &gpu,
                version.id,
                (*render, *display),
                (warm_up, frames),
            ) {
                Ok(t) => {
                    let sane = t.error <= TOLERANCE;
                    failed |= !sane;
                    let verdict = if sane { "ok" } else { "WRONG IMAGE" };
                    let time = if frames == CHECK_FRAMES {
                        "not timed".into()
                    } else {
                        format!("median {:6.3} ms  p95 {:6.3} ms", t.median, t.p95)
                    };
                    println!("  {case:<18} {time}  mean error {:.4}  {verdict}", t.error);
                }
                Err(error) => {
                    failed = true;
                    println!("  {case:<18} FAILED: {error}");
                }
            }
        }
    }
    Ok(if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}
