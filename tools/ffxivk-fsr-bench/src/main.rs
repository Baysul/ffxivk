//! Gate 0b: does the installed FSR library run on this GPU, does it give a sane image, and what does it cost?
//!
//! The input is a still, smooth synthetic image, so the right output is known.

mod gpu;

use ash::vk;
use ffxivk_upscale::ffx::{self, Coords, Dimensions, Header, Resource};
use gpu::{Gpu, Image, Result};
use half::f16;
use libloading::Library;
use std::{
    env,
    ffi::{CStr, c_char, c_void},
    process::ExitCode,
    ptr,
};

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

struct Api {
    create: ffx::CreateContext,
    destroy: ffx::DestroyContext,
    query: ffx::Query,
    dispatch: ffx::Dispatch,
}

fn check(what: &str, code: u32) -> Result<()> {
    if code == ffx::OK {
        Ok(())
    } else {
        Err(format!("{what} returned {code}").into())
    }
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

fn versions(api: &Api, gpu: &Gpu) -> Result<Vec<(u64, String)>> {
    let context = gpu.context();
    let mut count = 0;
    let mut query = ffx::QueryVersions {
        header: Header::new(ffx::QUERY_VERSIONS),
        create_kind: ffx::CREATE_UPSCALE,
        device: (&raw const context).cast(),
        count: &mut count,
        ids: ptr::null_mut(),
        names: ptr::null_mut(),
    };
    // SAFETY: the first call asks for the count, and the second gets arrays of that length.
    unsafe {
        check(
            "query versions",
            (api.query)(ptr::null_mut(), (&raw mut query).cast()),
        )?;
        let mut ids = vec![0u64; *query.count as usize];
        let mut names = vec![ptr::null::<c_char>(); ids.len()];
        query.ids = ids.as_mut_ptr();
        query.names = names.as_mut_ptr();
        check(
            "query versions",
            (api.query)(ptr::null_mut(), (&raw mut query).cast()),
        )?;
        let name = |n: *const c_char| {
            if n.is_null() {
                "?".into()
            } else {
                CStr::from_ptr(n).to_string_lossy()
            }
        };
        Ok(ids
            .into_iter()
            .zip(names)
            .map(|(id, n)| (id, name(n).into_owned()))
            .collect())
    }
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
    api: &Api,
    gpu: &Gpu,
    version: u64,
    (render, display): (Dimensions, Dimensions),
    (warm_up, count): (usize, usize),
) -> Result<Timing> {
    // Built from the tail up: a descriptor must not change once the one before it points at it.
    let mut api_version = ffx::CreateUpscaleVersion {
        header: Header::new(ffx::CREATE_UPSCALE_VERSION),
        version: ffx::UPSCALER_VERSION,
    };
    let mut choice = ffx::OverrideVersion {
        header: Header {
            kind: ffx::OVERRIDE_VERSION,
            next: (&raw mut api_version).cast(),
        },
        version_id: version,
    };
    let mut backend = ffx::CreateBackendVk {
        header: Header {
            kind: ffx::CREATE_BACKEND_VK,
            next: (&raw mut choice).cast(),
        },
        context: gpu.context(),
    };
    let mut create = ffx::CreateUpscale {
        header: Header {
            kind: ffx::CREATE_UPSCALE,
            next: (&raw mut backend).cast(),
        },
        flags: ffx::create_flags::HIGH_DYNAMIC_RANGE
            | ffx::create_flags::DEPTH_INVERTED
            | ffx::create_flags::DEPTH_INFINITE
            | ffx::create_flags::AUTO_EXPOSURE
            | ffx::create_flags::DEBUG_CHECKING,
        max_render_size: render,
        max_upscale_size: display,
        message: Some(message),
    };

    let mut context: *mut c_void = ptr::null_mut();
    // SAFETY: the descriptor chain lives until the call returns.
    check("create context", unsafe {
        (api.create)(&mut context, (&raw mut create).cast(), ptr::null())
    })?;
    let images = images(gpu, render, display)?;
    let result = frames(api, gpu, &mut context, &images, (warm_up, count));
    // SAFETY: every run has finished, so nothing uses the context.
    check("destroy context", unsafe {
        (api.destroy)(&mut context, ptr::null())
    })?;
    for image in [images.color, images.depth, images.motion, images.output] {
        gpu.destroy(image);
    }
    result
}

fn frames(
    api: &Api,
    gpu: &Gpu,
    context: &mut *mut c_void,
    images: &Images,
    (warm_up, count): (usize, usize),
) -> Result<Timing> {
    let (render, display) = (images.color.size, images.output.size);
    let mut phases = 0;
    let mut query = ffx::QueryJitterPhaseCount {
        header: Header::new(ffx::QUERY_JITTER_PHASE_COUNT),
        render_width: render.width,
        display_width: display.width,
        count: &mut phases,
    };
    // SAFETY: the query points at a live integer.
    check("query jitter phases", unsafe {
        (api.query)(context, (&raw mut query).cast())
    })?;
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
            check("dispatch", unsafe {
                (api.dispatch)(context, (&raw const dispatch).cast())
            })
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
        "usage: ffxivk-fsr-bench <amd_fidelityfx_upscaler_vk.dll> [list | check | case filter]",
    )?;
    let filter = env::args().nth(2).unwrap_or_default();
    // SAFETY: the user names a FidelityFX library, whose exports have the types in `ffx`.
    let (_library, api) = unsafe {
        let library = Library::new(path)?;
        let api = Api {
            create: *library.get(b"ffxCreateContext\0")?,
            destroy: *library.get(b"ffxDestroyContext\0")?,
            query: *library.get(b"ffxQuery\0")?,
            dispatch: *library.get(b"ffxDispatch\0")?,
        };
        (library, api)
    };
    let gpu = Gpu::new()?;
    println!("{}, optional extensions: {:?}", gpu.name, gpu.extensions);
    let versions = versions(&api, &gpu)?;
    println!("providers: {versions:x?}");
    if filter == "list" {
        return Ok(ExitCode::SUCCESS);
    }
    let (filter, warm_up, frames) = match filter.as_str() {
        "check" => ("", 0, CHECK_FRAMES),
        filter => (filter, WARM_UP, FRAMES),
    };

    let mut failed = false;
    for (id, name) in &versions {
        println!("FSR {name}");
        for (case, render, display) in CASES.iter().filter(|(case, ..)| case.contains(filter)) {
            match bench(&api, &gpu, *id, (*render, *display), (warm_up, frames)) {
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
