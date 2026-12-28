//! Draws a recorded frame with our own Vulkan code, and compares each pass with what DXVK made of it. That finds
//! differences. Which of the two is right is up to the rules of D3D11, and DXVK can be wrong.

mod bounds;
mod compare;
mod objects;
mod prepare;
mod record;
mod state;

use crate::Result;
use ash::vk;
use ffxivk_frame::{
    format::Shape,
    pairing,
    passes::{self, Pass, passes},
    recording::Recording,
};
use ffxivk_gpu::gpu::Gpu;
use ffxivk_shaders::dxbc_spirv::DxbcSpirv;
use objects::Objects;
use prepare::Prepared;
use record::Recorder;
use std::{collections::BTreeMap, fs, io, ops::Range, path::Path, time::Instant};

#[derive(Debug, Clone)]
pub struct Options {
    /// Runs on the real GPU instead of the software renderer. A mistake can then reset the GPU and end the desktop
    /// session, so the software renderer goes first.
    real_gpu: bool,
    /// Passes start from what the ones before them drew. Otherwise they start from the reference, so that a mistake shows
    /// only in the pass that makes it.
    chained: bool,
    /// Copies of 24-bit depth keep the 32 bits that the GPU has, and what is read back is cut off instead of rounded. DXVK
    /// does both on RADV, and D3D11 asks for neither. This is for comparing with DXVK to the last bit.
    like_dxvk: bool,
    /// The passes to run. What the ones before them wrote comes from the reference.
    passes: Range<usize>,
    /// The draws to run of each pass, by number in the pass. With some left out, nothing is compared.
    draws: Range<usize>,
}

impl Options {
    const ALL: Range<usize> = 0..usize::MAX;

    /// `None` when one of them does not exist.
    pub fn parse<'a>(options: impl Iterator<Item = &'a str>) -> Option<Self> {
        let mut parsed = Self {
            real_gpu: false,
            chained: false,
            like_dxvk: false,
            passes: Self::ALL,
            draws: Self::ALL,
        };
        for option in options {
            let range = |text: &str| {
                let (start, end) = text.split_once("..")?;
                Some(start.parse().ok()?..end.parse().ok()?)
            };
            match option.split_once('=') {
                None if option == "real-gpu" => parsed.real_gpu = true,
                None if option == "chained" => parsed.chained = true,
                None if option == "like-dxvk" => parsed.like_dxvk = true,
                Some(("passes", text)) => parsed.passes = range(text)?,
                Some(("draws", text)) => parsed.draws = range(text)?,
                _ => return None,
            }
        }
        Some(parsed)
    }
}

/// `reference` is what the mode of that name wrote.
pub fn run(
    recording: &Recording,
    reference: &Path,
    compiler: &Path,
    options: &Options,
) -> Result<()> {
    let start = Instant::now();
    let gpu = Gpu::new(if options.real_gpu {
        vk::PhysicalDeviceType::DISCRETE_GPU
    } else {
        vk::PhysicalDeviceType::CPU
    })?;
    println!("{}", gpu.name);
    let compiler = DxbcSpirv::load(compiler)?;
    let pairing = pairing::pair(recording)?;
    let passes = passes(recording);
    let mut objects = Objects::new(&gpu, recording, options.like_dxvk)?;
    println!("resources ready after {:.1?}", start.elapsed());
    let prepared = prepare::prepare(&gpu, &mut objects, recording, &pairing, &passes, &compiler)?;
    println!(
        "{} pipelines ready after {:.1?}",
        prepared.pipelines.len(),
        start.elapsed()
    );

    let contents = bounds::Contents::new(&objects, recording);
    let report = bounds::check(&prepared, &contents);
    println!(
        "{} draws and dispatches checked after {:.1?}, {} kinds of problem",
        report.checked,
        start.elapsed(),
        report.problems.len()
    );
    for (problem, (count, place)) in &report.problems {
        println!("  {count} x {problem}; first in {place}");
    }
    println!(
        "{} slots with another kind of view than the shader expects",
        objects.mismatches
    );
    if options.real_gpu && !report.problems.is_empty() {
        return Err("this could make the GPU read memory that is not there".into());
    }

    let expected = |pass, address| fs::read(reference.join(passes::reference_file(pass, address)));
    let mut skipped = BTreeMap::new();
    for (number, pass) in passes.iter().enumerate().take(options.passes.start) {
        skipped.extend(pass.writes.iter().map(|address| (*address, number)));
    }
    for (address, pass) in skipped {
        objects.write(&BTreeMap::from([(address, expected(pass, address)?)]))?;
    }

    let result = run_passes(&gpu, &mut objects, &prepared, &passes, options, expected);
    for pipeline in prepared.pipelines {
        // SAFETY: `Gpu::run` waits for the GPU, even when it fails.
        unsafe { gpu.device().destroy_pipeline(pipeline, None) };
    }
    println!("done after {:.1?}", start.elapsed());
    result
}

/// `expected` is what a pass left in a resource in the reference.
fn run_passes(
    gpu: &Gpu,
    objects: &mut Objects<'_>,
    prepared: &Prepared,
    passes: &[Pass],
    options: &Options,
    expected: impl Fn(usize, u64) -> io::Result<Vec<u8>>,
) -> Result<()> {
    let (mut same, mut close, mut far) = (0, 0, 0);
    let to_run = passes.iter().zip(&prepared.steps).enumerate();
    for (number, (pass, steps)) in to_run.take(options.passes.end).skip(options.passes.start) {
        // Before the pass runs, because it could be the last thing that this process does.
        eprintln!("running pass {number}");
        bounds::check_indirect(objects, pass, steps)
            .map_err(|error| format!("pass {number}: {error}"))?;
        gpu.run(|commands| {
            let recorder = Recorder {
                gpu,
                objects,
                prepared,
                commands,
                draws: options.draws.clone(),
            };
            // SAFETY: the command buffer is new.
            unsafe { recorder.steps(steps) }
        })
        .map_err(|error| format!("pass {number}: {error}"))?;
        if options.draws != Options::ALL {
            continue;
        }

        let found = objects
            .read(pass.writes.iter().copied())
            .map_err(|error| format!("reading back pass {number}: {error}"))?;
        let mut corrections = BTreeMap::new();
        for (address, found) in found {
            let shape = objects.textures.get(&address).map_or(
                Shape::Buffer {
                    bytes: found.len() as u32,
                },
                |texture| texture.shape,
            );
            let expected = expected(number, address)?;
            let Some(difference) = compare::compare(shape, &expected, &found) else {
                same += 1;
                continue;
            };
            if difference.far == 0 {
                close += 1;
            } else {
                far += 1;
            }
            println!(
                "pass {number}, {:?}, {} draws, {address:#x} {}: {difference}",
                pass.work,
                pass.draws,
                describe(shape),
            );
            corrections.insert(address, expected);
        }
        if !options.chained {
            objects
                .correct(&corrections)
                .map_err(|error| format!("correcting pass {number}: {error}"))?;
        }
    }
    println!(
        "results of passes: {same} the same to the last bit, {close} apart by rounding, {far} further apart"
    );
    Ok(())
}

fn describe(shape: Shape) -> String {
    match shape {
        Shape::Buffer { bytes } => format!("buffer of {bytes} bytes"),
        Shape::Texture { size, format, .. } => {
            format!("{}x{}x{} format {format}", size[0], size[1], size[2])
        }
    }
}
