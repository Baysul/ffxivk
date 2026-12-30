//! Draws a recorded frame with our own Vulkan code, and compares each pass with what DXVK made of it. That finds
//! differences. Which of the two is right is up to the rules of D3D11, and DXVK can be wrong.

mod bounds;
mod compare;
mod game_memory;
mod objects;
mod passes;

use crate::Result;
use ash::vk;
use ffxivk_backend::{
    Device, Frame, builder::Builder, contents::Depth24, device, record::Recorder, turn::Turn,
};
use ffxivk_cmd_ir::memory;
use ffxivk_frame::{
    format::Shape,
    passes::{Pass, reference_file},
    recording::Recording,
};
use ffxivk_gpu::gpu::{Choice, Gpu};
use ffxivk_shaders::dxbc_spirv::DxbcSpirv;
use game_memory::GameMemory;
use objects::{Access, Table};
use passes::Built;
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs, io,
    ops::Range,
    path::Path,
    time::Instant,
};

#[derive(Debug, Clone)]
pub struct Options {
    /// Runs on the real GPU instead of the software renderer. A mistake can then reset the GPU and end the desktop
    /// session, so the software renderer goes first.
    real_gpu: bool,
    /// Passes start from what the ones before them drew. Otherwise they start from the reference, so that a mistake shows
    /// only in the pass that makes it.
    chained: bool,
    /// All passes run in one piece, which shows whether they wait for each other where they have to. Nothing can check the
    /// group counts that shaders write then, so on the real GPU the passes run one by one first.
    at_once: bool,
    /// How often to build and record the frame, instead of running it.
    bench: usize,
    /// How often the GPU runs the passes again after `at_once`, to measure how long they take.
    times: u32,
    /// Copies of 24-bit depth keep the 32 bits that the GPU has, and what is read back is cut off instead of rounded. DXVK
    /// does both on RADV, and D3D11 asks for neither. This is for comparing with DXVK to the last bit.
    like_dxvk: bool,
    /// Pipelines are only put together from their libraries, and not optimized as a whole.
    fast_link: bool,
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
            at_once: false,
            bench: 0,
            times: 0,
            like_dxvk: false,
            fast_link: false,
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
                None if option == "at-once" => parsed.at_once = true,
                None if option == "like-dxvk" => parsed.like_dxvk = true,
                None if option == "fast-link" => parsed.fast_link = true,
                Some(("passes", text)) => parsed.passes = range(text)?,
                Some(("bench", text)) => parsed.bench = text.parse().ok()?,
                // More could take so long that the kernel resets the GPU.
                Some(("times", text)) => {
                    parsed.times = text.parse().ok().filter(|times| *times <= 100)?;
                }
                Some(("draws", text)) => parsed.draws = range(text)?,
                _ => return None,
            }
        }
        (parsed.times == 0 || parsed.at_once).then_some(parsed)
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
    let gpu: &'static Gpu = Box::leak(Box::new(Gpu::new(
        Choice::Kind(if options.real_gpu {
            vk::PhysicalDeviceType::DISCRETE_GPU
        } else {
            vk::PhysicalDeviceType::CPU
        }),
        false,
    )?));
    println!("{}", gpu.name);
    let device = Device::new(
        gpu,
        Box::new(DxbcSpirv::load(compiler)?),
        device::Options {
            linking: if options.fast_link {
                device::Linking::Fast
            } else {
                device::Linking::Optimized
            },
            keeps_depth_bits: options.like_dxvk,
            ..device::Options::default()
        },
    )?;
    let table = Table::load(device, recording)?;
    println!("resources ready after {:.1?}", start.elapsed());
    // SAFETY: this is the only one.
    let mut turn = unsafe { Turn::new() };
    let passes = ffxivk_frame::passes::passes(recording);
    let building = Instant::now();
    let mut builder = Builder::new(device);
    let frame = recording.buffered_frame();
    let frame = frame.ok_or("the recording does not tell which buffers belong to its frame")?;
    let queue = (recording, frame);
    let built = passes::build(
        &mut builder,
        &mut turn,
        queue,
        &table,
        &passes,
        !options.at_once,
    )?;
    println!(
        "{} steps with {} draws built in {:.1?}",
        built.frame.steps.len(),
        built.frame.draws.len(),
        building.elapsed()
    );
    device.finish_compiling();
    println!("pipelines ready after {:.1?}", start.elapsed());
    if options.bench != 0 {
        drop(built);
        let _memory = GameMemory::map(recording)?;
        // SAFETY: all that the commands lead to was recorded, and is now where it was.
        let live = unsafe { memory::Live::new() };
        return bench(options.bench, device, || {
            passes::build_at_once(&mut builder, &mut turn, queue, &live, &table)
        });
    }

    // SAFETY: the GPU only starts with the first pass.
    let report = unsafe { bounds::check(&built.frame, &built.steps) };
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
        built.mismatches
    );
    if options.real_gpu && !report.problems.is_empty() {
        return Err("this could make the GPU read memory that is not there".into());
    }

    let depth = if options.like_dxvk {
        Depth24::CutOff
    } else {
        Depth24::Rounded
    };
    let expected = |pass, address| fs::read(reference.join(reference_file(pass, address)));
    let to_run = options.passes.start..options.passes.end.min(passes.len());
    let mut skipped = BTreeMap::new();
    for (number, pass) in passes.iter().enumerate().take(to_run.start) {
        skipped.extend(pass.writes.iter().map(|address| (*address, number)));
    }
    let mut run = Run {
        device,
        recording,
        table: &table,
        access: Access::new(device, &table, &turn, depth),
        built: &built,
        passes: &passes,
        options,
        expected,
        tally: Tally::default(),
    };
    for (address, pass) in skipped {
        let contents = BTreeMap::from([(address, expected(pass, address)?)]);
        run.access.write(&contents)?;
    }
    if options.at_once {
        run.at_once(to_run.clone())?;
        if options.times != 0 {
            run.time(to_run)?;
        }
    } else {
        run.one_by_one(to_run)?;
    }
    let Tally { same, close, far } = run.tally;
    println!(
        "results of passes: {same} the same to the last bit, {close} apart by rounding, {far} further apart"
    );
    println!("done after {:.1?}", start.elapsed());
    Ok(())
}

/// Measures how long the CPU takes to build and record the frame. The GPU never gets it.
fn bench(
    count: usize,
    device: &'static Device,
    mut build: impl FnMut() -> Result<Frame>,
) -> Result<()> {
    let mut times = [Vec::new(), Vec::new()];
    for _ in 0..count {
        let start = Instant::now();
        let frame = build()?;
        times[0].push(start.elapsed());
        let start = Instant::now();
        device.gpu.record(|commands| {
            let recorder = Recorder {
                device,
                frame: &frame,
                commands,
            };
            // SAFETY: the command buffer is new, and it is never submitted.
            unsafe { recorder.steps(0..frame.steps.len(), Options::ALL) }
        })?;
        times[1].push(start.elapsed());
    }
    for (what, times) in ["build", "record"].into_iter().zip(&mut times) {
        times.sort_unstable();
        println!(
            "{what}: {:.2?} at best, {:.2?} in the middle of {count}",
            times[0],
            times[times.len() / 2]
        );
    }
    Ok(())
}

/// How many results are the same to the last bit, apart by rounding, and further apart.
#[derive(Default)]
struct Tally {
    same: usize,
    close: usize,
    far: usize,
}

/// Runs passes, and compares what they leave in resources. `expected` is what a pass left in one in the reference.
struct Run<'a, E> {
    device: &'static Device,
    recording: &'a Recording,
    table: &'a Table,
    access: Access<'a>,
    built: &'a Built,
    passes: &'a [Pass],
    options: &'a Options,
    expected: E,
    tally: Tally,
}

impl<E: Fn(usize, u64) -> io::Result<Vec<u8>>> Run<'_, E> {
    fn steps(&self, steps: Range<usize>) -> Result<()> {
        self.device.gpu.run(|commands| {
            let recorder = Recorder {
                device: self.device,
                frame: &self.built.frame,
                commands,
            };
            // SAFETY: the command buffer is new. Skipped passes have what the reference has.
            unsafe { recorder.steps(steps, self.options.draws.clone()) }
        })
    }

    /// Measures how long the GPU takes for passes that ran before. All runs are in one submission, so that the clock stays up. Each
    /// goes on with what the last one left, which is not quite the recorded frame.
    fn time(&self, passes: Range<usize>) -> Result<()> {
        let gpu = self.device.gpu;
        let count = self.options.times + 1;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count);
        // SAFETY: the info is complete.
        let pool = unsafe { gpu.device().create_query_pool(&info, None) }?;
        let steps = &self.built.steps[passes];
        let steps =
            steps.first().map_or(0, |first| first.start)..steps.last().map_or(0, |last| last.end);
        let recorder = |commands| Recorder {
            device: self.device,
            frame: &self.built.frame,
            commands,
        };
        let done = gpu.run(|commands| {
            // SAFETY: the command buffer is recording, and nothing else uses the pool. The passes ran like this before, and
            // each run waits for the last one.
            unsafe {
                gpu.device().cmd_reset_query_pool(commands, pool, 0, count);
                for number in 0..count {
                    if number != 0 {
                        recorder(commands).steps(steps.clone(), Options::ALL)?;
                    }
                    gpu.full_barrier(commands);
                    let stages = vk::PipelineStageFlags2::ALL_COMMANDS;
                    gpu.device()
                        .cmd_write_timestamp2(commands, stages, pool, number);
                }
            }
            Ok(())
        });
        let mut ticks = vec![0_u64; count as usize];
        // SAFETY: `Gpu::run` waits for the GPU, and nobody uses the pool any more.
        let read = unsafe {
            let flags = vk::QueryResultFlags::TYPE_64;
            let read = done.and_then(|()| {
                let device = gpu.device();
                Ok(device.get_query_pool_results(pool, 0, &mut ticks, flags)?)
            });
            gpu.device().destroy_query_pool(pool, None);
            read
        };
        read?;
        let mut times: Vec<_> = ticks
            .windows(2)
            .map(|pair| gpu.nanoseconds(pair[1] - pair[0]) as f64 / 1e6)
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "GPU: {:.3} ms at best, {:.3} in the middle of {}",
            times[0],
            times[times.len() / 2],
            times.len()
        );
        Ok(())
    }

    /// Compares what a pass left in resources, and returns what should be there for those that differ.
    fn compare(&mut self, number: usize, addresses: &[u64]) -> Result<BTreeMap<u64, Vec<u8>>> {
        let pass = &self.passes[number];
        let mut corrections = BTreeMap::new();
        for (address, found) in self.access.read(addresses.iter().copied())? {
            let shape = self.shape(address)?;
            let expected = (self.expected)(number, address)?;
            let Some(difference) = compare::compare(shape, &expected, &found) else {
                self.tally.same += 1;
                continue;
            };
            if difference.far == 0 {
                self.tally.close += 1;
            } else {
                self.tally.far += 1;
            }
            println!(
                "pass {number}, {:?}, {} draws, {address:#x} {}: {difference}",
                pass.work,
                pass.draws,
                describe(shape),
            );
            corrections.insert(address, expected);
        }
        Ok(corrections)
    }

    /// Runs one pass after the other, and compares each.
    fn one_by_one(&mut self, passes: Range<usize>) -> Result<()> {
        for number in passes {
            // Before the pass runs, because it could be the last thing that this process does.
            eprintln!("running pass {number}");
            let context = |error: Box<dyn Error>| format!("pass {number}: {error}");
            let steps = self.built.steps[number].clone();
            // SAFETY: `Gpu::run` waits for the GPU.
            unsafe { bounds::check_indirect(&self.built.frame.steps[steps.clone()]) }
                .map_err(context)?;
            self.steps(steps).map_err(context)?;
            if self.options.draws != Options::ALL {
                continue;
            }
            let writes: Vec<_> = self.passes[number].writes.iter().copied().collect();
            let corrections = self.compare(number, &writes).map_err(context)?;
            if !self.options.chained && !self.options.at_once {
                self.access.correct(&corrections).map_err(context)?;
            }
        }
        Ok(())
    }

    /// Puts back what was there before the first of these passes.
    fn restart(&mut self, passes: Range<usize>) -> Result<()> {
        if passes.start != 0 {
            return Err("only the whole frame can start again".into());
        }
        let written: BTreeSet<_> = self.passes[passes]
            .iter()
            .flat_map(|pass| pass.writes.iter().copied())
            .collect();
        for address in written {
            let shape = self.shape(address)?;
            let before = objects::before(self.recording, address, shape)?;
            self.access.write(&BTreeMap::from([(address, before)]))?;
        }
        Ok(())
    }

    fn shape(&self, address: u64) -> Result<Shape> {
        if let Some(texture) = self.table.textures.get(&address) {
            return Ok(texture.shape);
        }
        let buffer = self.table.buffers.get(&address);
        let bytes = buffer.ok_or("a resource is missing")?.size;
        Ok(Shape::Buffer { bytes })
    }

    /// Runs all passes without a break, as the game does, and compares what is there at the end.
    fn at_once(&mut self, passes: Range<usize>) -> Result<()> {
        if self.options.real_gpu {
            self.one_by_one(passes.clone())?;
            self.restart(passes.clone())?;
            println!("and now all of it at once");
            self.tally = Tally::default();
        }
        let steps = &self.built.steps[passes.clone()];
        if let [first, .., last] | [first @ last] = steps {
            self.steps(first.start..last.end)?;
        }
        let mut last = BTreeMap::new();
        for number in passes {
            last.extend(self.passes[number].writes.iter().map(|one| (*one, number)));
        }
        for (address, number) in last {
            self.compare(number, &[address])?;
        }
        Ok(())
    }
}

fn describe(shape: Shape) -> String {
    match shape {
        Shape::Buffer { bytes } => format!("buffer of {bytes} bytes"),
        Shape::Texture { size, format, .. } => {
            format!("{}x{}x{} format {format}", size[0], size[1], size[2])
        }
    }
}
