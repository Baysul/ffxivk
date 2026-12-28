//! Gates 0b and 0d: compares dxbc-spirv with vkd3d-shader on the game's own shaders.
//!
//! - `compare` puts every shader through both compilers. An even sample of the vertex and pixel shader pairs that the
//!   game uses then becomes pipelines, to compare compile times and what the driver reports about the generated code.
//! - `details` writes the SPIR-V, the driver's listings and its statistics for each pair of the sample.
//! - `draw` measures the GPU time of the pixel shaders in the sample, for vkd3d-shader and any number of builds of
//!   dxbc-spirv. It needs a GPU with nothing else to do.

mod canvas;
mod draw;
mod full_screen;
mod gpu;
mod loops;
mod vkd3d;

use draw::Variant;
use ffxivk_shaders::{
    Compiler, Result,
    corpus::{self, Package, spread},
    dxbc_spirv::DxbcSpirv,
    spirv,
};
use gpu::{Gpu, Statistics};
use std::{
    collections::BTreeMap,
    env,
    fmt::Write,
    fs,
    hint::black_box,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};
use vkd3d::Vkd3d;

const PAIRS_PER_PACKAGE: usize = 10;
/// Processors left alone while every shader is compiled.
const SPARE_THREADS: usize = 4;
/// A difference in a statistic below this share counts as equal.
const SAME: f64 = 0.02;

const USAGE: &str = "usage: compare <shader directory> <libffxivk_dxbc.so> <libvkd3d-shader.so>
       details <shader directory> <libffxivk_dxbc.so> <libvkd3d-shader.so> <directory to write to>
       draw <shader directory> <table to write> <libvkd3d-shader.so> <libffxivk_dxbc.so>...";

type Compilers<'a> = [&'a dyn Compiler; 2];

fn main() -> Result<()> {
    // RADV otherwise keeps finished shaders on disk and in memory, and the second compile of a pipeline costs nothing.
    // SAFETY: no other thread is running yet.
    unsafe { env::set_var("RADV_DEBUG", "nocache") };
    let arguments: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [mode, shaders, rest @ ..] = &arguments[..] else {
        return Err(USAGE.into());
    };
    let packages = corpus::load(shaders)?;
    let sample: Vec<_> = packages
        .iter()
        .flat_map(|package| {
            spread(&package.pairs, PAIRS_PER_PACKAGE)
                .into_iter()
                .map(move |pair| (package, pair))
        })
        .collect();
    let gpu = Gpu::new()?;
    match (mode.to_str(), rest) {
        (Some("compare"), [dxbc_spirv, vkd3d]) => {
            let (dxbc_spirv, vkd3d) = (DxbcSpirv::load(dxbc_spirv)?, Vkd3d::load(vkd3d)?);
            let compilers: Compilers = [&dxbc_spirv, &vkd3d];
            compile_all(&packages, compilers);
            let compiled = compile_sample(&sample, compilers);
            compare_pipelines(&gpu, &compiled, compilers)
        }
        (Some("details"), [dxbc_spirv, vkd3d, directory]) => {
            let (dxbc_spirv, vkd3d) = (DxbcSpirv::load(dxbc_spirv)?, Vkd3d::load(vkd3d)?);
            write_details(directory, &gpu, &sample, [&dxbc_spirv, &vkd3d])
        }
        (Some("draw"), [table, vkd3d, dxbc_spirv @ ..]) if !dxbc_spirv.is_empty() => {
            let vkd3d = Vkd3d::load(vkd3d)?;
            let loaded: Vec<_> = dxbc_spirv
                .iter()
                .map(|path| DxbcSpirv::load(path))
                .collect::<Result<_>>()?;
            let mut variants: Vec<_> = dxbc_spirv
                .iter()
                .zip(&loaded)
                .map(|(path, compiler)| Variant {
                    name: path.file_stem().unwrap_or_default().display().to_string(),
                    compiler,
                })
                .collect();
            variants.push(Variant {
                name: vkd3d.name().to_owned(),
                compiler: &vkd3d,
            });
            draw::compare(&gpu, &sample, &variants, table)
        }
        _ => Err(USAGE.into()),
    }
}

/// Calls `work` for every item, on several threads, and returns the results in the order of the items.
fn on_all_threads<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .saturating_sub(SPARE_THREADS)
        .max(1);
    let next = AtomicUsize::new(0);
    let mut results: Vec<_> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut results = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else {
                            return results;
                        };
                        results.push((index, work(item)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a worker panicked"))
            .collect()
    });
    results.sort_unstable_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

/// Compiles every shader with both compilers, on several threads, and reports what fails.
fn compile_all(packages: &[Package], compilers: Compilers) {
    let shaders: Vec<_> = packages
        .iter()
        .flat_map(|package| (0..package.shaders.len()).map(move |shader| (package, shader)))
        .collect();
    for compiler in compilers {
        let results = on_all_threads(&shaders, |(package, shader)| {
            compiler
                .compile(package.dxbc(*shader), 0)
                .and_then(|spirv| spirv::reflect(&spirv).map(|_| spirv.len()))
                .map_err(|error| {
                    (
                        format!("{} {error}", package.shaders[*shader].stage),
                        format!("{} {shader}", package.name),
                    )
                })
        });
        let words: usize = results.iter().flatten().sum();
        let mut failures: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (error, shader) in results.into_iter().filter_map(|result| result.err()) {
            failures.entry(error).or_default().push(shader);
        }
        let failed: usize = failures.values().map(Vec::len).sum();
        println!(
            "{:<13} {} of {} shaders compiled, {:.0} MB of SPIR-V",
            compiler.name(),
            shaders.len() - failed,
            shaders.len(),
            words as f64 * 4e-6,
        );
        for (error, shaders) in failures {
            println!("  {} x {error} (first: {})", shaders.len(), shaders[0]);
        }
    }
}

/// A pair of shaders as SPIR-V from each compiler.
struct Compiled {
    name: String,
    /// By compiler, then vertex and pixel.
    spirv: [[Vec<u32>; 2]; 2],
}

/// Compiles the sample on this thread alone and reports how long each compiler takes.
fn compile_sample(sample: &[(&Package, [usize; 2])], compilers: Compilers) -> Vec<Compiled> {
    let mut times = [Vec::new(), Vec::new()];
    let mut compiled = Vec::new();
    for (package, pair) in sample {
        let mut spirv: [[Vec<u32>; 2]; 2] = Default::default();
        let mut complete = true;
        for (stage, shader) in pair.iter().enumerate() {
            let dxbc = package.dxbc(*shader);
            for (index, compiler) in compilers.iter().enumerate() {
                // The first run warms the caches for this shader.
                let _ = black_box(compiler.compile(dxbc, stage as u32));
                let start = Instant::now();
                match compiler.compile(dxbc, stage as u32) {
                    Ok(code) => {
                        times[index].push(start.elapsed());
                        spirv[index][stage] = code;
                    }
                    Err(_) => complete = false,
                }
            }
        }
        if complete {
            compiled.push(Compiled {
                name: format!("{} {}-{}", package.name, pair[0], pair[1]),
                spirv,
            });
        }
    }
    println!(
        "\nDXBC to SPIR-V, one thread, {} pairs from {} packages",
        compiled.len(),
        sample
            .iter()
            .map(|(package, _)| &package.name)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
    );
    for (compiler, times) in compilers.iter().zip(&mut times) {
        print_times(compiler.name(), times);
    }
    compiled
}

fn print_times(name: &str, times: &mut [Duration]) {
    if times.is_empty() {
        println!("  {name:<13} nothing compiled");
        return;
    }
    times.sort_unstable();
    let total: Duration = times.iter().sum();
    let at = |share: f64| times[((times.len() - 1) as f64 * share) as usize].as_secs_f64() * 1e3;
    println!(
        "  {name:<13} total {:7.1} ms  median {:6.3} ms  p95 {:6.3} ms  max {:6.3} ms",
        total.as_secs_f64() * 1e3,
        at(0.5),
        at(0.95),
        at(1.0),
    );
}

/// Writes the SPIR-V and the driver's listings of every pair, by compiler, and all statistics as one table.
fn write_details(
    directory: &Path,
    gpu: &Gpu,
    sample: &[(&Package, [usize; 2])],
    compilers: Compilers,
) -> Result<()> {
    for compiler in compilers {
        fs::create_dir_all(directory.join(compiler.name()))?;
    }
    let tables = on_all_threads(sample, |(package, pair)| {
        let mut table = String::new();
        let name = format!("{}-{}-{}", package.name, pair[0], pair[1]);
        for compiler in compilers {
            write_pair(directory, gpu, package, *pair, compiler, &name, &mut table)
                .map_err(|error| format!("{name}, {}: {error}", compiler.name()))?;
        }
        Ok(table)
    });
    let mut all = String::from("pair\tcompiler\tstage\tstatistic\tvalue\n");
    for table in tables {
        all.push_str(&table.map_err(|error: String| error)?);
    }
    fs::write(directory.join("statistics.tsv"), all)?;
    Ok(())
}

fn write_pair(
    directory: &Path,
    gpu: &Gpu,
    package: &Package,
    pair: [usize; 2],
    compiler: &dyn Compiler,
    name: &str,
    table: &mut String,
) -> Result<()> {
    let directory = directory.join(compiler.name());
    let vertex = compiler.compile(package.dxbc(pair[0]), 0)?;
    let pixel = compiler.compile(package.dxbc(pair[1]), 1)?;
    for (stage, code) in [("vs", &vertex), ("ps", &pixel)] {
        fs::write(
            directory.join(format!("{name}.{stage}.spv")),
            bytemuck::cast_slice::<u32, u8>(code),
        )?;
    }
    let pipeline = gpu.pair([&vertex, &pixel])?;
    for ((stage, statistic), value) in pipeline.statistics()? {
        let compiler = compiler.name();
        writeln!(table, "{name}\t{compiler}\t{stage}\t{statistic}\t{value}")?;
    }
    for listing in pipeline.listings()? {
        let file = format!("{name}.{}.{}.txt", listing.stage, listing.name);
        fs::write(directory.join(file.replace(' ', "-")), listing.text)?;
    }
    Ok(())
}

fn compare_pipelines(gpu: &Gpu, compiled: &[Compiled], compilers: Compilers) -> Result<()> {
    let mut times = [Vec::new(), Vec::new()];
    let mut statistics = Vec::new();
    for (count, pair) in compiled.iter().enumerate() {
        let mut found: [Option<Statistics>; 2] = [None, None];
        // Take turns at going first.
        for index in if count % 2 == 0 { [0, 1] } else { [1, 0] } {
            let [vertex, pixel] = &pair.spirv[index];
            let result = gpu.pair([vertex, pixel]).and_then(|pipeline| {
                pipeline.time()?;
                Ok((pipeline.time()?, pipeline.statistics()?))
            });
            match result {
                Ok((time, values)) => {
                    times[index].push(time);
                    found[index] = Some(values);
                }
                Err(error) => println!("{} {}: {error}", compilers[index].name(), pair.name),
            }
        }
        if let [Some(a), Some(b)] = found {
            statistics.push((a, b));
        }
    }
    println!("\nSPIR-V to machine code on {}, one thread", gpu.name);
    for (compiler, times) in compilers.iter().zip(&mut times) {
        print_times(compiler.name(), times);
    }

    let names: std::collections::BTreeSet<_> =
        statistics.iter().flat_map(|(a, _)| a.keys()).collect();
    println!(
        "\n{:<44} {:>12} {:>12} {:>7}  {:>7} {:>7} {:>7}",
        "driver statistics, summed over all pairs",
        compilers[0].name(),
        compilers[1].name(),
        "ratio",
        "lower",
        "same",
        "higher",
    );
    for name in names {
        let values: Vec<_> = statistics
            .iter()
            .filter_map(|(a, b)| Some((*a.get(name)?, *b.get(name)?)))
            .collect();
        let total = |pick: fn(&(f64, f64)) -> f64| values.iter().map(pick).sum::<f64>();
        let (a, b) = (total(|v| v.0), total(|v| v.1));
        let count = |test: fn(f64, f64) -> bool| values.iter().filter(|v| test(v.0, v.1)).count();
        let lower = count(|a, b| a < b * (1.0 - SAME));
        let higher = count(|a, b| a > b * (1.0 + SAME));
        println!(
            "{:<44} {a:>12.0} {b:>12.0} {:>7.3}  {lower:>7} {:>7} {higher:>7}",
            format!("{}: {}", name.0, name.1),
            a / b,
            values.len() - lower - higher,
        );
    }
    Ok(())
}
