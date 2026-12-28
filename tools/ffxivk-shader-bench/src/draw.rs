//! Runs each pixel shader of the sample over the whole screen and compares the GPU time of what each compiler made.

use crate::{
    SAME,
    canvas::{Canvas, Painting},
    full_screen,
    gpu::Gpu,
    loops, on_all_threads,
};
use ffxivk_shaders::{Compiler, Result, corpus::Package, spirv};
use half::f16;
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write,
    fs,
    path::Path,
    time::Duration,
};

/// Measurements of each shader. The first is left out.
const ROUNDS: usize = 12;
/// How long one measurement should take.
const MEASUREMENT: Duration = Duration::from_micros(1000);
/// Numbers that differ by less than this, or by less than this share, count as the same color.
const TOLERANCE: f32 = 0.01;

/// A compiler with the name to print for it.
pub struct Variant<'a> {
    pub name: String,
    pub compiler: &'a dyn Compiler,
}

/// One pixel shader and what was measured, by variant.
struct Measured {
    name: String,
    times: Vec<Duration>,
    /// The share of pixels that look different from the first variant's.
    different: Vec<f64>,
}

/// The first variant is what the others are compared with, and the one whose loops have to be readable; see [`loops`].
/// It is also measured a second time, which shows how far to trust the numbers.
pub fn compare(
    gpu: &Gpu,
    sample: &[(&Package, [usize; 2])],
    variants: &[Variant],
    table: &Path,
) -> Result<()> {
    let mut seen = HashSet::new();
    let shaders: Vec<_> = sample
        .iter()
        .map(|(package, [_, pixel])| (package, *pixel))
        .filter(|(package, pixel)| seen.insert(package.dxbc(*pixel)))
        .collect();
    let prepared = on_all_threads(&shaders, |(package, pixel)| {
        prepare(gpu, package.dxbc(*pixel), variants).map_err(|error| error.to_string())
    });
    let mut refused: BTreeMap<_, usize> = BTreeMap::new();
    let mut canvas = Canvas::new(gpu, 1)?;
    let mut measured = Vec::new();
    for ((package, pixel), paintings) in shaders.iter().zip(prepared) {
        let paintings = match paintings {
            Ok(paintings) => paintings,
            Err(error) => {
                *refused.entry(error).or_default() += 1;
                continue;
            }
        };
        let pictures: Vec<_> = paintings
            .iter()
            .map(|painting| canvas.picture(painting))
            .collect::<Result<_>>()?;
        let turns: Vec<_> = paintings.iter().chain([&paintings[0]]).collect();
        let times = canvas.measure(&turns, ROUNDS, MEASUREMENT)?;
        measured.push(Measured {
            name: format!("{}-{pixel}", package.name),
            times: times.into_iter().map(middle).collect(),
            different: pictures
                .iter()
                .map(|picture| difference(&pictures[0], picture))
                .collect(),
        });
    }

    println!("{} pixel shaders drawn on {}", measured.len(), gpu.name);
    for (reason, count) in refused {
        println!("  {count} left out: {reason}");
    }
    let mut names: Vec<_> = variants
        .iter()
        .map(|variant| variant.name.as_str())
        .collect();
    let again = format!("{} again", names[0]);
    names.push(&again);
    print_summary(&names, &measured);

    let mut rows = String::from("shader\tvariant\tnanoseconds\tdifferent pixels\n");
    for shader in &measured {
        for (index, name) in names.iter().enumerate() {
            let time = shader.times[index].as_nanos();
            let different = shader.different.get(index).copied().unwrap_or_default();
            writeln!(rows, "{}\t{name}\t{time}\t{different:.5}", shader.name)?;
        }
    }
    fs::write(table, rows)?;
    Ok(())
}

/// Makes a pipeline from what each variant compiles.
fn prepare<'a>(gpu: &'a Gpu, dxbc: &[u8], variants: &[Variant]) -> Result<Vec<Painting<'a>>> {
    let mut paintings = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        let pixel = variant.compiler.compile(dxbc, 1)?;
        if index == 0 && !loops::all_end(&pixel)? {
            return Err("a loop with a bound from data".into());
        }
        let locations = spirv::reflect(&pixel)?
            .inputs
            .last()
            .map_or(0, |last| last.number + 1);
        let vertex = full_screen::vertex_shader(locations);
        paintings.push(Painting::new(gpu, &vertex, &pixel)?);
    }
    Ok(paintings)
}

/// The median, without the first time.
fn middle(mut times: Vec<Duration>) -> Duration {
    times.remove(0);
    times.sort_unstable();
    times[times.len() / 2]
}

/// The share of pixels with a number that differs.
fn difference(a: &[f16], b: &[f16]) -> f64 {
    let same = |(a, b): (&f16, &f16)| {
        let (a, b) = (a.to_f32(), b.to_f32());
        a == b
            || a.is_nan() && b.is_nan()
            || (a - b).abs() <= TOLERANCE * a.abs().max(b.abs()).max(1.0)
    };
    let pixels = a.len() / 4;
    let different = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(a, b)| !a.iter().zip(*b).all(same))
        .count();
    different as f64 / pixels.max(1) as f64
}

fn print_summary(names: &[&str], measured: &[Measured]) {
    println!(
        "\n{:<28} {:>10} {:>8} {:>8}  {:>6} {:>6} {:>6}  {:>16}",
        "GPU time of one draw",
        "sum, ms",
        "of sum",
        "average",
        "lower",
        "same",
        "higher",
        "looks different",
    );
    for (index, name) in names.iter().enumerate() {
        let sum = |index: usize| {
            measured
                .iter()
                .map(|shader| shader.times[index])
                .sum::<Duration>()
                .as_secs_f64()
        };
        let ratios: Vec<_> = measured
            .iter()
            .map(|shader| shader.times[index].div_duration_f64(shader.times[0]))
            .collect();
        let average =
            (ratios.iter().map(|ratio| ratio.ln()).sum::<f64>() / ratios.len() as f64).exp();
        let lower = ratios.iter().filter(|ratio| **ratio < 1.0 - SAME).count();
        let higher = ratios.iter().filter(|ratio| **ratio > 1.0 + SAME).count();
        let different = measured
            .iter()
            .filter(|shader| {
                shader
                    .different
                    .get(index)
                    .is_some_and(|share| *share > TOLERANCE.into())
            })
            .count();
        println!(
            "{name:<28} {:>10.3} {:>8.4} {average:>8.4}  {lower:>6} {:>6} {higher:>6}  {different:>16}",
            sum(index) * 1e3,
            sum(index) / sum(0),
            ratios.len() - lower - higher,
        );
    }
}
