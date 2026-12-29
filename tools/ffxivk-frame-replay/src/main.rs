//! Gate 1: looks into a recorded frame, and replays its D3D11 calls.
//!
//! `check` works anywhere. It says what a recording holds, and whether each D3D11 draw can be traced back to a command
//! in the queue. `commands` runs the queue through our own version of the engine's context, and compares everything that it
//! binds with the calls. `passes` lists what each pass reads and writes. `replay` needs Windows or Wine with DXVK. It runs the calls on a new device and compares every resource
//! that the frame wrote with what the game had at the end. `reference` runs them too, and saves what every pass wrote.

mod commands;
#[cfg(windows)]
mod device;
#[cfg(windows)]
mod replay;
#[cfg(not(windows))]
mod vulkan;

use ffxivk_cmd_ir::{Address, Memory, object::VertexShader};
use ffxivk_frame::{
    Call, ObjectKind, Stage,
    format::{self, Shape},
    pairing::{self, Source},
    recording::Recording,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    env,
    error::Error,
    path::PathBuf,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const USAGE: &str = "usage: check <recording>\n       commands <recording>\n       passes <recording>\n       replay <recording> [<directory for what differs>]\n       \
                     reference <recording> <directory>\n       \
                     vulkan <recording> <reference> <libffxivk_dxbc.so> [real-gpu] [chained | at-once [times=<times>]] [like-dxvk] [fast-link] [bench=<times>] [passes=<first>..<end>] [draws=<first>..<end>]";

fn main() -> Result<()> {
    let arguments: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    #[cfg(not(windows))]
    if let [mode, directory, reference, compiler, options @ ..] = &arguments[..]
        && mode.as_os_str() == "vulkan"
    {
        let options = options.iter().filter_map(|option| option.to_str());
        let options = vulkan::Options::parse(options).ok_or(USAGE)?;
        return vulkan::run(&Recording::load(directory)?, reference, compiler, &options);
    }
    let (mode, directory, output) = match &arguments[..] {
        [mode, directory] => (mode, directory, None),
        [mode, directory, output] => (mode, directory, Some(output.as_path())),
        _ => return Err(USAGE.into()),
    };
    let recording = Recording::load(directory)?;
    match mode.to_str() {
        Some("check") => check(&recording),
        Some("commands") => commands::run(&recording),
        Some("passes") => {
            passes(&recording);
            Ok(())
        }
        #[cfg(windows)]
        Some("replay") => replay::run(&recording, output),
        #[cfg(windows)]
        Some("reference") => replay::write_reference(&recording, output.ok_or(USAGE)?),
        #[cfg(not(windows))]
        Some("replay" | "reference") => {
            let _ = output;
            Err("this needs the Windows build, under Wine with DXVK".into())
        }
        _ => Err(USAGE.into()),
    }
}

fn check(recording: &Recording) -> Result<()> {
    let info = &recording.info;
    println!("game version {}", info.game_version);
    let suspects = ["reshade", "dxgi.dll", "optiscaler", "version.dll", "nvngx"];
    for module in &info.modules {
        if suspects
            .iter()
            .any(|suspect| module.to_lowercase().contains(suspect))
        {
            println!("  loaded: {module}");
        }
    }
    match &recording.end {
        None => println!("INCOMPLETE: the recording was cut short"),
        Some(end) if end.problems.is_empty() => println!("the recorder reported no problems"),
        Some(end) => {
            for problem in &end.problems {
                println!("PROBLEM: {problem}");
            }
        }
    }

    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for object in &recording.objects {
        *kinds.entry(format!("{:?}", object.kind)).or_default() += 1;
    }
    println!("objects: {kinds:?}");
    let mut calls: BTreeMap<String, usize> = BTreeMap::new();
    for (call, _) in recording.calls() {
        let text = format!("{call:?}");
        let name = text.split([' ', '{']).next().unwrap_or_default();
        *calls.entry(name.to_owned()).or_default() += 1;
    }
    println!("calls: {calls:?}");

    let without_code = recording
        .objects
        .iter()
        .filter(|object| {
            matches!(object.kind, ObjectKind::Shader(_))
                && !recording.shaders.contains_key(&object.address)
        })
        .count();
    println!("shaders without code: {without_code}");

    let mut commands: BTreeMap<String, usize> = BTreeMap::new();
    for command in ffxivk_frame::queue::commands(recording)? {
        *commands.entry(format!("{:?}", command.kind)).or_default() += 1;
    }
    println!("commands: {commands:?}");
    let pairing = pairing::pair(recording)?;
    let count = |test: fn(&Source) -> bool| {
        pairing
            .sources
            .iter()
            .filter(|(_, source)| test(source))
            .count()
    };
    println!(
        "draws and dispatches: {} from commands, {} by the engine itself, {} unexplained; {} commands left over",
        count(|source| matches!(source, Source::Command(_))),
        count(|source| matches!(source, Source::Helper(_))),
        count(|source| matches!(source, Source::Unknown { .. })),
        pairing.left_over,
    );
    if let Some((index, source)) = pairing
        .sources
        .iter()
        .find(|(_, source)| matches!(source, Source::Unknown { .. }))
    {
        let call = recording.calls().nth(*index).map(|(call, _)| call);
        println!("  first unexplained: call {index}, {call:?}, {source:?}");
    }
    let used: HashSet<u64> = recording
        .calls()
        .filter_map(|(call, _)| match call {
            Call::SetInputLayout { layout } if *layout != 0 => Some(*layout),
            _ => None,
        })
        .collect();
    let unknown = used
        .iter()
        .filter(|layout| !pairing.layouts.contains_key(layout))
        .count();
    println!(
        "input layouts: {} known, {unknown} unknown",
        used.len() - unknown
    );
    let vertex_shaders = recording
        .shaders
        .iter()
        .filter(|(_, shader)| shader.stage == Stage::Vertex);
    let (mut same, mut different) = (0, 0);
    for (_, shader) in vertex_shaders {
        let kept = recording
            .value::<VertexShader>(Address(shader.engine_object))
            .and_then(|found| recording.bytes(found.code, found.shader.code_size as usize));
        // The engine keeps the 8 bytes before the container, too.
        if kept.is_some_and(|kept| kept.ends_with(&shader.dxbc) || shader.dxbc.starts_with(kept)) {
            same += 1;
        } else {
            different += 1;
        }
    }
    println!("vertex shaders whose file matches the game's memory: {same}, not: {different}");
    Ok(())
}

/// Lists the passes. Of what they read, only what another pass wrote.
fn passes(recording: &Recording) {
    let passes = ffxivk_frame::passes::passes(recording);
    let named: HashMap<u64, String> = recording
        .objects
        .iter()
        .filter_map(|object| {
            let text = match format::shape(object.kind, &object.description)? {
                Shape::Buffer { bytes } => format!("{:#x} buffer {bytes}", object.address),
                Shape::Texture {
                    size: [width, height, depth],
                    mips,
                    layers,
                    format,
                    ..
                } => format!(
                    "{:#x} {width}x{height}x{depth} mips {mips} layers {layers} format {format}",
                    object.address
                ),
            };
            Some((object.address, text))
        })
        .collect();
    let name = |resource: &u64| {
        named
            .get(resource)
            .map_or("something unusual", String::as_str)
    };
    let written: BTreeSet<u64> = passes
        .iter()
        .flat_map(|pass| pass.writes.iter().copied())
        .collect();
    for (index, pass) in passes.iter().enumerate() {
        println!(
            "pass {index}: {:?}, calls {}..={}, {} draws or dispatches",
            pass.work,
            pass.calls.start(),
            pass.calls.end(),
            pass.draws
        );
        for resource in &pass.writes {
            println!("  writes {}", name(resource));
        }
        // What no pass writes is an asset, and there can be thousands.
        for resource in pass.reads.intersection(&written) {
            println!("  reads {}", name(resource));
        }
        for (stage, address) in &pass.shaders {
            if let Some(shader) = recording.shaders.get(address) {
                println!("  {stage:?} {} {}", shader.file, shader.index);
            }
        }
    }
}
