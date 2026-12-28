//! Which shader is which. The D3D11 objects do not give their bytecode back, and the engine keeps it only for vertex
//! shaders. So the plugin notes where each shader that the frame uses comes from, and saves those files.
//!
//! [`TABLE`] has one line for each shader: the address of the D3D11 object and of the engine's object, the stage, the
//! file in [`DIRECTORY`], and the index among that file's shaders of that stage, separated by tabs.

use crate::Stage;
use std::{
    collections::HashMap,
    fs, io,
    ops::Range,
    path::{Path, PathBuf},
};

pub const TABLE: &str = "shaders.tsv";
pub const DIRECTORY: &str = "shaders";

const DXBC: &[u8] = b"DXBC";
/// Where a DXBC container has its own length.
const DXBC_LENGTH: usize = 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shader {
    pub engine_object: u64,
    pub stage: Stage,
    pub file: String,
    pub index: usize,
    pub dxbc: Vec<u8>,
}

/// Reads the shaders of a recording, by the address of their D3D11 object.
pub fn load(recording: &Path) -> io::Result<HashMap<u64, Shader>> {
    let mut files: HashMap<PathBuf, Vec<u8>> = HashMap::new();
    let mut shaders = HashMap::new();
    for line in fs::read_to_string(recording.join(TABLE))?.lines() {
        let bad = |what: &str| io::Error::other(format!("{TABLE}: {what} in {line:?}"));
        let [object, engine_object, stage, file, index] = line.split('\t').collect::<Vec<_>>()[..]
        else {
            return Err(bad("wrong number of columns"));
        };
        let address = |text: &str| {
            u64::from_str_radix(text.trim_start_matches("0x"), 16).map_err(|_| bad("bad address"))
        };
        let stage = stage_named(stage).ok_or_else(|| bad("unknown stage"))?;
        let index = index.parse().map_err(|_| bad("bad index"))?;
        let path = recording.join(DIRECTORY).join(file);
        if !files.contains_key(&path) {
            files.insert(path.clone(), fs::read(&path)?);
        }
        let dxbc = find(&files[&path], stage, index).ok_or_else(|| bad("no such shader"))?;
        shaders.insert(
            address(object)?,
            Shader {
                engine_object: address(engine_object)?,
                stage,
                file: file.to_owned(),
                index,
                dxbc: dxbc.to_vec(),
            },
        );
    }
    Ok(shaders)
}

fn stage_named(name: &str) -> Option<Stage> {
    Some(match name {
        "vs" => Stage::Vertex,
        "hs" => Stage::Hull,
        "ds" => Stage::Domain,
        "gs" => Stage::Geometry,
        "ps" => Stage::Pixel,
        "cs" => Stage::Compute,
        _ => return None,
    })
}

/// The bytecode of a shader in a `.shpk` package, a `.shcd` file or a bare DXBC container.
pub fn find(file: &[u8], stage: Stage, index: usize) -> Option<&[u8]> {
    if file.starts_with(b"ShPk") {
        let range = package_ranges(file, stage)?.nth(index)?;
        container(file.get(range)?)
    } else {
        (index == 0).then(|| container(file))?
    }
}

/// The first DXBC container in `bytes`. Vertex shaders have 8 bytes of something else before it.
fn container(bytes: &[u8]) -> Option<&[u8]> {
    let start = bytes.windows(DXBC.len()).position(|at| at == DXBC)?;
    let bytes = &bytes[start..];
    let length = u32_at(bytes, DXBC_LENGTH)? as usize;
    bytes.get(..length)
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

/// Where the blobs of one stage are in a package.
fn package_ranges(file: &[u8], stage: Stage) -> Option<impl Iterator<Item = Range<usize>>> {
    /// From this version on, packages have hull, domain and geometry shaders.
    const MORE_STAGES: u32 = 0x0D01;
    /// From this version on, the header has one more count.
    const CLUSTERS: u32 = 0x0E01;
    /// Bytes of each constant buffer, sampler and so on that a shader lists.
    const PARAMETER: usize = 16;

    let version = u32_at(file, 4)?;
    let data = u32_at(file, 16)? as usize;
    let more = version >= MORE_STAGES;
    let count = |at: usize| u32_at(file, at).map(|count| count as usize);
    // In the order of the file.
    let mut counts = vec![(Stage::Vertex, count(24)?), (Stage::Pixel, count(28)?)];
    if more {
        counts.extend([
            (Stage::Hull, count(72)?),
            (Stage::Domain, count(76)?),
            (Stage::Geometry, count(80)?),
        ]);
    }
    let mut at = match version {
        CLUSTERS.. => 88,
        MORE_STAGES.. => 84,
        _ => 72,
    };
    let mut ranges = Vec::new();
    for (listed, count) in counts {
        for _ in 0..count {
            let start = data + u32_at(file, at)? as usize;
            let length = u32_at(file, at + 4)? as usize;
            let mut parameters = 0;
            for list in 0..4 {
                parameters += usize::from(u16_at(file, at + 8 + list * 2)?);
            }
            at += if more { 20 } else { 16 } + parameters * PARAMETER;
            if listed == stage {
                ranges.push(start..start + length);
            }
        }
    }
    Some(ranges.into_iter())
}
