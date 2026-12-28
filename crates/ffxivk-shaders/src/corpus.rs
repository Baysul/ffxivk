//! Shaders extracted from a game install: `<package>.bin` holds the DXBC and `<package>.txt` one line for each shader
//! (`shader <stage> <offset> <size>`) and each vertex and pixel shader used together (`pair <index> <index>`).

use crate::Result;
use std::{fs, ops::Range, path::Path};

pub struct Package {
    pub name: String,
    bytes: Vec<u8>,
    pub shaders: Vec<Shader>,
    pub pairs: Vec<[usize; 2]>,
}

pub struct Shader {
    pub stage: String,
    range: Range<usize>,
}

impl Package {
    pub fn dxbc(&self, shader: usize) -> &[u8] {
        &self.bytes[self.shaders[shader].range.clone()]
    }
}

pub fn load(directory: &Path) -> Result<Vec<Package>> {
    let mut packages = Vec::new();
    for entry in fs::read_dir(directory)? {
        let index = entry?.path();
        if index.extension().is_none_or(|extension| extension != "txt") {
            continue;
        }
        let mut package = Package {
            name: index
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            bytes: fs::read(index.with_extension("bin"))?,
            shaders: Vec::new(),
            pairs: Vec::new(),
        };
        for line in fs::read_to_string(&index)?.lines() {
            match line.split(' ').collect::<Vec<_>>()[..] {
                ["shader", stage, offset, size] => {
                    let offset = offset.parse()?;
                    package.shaders.push(Shader {
                        stage: stage.to_owned(),
                        range: offset..offset + size.parse::<usize>()?,
                    });
                }
                ["pair", vertex, pixel] => package.pairs.push([vertex.parse()?, pixel.parse()?]),
                _ => return Err(format!("{}: unexpected line {line:?}", index.display()).into()),
            }
        }
        packages.push(package);
    }
    packages.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(packages)
}

/// Up to `count` items spread evenly over `items`.
pub fn spread<T: Copy>(items: &[T], count: usize) -> Vec<T> {
    let count = count.min(items.len());
    (0..count).map(|i| items[i * items.len() / count]).collect()
}
