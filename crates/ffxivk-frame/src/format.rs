//! How large the data of recorded buffers and textures is.

use crate::ObjectKind;
pub use ffxivk_cmd_ir::shape::{Block, Shape, mip};

/// Reads the structure that `GetDesc` gives. `None` for what the format does not cover, such as multisampling.
pub fn shape(kind: ObjectKind, description: &[u8]) -> Option<Shape> {
    let words: Vec<u32> = description
        .as_chunks()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    match kind {
        ObjectKind::Buffer => words.first().map(|bytes| Shape::Buffer { bytes: *bytes }),
        ObjectKind::Texture1D => Shape::texture_1d(&words),
        ObjectKind::Texture2D => Shape::texture_2d(&words),
        ObjectKind::Texture3D => Shape::texture_3d(&words),
        _ => None,
    }
}
