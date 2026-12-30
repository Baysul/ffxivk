//! How the game ends a frame.
//!
//! First it puts the finished scene into the back buffer and draws the UI over it. If the brightness in its settings is not the
//! usual one, or it helps color-blind people, it does that in a texture of its own, and one last draw changes the colors of
//! everything on the way to the back buffer. Nothing in the queue says where the UI begins, but it has shaders of its own.

use crate::{
    live::POINTERS,
    tones::{covers, is_full},
};
use ash::vk;
use ffxivk_backend::{
    builder::Objects as _,
    resource::{Target, Texture},
};
use ffxivk_cmd_ir::{context::Bound, state::Stage};
use std::sync::Arc;

/// Of the targets that the UI is drawn to.
const FORMATS: [vk::Format; 2] = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM];

fn is_finished(target: &Target, size: [u32; 2]) -> bool {
    target.texture().flat_size() == Some(size) && FORMATS.contains(&target.format())
}

/// Whether a draw is one of the UI, by its shader. Quick, because this looks at every draw until it finds the first one.
pub fn is_ui(bound: &Bound) -> bool {
    /// The start of the checksums of `PrimitiveUIVS` and the same of a newer version of the game, of `FontGlareVS` and
    /// `FontEdgeVS`, which are the same, and of `FontVS` and `FontEmbossVS`.
    const UI: [[u8; 4]; 4] = [
        [0xEB, 0x7E, 0xAB, 0x9B],
        [0x30, 0x4D, 0xB5, 0x28],
        [0xDE, 0xD8, 0x34, 0x1C],
        [0x92, 0x1F, 0x79, 0x69],
    ];
    let shader = POINTERS.shader(bound.stages[Stage::Vertex as usize].shader);
    shader.is_some_and(|shader| UI.iter().any(|known| shader.is(*known)))
}

/// Whether the finished scene can be in the target of a draw, in a window of this size. The UI also draws to smaller textures.
pub fn is_over_scene(bound: &Bound, size: [u32; 2]) -> bool {
    let target = POINTERS.target(bound.targets[0]);
    bound.target_count == 1 && target.is_some_and(|target| is_finished(target, size))
}

/// Whether this is the last draw, the one that changes all colors, in a window of this size. If it makes each pixel from the
/// one at the same place, this returns where they come from and where they go.
pub fn last_draw(bound: &Bound, size: [u32; 2]) -> Option<[Arc<Texture>; 2]> {
    /// The start of the checksum of `ToneAdjust`.
    const LAST: [u8; 4] = [0x99, 0xAA, 0x14, 0xEB];
    if !is_full(bound, LAST) {
        return None;
    }
    let from = POINTERS.view(bound.stages[Stage::Pixel as usize].views[0])?;
    let (from, to) = (from.texture()?, POINTERS.target(bound.targets[0])?);
    let is_whole = is_finished(to, size) && covers(bound, [from, to.texture()], size);
    is_whole.then(|| [from.clone(), to.texture().clone()])
}
