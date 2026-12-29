//! Faster versions of a few functions of the engine that have nothing to do with drawing, but that cost its main thread
//! the most in a crowd. They do the same as the engine's own. They come from the XIVPerf plugin, whose research says why
//! each of them is slow and what it may count on.
//!
//! Each is only put in place if the engine's code is exactly the code that we know. If it is not, or if something else has
//! changed it already, the engine keeps its own. They are put in place before the engine starts to draw, and stay.

#![cfg(windows)]

mod allocator;
mod bones;
mod commands;
mod jobs;
mod nodes;
mod poses;

use ffxivk_core::program::{Result, Searched};

type Install = unsafe fn(&Searched) -> Result<()>;

const ALL: [(&str, Install); 6] = [
    ("allocations", allocator::install),
    ("bones", bones::install),
    ("commands", commands::install),
    ("jobs", jobs::install),
    ("nodes", nodes::install),
    ("poses", poses::install),
];

/// Puts all of them in place that are wanted, and says for each of these whether it worked.
///
/// # Safety
/// This is the game, which is creating its device, and nobody has called this before.
pub unsafe fn install(
    program: &Searched,
    is_wanted: impl Fn(&str) -> bool,
) -> impl Iterator<Item = (&'static str, Result<()>)> {
    let wanted = ALL.into_iter().filter(move |(name, _)| is_wanted(name));
    // SAFETY: the caller guarantees it.
    wanted.map(|(name, install)| (name, unsafe { install(program) }))
}
