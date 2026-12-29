//! Shared pieces: reading the game's PE image, locating what we need in it, and changing its code.

pub mod pe;
#[cfg(windows)]
pub mod program;
pub mod signature;
pub mod targets;
