//! Upscalers, antialiasing of our own, and frames in between. The libraries of AMD and Apex are loaded from the user's own files and are never shipped.

#[cfg(windows)]
pub mod apex;
pub mod compute;
pub mod ffx;
pub mod fsr;
pub mod generation;
pub mod ngx;
pub mod technique;
