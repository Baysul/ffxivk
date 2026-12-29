//! Draws the engine's render command queue with Vulkan.
//!
//! [`Context`](ffxivk_cmd_ir::context::Context) turns the queue into draws, [`builder`] turns those into a [`Frame`] that
//! names Vulkan objects, and [`record`] turns that into commands for the GPU. The resources come from their D3D11
//! descriptions; see [`Device`]. Where the queue and the objects come from makes no difference here: they can be those of
//! the running game, or those of a recorded frame.

pub mod builder;
pub mod contents;
pub mod device;
pub mod frame;
pub mod gpu_times;
pub mod own;
pub mod pipelines;
pub mod query;
pub mod record;
pub(crate) mod residency;
pub mod resource;
pub mod shader;
pub mod state;
pub mod sync;
pub mod turn;
pub mod workers;

pub use device::Device;
pub use frame::Frame;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
