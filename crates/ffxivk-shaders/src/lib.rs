//! Turns the game's DXBC shaders into SPIR-V and describes what a pipeline needs to know about them.

pub mod cache;
pub mod corpus;
pub mod dxbc_spirv;
pub mod signature;
pub mod spirv;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// A DXBC to SPIR-V compiler. Every implementation gives a register the same binding; see [`binding`].
pub trait Compiler: Sync {
    fn name(&self) -> &'static str;
    /// Compiles one shader whose resources go to descriptor set `set`.
    fn compile(&self, dxbc: &[u8], set: u32) -> Result<Vec<u32>>;
}

/// The first binding of each kind of register. Register `n` of a kind gets the binding `n` after it.
pub mod binding {
    pub const CONSTANT_BUFFERS: u32 = 0;
    pub const RESOURCES: u32 = 32;
    pub const UNORDERED_ACCESS: u32 = 192;
    pub const SAMPLERS: u32 = 256;
}
