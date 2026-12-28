//! Memory layout of the engine's render command queue.
//!
//! Offsets are read from game version 2026.11.25.0000.0000 unless a comment says otherwise. Pointers are
//! plain addresses, so the same types describe live memory and a recorded frame.

pub mod command;
pub mod device;
pub mod object;
pub mod state;

pub use command::{CommandEntry, CommandType};

/// An address in the game process.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Address(pub u64);

impl Address {
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// Fails the build when a field is not where the game puts it.
macro_rules! layout {
    ($type:ty, size $size:literal, { $($field:ident @ $offset:literal),* $(,)? }) => {
        const _: () = {
            assert!(size_of::<$type>() == $size);
            $(assert!(core::mem::offset_of!($type, $field) == $offset);)*
        };
    };
}
pub(crate) use layout;
