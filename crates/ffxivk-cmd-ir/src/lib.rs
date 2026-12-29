//! Memory layout of the engine's render command queue.
//!
//! Offsets are read from game version 2026.11.25.0000.0000 unless a comment says otherwise. Pointers are
//! plain addresses, so the same types describe live memory and a recorded frame.

pub mod command;
pub mod context;
pub mod description;
pub mod device;
pub mod input;
pub mod memory;
pub mod object;
pub mod queue;
pub mod shape;
pub mod state;

pub use command::{CommandEntry, CommandType};
pub use memory::{Memory, Missing};

/// An address in the game process.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Address(pub u64);

impl Address {
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    /// Null stays null, so that a field of an object that is not there is not there either.
    pub const fn offset(self, bytes: usize) -> Self {
        if self.is_null() {
            return self;
        }
        match self.0.checked_add(bytes as u64) {
            Some(address) => Self(address),
            None => Self(0),
        }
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
