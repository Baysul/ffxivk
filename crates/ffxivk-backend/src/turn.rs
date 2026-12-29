//! State that belongs to whoever runs D3D11's immediate context.
//!
//! D3D11 lets one thread at a time use the immediate context. What changes with it, such as where the contents of a buffer
//! are, needs no lock, but Rust has to know that nobody else changes it. [`Turn`] is that knowledge: there is only one, so
//! whoever has it alone can change every [`Held`], and whoever shares it can read them.

use std::cell::UnsafeCell;

/// The right to use the immediate context.
pub struct Turn(());

impl Turn {
    /// # Safety
    /// There is no other one in this process, unless no [`Held`] is ever used with both.
    pub const unsafe fn new() -> Self {
        Self(())
    }
}

/// Something that only changes in the holder's [`Turn`].
#[derive(Default)]
#[repr(transparent)]
pub struct Held<T>(UnsafeCell<T>);

// SAFETY: sharing it gives access only together with the turn. A shared turn gives shared references, for which `T` has to
// be `Sync`, and a turn that nobody shares gives one that is exclusive, for which it has to be `Send`.
unsafe impl<T: Send + Sync> Sync for Held<T> {}

impl<T> Held<T> {
    pub const fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }

    pub fn get<'a>(&'a self, _: &'a Turn) -> &'a T {
        // SAFETY: a reference from `get_mut` borrows the only turn, so there is none now.
        unsafe { &*self.0.get() }
    }

    pub fn get_mut<'a>(&'a self, _: &'a mut Turn) -> &'a mut T {
        // SAFETY: every other reference borrows the only turn, so there is none now.
        unsafe { &mut *self.0.get() }
    }

    /// Nobody else can have a reference while there is an exclusive one.
    pub const fn alone(&mut self) -> &mut T {
        self.0.get_mut()
    }

    pub fn into_inner(self) -> T {
        self.0.into_inner()
    }
}
