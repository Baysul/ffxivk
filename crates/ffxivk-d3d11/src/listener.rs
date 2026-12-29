//! Overlays that draw into the game's picture find their moment by the targets that the game sets: they hook
//! `OMSetRenderTargets` of the immediate context. The engine's queue does not come by there any more, see
//! [`crate::engine`], so somebody has to call it for them.
//!
//! Without a hook, nobody notices, and nothing is called.

use crate::device;
use ffxivk_cmd_ir::context::{Bound, TARGETS};
use std::{
    ffi::c_void,
    mem::offset_of,
    ptr,
    sync::{
        OnceLock,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
};
use windows::{
    Win32::Graphics::Direct3D11::{ID3D11DeviceContext, ID3D11DeviceContext_Vtbl},
    core::Interface,
};

/// More than what a hook writes over the start of a function.
const START: usize = 16;
/// `jmp` with the distance in the next four bytes.
const JUMP: u8 = 0xE9;
/// Enough for a function that only jumps to another one.
const MOST_JUMPS: usize = 4;

/// Code of ours, as it was before anybody could change it.
struct Code {
    address: usize,
    /// A jump can be all that there is.
    length: usize,
    start: [u8; START],
}

/// # Safety
/// This is in a function of ours, which is never gone.
unsafe fn read(address: usize) -> u8 {
    // SAFETY: the caller guarantees it. Whoever hooks the function writes to it at any time, so it takes an atomic.
    unsafe { AtomicU8::from_ptr(ptr::with_exposed_provenance_mut(address)) }.load(Ordering::Relaxed)
}

impl Code {
    /// # Safety
    /// A function of ours starts here.
    unsafe fn at(address: usize) -> Self {
        // SAFETY: the caller guarantees it, for as much as the function has.
        unsafe {
            let length = if read(address) == JUMP { 5 } else { START };
            Self {
                address,
                length,
                start: Self::bytes(address, length),
            }
        }
    }

    /// # Safety
    /// A function of ours is here, with that many bytes.
    unsafe fn bytes(address: usize, length: usize) -> [u8; START] {
        std::array::from_fn(|index| {
            if index < length {
                // SAFETY: the caller guarantees it.
                unsafe { read(address + index) }
            } else {
                0
            }
        })
    }

    /// Where it goes if it is nothing but a jump.
    fn target(&self) -> Option<usize> {
        let [JUMP, a, b, c, d, ..] = self.start else {
            return None;
        };
        let distance = i32::from_le_bytes([a, b, c, d]) as isize;
        Some((self.address + 5).wrapping_add_signed(distance))
    }

    fn is_changed(&self) -> bool {
        // SAFETY: it was there when this was made.
        unsafe { Self::bytes(self.address, self.length) != self.start }
    }
}

/// The function that the vtable names, and those that it jumps to. Dalamud follows such jumps, and hooks the last one.
static OURS: OnceLock<Vec<Code>> = OnceLock::new();

/// The address of the function that the context has now.
fn current(context: &ID3D11DeviceContext) -> usize {
    let object = context.as_raw().cast::<usize>();
    // SAFETY: every COM object starts with the pointer to its vtable. A hook can write to either at any time.
    unsafe {
        let vtable = AtomicUsize::from_ptr(object).load(Ordering::Relaxed);
        let slot = vtable + offset_of!(ID3D11DeviceContext_Vtbl, OMSetRenderTargets);
        AtomicUsize::from_ptr(ptr::with_exposed_provenance_mut(slot)).load(Ordering::Relaxed)
    }
}

/// Remembers the function of the immediate context, which nobody else has seen yet.
pub fn remember(context: &ID3D11DeviceContext) {
    // SAFETY: the context is ours, and what our function jumps to is, too.
    let mut codes = vec![unsafe { Code::at(current(context)) }];
    while let Some(next) = codes.last().and_then(Code::target)
        && codes.len() < MOST_JUMPS
    {
        // SAFETY: as above.
        codes.push(unsafe { Code::at(next) });
    }
    _ = OURS.set(codes);
}

/// Whether somebody hooked the function.
pub fn is_there() -> bool {
    let (Some(ours), Some(context)) = (OURS.get(), device::context()) else {
        return false;
    };
    // Only our own code is read. That of others can be where nobody may read it.
    ours.first()
        .is_some_and(|first| first.address != current(&context))
        || ours.iter().any(Code::is_changed)
}

/// Sets the targets as the engine does it, on the immediate context. It must not be locked: whoever listens uses it.
///
/// # Safety
/// The targets are null or objects that are alive.
pub unsafe fn tell(bound: &Bound) {
    let Some(context) = device::context() else {
        return;
    };
    let object = |address: ffxivk_cmd_ir::Address| -> *mut c_void {
        ptr::with_exposed_provenance_mut(address.0 as usize)
    };
    let targets = bound.targets.map(object);
    // SAFETY: the caller guarantees the objects, and there are more than the count says.
    unsafe {
        (context.vtable().OMSetRenderTargets)(
            context.as_raw(),
            bound.target_count.min(TARGETS) as u32,
            targets.as_ptr(),
            object(bound.depth),
        );
    }
}
