//! Leads the calls into chosen COM objects through this library first.
//!
//! An intercepted object is given its own copy of its vtable whose entries lead here. That is one pointer write per
//! object to start and one to stop, and no code or shared table is patched. The copies are never freed, because a
//! thread may still be on its way through one after interception stops.

use crate::{audit, capture, memory};
use std::{
    arch::global_asm,
    ffi::c_void,
    ops::Range,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Objects that can be intercepted at the same time: those of [`audit`], then the one of [`capture`].
pub const OBJECTS: usize = audit::OBJECTS.len() + 1;
pub const CAPTURED: usize = audit::OBJECTS.len();

/// Thunks reserved per object.
pub const SLOTS: usize = 150;
pub const THUNKS: usize = SLOTS * OBJECTS;
/// Bytes from one thunk to the next.
const STRIDE: usize = 16;

/// Entries copied after the vtable's start. An implementation can have virtual functions of its own after the interface.
const COPIED: usize = 256;
/// Entries copied before the vtable's start: type information, two entries in the Itanium ABI and one in Microsoft's.
const BEFORE: usize = 2;

// Each thunk only says which one it is. `ffxivk_thunk` then keeps the argument registers, asks `on_call` where the call
// should go, and jumps there with the stack as the caller left it. [`Arguments`] knows this stack layout.
global_asm!(
    ".p2align 4",
    "ffxivk_thunks:",
    ".rept {thunks}",
    ".p2align 4",
    "lea r11, [rip]",
    "jmp ffxivk_thunk",
    ".endr",
    ".p2align 4",
    ".seh_proc ffxivk_thunk",
    "ffxivk_thunk:",
    "sub rsp, 0x88",
    ".seh_stackalloc 0x88",
    ".seh_endprologue",
    "mov [rsp + 0x20], rcx",
    "mov [rsp + 0x28], rdx",
    "mov [rsp + 0x30], r8",
    "mov [rsp + 0x38], r9",
    "movaps [rsp + 0x40], xmm0",
    "movaps [rsp + 0x50], xmm1",
    "movaps [rsp + 0x60], xmm2",
    "movaps [rsp + 0x70], xmm3",
    "mov rcx, r11",
    "mov rdx, [rsp + 0x88]",
    "lea r8, [rsp + 0x20]",
    "call {on_call}",
    "mov rcx, [rsp + 0x20]",
    "mov rdx, [rsp + 0x28]",
    "mov r8, [rsp + 0x30]",
    "mov r9, [rsp + 0x38]",
    "movaps xmm0, [rsp + 0x40]",
    "movaps xmm1, [rsp + 0x50]",
    "movaps xmm2, [rsp + 0x60]",
    "movaps xmm3, [rsp + 0x70]",
    "add rsp, 0x88",
    "jmp rax",
    ".seh_endproc",
    thunks = const THUNKS,
    on_call = sym on_call,
);

unsafe extern "C" {
    #[link_name = "ffxivk_thunks"]
    static THUNK_CODE: [[u8; STRIDE]; THUNKS];
}

static ORIGINALS: [AtomicUsize; THUNKS] = [const { AtomicUsize::new(0) }; THUNKS];

/// The arguments of an intercepted call, by position. The object itself is the first.
#[derive(Clone, Copy)]
pub struct Arguments(*const u64);

impl Arguments {
    /// Arguments that are passed in registers.
    const REGISTERS: usize = 4;
    /// From the first saved register to the first argument on the stack: over the rest of the thunk's frame, the
    /// return address and the caller's space for the four registers. In units of 8 bytes.
    const TO_STACK: usize = (0x88 - 0x20 + 0x08 + 0x20) / 8;
    /// From the first saved register to the first floating-point one.
    const TO_FLOATS: usize = (0x40 - 0x20) / 8;

    /// # Safety
    /// The call has that many arguments.
    pub unsafe fn word(self, index: usize) -> u64 {
        let at = if index < Self::REGISTERS {
            index
        } else {
            Self::TO_STACK + index - Self::REGISTERS
        };
        // SAFETY: `on_call` passes on the frame that the thunk made, and the caller vouches for the index.
        unsafe { self.0.add(at).read() }
    }

    /// # Safety
    /// The argument is a `float` in a register.
    pub unsafe fn float(self, index: usize) -> f32 {
        // SAFETY: as above. Every saved vector register takes two words.
        f32::from_bits(unsafe { self.0.add(Self::TO_FLOATS + index * 2).read() } as u32)
    }
}

/// Returns the function that a call goes to. `after_lea` is the address that the thunk's `lea` produced.
extern "system" fn on_call(after_lea: usize, caller: usize, arguments: *const u64) -> usize {
    let thunk = (after_lea - (&raw const THUNK_CODE).addr()) / STRIDE;
    let original = ORIGINALS[thunk].load(Ordering::Acquire);
    if thunk / SLOTS == CAPTURED {
        // SAFETY: these are the arguments of a call to this method.
        unsafe { capture::on_call(thunk % SLOTS, Arguments(arguments), original) }
    } else {
        audit::on_call(thunk, caller);
        original
    }
}

struct Attached {
    index: usize,
    /// The object's vtable pointer.
    slot: usize,
    original: usize,
    copy: usize,
}

static ATTACHED: Mutex<Vec<Attached>> = Mutex::new(Vec::new());

/// Starts intercepting the first `methods` methods of an object, as number `index`. Returns whether that worked. An
/// object can only be intercepted once.
///
/// # Safety
/// `object` implements an interface with that many methods, and stays alive until [`detach`].
pub unsafe fn attach(index: usize, object: *mut c_void, methods: usize) -> bool {
    assert!(index < OBJECTS && methods <= SLOTS);
    let slot = object.addr();
    let mut attached = ATTACHED.lock().unwrap_or_else(PoisonError::into_inner);
    if object.is_null() || attached.iter().any(|other| other.slot == slot) {
        return false;
    }
    let Some(original) = memory::read_word(slot as u64).map(|word| word as usize) else {
        return false;
    };
    let first = original.wrapping_sub(BEFORE * size_of::<usize>());
    let mut copy: Vec<usize> = (0..BEFORE + COPIED)
        .map_while(|entry| memory::read_word(first.wrapping_add(entry * size_of::<usize>()) as u64))
        .map(|word| word as usize)
        .collect();
    if copy.len() < BEFORE + methods {
        return false;
    }
    for method in 0..methods {
        let thunk = index * SLOTS + method;
        let entry = &mut copy[BEFORE + method];
        ORIGINALS[thunk].store(*entry, Ordering::Release);
        *entry = (&raw const THUNK_CODE).addr() + thunk * STRIDE;
    }
    let copy = copy.leak()[BEFORE..].as_ptr().expose_provenance();
    // SAFETY: a COM object starts with its aligned vtable pointer, and the caller keeps it alive.
    let vtable = unsafe { AtomicUsize::from_ptr(object.cast()) };
    let swapped = vtable
        .compare_exchange(original, copy, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok();
    if swapped {
        attached.push(Attached {
            index,
            slot,
            original,
            copy,
        });
    }
    swapped
}

/// Puts the vtable pointers of these objects back. Returns how many had been changed by someone else meanwhile and were
/// left alone, which is safe because the copies stay valid.
pub fn detach(objects: Range<usize>) -> usize {
    let mut attached = ATTACHED.lock().unwrap_or_else(PoisonError::into_inner);
    attached
        .extract_if(.., |object| objects.contains(&object.index))
        .filter(|object| {
            // SAFETY: the caller of `attach` keeps the object alive until now.
            let vtable = unsafe {
                AtomicUsize::from_ptr(std::ptr::with_exposed_provenance_mut(object.slot))
            };
            vtable
                .compare_exchange(
                    object.copy,
                    object.original,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_err()
        })
        .count()
}
