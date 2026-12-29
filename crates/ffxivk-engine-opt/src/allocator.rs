//! `Client.Graphics.Temp.Allocator`: the main thread, all workers and the render thread allocate from it at the same time,
//! more than 100,000 times a second in a crowd, and each time wait for one or two locks. This gives them memory from
//! mimalloc instead, where every thread has its own.

use crate::Switch;
use ffxivk_core::{
    program::{Result, Searched},
    signature::Check,
    targets::patches::{ALLOCATOR_TABLE, ALLOCATORS},
};
use libmimalloc_sys::{
    mi_any_heap_contains, mi_free, mi_malloc_aligned, mi_realloc_aligned, mi_usable_size,
};
use std::{
    ffi::c_void,
    mem::transmute,
    ptr,
    sync::{
        OnceLock,
        atomic::{AtomicPtr, Ordering},
    },
};
use windows::Win32::Foundation::{GetLastError, SetLastError};

type Allocate = unsafe extern "system" fn(*mut c_void, usize, usize) -> *mut c_void;
type Reallocate = unsafe extern "system" fn(*mut c_void, *mut c_void, usize, usize) -> *mut c_void;
type Free = unsafe extern "system" fn(*mut c_void, *mut c_void);
type Size = unsafe extern "system" fn(*mut c_void, *mut c_void) -> usize;

/// The virtual functions of an allocator, of which we replace some.
type Table = [*const (); 12];
const ALLOCATE: usize = 2;
const REALLOCATE: usize = 3;
const FREE: usize = 4;
const SIZE: usize = 9;

/// The engine's own functions, for memory that was allocated before.
struct Engine {
    allocate: Allocate,
    reallocate: Reallocate,
    free: Free,
    size: Size,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();
/// Only for new memory. What was allocated before goes back to where it is from.
pub static SWITCH: Switch = Switch::new();

fn engine() -> &'static Engine {
    ENGINE.get().expect("it is there before this is called")
}

/// What the engine's allocator aligns to, at least.
const ALIGNMENT: usize = 16;

fn is_ours(memory: *const c_void) -> bool {
    // SAFETY: this can be asked about any address.
    unsafe { mi_any_heap_contains(memory) }
}

/// Keeps the last error of this thread, which mimalloc changes when it asks Windows for memory. The engine can still be
/// about to look at it.
fn quietly<R>(work: impl FnOnce() -> R) -> R {
    // SAFETY: both are always possible.
    let before = unsafe { GetLastError() };
    let result = work();
    // SAFETY: as above.
    unsafe { SetLastError(before) };
    result
}

/// # Safety
/// `this` is the engine's allocator, as for all of these functions.
unsafe extern "system" fn allocate(
    this: *mut c_void,
    size: usize,
    alignment: usize,
) -> *mut c_void {
    let wanted = alignment.max(ALIGNMENT);
    if SWITCH.is_on() && wanted.is_power_of_two() {
        // SAFETY: the alignment is valid.
        let memory = quietly(|| unsafe { mi_malloc_aligned(size, wanted) });
        if !memory.is_null() {
            return memory;
        }
    }
    // SAFETY: this is the function for these arguments.
    unsafe { (engine().allocate)(this, size, alignment) }
}

/// # Safety
/// As above, and the memory comes from it, or is null.
unsafe extern "system" fn reallocate(
    this: *mut c_void,
    memory: *mut c_void,
    size: usize,
    alignment: usize,
) -> *mut c_void {
    if size == 0 {
        // SAFETY: the caller guarantees it.
        unsafe { free(this, memory) };
        return ptr::null_mut();
    }
    if memory.is_null() {
        // SAFETY: as above.
        return unsafe { allocate(this, size, alignment) };
    }
    if !is_ours(memory) {
        // SAFETY: it comes from the engine's own functions.
        return unsafe { (engine().reallocate)(this, memory, size, alignment) };
    }
    let wanted = alignment.max(ALIGNMENT);
    if wanted.is_power_of_two() {
        // SAFETY: it comes from mimalloc, and the alignment is valid.
        let moved = quietly(|| unsafe { mi_realloc_aligned(memory, size, wanted) });
        if !moved.is_null() {
            return moved;
        }
    }
    // SAFETY: as for `allocate`, and both have room for what is copied.
    unsafe {
        let moved = (engine().allocate)(this, size, alignment);
        if !moved.is_null() {
            let kept = size.min(mi_usable_size(memory));
            moved
                .cast::<u8>()
                .copy_from_nonoverlapping(memory.cast(), kept);
            free(this, memory);
        }
        moved
    }
}

/// # Safety
/// As above.
unsafe extern "system" fn free(this: *mut c_void, memory: *mut c_void) {
    // SAFETY: it comes from one of the two.
    unsafe {
        if is_ours(memory) {
            quietly(|| mi_free(memory));
        } else {
            (engine().free)(this, memory);
        }
    }
}

/// # Safety
/// As above.
unsafe extern "system" fn size(this: *mut c_void, memory: *mut c_void) -> usize {
    // SAFETY: it comes from one of the two.
    unsafe {
        if is_ours(memory) {
            mi_usable_size(memory)
        } else {
            (engine().size)(this, memory)
        }
    }
}

const CHECKS: [(usize, Check); 4] = [
    (
        ALLOCATE,
        Check {
            hash: 0x48B7_DA91_C9E7_22A0,
            length: 0x1B,
            displacements: &[],
        },
    ),
    (
        REALLOCATE,
        Check {
            hash: 0xBEEF_36F7_6914_3C09,
            length: 0x20,
            displacements: &[],
        },
    ),
    (
        FREE,
        Check {
            hash: 0x7BF3_65E5_B25C_4E12,
            length: 0x0E,
            displacements: &[],
        },
    ),
    (
        SIZE,
        Check {
            hash: 0x7BF3_8DE5_B25C_920A,
            length: 0x0E,
            displacements: &[],
        },
    ),
];

/// Where the manager of all allocators has this one.
const TEMPORARY: usize = 0x10;

/// # Safety
/// As for [`install`](crate::install).
pub unsafe fn install(program: &Searched) -> Result<()> {
    let manager = program.at::<*const c_void>(program.find(&ALLOCATORS)?);
    let table = program.at::<Table>(program.find(&ALLOCATOR_TABLE)?);
    // SAFETY: both are data of the program. The manager has this allocator from its start.
    let (theirs, allocator) = unsafe {
        let manager = manager.read();
        if manager.is_null() {
            return Err("the engine has no allocators yet".into());
        }
        let allocator = manager.byte_add(TEMPORARY).cast::<*mut *mut Table>();
        (table.read(), allocator.read())
    };
    if allocator.is_null() || !allocator.is_aligned() {
        return Err("the engine has no such allocator yet".into());
    }
    for (index, check) in &CHECKS {
        let place = program.place(theirs[*index].addr(), check.length);
        let place = place.ok_or("a function of the allocator is somewhere else")?;
        program.check(place, check)?;
    }
    // SAFETY: these are the functions, see `CHECKS`.
    let engine = unsafe {
        Engine {
            allocate: transmute::<*const (), Allocate>(theirs[ALLOCATE]),
            reallocate: transmute::<*const (), Reallocate>(theirs[REALLOCATE]),
            free: transmute::<*const (), Free>(theirs[FREE]),
            size: transmute::<*const (), Size>(theirs[SIZE]),
        }
    };
    assert!(ENGINE.set(engine).is_ok(), "this runs once");
    let mut ours = theirs;
    ours[ALLOCATE] = allocate as *const ();
    ours[REALLOCATE] = reallocate as *const ();
    ours[FREE] = free as *const ();
    ours[SIZE] = size as *const ();
    let ours = Box::into_raw(Box::new(ours));
    // SAFETY: an object with virtual functions starts with their address. The engine reads it for every call, and ours do
    // what theirs do.
    let changed = unsafe {
        let used = AtomicPtr::from_ptr(allocator);
        used.compare_exchange(table, ours, Ordering::Release, Ordering::Relaxed)
    };
    changed.map_err(|_| "the allocator is another one")?;
    Ok(())
}
