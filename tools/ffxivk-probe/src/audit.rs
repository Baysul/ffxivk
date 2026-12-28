//! Counts calls into D3D11 and DXGI objects by method, call site and phase of the frame.
//!
//! An audited object is given its own copy of its vtable whose entries lead here first. That is one pointer write per
//! object to start and one to stop, and no code or shared table is patched. The copies are never freed, because a
//! thread may still be on its way through one after auditing stops.

use crate::methods;
use std::{
    arch::global_asm,
    ffi::c_void,
    fmt::Write,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
};

/// The audited objects: what the game calls, then what it wraps when ReShade is in between. The number is part of the
/// interface to the plugin.
const OBJECTS: [Object; 5] = [
    Object::new("game", "context", methods::CONTEXT),
    Object::new("game", "device", methods::DEVICE),
    Object::new("game", "swap chain", methods::SWAP_CHAIN),
    Object::new("dalamud", "context", methods::CONTEXT),
    Object::new("dalamud", "device", methods::DEVICE),
];

struct Object {
    layer: &'static str,
    interface: &'static str,
    methods: &'static [&'static str],
}

impl Object {
    const fn new(
        layer: &'static str,
        interface: &'static str,
        methods: &'static [&'static str],
    ) -> Self {
        assert!(methods.len() <= SLOTS);
        Self {
            layer,
            interface,
            methods,
        }
    }
}

/// Thunks reserved per object.
const SLOTS: usize = 150;
const THUNKS: usize = SLOTS * OBJECTS.len();
/// Bytes from one thunk to the next.
const STRIDE: usize = 16;

/// Entries copied after the vtable's start. An implementation can have virtual functions of its own after the interface.
const COPIED: usize = 256;
/// Entries copied before the vtable's start: type information, two entries in the Itanium ABI and one in Microsoft's.
const BEFORE: usize = 2;

// Each thunk only says which one it is. `ffxivk_thunk` then keeps the argument registers, asks `record` where the call
// was going, and jumps there with the stack as the caller left it.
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
    "call {record}",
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
    record = sym record,
);

unsafe extern "C" {
    #[link_name = "ffxivk_thunks"]
    static THUNK_CODE: [[u8; STRIDE]; THUNKS];
}

unsafe extern "system" {
    safe fn GetCurrentThreadId() -> u32;
    safe fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(
        process: *mut c_void,
        address: *const c_void,
        buffer: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
}

static ORIGINALS: [AtomicUsize; THUNKS] = [const { AtomicUsize::new(0) }; THUNKS];
static RECORDING: AtomicBool = AtomicBool::new(false);
/// The thread inside `ProcessCommands`, or zero.
static IN_QUEUE: AtomicU32 = AtomicU32::new(0);
/// The last thread that was.
static RENDER_THREAD: AtomicU32 = AtomicU32::new(0);

const PHASES: [&str; 3] = ["queue", "render thread", "other thread"];

/// Call sites, in an open-addressed table that threads fill without locking.
static CALLS: [Calls; 1 << CALLS_BITS] = [const { Calls::new() }; 1 << CALLS_BITS];
const CALLS_BITS: u32 = 13;
const PROBES: usize = 64;
static DROPPED: AtomicU64 = AtomicU64::new(0);

struct Calls {
    /// The return address in bits 0..47, the thunk in 47..57 and the phase above. Zero when free.
    key: AtomicU64,
    count: AtomicU64,
}

const CALLER_BITS: u32 = 47;
const THUNK_BITS: u32 = 10;
const _: () = assert!(THUNKS <= 1 << THUNK_BITS);

impl Calls {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

fn count(thunk: usize, phase: usize, caller: usize) {
    let key = caller as u64
        | (thunk as u64) << CALLER_BITS
        | (phase as u64) << (CALLER_BITS + THUNK_BITS);
    let start = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (u64::BITS - CALLS_BITS)) as usize;
    for step in 0..PROBES {
        let calls = &CALLS[(start + step) % CALLS.len()];
        let found = match calls.key.load(Ordering::Relaxed) {
            0 => calls
                .key
                .compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed)
                .unwrap_or_else(|current| current),
            current => current,
        };
        if found == 0 || found == key {
            calls.count.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    DROPPED.fetch_add(1, Ordering::Relaxed);
}

/// Counts a call and returns the function it was meant for. `after_lea` is the address that thunk's `lea` produced.
extern "system" fn record(after_lea: usize, caller: usize) -> usize {
    let thunk = (after_lea - (&raw const THUNK_CODE).addr()) / STRIDE;
    if RECORDING.load(Ordering::Relaxed) {
        let thread = GetCurrentThreadId();
        let phase = if IN_QUEUE.load(Ordering::Relaxed) == thread {
            0
        } else if RENDER_THREAD.load(Ordering::Relaxed) == thread {
            1
        } else {
            2
        };
        count(thunk, phase, caller);
    }
    ORIGINALS[thunk].load(Ordering::Acquire)
}

struct Attached {
    /// The object's vtable pointer.
    slot: usize,
    original: usize,
    copy: usize,
}

static ATTACHED: Mutex<Vec<Attached>> = Mutex::new(Vec::new());

/// Reads one pointer, or `None` when the address is not readable.
fn read(address: usize) -> Option<usize> {
    let mut value = 0_usize;
    // SAFETY: the target is a local of the size given, and a bad source address makes the call fail.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            (&raw mut value).cast(),
            size_of::<usize>(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(value)
}

/// Starts auditing an object. Returns whether it is audited now.
///
/// # Safety
/// `object` implements the interface that [`OBJECTS`] gives `index`, and stays alive until [`detach`].
pub unsafe fn attach(index: usize, object: *mut c_void) -> bool {
    let Some(kind) = OBJECTS.get(index) else {
        return false;
    };
    let slot = object.addr();
    let mut attached = ATTACHED.lock().unwrap_or_else(PoisonError::into_inner);
    if object.is_null() || attached.iter().any(|other| other.slot == slot) {
        return false;
    }
    let Some(original) = read(slot) else {
        return false;
    };
    let first = original.wrapping_sub(BEFORE * size_of::<usize>());
    let mut copy: Vec<usize> = (0..BEFORE + COPIED)
        .map_while(|entry| read(first.wrapping_add(entry * size_of::<usize>())))
        .collect();
    if copy.len() < BEFORE + kind.methods.len() {
        return false;
    }
    for method in 0..kind.methods.len() {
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
            slot,
            original,
            copy,
        });
    }
    swapped
}

pub fn start() {
    for calls in &CALLS {
        calls.key.store(0, Ordering::Relaxed);
        calls.count.store(0, Ordering::Relaxed);
    }
    DROPPED.store(0, Ordering::Relaxed);
    RECORDING.store(true, Ordering::Relaxed);
}

/// Stops counting and puts every vtable pointer back. Returns how many had been changed by someone else meanwhile and
/// were left alone, which is safe because the copies stay valid.
pub fn detach() -> usize {
    RECORDING.store(false, Ordering::Relaxed);
    let mut attached = ATTACHED.lock().unwrap_or_else(PoisonError::into_inner);
    attached
        .drain(..)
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

pub fn enter_queue() {
    let thread = GetCurrentThreadId();
    RENDER_THREAD.store(thread, Ordering::Relaxed);
    IN_QUEUE.store(thread, Ordering::Relaxed);
}

pub fn leave_queue() {
    IN_QUEUE.store(0, Ordering::Relaxed);
}

/// The counted calls as a JSON array, and how many did not fit the table.
pub fn to_json() -> (String, u64) {
    let mut out = String::from("[");
    for calls in &CALLS {
        let key = calls.key.load(Ordering::Relaxed);
        if key == 0 {
            continue;
        }
        let caller = key & ((1 << CALLER_BITS) - 1);
        let thunk = (key >> CALLER_BITS) as usize & ((1 << THUNK_BITS) - 1);
        let object = &OBJECTS[thunk / SLOTS];
        let separator = if out.len() == 1 { "" } else { ", " };
        // Writing to a `String` cannot fail.
        let _ = write!(
            out,
            "{separator}{{\"function\": {caller}, \"layer\": \"{}\", \"interface\": \"{}\", \"method\": \"{}\", \
             \"phase\": \"{}\", \"count\": {}}}",
            object.layer,
            object.interface,
            object.methods[thunk % SLOTS],
            PHASES[(key >> (CALLER_BITS + THUNK_BITS)) as usize],
            calls.count.load(Ordering::Relaxed),
        );
    }
    out.push(']');
    (out, DROPPED.load(Ordering::Relaxed))
}
