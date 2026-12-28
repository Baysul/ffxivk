//! Counts calls into D3D11 and DXGI objects by method, call site and phase of the frame.

use crate::{
    methods,
    thunks::{self, SLOTS, THUNKS},
};
use std::{
    ffi::c_void,
    fmt::Write,
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};

/// The audited objects: what the game calls, then what it wraps when ReShade is in between. The number is part of the
/// interface to the plugin.
pub const OBJECTS: [Object; 5] = [
    Object::new("game", "context", methods::CONTEXT),
    Object::new("game", "device", methods::DEVICE),
    Object::new("game", "swap chain", methods::SWAP_CHAIN),
    Object::new("dalamud", "context", methods::CONTEXT),
    Object::new("dalamud", "device", methods::DEVICE),
];

pub struct Object {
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

unsafe extern "system" {
    pub safe fn GetCurrentThreadId() -> u32;
}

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

pub fn on_call(thunk: usize, caller: usize) {
    if !RECORDING.load(Ordering::Relaxed) {
        return;
    }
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

/// Starts auditing an object. Returns whether it is audited now.
///
/// # Safety
/// `object` implements the interface that [`OBJECTS`] gives `index`, and stays alive until [`stop`].
pub unsafe fn attach(index: usize, object: *mut c_void) -> bool {
    OBJECTS.get(index).is_some_and(|kind| {
        // SAFETY: the caller guarantees it.
        unsafe { thunks::attach(index, object, kind.methods.len()) }
    })
}

pub fn start() {
    for calls in &CALLS {
        calls.key.store(0, Ordering::Relaxed);
        calls.count.store(0, Ordering::Relaxed);
    }
    DROPPED.store(0, Ordering::Relaxed);
    RECORDING.store(true, Ordering::Relaxed);
}

/// Stops counting. Returns how many of the objects someone else had changed meanwhile.
pub fn stop() -> usize {
    RECORDING.store(false, Ordering::Relaxed);
    thunks::detach(0..OBJECTS.len())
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
