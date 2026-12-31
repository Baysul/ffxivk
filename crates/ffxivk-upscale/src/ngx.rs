//! What a game and NVIDIA's libraries (NGX) tell each other, and how. In the game we are the library, and for Apex's library we are
//! the game.

use std::{
    collections::HashMap,
    ffi::{CStr, c_char},
    sync::{Mutex, MutexGuard, PoisonError},
};

/// `NVSDK_NGX_Result`. Everything that starts with `0xBAD` is a failure.
pub type Status = u32;
pub const SUCCESS: Status = 1;
pub const FAILED: Status = 0xBAD0_0000;
const UNKNOWN_PARAMETER: Status = FAILED | 16;

/// What the game and the library tell each other, by name.
#[derive(Debug, Clone, Copy)]
pub enum Value {
    Whole(i64),
    Fraction(f64),
    Pointer(usize),
}

impl Value {
    const fn whole(self) -> i64 {
        match self {
            Self::Whole(value) => value,
            Self::Fraction(value) => value as i64,
            Self::Pointer(value) => value as i64,
        }
    }

    const fn fraction(self) -> f64 {
        match self {
            Self::Whole(value) => value as f64,
            Self::Fraction(value) => value,
            Self::Pointer(_) => 0.0,
        }
    }

    const fn pointer(self) -> usize {
        match self {
            Self::Pointer(value) => value,
            Self::Whole(value) => value as usize,
            Self::Fraction(_) => 0,
        }
    }
}

/// `NVSDK_NGX_Parameter`, a C++ object with nothing but virtual functions.
#[repr(C)]
pub struct Parameters {
    vtable: &'static Vtable,
    values: Mutex<HashMap<String, Value>>,
    start: fn(&Self),
}

type Set<T> = unsafe extern "system" fn(&Parameters, *const c_char, T);
type Get<T> = unsafe extern "system" fn(&Parameters, *const c_char, *mut T) -> Status;

/// Microsoft's compiler puts functions of the same name together, in the opposite order of their declaration.
#[repr(C)]
struct Vtable {
    set_pointer: Set<usize>,
    set_resource_12: Set<usize>,
    set_resource_11: Set<usize>,
    set_i32: Set<i32>,
    set_u32: Set<u32>,
    set_f64: Set<f64>,
    set_f32: Set<f32>,
    set_u64: Set<u64>,
    get_pointer: Get<usize>,
    get_resource_12: Get<usize>,
    get_resource_11: Get<usize>,
    get_i32: Get<i32>,
    get_u32: Get<u32>,
    get_f64: Get<f64>,
    get_f32: Get<f32>,
    get_u64: Get<u64>,
    reset: unsafe extern "system" fn(&Parameters),
}

/// The game reads some of these through their places in the table.
const _: () = {
    assert!(std::mem::offset_of!(Vtable, get_i32) == 0x58);
    assert!(std::mem::offset_of!(Vtable, get_u32) == 0x60);
};

static VTABLE: Vtable = Vtable {
    set_pointer: set::<usize>,
    set_resource_12: set::<usize>,
    set_resource_11: set::<usize>,
    set_i32: set::<i32>,
    set_u32: set::<u32>,
    set_f64: set::<f64>,
    set_f32: set::<f32>,
    set_u64: set::<u64>,
    get_pointer: get::<usize>,
    get_resource_12: get::<usize>,
    get_resource_11: get::<usize>,
    get_i32: get::<i32>,
    get_u32: get::<u32>,
    get_f64: get::<f64>,
    get_f32: get::<f32>,
    get_u64: get::<u64>,
    reset,
};

/// A type that a parameter can have.
pub trait Parameter: Copy {
    fn into_value(self) -> Value;
    fn from_value(value: Value) -> Self;
}

macro_rules! parameters {
    ($($kind:ty: $variant:ident($wide:ty) $read:ident;)*) => {$(
        impl Parameter for $kind {
            fn into_value(self) -> Value {
                Value::$variant(self as $wide)
            }

            fn from_value(value: Value) -> Self {
                value.$read() as Self
            }
        }
    )*};
}

parameters! {
    i32: Whole(i64) whole;
    u32: Whole(i64) whole;
    u64: Whole(i64) whole;
    f32: Fraction(f64) fraction;
    f64: Fraction(f64) fraction;
    usize: Pointer(usize) pointer;
}

/// # Safety
/// The name is a string, as for all of these functions.
unsafe extern "system" fn set<T: Parameter>(this: &Parameters, name: *const c_char, value: T) {
    // SAFETY: the caller guarantees it.
    let name = unsafe { CStr::from_ptr(name) };
    this.put(&name.to_string_lossy(), value);
}

/// # Safety
/// As above, and `to` is valid to write to.
unsafe extern "system" fn get<T: Parameter>(
    this: &Parameters,
    name: *const c_char,
    to: *mut T,
) -> Status {
    // SAFETY: the caller guarantees it.
    let name = unsafe { CStr::from_ptr(name) };
    let Some(value) = this.take(&name.to_string_lossy()) else {
        return UNKNOWN_PARAMETER;
    };
    // SAFETY: as above.
    unsafe { to.write(value) };
    SUCCESS
}

unsafe extern "system" fn reset(this: &Parameters) {
    this.lock().clear();
    (this.start)(this);
}

impl Parameters {
    /// `start` puts in what is there before anybody asks, now and after each reset.
    #[must_use]
    pub fn new(start: fn(&Self)) -> Self {
        let new = Self {
            vtable: &VTABLE,
            values: Mutex::default(),
            start,
        };
        start(&new);
        new
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Value>> {
        self.values.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn put(&self, name: &str, value: impl Parameter) {
        let mut values = self.lock();
        match values.get_mut(name) {
            Some(place) => *place = value.into_value(),
            None => {
                values.insert(name.into(), value.into_value());
            }
        }
    }

    pub fn take<T: Parameter>(&self, name: &str) -> Option<T> {
        self.lock().get(name).copied().map(T::from_value)
    }

    pub fn number<T: Parameter + Default>(&self, name: &str) -> T {
        self.take(name).unwrap_or_default()
    }

    pub fn size(&self, width: &str, height: &str) -> [u32; 2] {
        [self.number(width), self.number(height)]
    }
}
