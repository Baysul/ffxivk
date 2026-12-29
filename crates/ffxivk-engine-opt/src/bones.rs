//! The task that uploads the matrices of a model part's bones. Each is the product of the matrix of the model, the transform
//! of the bone, and the inverse of the matrix that the bone has in its bind pose. The engine does one bone at a time through
//! several calls. This does two at once with AVX.
//!
//! All of it keeps the order of the engine's operations, and its products with 0 and 1, because they decide how the results
//! are rounded and the sign of zeros. They are the same bit for bit. Fused operations would round differently.

use crate::{
    Switch,
    poses::{Calculate, MODEL_IS_OLD, Pose, Transform},
};
use ffxivk_core::{
    program::{Program, Result, Searched},
    signature::Check,
    targets::patches::{UPLOAD_BONES, UPLOAD_BONES_TABLE},
};
use std::{
    arch::x86_64::*,
    ffi::c_void,
    mem::{offset_of, transmute},
    sync::OnceLock,
};

/// A part of a skeleton, like the face, with the pose that it is in.
#[repr(C)]
struct Partial {
    unknown_000: [u8; 0x148],
    pose: *mut Pose,
    unknown_150: [u8; 0xE0],
}

#[repr(C)]
struct Skeleton {
    unknown_00: [u8; 0x20],
    transform: Transform,
    partial_count: u16,
    unknown_52: [u8; 0x16],
    partials: *const Partial,
}

/// The task.
#[repr(C)]
struct Part {
    unknown_00: [u8; 0x50],
    transform: Transform,
    partials: *const Partial,
    partial_count: u32,
    /// They take turns.
    buffers: [*mut c_void; 2],
    unknown_a0: [u8; 0x10],
    view: u16,
    view_slot: u16,
    /// The three rows of a matrix for each bone.
    inverse_binds: *const [f32; 12],
    /// For each bone, its partial skeleton in the highest 4 bits, and which one it is there.
    bones: *const u16,
    bone_count: u32,
    is_changed: u8,
    was_changed: u8,
    skeleton: *const Skeleton,
}

/// The render manager has an array of these.
#[repr(C)]
struct View {
    unknown_00: [u8; 0x28],
    slots: [Slot; 15],
}

#[repr(C)]
struct Slot {
    /// Its matrix is at [`CAMERA_MATRIX`].
    camera: *const c_void,
    unknown_08: [u8; 0x10],
}

const CAMERA_MATRIX: usize = 0x10;
/// Where the render manager has which of the two buffers it is the turn of.
const TURN: usize = 0x3_8384;

const _: () = assert!(
    size_of::<Partial>() == 0x230
        && offset_of!(Skeleton, partial_count) == 0x50
        && offset_of!(Skeleton, partials) == 0x68
        && offset_of!(Part, partials) == 0x80
        && offset_of!(Part, buffers) == 0x90
        && offset_of!(Part, inverse_binds) == 0xB8
        && offset_of!(Part, is_changed) == 0xCC
        && offset_of!(Part, skeleton) == 0xD0
        && size_of::<View>() == 0x190
);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Matrix([f32; 16]);

type Map = unsafe extern "system" fn(*mut c_void, i32, i32, i32) -> *mut [f32; 12];
type Unmap = unsafe extern "system" fn(*mut c_void);
/// Writes the rotation of a quaternion to a matrix.
type Rotate = unsafe extern "system" fn(*mut Matrix, *const [f32; 4]);
type Multiply = unsafe extern "system" fn(*mut Matrix, *const Matrix, *const Matrix);
type Upload = unsafe extern "system" fn(*mut Part);

/// The engine's function, and what it uses, found through its code.
struct Engine {
    upload: Upload,
    map: Map,
    unmap: Unmap,
    rotate: Rotate,
    multiply: Multiply,
    calculate: Calculate,
    render_manager: *const *const c_void,
    /// For bones whose partial skeleton has no pose.
    identity: *const Transform,
    /// The matrix of a model without a camera.
    without_camera: *const Matrix,
}

// SAFETY: all of these are functions and data of the engine that stay where they are.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

static ENGINE: OnceLock<Engine> = OnceLock::new();
pub static SWITCH: Switch = Switch::new();

impl Engine {
    /// Where a bone is in the model.
    ///
    /// # Safety
    /// The skeleton has this bone.
    #[inline]
    unsafe fn bone(&self, partials: *const Partial, bone: u16) -> *const Transform {
        let (partial, bone) = (usize::from(bone >> 12), usize::from(bone & 0xFFF));
        // SAFETY: the caller guarantees it.
        unsafe {
            let pose = (*partials.add(partial)).pose;
            if pose.is_null() {
                self.identity
            } else if *(*pose).flags.add(bone) & MODEL_IS_OLD != 0 {
                (self.calculate)(pose, bone as i32)
            } else {
                (*pose).model.add(bone)
            }
        }
    }

    /// # Safety
    /// The part is valid.
    unsafe fn world(&self, part: &Part) -> Matrix {
        // SAFETY: the render manager has all views, and the engine's functions take what they get here.
        unsafe {
            let views = self.render_manager.read().cast::<View>();
            let view = views.add(part.view.into());
            let slots = (&raw const (*view).slots).cast::<Slot>();
            let camera = (*slots.add(part.view_slot.into())).camera;
            if camera.is_null() {
                return self.without_camera.read_unaligned();
            }
            let Transform {
                position: [x, y, z, _],
                rotation,
                scale: [width, height, depth, _],
            } = &part.transform;
            let mut local = Matrix([0.0; _]);
            local.0[0] = *width;
            local.0[5] = *height;
            local.0[10] = *depth;
            (self.rotate)(&mut local, rotation);
            local.0[12] += x;
            local.0[13] += y;
            local.0[14] += z;
            let camera = camera.byte_add(CAMERA_MATRIX).cast::<Matrix>();
            let camera = camera.read_unaligned();
            let mut world = Matrix([0.0; _]);
            (self.multiply)(&mut world, &local, &camera);
            world
        }
    }
}

/// Takes the first two numbers from `a` and the others from `b`, for each half of the registers.
macro_rules! shuffle {
    ($a:expr, $b:expr, $x:literal, $y:literal, $z:literal, $w:literal) => {
        _mm256_shuffle_ps::<{ $w << 6 | $z << 4 | $y << 2 | $x }>($a, $b)
    };
}
macro_rules! splat {
    ($a:expr, $lane:literal) => {
        shuffle!($a, $a, $lane, $lane, $lane, $lane)
    };
}

/// The first number of each half.
const FIRST_OF_BOTH: i32 = 0x11;

#[inline]
#[target_feature(enable = "avx")]
fn both([x, y, z, w]: [f32; 4]) -> __m256 {
    _mm256_setr_ps(x, y, z, w, x, y, z, w)
}

/// # Safety
/// There are four numbers at both.
#[inline]
#[target_feature(enable = "avx")]
unsafe fn load(low: *const f32, high: *const f32) -> __m256 {
    // SAFETY: the caller guarantees it.
    unsafe { _mm256_loadu2_m128(high, low) }
}

/// The columns of the matrices of two rotations.
#[inline]
#[target_feature(enable = "avx")]
fn rotation_columns(q: __m256) -> [__m256; 3] {
    let one = both([1.0, 0.0, 0.0, 0.0]);
    let negate_xzw = both([-0.0, 0.0, -0.0, -0.0]);
    let negate_yzw = both([0.0, -0.0, -0.0, -0.0]);
    let q2 = _mm256_add_ps(q, q);
    // Only the first number of this counts.
    let xx = _mm256_mul_ps(q, q2);
    // yy xy xz yz
    let a = _mm256_mul_ps(shuffle!(q2, q2, 1, 1, 2, 2), shuffle!(q, q, 1, 0, 0, 1));
    // zz wz wy wx
    let b = _mm256_mul_ps(shuffle!(q, q, 2, 3, 3, 3), shuffle!(q2, q2, 2, 2, 1, 0));
    let last = _mm256_sub_ps(_mm256_sub_ps(one, xx), a);
    let a = _mm256_xor_ps(a, negate_yzw);
    let b = _mm256_xor_ps(b, negate_xzw);
    // Adding 0 to the others would turn -0 into 0.
    let b = _mm256_blend_ps::<FIRST_OF_BOTH>(b, _mm256_add_ps(b, one));
    let mixed = _mm256_sub_ps(
        _mm256_xor_ps(negate_yzw, b),
        _mm256_blend_ps::<FIRST_OF_BOTH>(a, xx),
    );
    let first = _mm256_sub_ps(b, a);
    let second = shuffle!(mixed, mixed, 1, 0, 3, 2);
    let third = shuffle!(shuffle!(second, first, 2, 3, 2, 3), last, 1, 3, 0, 2);
    [first, second, third]
}

/// The columns times a scale, which the engine makes a column of a diagonal matrix.
#[inline]
#[target_feature(enable = "avx")]
fn scaled_column(columns: [__m256; 3], scale: __m256) -> __m256 {
    let [x, y, z] = columns;
    _mm256_add_ps(
        _mm256_add_ps(
            _mm256_mul_ps(splat!(scale, 1), y),
            _mm256_mul_ps(splat!(scale, 0), x),
        ),
        _mm256_mul_ps(splat!(scale, 2), z),
    )
}

/// The rows a, b and c of two matrices, by columns: a0 b0 c0 a1, b1 c1 a2 b2, c2 a3 b3 c3.
#[inline]
#[target_feature(enable = "avx")]
fn transposed([a, b, c]: [__m256; 3]) -> [__m256; 3] {
    let low = _mm256_unpacklo_ps(a, b);
    let high = _mm256_unpackhi_ps(a, b);
    [
        shuffle!(low, shuffle!(c, low, 0, 0, 2, 2), 0, 1, 0, 2),
        shuffle!(shuffle!(low, c, 3, 3, 1, 1), high, 0, 2, 0, 1),
        shuffle!(
            shuffle!(c, high, 2, 2, 2, 2),
            shuffle!(high, c, 3, 3, 3, 3),
            0,
            2,
            0,
            2
        ),
    ]
}

/// # Safety
/// The part is valid, `partials` is its skeleton, and there is room for all of its bones.
#[target_feature(enable = "avx")]
unsafe fn write(
    engine: &Engine,
    part: &Part,
    partials: *const Partial,
    world: &Matrix,
    output: *mut [f32; 12],
) {
    let units = [
        both([1.0, 0.0, 0.0, 0.0]),
        both([0.0, 1.0, 0.0, 0.0]),
        both([0.0, 0.0, 1.0, 0.0]),
    ];
    let unit_w = both([0.0, 0.0, 0.0, 1.0]);
    let world = [0, 1, 2].map(|row| {
        let [x, y, z, w] = [0, 4, 8, 12].map(|column| _mm256_set1_ps(world.0[column + row]));
        [x, y, z, _mm256_mul_ps(unit_w, w)]
    });
    let count = part.bone_count as usize;
    for index in (0..count).step_by(2) {
        // The last bone can be alone, and is computed twice then.
        let next = (index + 1).min(count - 1);
        // SAFETY: the caller guarantees the bones. Calculating the second one never changes the first, which is up to
        // date by then.
        let (rotation, scale, position, bind) = unsafe {
            let first = &*engine.bone(partials, *part.bones.add(index));
            let second = &*engine.bone(partials, *part.bones.add(next));
            let binds = [index, next].map(|at| part.inverse_binds.add(at).cast::<f32>());
            (
                load(first.rotation.as_ptr(), second.rotation.as_ptr()),
                load(first.scale.as_ptr(), second.scale.as_ptr()),
                load(first.position.as_ptr(), second.position.as_ptr()),
                [0, 4, 8].map(|row| load(binds[0].add(row), binds[1].add(row))),
            )
        };
        let rotation = rotation_columns(rotation);
        let [x, y, z] = units.map(|unit| scaled_column(rotation, _mm256_mul_ps(scale, unit)));
        let (xy01, xy23) = (_mm256_unpacklo_ps(x, y), _mm256_unpacklo_ps(z, position));
        let (zw01, zw23) = (_mm256_unpackhi_ps(x, y), _mm256_unpackhi_ps(z, position));
        let bone = [
            shuffle!(xy01, xy23, 0, 1, 0, 1),
            shuffle!(xy01, xy23, 2, 3, 2, 3),
            shuffle!(zw01, zw23, 0, 1, 0, 1),
        ];
        let rows = world.map(|[x, y, z, w]| {
            let posed = _mm256_add_ps(
                _mm256_add_ps(w, _mm256_mul_ps(bone[2], z)),
                _mm256_add_ps(_mm256_mul_ps(bone[1], y), _mm256_mul_ps(bone[0], x)),
            );
            _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(bind[0], splat!(posed, 0)),
                    _mm256_mul_ps(bind[1], splat!(posed, 1)),
                ),
                _mm256_add_ps(
                    _mm256_mul_ps(bind[2], splat!(posed, 2)),
                    _mm256_mul_ps(unit_w, splat!(posed, 3)),
                ),
            )
        });
        for (column, numbers) in transposed(rows).into_iter().enumerate() {
            // SAFETY: the caller guarantees the room.
            unsafe {
                let [first, second] =
                    [index, next].map(|at| output.add(at).cast::<f32>().add(4 * column));
                _mm_storeu_ps(second, _mm256_extractf128_ps::<1>(numbers));
                _mm_storeu_ps(first, _mm256_castps256_ps128(numbers));
            }
        }
    }
}

/// # Safety
/// The engine runs this as the task of this part.
unsafe extern "system" fn upload(part: *mut Part) {
    let engine = ENGINE.get().expect("it is there before this is called");
    if !SWITCH.is_on() {
        // SAFETY: this is the function for this task.
        unsafe { (engine.upload)(part) };
        return;
    }
    // SAFETY: the engine guarantees the part. The order is that of its own function: it reads which skeleton it is before
    // it updates that.
    unsafe {
        let part = &mut *part;
        let partials = part.partials;
        part.was_changed = part.is_changed;
        part.is_changed = 0;
        let turn = engine.render_manager.read().byte_add(TURN).cast::<u8>();
        let buffer = part.buffers.as_ptr().add((*turn).into()).read();
        if buffer.is_null() {
            return;
        }
        const WHOLE: (i32, i32) = (0, 0);
        const WRITE: i32 = 2;
        let output = (engine.map)(buffer, WHOLE.0, WHOLE.1, WRITE);
        if let Some(skeleton) = part.skeleton.as_ref() {
            let (from, to) = (&skeleton.transform, &mut part.transform);
            // The engine leaves the fourth numbers alone.
            to.position[..3].copy_from_slice(&from.position[..3]);
            to.rotation = from.rotation;
            to.scale[..3].copy_from_slice(&from.scale[..3]);
            part.partials = skeleton.partials;
            part.partial_count = skeleton.partial_count.into();
        }
        if output.is_null() {
            return;
        }
        let world = engine.world(part);
        write(engine, part, partials, &world, output);
        (engine.unmap)(buffer);
    }
}

const MAP: Check = Check {
    hash: 0x8A36_6E8A_D569_94EA,
    length: 0xBA,
    displacements: &[0x37, 0x69, 0x85],
};
/// `hkQsTransformf::get4x4ColumnMajor`, and the functions that it calls.
const GET_MATRIX: Check = Check {
    hash: 0x65E1_C413_1AB1_4A6B,
    length: 0xBC,
    displacements: &[0x20, 0x3B, 0x4A, 0x51, 0x65, 0xA7],
};
const GET_ROTATION: Check = Check {
    hash: 0x9B7F_D48D_BCA1_7499,
    length: 0x91,
    displacements: &[0x07, 0x37, 0x4F, 0x6B],
};
const MULTIPLY: Check = Check {
    hash: 0xB299_B082_734E_489D,
    length: 0x53,
    displacements: &[],
};
const SET_MATRIX: Check = Check {
    hash: 0xA40D_7CD6_8C40_53CC,
    length: 0x4B,
    displacements: &[0x15],
};

/// Fails if the code uses other numbers than [`write`].
fn check_numbers<const N: usize>(
    program: &Program,
    displacement: u32,
    expected: [f32; N],
) -> Result<()> {
    let numbers = program.at::<[f32; N]>(program.target(displacement)?);
    let place = program.place(numbers.addr(), size_of::<[f32; N]>());
    place.ok_or("a number is outside of the program")?;
    // SAFETY: the program has them.
    let numbers = unsafe { numbers.read_unaligned() };
    if numbers.map(f32::to_bits) == expected.map(f32::to_bits) {
        Ok(())
    } else {
        Err("the engine computes with other numbers".into())
    }
}

/// # Safety
/// As for [`install`](crate::install).
pub unsafe fn install(program: &Searched) -> Result<()> {
    if !is_x86_feature_detected!("avx") {
        return Err("the processor has no AVX".into());
    }
    let function = program.find_checked(&UPLOAD_BONES)?;
    let at = |offset| program.target(function + offset);
    let map = at(0x9A)?;
    program.check(map, &MAP)?;
    let render_manager = program.common_target(&[function + 0x60, function + 0x13B])?;
    // The four rows of the matrix.
    let without_camera = at(0x227)?;
    for (row, offset) in (1..).zip([0x22E, 0x23A, 0x245]) {
        if at(offset)? != without_camera + 16 * row {
            return Err("a matrix is not in one piece".into());
        }
    }
    check_numbers(program, function + 0x27B, [1.0])?;

    let get_matrix = at(0x363)?;
    program.check(get_matrix, &GET_MATRIX)?;
    let get_rotation = program.target(get_matrix + 0x20)?;
    program.check(get_rotation, &GET_ROTATION)?;
    program.check(program.target(get_matrix + 0x65)?, &MULTIPLY)?;
    let set_matrix = program.target(get_matrix + 0xA7)?;
    program.check(set_matrix, &SET_MATRIX)?;
    for (displacement, expected) in [
        (get_matrix + 0x3B, [1.0, 0.0, 0.0, 0.0]),
        (get_matrix + 0x51, [0.0, 1.0, 0.0, 0.0]),
        (get_matrix + 0x4A, [0.0, 0.0, 1.0, 0.0]),
        (get_rotation + 0x37, [1.0, 0.0, 0.0, 0.0]),
        (get_rotation + 0x07, [0.0, -0.0, -0.0, -0.0]),
        (get_rotation + 0x6B, [0.0, -0.0, -0.0, -0.0]),
        (get_rotation + 0x4F, [-0.0, 0.0, -0.0, -0.0]),
        (set_matrix + 0x15, [1.0; 4]),
    ] {
        check_numbers(program, displacement, expected)?;
    }

    /// The task runs the second of its virtual functions.
    const RUN: u32 = size_of::<usize>() as u32;
    let slot = program.find(&UPLOAD_BONES_TABLE)? + RUN;
    // SAFETY: these are the functions and the data that the engine's function uses for this.
    let engine = unsafe {
        Engine {
            upload: transmute::<*mut u8, Upload>(program.at(function)),
            map: transmute::<*mut u8, Map>(program.at(map)),
            unmap: transmute::<*mut u8, Unmap>(program.at(at(0x5B8)?)),
            rotate: transmute::<*mut u8, Rotate>(program.at(at(0x1D8)?)),
            multiply: transmute::<*mut u8, Multiply>(program.at(at(0x21E)?)),
            calculate: transmute::<*mut u8, Calculate>(program.at(at(0x357)?)),
            render_manager: program.at(render_manager),
            identity: program.at(at(0x2F4)?),
            without_camera: program.at(without_camera),
        }
    };
    assert!(ENGINE.set(engine).is_ok(), "this runs once");
    // SAFETY: ours does the same as the engine's, for the same task.
    unsafe { program.swap_pointer(slot, program.at(function), upload as *const ()) }
}
