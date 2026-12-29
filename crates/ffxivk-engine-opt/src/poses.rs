//! `hkaPose::accessBoneModelSpace` lets its caller change where a bone is in the model. The bone's children have to be up to
//! date before that, and the engine finds them by looking at every bone that comes after it, one by one. Plugins that go
//! through whole skeletons call it tens of thousands of times a frame. This looks at 16 bones at once.

use crate::Switch;
use ffxivk_core::{
    program::{JUMP, Result, Searched, same},
    signature::Check,
    targets::patches::ACCESS_BONE_MODEL_SPACE,
};
use std::{
    arch::x86_64::{
        __m128i, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8, _mm_packs_epi16,
        _mm_set1_epi16,
    },
    mem::{offset_of, transmute},
    slice,
    sync::OnceLock,
};

/// `hkQsTransformf`
#[repr(C)]
pub struct Transform {
    pub position: [f32; 4],
    pub rotation: [f32; 4],
    pub scale: [f32; 4],
}

/// `hkaSkeleton`
#[repr(C)]
struct Skeleton {
    unknown_00: [u8; 0x18],
    /// The parent of each bone, which comes before it, or -1.
    parents: *const i16,
    unknown_20: [u8; 0x10],
    bone_count: i32,
}

/// `hkaPose`. A bone has two transforms: from its parent (local) and from the model.
#[repr(C)]
pub struct Pose {
    skeleton: *const Skeleton,
    unknown_08: [u8; 0x10],
    pub model: *mut Transform,
    unknown_20: u64,
    pub flags: *mut u32,
    unknown_30: [u8; 9],
    is_local_in_sync: u8,
}

const _: () = assert!(
    size_of::<Transform>() == 0x30
        && offset_of!(Skeleton, bone_count) == 0x30
        && offset_of!(Pose, model) == 0x18
        && offset_of!(Pose, flags) == 0x28
        && offset_of!(Pose, is_local_in_sync) == 0x39
);

const LOCAL_IS_OLD: u32 = 1;
pub const MODEL_IS_OLD: u32 = 2;

/// `hkaPose::calculateBoneModelSpace`: brings the transform from the model up to date and returns it.
pub type Calculate = unsafe extern "system" fn(*mut Pose, i32) -> *const Transform;
type Access = unsafe extern "system" fn(*mut Pose, i32, i32) -> *mut Transform;

struct Engine {
    calculate: Calculate,
    access: Access,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();
pub static SWITCH: Switch = Switch::new();

const TOGETHER: usize = 16;

/// Which of these bones have this parent, with one bit for each.
#[inline]
fn children(parents: &[i16; TOGETHER], parent: __m128i) -> u32 {
    let parents = parents.as_ptr().cast::<__m128i>();
    // SAFETY: there are 16 of them, for two registers, and every x86-64 processor has SSE2.
    unsafe {
        let [first, second] = [parents, parents.add(1)]
            .map(|parents| _mm_cmpeq_epi16(_mm_loadu_si128(parents), parent));
        _mm_movemask_epi8(_mm_packs_epi16(first, second)).cast_unsigned()
    }
}

/// The caller can change where the bone is in the model, so where it is from its parent is not up to date afterwards.
///
/// # Safety
/// The pose is valid and has this bone.
#[inline]
unsafe fn open(engine: &Engine, pose: *mut Pose, bone: usize) {
    // SAFETY: the caller guarantees it.
    unsafe {
        if *(*pose).flags.add(bone) & MODEL_IS_OLD != 0 {
            (engine.calculate)(pose, bone as i32);
        }
        *(*pose).flags.add(bone) = LOCAL_IS_OLD;
        (*pose).is_local_in_sync = 0;
    }
}

/// # Safety
/// The arguments are those of the engine's function.
unsafe extern "system" fn access(pose: *mut Pose, bone: i32, propagate: i32) -> *mut Transform {
    let engine = ENGINE.get().expect("it is there before this is called");
    let (Ok(parent), 0, true) = (i16::try_from(bone), propagate, SWITCH.is_on()) else {
        // SAFETY: this is the function for these arguments.
        return unsafe { (engine.access)(pose, bone, propagate) };
    };
    if parent < 0 {
        // SAFETY: as above.
        return unsafe { (engine.access)(pose, bone, propagate) };
    }
    let bone = bone as usize;
    // SAFETY: the caller guarantees a valid pose, whose skeleton has a parent for each bone.
    unsafe {
        let skeleton = &*(*pose).skeleton;
        let count = usize::try_from(skeleton.bone_count).unwrap_or(0);
        if count > bone + 1 {
            let after = slice::from_raw_parts(skeleton.parents.add(bone + 1), count - bone - 1);
            let parent = _mm_set1_epi16(parent);
            let open_all = |first: usize, mut children: u32| {
                while children != 0 {
                    open(engine, pose, first + children.trailing_zeros() as usize);
                    children &= children - 1;
                }
            };
            let (all, rest) = after.as_chunks::<TOGETHER>();
            for (index, parents) in all.iter().enumerate() {
                open_all(bone + 1 + index * TOGETHER, children(parents, parent));
            }
            let last = if let Some(last) = after.last_chunk::<TOGETHER>() {
                // The first of these were there already.
                children(last, parent) >> (TOGETHER - rest.len())
            } else {
                let mut last = [-1; TOGETHER];
                last[..rest.len()].copy_from_slice(rest);
                children(&last, parent)
            };
            open_all(count - rest.len(), last);
        }
        open(engine, pose, bone);
        (*pose).model.add(bone)
    }
}

/// What the function jumps to for its end.
const TAIL: Check = Check {
    hash: 0xB0D4_31B6_16F4_6CD3,
    length: 0x4D,
    displacements: &[0x24],
};

/// # Safety
/// As for [`install`](crate::install).
pub unsafe fn install(program: &Searched) -> Result<()> {
    let function = program.find_checked(&ACCESS_BONE_MODEL_SPACE)?;
    let find_calculate = || {
        let tail = program.common_target(&[function + 0x35, function + 0x86])?;
        program.check(tail, &TAIL)?;
        program.common_target(&[function + 0x60, tail + 0x24])
    };
    let calculate = find_calculate()?;

    // mov rax, rsp; mov [rax + 0x10], edx; push rbx; push rdi; sub rsp, 0xB8; mov [rax + 0x18], rbp
    const FIRST: [u8; 0x13] = [
        0x48, 0x8B, 0xC4, 0x89, 0x50, 0x10, 0x53, 0x57, 0x48, 0x81, 0xEC, 0xB8, 0, 0, 0, 0x48,
        0x89, 0x68, 0x18,
    ];
    /// Where `sub` is.
    const PLACE: u32 = 8;
    // pop rdi; pop rbx
    const UNDO: [u8; 2] = [0x5F, 0x5B];
    let whole = program.continued(&FIRST, function + FIRST.len() as u32)?;
    // SAFETY: these are the two functions, and ours does what the engine's does for the same arguments.
    unsafe {
        let engine = Engine {
            calculate: transmute::<*mut u8, Calculate>(program.at(calculate)),
            access: transmute::<*const (), Access>(whole),
        };
        assert!(ENGINE.set(engine).is_ok(), "this runs once");
        program.redirect(
            function + PLACE,
            || {
                program.check(function, &ACCESS_BONE_MODEL_SPACE.1)?;
                same(find_calculate()?, calculate)
            },
            JUMP,
            &UNDO,
            access as *const (),
        )
    }
}
