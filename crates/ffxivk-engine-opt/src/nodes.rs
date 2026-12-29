//! `Kernel::Notifier`: twice a frame, the engine goes through a list of all of its graphics resources, of which a crowd has
//! about 60,000, and calls each of them. Nearly all return at once, because their flags say that they never have anything
//! to do. This keeps those off the list.
//!
//! Such a resource looks as if it had been taken off the list already, which the engine's `Unlink` leaves alone. The flags
//! are set when a resource is made, before it joins the list, and nothing changes them later.

use ffxivk_core::{
    program::{JUMP, Program, Result, Searched, same},
    signature::Check,
    targets::patches::{LINK, UNLINK},
};
use std::{
    ptr,
    sync::{Mutex, OnceLock, PoisonError},
};
use windows::Win32::System::Threading::{
    CRITICAL_SECTION, EnterCriticalSection, LeaveCriticalSection,
};

/// What every graphics resource has.
#[repr(C)]
struct Node {
    table: *const Table,
    newer: *mut Node,
    older: *mut Node,
}

/// Its virtual functions.
#[repr(C)]
struct Table {
    destroy: *const u8,
    begin_frame: *const u8,
    end_frame: *const u8,
}

/// What decides whether a resource has anything to do at the start or the end of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unknown,
    /// Both functions do nothing at all.
    Idle,
    Buffer,
    IndexBuffer,
    Texture,
    ConstantBuffer,
}

/// The functions that return at once if [`is_idle`] says so.
const KNOWN: [(Kind, Check); 9] = [
    (
        Kind::Buffer,
        Check {
            hash: 0x2C58_D92E_A652_A7E4,
            length: 0x80,
            displacements: &[0x08, 0x4C],
        },
    ),
    (
        Kind::Buffer,
        Check {
            hash: 0xB4A5_0746_1508_F926,
            length: 0x4B,
            displacements: &[0x08, 0x29],
        },
    ),
    (
        Kind::Buffer,
        Check {
            hash: 0x8131_EF41_C23D_35B4,
            length: 0x80,
            displacements: &[0x08, 0x4C],
        },
    ),
    (
        Kind::Buffer,
        Check {
            hash: 0xA378_5E18_544A_48E6,
            length: 0x4B,
            displacements: &[0x08, 0x29],
        },
    ),
    (
        Kind::IndexBuffer,
        Check {
            hash: 0x832B_853D_32DD_3787,
            length: 0x88,
            displacements: &[0x08, 0x54],
        },
    ),
    (
        Kind::IndexBuffer,
        Check {
            hash: 0x3249_EA8D_DDB9_B8B5,
            length: 0x50,
            displacements: &[0x08, 0x2E],
        },
    ),
    (
        Kind::Texture,
        Check {
            hash: 0xA13D_9683_33BC_67BF,
            length: 0x108,
            displacements: &[0x63, 0x78],
        },
    ),
    (
        Kind::Texture,
        Check {
            hash: 0x0E18_2104_8EE1_A50E,
            length: 0x21F,
            displacements: &[0x86, 0x8C, 0xFA, 0x14A, 0x18C, 0x1CB],
        },
    ),
    (
        Kind::ConstantBuffer,
        Check {
            hash: 0xBAAC_0945_4143_6ADA,
            length: 0xA4,
            displacements: &[0x0C, 0x30, 0x79],
        },
    ),
];

struct Engine {
    program: Program,
    lock: *mut CRITICAL_SECTION,
    /// The newest node of the list.
    newest: *mut *mut Node,
    /// The kind for each table that was there so far.
    kinds: Mutex<Vec<(usize, Kind)>>,
}

// SAFETY: both pointers are to the engine's data, which stays where it is and is made for several threads.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

static ENGINE: OnceLock<Engine> = OnceLock::new();

impl Engine {
    fn kind_of_function(&self, function: *const u8) -> Kind {
        const RETURN: usize = 3;
        let Some(place) = self.program.place(function.addr(), RETURN) else {
            return Kind::Unknown;
        };
        // `ret`, or `ret 0`
        let start = self.program.read(place, RETURN);
        if matches!(start.as_deref(), Some([0xC3, ..] | [0xC2, 0, 0])) {
            return Kind::Idle;
        }
        let known = KNOWN
            .iter()
            .find(|(_, check)| self.program.matches(place, check));
        known.map_or(Kind::Unknown, |&(kind, _)| kind)
    }

    fn kind(&self, table: *const Table) -> Kind {
        let mut kinds = self.kinds.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&(_, kind)) = kinds.iter().find(|(known, _)| *known == table.addr()) {
            return kind;
        }
        let is_inside = self.program.place(table.addr(), size_of::<Table>());
        if is_inside.is_none() || !table.is_aligned() {
            return Kind::Unknown;
        }
        // SAFETY: the program has something there, which can be read as pointers.
        let table = unsafe { &*table };
        let kind = match [table.begin_frame, table.end_frame].map(|at| self.kind_of_function(at)) {
            [Kind::Idle, Kind::ConstantBuffer] => Kind::ConstantBuffer,
            [begin, end] if begin == end => end,
            _ => Kind::Unknown,
        };
        kinds.push((ptr::from_ref(table).addr(), kind));
        kind
    }
}

/// Whether a resource will never have anything to do, by the flags that it was made with.
///
/// # Safety
/// This is a node of this kind.
unsafe fn is_idle(node: *const Node, kind: Kind) -> bool {
    // SAFETY: the kind of the resource decides where its flags are.
    let flags = |offset: isize| unsafe { node.byte_offset(offset).cast::<u32>().read() };
    match kind {
        Kind::Unknown => false,
        Kind::Idle => true,
        Kind::Buffer => flags(0x1C) & 0x11 == 0,
        Kind::IndexBuffer => flags(0x20) & 0x11 == 0 || flags(0x20) & 0x40 != 0,
        Kind::Texture => flags(0x3C) & 0x10_0010 != 0x10_0010 && flags(0x3C) & 0x2000 == 0,
        Kind::ConstantBuffer => flags(-0x14) & 0x4000 == 0,
    }
}

/// # Safety
/// The node is one of the engine's, and nobody else has it yet.
unsafe extern "system" fn link(node: *mut Node) {
    let engine = ENGINE.get().expect("it is there before this is called");
    // SAFETY: the caller guarantees the node, and the lock guards the list.
    unsafe {
        let is_free = (*node).newer.is_null() && (*node).older.is_null();
        if is_free && is_idle(node, engine.kind((*node).table)) {
            return;
        }
        EnterCriticalSection(engine.lock);
        let newest = *engine.newest;
        if !newest.is_null() {
            (*newest).newer = node;
        }
        (*node).older = newest;
        (*node).newer = ptr::null_mut();
        *engine.newest = node;
        LeaveCriticalSection(engine.lock);
    }
}

/// # Safety
/// As for [`install`](crate::install).
pub unsafe fn install(program: &Searched) -> Result<()> {
    let link_place = program.find_checked(&LINK)?;
    let unlink = program.find_checked(&UNLINK)?;
    let lock = [
        link_place + 0x0C,
        link_place + 0x40,
        unlink + 0x0C,
        unlink + 0x65,
    ];
    let newest = [
        link_place + 0x19,
        link_place + 0x2B,
        link_place + 0x47,
        unlink + 0x33,
        unlink + 0x3C,
        unlink + 0x45,
    ];
    let find = || {
        Ok::<_, Box<dyn std::error::Error>>([
            program.common_target(&lock)?,
            program.common_target(&newest)?,
        ])
    };
    let found = find()?;
    let engine = Engine {
        program: **program,
        lock: program.at(found[0]),
        newest: program.at(found[1]),
        kinds: Mutex::default(),
    };
    assert!(ENGINE.set(engine).is_ok(), "this runs once");
    /// Where the address of the lock is loaded.
    const PLACE: u32 = 9;
    // add rsp, 0x20; pop rbx
    const UNDO: [u8; 5] = [0x48, 0x83, 0xC4, 0x20, 0x5B];
    // SAFETY: ours does what the engine's does, except for nodes that make no difference.
    unsafe {
        program.redirect(
            link_place + PLACE,
            || {
                program.check(link_place, &LINK.1)?;
                program.check(unlink, &UNLINK.1)?;
                same(find()?, found)
            },
            JUMP,
            &UNDO,
            link as *const (),
        )
    }
}
