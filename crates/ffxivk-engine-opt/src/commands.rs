//! `Context::GatherCommands` collects the render commands that one context has for a list, and sorts them by their keys.
//! The engine copies them twice and then sorts them with a merge sort. This is a radix sort whose first pass is the copy.
//! Both keep the order of commands with the same key, so there is only one possible result.

use crate::Switch;
use ffxivk_core::{
    program::{CALL, Result, Searched, same},
    signature::Check,
    targets::patches::{GATHER_CONTEXT, GATHER_DEVICE},
};
use std::{
    ffi::c_void,
    mem::{MaybeUninit, offset_of, swap, transmute},
    ptr, slice,
    sync::OnceLock,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Command {
    key: u32,
    /// Not everything in it has to be set.
    rest: [MaybeUninit<u32>; 3],
}

const BLOCK: usize = 1024;

#[repr(C)]
struct Block {
    /// The last of them is where [`NEXT`] is.
    commands: [Command; BLOCK],
}

/// Where a block has the address of the next one.
const NEXT: usize = 0x3FF0;

#[repr(C)]
struct List {
    first: *const Block,
    unknown_08: u64,
    /// At the end of the last block.
    unused: u32,
    block_count: u32,
}

const LISTS: usize = 0x18;
const _: () = assert!(size_of::<Block>() == NEXT + size_of::<Command>());
const _: () = assert!(size_of::<List>() == 0x18 && offset_of!(List, block_count) == 0x14);

impl List {
    /// The first `count` commands, block by block.
    ///
    /// # Safety
    /// The list has that many, and stays as it is.
    unsafe fn parts(&self, count: usize) -> impl Iterator<Item = &[Command]> + Clone {
        let mut block = self.first;
        (0..count).step_by(BLOCK).map(move |start| {
            // SAFETY: the caller guarantees the blocks. Each but the last one has the address of the next one.
            unsafe {
                if start != 0 {
                    block = block.byte_add(NEXT).cast::<*const Block>().read();
                }
                slice::from_raw_parts(block.cast(), BLOCK.min(count - start))
            }
        })
    }
}

/// How often each value is there.
type Counts = [u32; 256];

/// Where commands go. There can be anything before.
type Room = [MaybeUninit<Command>];

/// Sorts by one byte of the key, and keeps the order among those where it is the same. The counts say how often each value is
/// there, so this fills the room.
fn sort_by_byte<'a>(
    parts: impl Iterator<Item = &'a [Command]>,
    to: &mut Room,
    byte: usize,
    counts: &Counts,
) {
    let mut start = 0;
    let mut places = counts.map(|count| {
        start += count;
        start - count
    });
    for part in parts {
        for command in part {
            let place = &mut places[usize::from(command.key.to_le_bytes()[byte])];
            to[*place as usize].write(*command);
            *place += 1;
        }
    }
}

/// Fills the room with as many commands.
fn copy<'a>(parts: impl Iterator<Item = &'a [Command]>, to: &mut Room) {
    for (part, to) in parts.zip(to.chunks_mut(BLOCK)) {
        to.write_copy_of_slice(part);
    }
}

/// Writes them to the output in the order of their keys. The spare room is as long as the output.
fn sort<'a>(
    parts: impl Iterator<Item = &'a [Command]> + Clone,
    output: &mut Room,
    spare: &mut Room,
) {
    /// For fewer than this, counting is not worth it.
    const FEW: usize = 64;
    if output.len() < FEW {
        copy(parts, output);
        // SAFETY: that filled it.
        unsafe { output.assume_init_mut() }.sort_by_key(|command| command.key);
        return;
    }
    let mut counts: [Counts; 4] = [[0; _]; _];
    for part in parts.clone() {
        for command in part {
            for (counts, byte) in counts.iter_mut().zip(command.key.to_le_bytes()) {
                counts[usize::from(byte)] += 1;
            }
        }
    }
    let all = output.len() as u32;
    let passes = || {
        let counts = counts.iter().enumerate();
        counts.filter(|(_, counts)| !counts.contains(&all))
    };
    // The last pass has to end in the output.
    let (mut to, mut from) = match passes().count() {
        0 => return copy(parts, output),
        count if count % 2 == 0 => (spare, output),
        _ => (output, spare),
    };
    let mut parts = Some(parts);
    for (byte, counts) in passes() {
        match parts.take() {
            Some(parts) => sort_by_byte(parts, to, byte, counts),
            None => {
                // SAFETY: the pass before filled it.
                let sorted = unsafe { from.assume_init_ref() };
                sort_by_byte(std::iter::once(sorted), to, byte, counts);
            }
        }
        swap(&mut to, &mut from);
    }
}

/// The context, how many commands there are, the number of the list, where they go, and how many fit there. There is room for
/// twice as many as the blocks of the list have.
type Gather =
    unsafe extern "system" fn(*const c_void, *mut u32, u32, *mut Command, u32) -> *mut Command;

static ENGINE: OnceLock<Gather> = OnceLock::new();
pub static SWITCH: Switch = Switch::new();

/// # Safety
/// The arguments are those of the engine's function.
unsafe extern "system" fn gather(
    context: *const c_void,
    count: *mut u32,
    list: u32,
    output: *mut Command,
    capacity: u32,
) -> *mut Command {
    let engine = ENGINE.get().expect("it is there before this is called");
    if !SWITCH.is_on() {
        // SAFETY: this is the function for these arguments.
        return unsafe { engine(context, count, list, output, capacity) };
    }
    let index = list as usize;
    // SAFETY: the caller guarantees the context with this list, whose blocks are in a chain, and the room for the output.
    unsafe {
        let list = &*context.byte_add(LISTS).cast::<List>().add(index);
        if list.block_count == 0 {
            *count = 0;
            return ptr::null_mut();
        }
        let blocks = list.block_count.checked_mul(BLOCK as u32);
        let Some(used) = blocks.and_then(|all| all.checked_sub(list.unused)) else {
            return engine(context, count, index as u32, output, capacity);
        };
        *count = used;
        let used = used as usize;
        let spare = output.add(list.block_count as usize * BLOCK);
        sort(
            list.parts(used),
            slice::from_raw_parts_mut(output.cast(), used),
            slice::from_raw_parts_mut(spare.cast(), used),
        );
        output
    }
}

/// The merge sort that the engine's function uses.
const SORT: Check = Check {
    hash: 0x0F2A_FA19_41A5_14A1,
    length: 0x1BA,
    displacements: &[0x197],
};

/// # Safety
/// As for [`install`](crate::install).
pub unsafe fn install(program: &Searched) -> Result<()> {
    let device = program.find_checked(&GATHER_DEVICE)?;
    let context = program.find_checked(&GATHER_CONTEXT)?;
    /// Where one calls the other.
    const PLACE: u32 = 0x99;
    let resolve_targets = || -> Result<(u32, u32)> {
        program.check(device, &GATHER_DEVICE.1)?;
        program.check(context, &GATHER_CONTEXT.1)?;
        if program.target(device + PLACE + 1)? != context {
            return Err("Device::GatherCommands calls something else".into());
        }
        let sort = program.common_target(&[context + 0x148, context + 0x15D])?;
        program.check(sort, &SORT)?;
        // All of these are `memcpy`.
        let copy = program.common_target(&[
            context + 0x7D,
            context + 0x9F,
            context + 0x1F1,
            sort + 0x197,
        ])?;
        Ok((sort, copy))
    };
    let expected = resolve_targets()?;
    let check = || same(resolve_targets()?, expected);
    // SAFETY: this is the function, and ours does the same for the same arguments.
    unsafe {
        let engine = transmute::<*mut u8, Gather>(program.at(context));
        assert!(ENGINE.set(engine).is_ok(), "this runs once");
        program.redirect(device + PLACE, check, CALL, &[], gather as *const ())
    }
}
