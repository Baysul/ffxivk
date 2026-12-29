//! Where the device keeps its command lists. The device is too large to mirror, so these are offsets.

use crate::{
    CommandType,
    command::{LIST_COUNT, MAIN_LIST},
};

pub const SIZE: usize = 0xE0AC8;
/// Pointer to the [`SwapChain`](crate::object::SwapChain).
pub const SWAP_CHAIN: usize = 0x70;
/// `u32`: the threshold for [`drops`]. Zero when nothing is dropped.
pub const SKIP_BELOW_KEY: usize = 0x80;
/// `[[*CommandEntry; LIST_COUNT]; 2]`
pub const LISTS: usize = 0xD8;
/// `[[u32; LIST_COUNT]; 2]`
pub const LIST_COUNTS: usize = 0x648;
/// `u32`: which of the two buffered frames the render thread reads.
pub const READ_FRAME: usize = 0x900;

/// The one list the threshold never applies to.
pub const UNSKIPPED_LIST: u32 = MAIN_LIST + 1;

const _: () = assert!(LISTS + 2 * LIST_COUNT * 8 == LIST_COUNTS);
const _: () = assert!(LIST_COUNTS + 2 * LIST_COUNT * 4 == READ_FRAME);

/// Whether the engine drops a command instead of running it.
pub const fn drops(threshold: u32, list: u32, sort_key: u32, command: CommandType) -> bool {
    if threshold == 0 || !command.is_skippable() {
        return false;
    }
    match list {
        MAIN_LIST => sort_key < threshold,
        UNSKIPPED_LIST => false,
        _ => true,
    }
}
