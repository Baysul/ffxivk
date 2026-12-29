//! The commands of a frame in the order in which the engine runs them.

use crate::{
    Address, CommandEntry, CommandType, Memory, Missing,
    command::{ExecuteSubCommandList, LIST_COUNT, MAIN_LIST},
    device,
};

/// Lists run others at most this deep before that has to be a mistake.
const MAX_DEPTH: u32 = 4;
/// More commands than this in a frame have to be a mistake, too. Few lists that name each other often are enough for
/// billions.
const MOST_COMMANDS: u32 = 1 << 22;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Command {
    pub kind: CommandType,
    pub payload: Address,
}

/// What `ProcessCommands` gets.
#[derive(Debug, Clone, Copy)]
pub struct Queue {
    /// The engine's device.
    pub device: Address,
    pub entries: Address,
    pub entry_count: u32,
}

impl Queue {
    /// Calls `run` for each command. Sub lists run in place of the commands that name them, and commands that the engine
    /// drops are left out.
    pub fn run<E: From<Missing>>(
        &self,
        memory: &impl Memory,
        run: &mut impl FnMut(Command) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut left = MOST_COMMANDS;
        self.list(
            memory,
            &mut left,
            [MAIN_LIST, 0],
            self.entries,
            self.entry_count,
            run,
        )
    }

    /// `left` is how many commands may still run.
    fn list<E: From<Missing>>(
        &self,
        memory: &impl Memory,
        left: &mut u32,
        [list, depth]: [u32; 2],
        entries: Address,
        count: u32,
        run: &mut impl FnMut(Command) -> Result<(), E>,
    ) -> Result<(), E> {
        if depth > MAX_DEPTH {
            return Err(Missing("the end of lists that run others", entries).into());
        }
        // The engine reads it for each list, so a callback can change it for later ones.
        let at = self.device.offset(device::SKIP_BELOW_KEY);
        let threshold = memory.value(at).ok_or(Missing("the device", at))?;
        *left = left
            .checked_sub(count)
            .ok_or(Missing("the end of the queue", entries))?;
        for index in 0..count as usize {
            let entry: CommandEntry = memory
                .item(entries, index)
                .ok_or(Missing("a list", entries))?;
            let payload = entry.command;
            if payload.is_null() {
                continue;
            }
            let tag = memory.value(payload).ok_or(Missing("a command", payload))?;
            let kind =
                CommandType::from_tag(tag).ok_or(Missing("a command that is known", payload))?;
            if device::drops(threshold, list, entry.sort_key, kind) {
                continue;
            }
            if kind != CommandType::ExecuteSubCommandList {
                run(Command { kind, payload })?;
                continue;
            }
            let sub: ExecuteSubCommandList =
                memory.value(payload).ok_or(Missing("a command", payload))?;
            let (first, length) = self.sub_list(memory, sub.list)?;
            self.list(memory, left, [sub.list, depth + 1], first, length, run)?;
        }
        Ok(())
    }

    /// Where a list is, and its length.
    fn sub_list(&self, memory: &impl Memory, list: u32) -> Result<(Address, u32), Missing> {
        let read_frame = self.device.offset(device::READ_FRAME);
        let frame: u32 = memory
            .value(read_frame)
            .filter(|frame| *frame < 2)
            .ok_or(Missing("the device", read_frame))?;
        if list as usize >= LIST_COUNT {
            return Err(Missing("a list of that number", self.device));
        }
        let slot = frame as usize * LIST_COUNT + list as usize;
        let lists = self.device.offset(device::LISTS);
        let counts = self.device.offset(device::LIST_COUNTS);
        memory
            .item(lists, slot)
            .zip(memory.item(counts, slot))
            .ok_or(Missing("a list", lists))
    }
}
