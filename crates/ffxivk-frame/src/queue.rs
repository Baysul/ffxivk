//! The recorded commands in the order in which the engine runs them.

use crate::recording::Recording;
use ffxivk_cmd_ir::{
    Address, CommandEntry, CommandType,
    command::{ExecuteSubCommandList, LIST_COUNT, MAIN_LIST},
    device,
};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Command {
    pub kind: CommandType,
    pub payload: Address,
}

/// Something that the recording should have, and does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Missing(pub &'static str, pub Address);

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at {:#x} was not recorded", self.0, self.1.0)
    }
}

impl std::error::Error for Missing {}

/// Sub lists are put in place of the commands that run them. Commands that the engine drops are left out.
pub fn commands(recording: &Recording) -> Result<Vec<Command>, Missing> {
    let info = &recording.info;
    let at = Address(info.device + device::SKIP_BELOW_KEY as u64);
    let threshold = recording.value(at).ok_or(Missing("the device", at))?;
    let mut commands = Vec::new();
    list(
        recording,
        threshold,
        MAIN_LIST,
        Address(info.entries),
        info.entry_count,
        &mut commands,
    )?;
    Ok(commands)
}

fn list(
    recording: &Recording,
    threshold: u32,
    list_index: u32,
    entries: Address,
    count: u32,
    commands: &mut Vec<Command>,
) -> Result<(), Missing> {
    let entries = recording
        .array::<CommandEntry>(entries, count)
        .ok_or(Missing("a list", entries))?;
    for entry in entries {
        let payload = entry.command;
        if payload.is_null() {
            continue;
        }
        let tag = recording
            .value(payload)
            .ok_or(Missing("a command", payload))?;
        let Some(kind) = CommandType::from_tag(tag) else {
            return Err(Missing("a known command", payload));
        };
        if device::drops(threshold, list_index, entry.sort_key, kind) {
            continue;
        }
        if kind != CommandType::ExecuteSubCommandList {
            commands.push(Command { kind, payload });
            continue;
        }
        let sub = recording
            .value::<ExecuteSubCommandList>(payload)
            .ok_or(Missing("a command", payload))?;
        let at =
            |offset: usize, slot: usize| Address(recording.info.device + (offset + slot) as u64);
        let read_frame = at(device::READ_FRAME, 0);
        let frame: u32 = recording
            .value(read_frame)
            .ok_or(Missing("the device", read_frame))?;
        let slot = frame as usize * LIST_COUNT + sub.list as usize;
        let (first, length) = (
            at(device::LISTS, slot * 8),
            at(device::LIST_COUNTS, slot * 4),
        );
        list(
            recording,
            threshold,
            sub.list,
            recording.value(first).ok_or(Missing("a list", first))?,
            recording.value(length).ok_or(Missing("a list", length))?,
            commands,
        )?;
    }
    Ok(())
}
