//! The switch for our upscalers. It changes the game's own setting "Graphics upscaling", where the game believes that ours is DLSS. So
//! its settings window always says the same as our panel, and the game makes its textures anew by itself.
//!
//! Only the game's main thread looks at the setting, because that one also makes, changes and removes it.

use super::{
    look::State,
    panel::{BROKEN, NOT_LOADED},
};
use crate::{
    choices::{self, Named as _, Turn, Upscaler},
    dlss,
    live::MEMORY,
    log,
    upscale::{self, Upscalers},
};
use ffxivk_cmd_ir::{Address, Memory as _};
use ffxivk_core::{program::Searched, targets::settings as targets};
use std::sync::{
    OnceLock,
    atomic::{AtomicU32, Ordering},
};

/// `ConfigEntry::SetValueUInt`: the entry, the value, and what to do with one that is out of bounds: 1 for the usual one.
/// Returns whether it was inside of them, as one byte.
type SetValue = unsafe extern "system" fn(*mut u8, u32, u32) -> u8;

/// Offsets in `Framework`, in its configuration and in an entry of that.
const CONFIGURATION: usize = 0x10;
const COUNT: usize = 0x14;
const ENTRIES: usize = 0x18;
const ENTRY: usize = 0x38;
const NAME: usize = 0x10;
const TYPE: usize = 0x18;
const VALUE: usize = 0x20;
const OWNER: usize = 0x28;
const INDEX: usize = 0x30;

/// The type of an entry with a whole number.
const WHOLE: u32 = 2;
/// The game has a thousand.
const MOST: u32 = 0x1000;
/// What the setting can be.
const FSR_1: u32 = 0;
const DLSS: u32 = 1;
/// Nobody knows it, which is no value of the setting.
const UNKNOWN: u32 = u32::MAX;

struct Game {
    /// Where the game keeps the address of its `Framework`.
    framework: Address,
    set_value: SetValue,
}

static GAME: OnceLock<Game> = OnceLock::new();
/// The setting as the main thread saw it last.
static SEEN: AtomicU32 = AtomicU32::new(UNKNOWN);
/// Where among the entries it was found. Every use checks that it is still there.
static FOUND: AtomicU32 = AtomicU32::new(0);

/// Looks for what the switch needs. Without it, the switch does nothing, and everything else is as it was.
pub fn find(program: &Searched) {
    let find = || -> ffxivk_core::program::Result<Game> {
        let framework = program.at::<u8>(program.find(&targets::FRAMEWORK)?);
        let set_value = program.at::<u8>(program.find_checked(&targets::SET_VALUE)?);
        Ok(Game {
            framework: Address(framework.addr() as u64),
            // SAFETY: this is the function, see `targets::SET_VALUE`.
            set_value: unsafe { std::mem::transmute::<*mut u8, SetValue>(set_value) },
        })
    };
    match find() {
        Ok(found) => _ = GAME.set(found),
        Err(error) => log::write(format_args!("no switch for the upscaler: {error}")),
    }
}

/// Whether there is exactly this text. It ends with a zero, so this reads nothing behind a shorter one.
fn is_text(place: Address, wanted: &[u8]) -> bool {
    let mut all = wanted.iter().enumerate();
    all.all(|(at, byte)| MEMORY.value::<u8>(place.offset(at)) == Some(*byte))
}

/// The entry with the setting, if the game has read its configuration and still has it. Everything about it has to be as we
/// know it, before anybody follows its name.
fn entry(game: &Game) -> Option<Address> {
    let there = |address: &Address| address.0 != 0;
    let framework: Address = MEMORY.value(game.framework).filter(there)?;
    let configuration = framework.offset(CONFIGURATION);
    let count: u32 = MEMORY.value(configuration.offset(COUNT))?;
    let entries: Address = MEMORY.value(configuration.offset(ENTRIES)).filter(there)?;
    if count > MOST {
        return None;
    }
    let is_it = |index: u32| {
        let entry = entries.offset(index as usize * ENTRY);
        let number = |at| MEMORY.value::<u32>(entry.offset(at));
        let is_known = number(TYPE) == Some(WHOLE)
            && number(INDEX) == Some(index)
            && MEMORY.value(entry.offset(OWNER)) == Some(configuration);
        let name = || MEMORY.value(entry.offset(NAME)).filter(there);
        let is_it = is_known
            && name().is_some_and(|name| is_text(name, targets::UPSCALER.to_bytes_with_nul()));
        is_it.then_some((index, entry))
    };
    let last = Some(FOUND.load(Ordering::Relaxed)).filter(|index| *index < count);
    let (index, entry) = last
        .and_then(is_it)
        .or_else(|| (0..count).find_map(is_it))?;
    FOUND.store(index, Ordering::Relaxed);
    Some(entry)
}

/// Looks at the setting, for [`state`]. Only for the game's main thread.
pub fn look() {
    if !dlss::is_there() {
        return;
    }
    let value = GAME.get().and_then(entry);
    let value = value.and_then(|entry| MEMORY.value(entry.offset(VALUE)));
    SEEN.store(value.unwrap_or(UNKNOWN), Ordering::Relaxed);
}

pub fn state() -> State {
    if !dlss::is_there() {
        return if upscale::is_wanted() {
            BROKEN
        } else {
            NOT_LOADED
        };
    }
    match SEEN.load(Ordering::Relaxed) {
        FSR_1 => State::Switch(false),
        DLSS => State::Switch(true),
        _ => BROKEN,
    }
}

/// The upscaler that is at work, as far as anybody can tell.
pub fn at_work() -> Option<Upscaler> {
    let is_on = state() == State::Switch(true);
    dlss::upscalers().filter(|_| is_on).map(Upscalers::chosen)
}

/// Goes to the upscaler before or after this one that there is. Between the last and the first one is the game's own. Only for the
/// game's main thread, as [`change`].
pub fn turn(turn: Turn) {
    let Some(upscalers) = dlss::upscalers() else {
        return;
    };
    look();
    let all = Upscaler::ALL.iter().map(|(upscaler, _)| *upscaler);
    let there: Vec<_> = all.filter(|upscaler| upscalers.has(*upscaler)).collect();
    let next = beside(&there, at_work(), turn);
    if let Some(next) = next {
        choices::change(|choices| choices.upscaler = next);
    }
    if next.is_none() || at_work().is_none() {
        change();
    }
}

/// The one before or after `now`, if there is one. `None` is between the last and the first one.
pub fn beside<T: Copy + PartialEq>(all: &[T], now: Option<T>, turn: Turn) -> Option<T> {
    // With `None` as the first place.
    let count = all.len() + 1;
    let at = now.and_then(|now| all.iter().position(|one| *one == now));
    let at = at.map_or(0, |at| at + 1);
    let next = match turn {
        Turn::On => (at + 1) % count,
        Turn::Back => (at + count - 1) % count,
    };
    next.checked_sub(1).and_then(|at| all.get(at)).copied()
}

/// Turns ours on or off. Only for the game's main thread. Nothing of ours may be locked: the game and plugins hear of the
/// change before this returns, and can wait for the render thread.
fn change() {
    look();
    let State::Switch(is_on) = state() else {
        return;
    };
    let Some((game, entry)) = GAME.get().and_then(|game| Some((game, entry(game)?))) else {
        return;
    };
    let value = if is_on { FSR_1 } else { DLSS };
    // SAFETY: the entry is one of the game's, it has a whole number, and this is the thread that changes them.
    unsafe { (game.set_value)(entry.0 as *mut u8, value, 1) };
    look();
    log::write(format_args!(
        "the game's upscaling is {} now",
        if is_on { "its own" } else { "ours" }
    ));
}
