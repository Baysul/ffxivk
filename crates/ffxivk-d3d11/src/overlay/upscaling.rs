//! The switch for FSR 4. It changes the game's own setting "Graphics upscaling", where the game believes that ours is DLSS. So
//! its settings window always says the same as our panel, and the game makes its textures anew by itself.

use super::{
    look::State,
    panel::{BROKEN, NOT_LOADED},
};
use crate::{dlss, live::MEMORY, log, upscale::Fsr};
use ffxivk_cmd_ir::{Address, memory::Memory as _};
use ffxivk_core::{program::Searched, targets::settings as targets};
use std::{
    ffi::{CStr, c_char},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

/// `ConfigEntry::SetValueUInt`: the entry, the value, and whether to tell whoever listens. Returns whether that is a new value.
type SetValue = unsafe extern "system" fn(*mut u8, u32, u32) -> bool;

/// Offsets in `Framework`, in its configuration and in an entry of that.
const CONFIGURATION: usize = 0x10;
const COUNT: usize = 0x14;
const ENTRIES: usize = 0x18;
const ENTRY: usize = 0x38;
const NAME: usize = 0x10;
const TYPE: usize = 0x18;
const VALUE: usize = 0x20;

/// The type of an entry with a whole number.
const WHOLE: u32 = 2;
/// The game has a few hundred.
const MOST: u32 = 0x1000;
/// What the setting can be.
const FSR_1: u32 = 0;
const DLSS: u32 = 1;

struct Game {
    /// Where the game keeps the address of its `Framework`.
    framework: Address,
    set_value: SetValue,
}

static GAME: OnceLock<Game> = OnceLock::new();
/// The address of the entry once it was found. It stays there until the game ends.
static FOUND: AtomicU64 = AtomicU64::new(0);

/// Looks for what the switch needs. Without it, the switch does nothing, and everything else is as it was.
pub fn find(program: &Searched) {
    let find = || -> ffxivk_core::program::Result<Game> {
        let framework = program.at::<u8>(program.find(&targets::FRAMEWORK)?);
        let set_value = program.at::<u8>(program.find(&targets::SET_VALUE)?);
        Ok(Game {
            framework: Address(framework.addr() as u64),
            // SAFETY: this is the function, see `targets::SET_VALUE`.
            set_value: unsafe { std::mem::transmute::<*mut u8, SetValue>(set_value) },
        })
    };
    match find() {
        Ok(found) => _ = GAME.set(found),
        Err(error) => log::write(format_args!("no switch for FSR: {error}")),
    }
}

/// The entry with the setting, once the game has read its configuration.
fn entry() -> Option<Address> {
    let found = FOUND.load(Ordering::Relaxed);
    if found != 0 {
        return Some(Address(found));
    }
    let game = GAME.get()?;
    let framework: Address = MEMORY.value(game.framework)?;
    if framework.0 == 0 {
        return None;
    }
    let configuration = framework.offset(CONFIGURATION);
    let count: u32 = MEMORY.value(configuration.offset(COUNT))?;
    let entries: Address = MEMORY.value(configuration.offset(ENTRIES))?;
    if entries.0 == 0 || count > MOST {
        return None;
    }
    let mut all = (0..count as usize).map(|index| entries.offset(index * ENTRY));
    let entry = all.find(|entry| {
        let kind: Option<u32> = MEMORY.value(entry.offset(TYPE));
        let name: Option<Address> = MEMORY.value(entry.offset(NAME));
        let name = name.filter(|name| name.0 != 0 && kind == Some(WHOLE));
        // SAFETY: the names of the game's entries are constants of its program.
        name.is_some_and(
            |name| unsafe { CStr::from_ptr(name.0 as *const c_char) } == targets::UPSCALER,
        )
    })?;
    FOUND.store(entry.0, Ordering::Relaxed);
    Some(entry)
}

pub fn state() -> State {
    if !dlss::is_there() {
        return if Fsr::is_wanted() { BROKEN } else { NOT_LOADED };
    }
    let value = entry().and_then(|entry| MEMORY.value(entry.offset(VALUE)));
    value.map_or(BROKEN, |value: u32| State::Switch(value == DLSS))
}

/// Chooses the other one. Only for the game's main thread, where the game changes its settings, too.
pub fn change() {
    let State::Switch(is_on) = state() else {
        return;
    };
    let (Some(game), Some(entry)) = (GAME.get(), entry()) else {
        return;
    };
    let value = if is_on { FSR_1 } else { DLSS };
    // SAFETY: the entry is one of the game's, it has a whole number, and this is the thread that changes them.
    unsafe { (game.set_value)(entry.0 as *mut u8, value, 1) };
    log::write(format_args!(
        "the game's upscaling is {} now",
        if is_on { "its own" } else { "FSR 4" }
    ));
}
