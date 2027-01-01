//! The panel with the player's choices: what it says, and what a click does.
//!
//! The game's main thread tells it about the mouse and the keyboard, and the render thread draws it.

use super::{
    look::{Panel, Row, State, back_of},
    upscaling,
};
use crate::{
    anti_lag,
    choices::{self, Choices, Generator, Key, Turn, Upscaler},
    dlss,
    upscale::Upscalers,
};
use epaint::{Rect, emath::pos2};
use std::sync::{
    Mutex, MutexGuard, PoisonError,
    atomic::{AtomicBool, Ordering},
};

/// What decides which switches do something. The render thread knows.
#[derive(Debug, Clone, Copy, Default)]
pub struct Facts {
    /// What can make frames in between, in the order of [`GENERATORS`].
    pub generators: [bool; 2],
    /// They should be there, so if they are not, they do not work.
    pub wants_generation: bool,
    pub has_reshade: bool,
    pub wants_reshade: bool,
    /// The game shows its frames in time with the screen, because of its frame limit or vertical synchronization. Then we
    /// cannot decide when a frame is shown.
    pub waits_for_screen: bool,
}

const GENERATORS: [Generator; 2] = [Generator::Amd, Generator::Apex];

/// Why a switch does nothing. Libraries are only loaded at the start, and the launcher says which.
pub const NOT_LOADED: State = State::Cannot("off in launcher");
pub const BROKEN: State = State::Cannot("does not work");
const LIMITED: State = State::Cannot("frame limit is on");

/// A button of the mouse, as a bit.
pub type Button = u8;
pub const LEFT: Button = 1;

struct Shared {
    facts: Facts,
    /// The size of the window's picture, where the display and the panel are on it, and the panel's lines.
    size: [f32; 2],
    areas: Vec<Rect>,
    rows: Vec<(Rect, Row)>,
    /// Where the pointer is on the window's picture. `None` until it moves.
    pointer: Option<[f32; 2]>,
    is_hidden: bool,
    /// Buttons that were pressed on the panel. The game must not hear that they are released.
    ours: Button,
    /// Those that were pressed somewhere else, for example to turn the camera. As long as there are any, the mouse is the game's.
    theirs: Button,
    /// The line that the left button was pressed on.
    pressed: Option<(Row, Turn)>,
    /// The next key is the new one for the panel.
    awaits_key: bool,
    keys: Keys,
}

/// Keys that the game did not hear of, by their codes. It must not hear of their release either.
struct Keys([u64; 4]);

impl Keys {
    fn has(&self, code: u16) -> bool {
        let [word, bit] = [code / 64, code % 64];
        self.0
            .get(usize::from(word))
            .is_some_and(|word| word >> bit & 1 != 0)
    }

    fn put(&mut self, code: u16, is_ours: bool) {
        let [word, bit] = [code / 64, code % 64];
        if let Some(word) = self.0.get_mut(usize::from(word)) {
            *word = *word & !(1 << bit) | u64::from(is_ours) << bit;
        }
    }
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    facts: Facts {
        generators: [false; 2],
        wants_generation: false,
        has_reshade: false,
        wants_reshade: false,
        waits_for_screen: false,
    },
    size: [0.0; 2],
    areas: Vec::new(),
    rows: Vec::new(),
    pointer: None,
    is_hidden: false,
    ours: 0,
    theirs: 0,
    pressed: None,
    awaits_key: false,
    keys: Keys([0; 4]),
});

static IS_OPEN: AtomicBool = AtomicBool::new(false);

fn shared() -> MutexGuard<'static, Shared> {
    SHARED.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn is_open() -> bool {
    IS_OPEN.load(Ordering::Relaxed)
}

impl Facts {
    /// What makes frames in between if there should be any.
    fn generator(&self, choices: Choices) -> Option<Generator> {
        let has = |generator: &Generator| self.all().any(|one| one == *generator);
        Some(choices.generator)
            .filter(has)
            .or_else(|| self.all().next())
    }

    fn all(&self) -> impl Iterator<Item = Generator> {
        let all = GENERATORS.into_iter().zip(self.generators);
        all.filter_map(|(generator, is_there)| is_there.then_some(generator))
    }

    /// Goes to the one before or after this one. Between the last and the first one is none.
    fn turn_generator(&self, choices: &mut Choices, turn: Turn) {
        let all: Vec<_> = self.all().collect();
        let now = self.generator(*choices).filter(|_| choices.generation);
        let next = upscaling::beside(&all, now, turn);
        choices.generation = next.is_some();
        // The one that was on last comes back in the launcher.
        choices.generator = next.unwrap_or(choices.generator);
    }
}

fn switches(facts: Facts) -> Vec<(Row, State)> {
    let missing = |is_wanted| if is_wanted { BROKEN } else { NOT_LOADED };
    let choices = choices::get();
    let at_work = upscaling::at_work();
    // Both have arrows when they are off too, because a step back from there goes to the last one.
    let upscaler = match upscaling::state() {
        State::Switch(_) => State::Choice(at_work.map_or("off", Upscaler::label)),
        cannot => cannot,
    };
    let preset = match at_work {
        None => State::Cannot("needs FSR"),
        Some(Upscaler::Own(_)) => State::Cannot("only for FSR"),
        Some(_) if !dlss::upscalers().is_some_and(Upscalers::has_presets) => {
            State::Cannot("not available")
        }
        Some(_) => State::Choice(choices.preset.label()),
    };
    let generator = facts.generator(choices);
    let generation = match generator {
        _ if at_work.is_none() => State::Cannot("needs upscaling"),
        None => missing(facts.wants_generation),
        Some(_) if facts.waits_for_screen => LIMITED,
        Some(generator) if choices.generation => State::Choice(generator.label()),
        Some(_) => State::Choice("off"),
    };
    let anti_lag = if anti_lag::is_there() {
        State::Switch(choices.anti_lag)
    } else {
        State::Cannot("not available")
    };
    let pacing = if facts.waits_for_screen {
        LIMITED
    } else {
        State::Switch(choices.pacing)
    };
    let reshade = if facts.has_reshade {
        State::Switch(choices.reshade)
    } else {
        missing(facts.wants_reshade)
    };
    vec![
        (Row::Upscaler, upscaler),
        (Row::Preset, preset),
        (Row::Generation, generation),
        (Row::AntiLag, anti_lag),
        (Row::Pacing, pacing),
        (Row::Engine, State::Switch(choices.engine)),
        (Row::Reshade, reshade),
    ]
}

/// What the panel says now. `None` if it is closed.
pub fn panel(facts: Facts) -> Option<Panel> {
    if !is_open() {
        return None;
    }
    let mut shared = shared();
    shared.facts = facts;
    let choices = choices::get();
    Some(Panel {
        switches: switches(facts),
        choices: [
            (Row::Size, State::Choice(choices.size_name())),
            (Row::Corner, State::Choice(choices.corner_name())),
            (Row::Background, State::Choice(choices.background_name())),
        ],
        hint: if shared.awaits_key {
            "Press the new key, or Esc".into()
        } else {
            format!("{} closes this", choices.key)
        },
        pointer: shared.pointer,
        draws_pointer: shared.is_hidden && shared.is_over(),
    })
}

/// The panel was drawn like this.
pub fn drawn(size: [f32; 2], areas: Vec<Rect>, rows: Vec<(Rect, Row)>) {
    let mut shared = shared();
    (shared.size, shared.areas, shared.rows) = (size, areas, rows);
}

impl Shared {
    fn is_over(&self) -> bool {
        let pointer = self.pointer.map(|[x, y]| pos2(x, y));
        pointer.is_some_and(|pointer| self.areas.iter().any(|area| area.contains(pointer)))
    }

    /// The line under the pointer, and which way a click goes there: back on the arrow to the left of a choice, and on everywhere
    /// else.
    fn marked(&self) -> Option<(Row, Turn)> {
        let pointer = self.pointer.map(|[x, y]| pos2(x, y))?;
        let mut rows = self.rows.iter();
        let (place, row) = rows.find(|(place, _)| place.contains(pointer))?;
        let is_back = back_of(*place).contains(pointer);
        Some((*row, if is_back { Turn::Back } else { Turn::On }))
    }

    /// Notes where the pointer is, as a part of the window.
    fn point(&mut self, [x, y]: [f32; 2]) {
        self.pointer = Some([x * self.size[0], y * self.size[1]]);
    }

    /// Notes which buttons are held. One that did not go down on the panel is the game's, also if that was while it was closed.
    fn hold(&mut self, held: Button) {
        // Another window can have got the release.
        self.ours &= held;
        self.theirs = held & !self.ours;
    }
}

/// Does what a line of the panel is for. Nothing may be locked, see [`upscaling::turn`].
fn click(row: Row, turn: Turn, facts: Facts) {
    let state = switches(facts);
    let state = state.iter().find(|(known, _)| *known == row);
    if matches!(state, Some((_, State::Cannot(_)))) {
        return;
    }
    // Only a choice has an arrow to go back.
    let has_arrows = matches!(state, Some((_, State::Choice(_))) | None);
    let turn = if has_arrows { turn } else { Turn::On };
    match row {
        Row::Upscaler => upscaling::turn(turn),
        Row::Preset => choices::change(|choices| choices.turn_preset(turn)),
        Row::Generation => choices::change(|choices| facts.turn_generator(choices, turn)),
        Row::AntiLag => choices::change(|choices| choices.anti_lag ^= true),
        Row::Pacing => choices::change(|choices| choices.pacing ^= true),
        Row::Engine => choices::change(|choices| choices.engine ^= true),
        Row::Reshade => choices::change(|choices| choices.reshade ^= true),
        Row::Size => choices::change(|choices| choices.turn_size(turn)),
        Row::Corner => choices::change(|choices| choices.turn_corner(turn)),
        Row::Background => choices::change(|choices| choices.turn_background(turn)),
        Row::Key => shared().awaits_key = true,
    }
}

/// Whether anybody has to hear of the mouse.
pub fn follows_mouse() -> bool {
    is_open() || shared().ours != 0
}

/// The pointer moved, with these buttons held. Returns whether that is only for the panel, like all of these. `is_hidden` says
/// whether the system shows no pointer.
pub fn moved(place: [f32; 2], held: Button, is_hidden: impl FnOnce() -> bool) -> bool {
    let mut shared = shared();
    shared.point(place);
    shared.hold(held);
    let is_ours = shared.ours != 0 || is_open() && shared.theirs == 0 && shared.is_over();
    if is_ours {
        shared.is_hidden = is_hidden();
    }
    is_ours
}

/// A button went down, with these held now.
pub fn pressed(place: [f32; 2], button: Button, held: Button) -> bool {
    let mut shared = shared();
    shared.point(place);
    shared.hold(held & !button);
    // Whoever clicks somewhere else has something else in mind than a new key.
    shared.awaits_key = false;
    let is_ours = is_open() && shared.theirs == 0 && shared.is_over();
    if is_ours {
        shared.ours |= button;
        if button == LEFT {
            shared.pressed = shared.marked();
        }
    } else {
        shared.theirs |= button;
    }
    is_ours
}

pub fn released(place: [f32; 2], button: Button) -> bool {
    let mut shared = shared();
    shared.point(place);
    let is_ours = shared.ours & button != 0;
    shared.ours &= !button;
    shared.theirs &= !button;
    if is_ours && button == LEFT {
        let row = shared.pressed.take();
        let row = row.filter(|row| is_open() && shared.marked() == Some(*row));
        let facts = shared.facts;
        drop(shared);
        if let Some((row, turn)) = row {
            click(row, turn, facts);
        }
    }
    is_ours
}

pub fn turned_wheel(held: Button) -> bool {
    let mut shared = shared();
    shared.hold(held);
    is_open() && shared.theirs == 0 && shared.is_over()
}

/// A key was pressed. `is_repeated` says whether it was held already.
pub fn key_pressed(key: Key, is_repeated: bool) -> bool {
    const ESCAPE: u16 = 0x1B;
    /// Shift, control and alt, also as left and right ones.
    const HELD: [std::ops::RangeInclusive<u16>; 2] = [0x10..=0x12, 0xA0..=0xA5];
    let mut shared = shared();
    if is_repeated {
        // Whoever got it first gets the rest, whatever is held by now.
        return shared.keys.has(key.code);
    }
    shared.keys.put(key.code, false);
    let awaits = shared.awaits_key && is_open();
    if awaits && !HELD.iter().any(|held| held.contains(&key.code)) {
        if key.code == ESCAPE {
            shared.awaits_key = false;
        } else if key.can_be() {
            shared.awaits_key = false;
            choices::change(|choices| choices.key = key);
        }
        shared.keys.put(key.code, true);
        return true;
    }
    if choices::get().key != key {
        return false;
    }
    IS_OPEN.fetch_xor(true, Ordering::Relaxed);
    shared.awaits_key = false;
    shared.pressed = None;
    // It can be anywhere by now.
    shared.pointer = None;
    shared.keys.put(key.code, true);
    true
}

pub fn key_released(code: u16) -> bool {
    let mut shared = shared();
    let is_ours = shared.keys.has(code);
    shared.keys.put(code, false);
    is_ours
}
