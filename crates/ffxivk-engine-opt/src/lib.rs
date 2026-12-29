//! Faster versions of a few functions of the engine that have nothing to do with drawing, but that cost its main thread
//! the most in a crowd. They do the same as the engine's own. They come from the XIVPerf plugin, whose research says why
//! each of them is slow and what it may count on.
//!
//! Each is only put in place if the engine's code is exactly the code that we know. If it is not, or if something else has
//! changed it already, the engine keeps its own. They are put in place before the engine starts to draw, and stay. All but one
//! can leave their work to the engine's own version for a while, to compare them in the running game.

#![cfg(windows)]

mod allocator;
mod bones;
mod commands;
mod jobs;
mod nodes;
mod poses;

use ffxivk_core::program::{Result, Searched};
use std::sync::atomic::{AtomicBool, Ordering};

type Install = unsafe fn(&Searched) -> Result<()>;

/// Whether ours does the work, or leaves it to the engine's own version. This can change between any two calls.
struct Switch(AtomicBool);

impl Switch {
    const fn new() -> Self {
        Self(AtomicBool::new(true))
    }

    #[inline]
    fn is_on(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

struct Part {
    name: &'static str,
    install: Install,
    /// None if there is no way back to the engine's version.
    switch: Option<&'static Switch>,
    is_in_place: AtomicBool,
}

impl Part {
    const fn new(name: &'static str, install: Install, switch: Option<&'static Switch>) -> Self {
        Self {
            name,
            install,
            switch,
            is_in_place: AtomicBool::new(false),
        }
    }
}

static ALL: [Part; 6] = [
    Part::new("allocations", allocator::install, Some(&allocator::SWITCH)),
    Part::new("bones", bones::install, Some(&bones::SWITCH)),
    Part::new("commands", commands::install, Some(&commands::SWITCH)),
    Part::new("jobs", jobs::install, Some(&jobs::SWITCH)),
    // The engine does not know the resources that were kept off its list, so it could not go through them.
    Part::new("nodes", nodes::install, None),
    Part::new("poses", poses::install, Some(&poses::SWITCH)),
];

/// Puts all of them in place that are wanted, and says for each of these whether it worked.
///
/// # Safety
/// This is the game, which is creating its device, and nobody has called this before.
pub unsafe fn install(
    program: &Searched,
    is_wanted: impl Fn(&str) -> bool,
) -> impl Iterator<Item = (&'static str, Result<()>)> {
    let wanted = ALL.iter().filter(move |part| is_wanted(part.name));
    wanted.map(|part| {
        // SAFETY: the caller guarantees it.
        let installed = unsafe { (part.install)(program) };
        part.is_in_place.store(installed.is_ok(), Ordering::Relaxed);
        (part.name, installed)
    })
}

/// Has those that are in place do their work if they are wanted, and otherwise leave it to the engine's own version, where that
/// is possible. Returns for each of them whether it does its work now.
pub fn choose(is_wanted: impl Fn(&str) -> bool) -> impl Iterator<Item = (&'static str, bool)> {
    let in_place = ALL
        .iter()
        .filter(|part| part.is_in_place.load(Ordering::Relaxed));
    in_place.map(move |part| {
        let is_on = part.switch.is_none_or(|switch| {
            let is_on = is_wanted(part.name);
            switch.0.store(is_on, Ordering::Relaxed);
            is_on
        });
        (part.name, is_on)
    })
}
