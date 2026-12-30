//! Changes settings while the game runs, to compare with and without them in the same place.
//!
//! The file `ffxivk.control`, next to the log, says what should be different, with one of these in each line:
//!
//! - `engine=off`, or the names of single parts, as for `FFXIVK_ENGINE`
//! - `times=gpu`, as for `FFXIVK_TIMES`
//! - `pacing=off`, as for `FFXIVK_PACING`
//! - `between=off`: no frames in between, if there are any
//!
//! While there is such a file, even an empty one, the log gets the times every second. It only counts for a minute after it was
//! written, so whoever measures has to write it again and again. So everything is as usual again soon after a script crashed,
//! and a file from another day changes nothing. Because an empty file means something, too, a new one has to be written under
//! another name and then renamed.
//!
//! A thread looks for the file, but only the render thread changes something, between two frames. So each time in the log is
//! about one state, and each frame is measured as a whole.

use crate::{between, choices, is_named, is_wanted_in_engine, log, pacing};
use std::{
    fs, io,
    path::Path,
    sync::{Mutex, MutexGuard, PoisonError},
    thread,
    time::Duration,
};

const EVERY: Duration = Duration::from_millis(250);
const LASTING: Duration = Duration::from_secs(60);

/// Everything is as usual by default: as the player chose it.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Wanted {
    /// Somebody measures.
    pub is_watched: bool,
    pub has_gpu_times: bool,
    /// Frames are shown as soon as they are ready.
    has_no_pacing: bool,
    /// Only frames that the game drew are shown.
    has_none_between: bool,
    /// The parts of the engine that should be its own.
    engine: String,
}

struct Latest {
    wanted: Wanted,
    /// The render thread has not seen it yet.
    is_new: bool,
}

static LATEST: Mutex<Option<Latest>> = Mutex::new(None);

fn latest() -> MutexGuard<'static, Option<Latest>> {
    LATEST.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What to change now, if it is something else than before.
pub fn next() -> Option<Wanted> {
    let mut latest = latest();
    let latest = latest.as_mut().filter(|latest| latest.is_new)?;
    latest.is_new = false;
    Some(latest.wanted.clone())
}

/// The player chose something else, so what is usual is different now.
pub fn choose_again() {
    let mut latest = latest();
    let wanted = latest.take().map(|latest| latest.wanted);
    *latest = Some(Latest {
        wanted: wanted.unwrap_or_default(),
        is_new: true,
    });
}

/// None if nobody measures.
fn read(path: &Path) -> Option<Wanted> {
    let written = fs::metadata(path).ok()?.modified().ok()?;
    if written.elapsed().ok()? > LASTING {
        return None;
    }
    let mut wanted = Wanted {
        is_watched: true,
        ..Wanted::default()
    };
    for line in fs::read_to_string(path).ok()?.lines() {
        match line.trim().split_once('=') {
            Some(("engine", names)) => wanted.engine = names.into(),
            Some(("times", "gpu")) => wanted.has_gpu_times = true,
            Some(("pacing", "off")) => wanted.has_no_pacing = true,
            Some(("between", "off")) => wanted.has_none_between = true,
            _ if line.trim().is_empty() => {}
            _ => log::once(format_args!("control: {line:?} means nothing")),
        }
    }
    Some(wanted)
}

impl Wanted {
    pub fn choose_pacing(&self) {
        let choices = choices::get();
        let is_on = choices.pacing && !self.has_no_pacing;
        pacing::turn(is_on);
        between::turn(choices.generation && !self.has_none_between);
        log::write(format_args!(
            "control: frames are {}{}",
            if is_on {
                "held back"
            } else {
                "shown when they are ready"
            },
            if self.has_none_between || !choices.generation {
                ", none in between"
            } else {
                ""
            }
        ));
    }

    /// Lets the engine have its own version of what it should have, and ours of the rest.
    pub fn choose_engine(&self) {
        let is_wanted = choices::get().engine;
        let parts = ffxivk_engine_opt::choose(|name| {
            is_wanted && is_wanted_in_engine(name) && !is_named(&self.engine, name)
        });
        let parts = parts
            .map(|(name, is_ours)| format!("{name} {}", if is_ours { "ours" } else { "theirs" }));
        let parts = parts.collect::<Vec<_>>().join(", ");
        let state = if self.is_watched {
            "measuring"
        } else {
            "as usual"
        };
        log::write(format_args!("control: {state}; {parts}"));
    }
}

/// Starts to look for the file.
pub fn start() -> io::Result<()> {
    let path = log::path().with_extension("control");
    let watch = move || {
        let mut last = Wanted::default();
        loop {
            let wanted = read(&path).unwrap_or_default();
            if wanted != last {
                last.clone_from(&wanted);
                *latest() = Some(Latest {
                    wanted,
                    is_new: true,
                });
            }
            thread::sleep(EVERY);
        }
    };
    thread::Builder::new()
        .name("ffxivk-control".into())
        .spawn(watch)?;
    Ok(())
}
