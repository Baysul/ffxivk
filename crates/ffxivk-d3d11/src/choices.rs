//! What the player chose of everything that can change while the game runs.
//!
//! It is in `ffxivk.settings`, next to the log, with a `name=value` in each line. The launcher writes that file before the game
//! starts, and we write it when the player changes something in our panel. So whoever wrote last is right, and the choices are
//! still there at the next start. Without the file, or for what it does not name, the environment variables count.
//!
//! `ffxivk.control` is stronger while it is there, see [`control`]: whoever measures needs to know what is on.

use crate::{control, log, pacing};
use std::{
    fmt, fs, io,
    path::PathBuf,
    sync::{Mutex, MutexGuard, PoisonError},
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    VK_DELETE, VK_END, VK_F1, VK_F4, VK_F11, VK_F24, VK_HOME, VK_INSERT, VK_NEXT, VK_PAUSE,
    VK_PRIOR, VK_SCROLL,
};

/// How much of the display is there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    Full,
    Small,
    Line,
    Off,
}

/// Where the display is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Corner {
    TopLeft,
    TopRight,
    BottomRight,
    BottomLeft,
}

/// Something with a few values that have names, in the order in which a click goes through them.
trait Named: Copy + PartialEq + 'static {
    const ALL: &'static [(Self, &'static str)];

    fn name(self) -> &'static str {
        let known = Self::ALL.iter().find(|(value, _)| *value == self);
        known.map_or("", |(_, name)| name)
    }

    fn read(name: &str) -> Option<Self> {
        let known = Self::ALL.iter().find(|(_, known)| *known == name);
        known.map(|(value, _)| *value)
    }

    fn next(self) -> Self {
        let at = Self::ALL.iter().position(|(value, _)| *value == self);
        Self::ALL[at.map_or(0, |at| (at + 1) % Self::ALL.len())].0
    }
}

impl Named for Size {
    const ALL: &'static [(Self, &'static str)] = &[
        (Self::Full, "full"),
        (Self::Small, "small"),
        (Self::Line, "line"),
        (Self::Off, "off"),
    ];
}

impl Named for Corner {
    const ALL: &'static [(Self, &'static str)] = &[
        (Self::TopLeft, "top left"),
        (Self::TopRight, "top right"),
        (Self::BottomRight, "bottom right"),
        (Self::BottomLeft, "bottom left"),
    ];
}

impl Named for bool {
    const ALL: &'static [(Self, &'static str)] = &[(true, "on"), (false, "off")];
}

/// How dark it is behind the letters, in percent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Background(pub u8);

impl Named for Background {
    const ALL: &'static [(Self, &'static str)] = &[
        (Self(40), "40%"),
        (Self(60), "60%"),
        (Self(80), "80%"),
        (Self(100), "100%"),
    ];
}

/// The key that opens the panel, with what has to be held with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key {
    /// `VIRTUAL_KEY`
    pub code: u16,
    pub control: bool,
    pub alt: bool,
    pub shift: bool,
}

/// The keys that have a name of their own.
const KEYS: [(u16, &str); 9] = [
    (VK_INSERT.0, "Insert"),
    (VK_DELETE.0, "Delete"),
    (VK_HOME.0, "Home"),
    (VK_END.0, "End"),
    (VK_PRIOR.0, "PageUp"),
    (VK_NEXT.0, "PageDown"),
    (VK_PAUSE.0, "Pause"),
    (VK_SCROLL.0, "ScrollLock"),
    (0xDC, "\\"),
];

impl Key {
    /// KDE keeps Ctrl+F7 to Ctrl+F10 and Ctrl+F12 for itself, so the game never hears of them. ReShade has Shift+F1.
    const USUAL: Self = Self {
        code: VK_F11.0,
        control: true,
        alt: false,
        shift: false,
    };

    /// Whether it can be the one: it has a name, and nobody types with it.
    pub fn can_be(self) -> bool {
        let is_typed = matches!(self.code, 0x30..=0x5A | 0xDC);
        // That one closes the window.
        let is_end = self.alt && self.code == VK_F4.0;
        self.word().is_some() && !is_end && (!is_typed || self.control || self.alt)
    }

    fn word(self) -> Option<String> {
        if (VK_F1.0..=VK_F24.0).contains(&self.code) {
            return Some(format!("F{}", self.code - VK_F1.0 + 1));
        }
        if let Some((_, name)) = KEYS.iter().find(|(code, _)| *code == self.code) {
            return Some((*name).into());
        }
        // Letters and digits are their own codes.
        let letter = u8::try_from(self.code).ok().map(char::from)?;
        (letter.is_ascii_uppercase() || letter.is_ascii_digit()).then(|| letter.into())
    }

    fn read(text: &str) -> Option<Self> {
        let mut key = Self {
            code: 0,
            control: false,
            alt: false,
            shift: false,
        };
        for part in text.split('+') {
            match part {
                "Ctrl" => key.control = true,
                "Alt" => key.alt = true,
                "Shift" => key.shift = true,
                word => {
                    key.code = (1..=0xFF).find(|code| {
                        let known = Self { code: *code, ..key };
                        known.word().as_deref() == Some(word)
                    })?;
                }
            }
        }
        key.can_be().then_some(key)
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (is_held, name) in [
            (self.control, "Ctrl+"),
            (self.alt, "Alt+"),
            (self.shift, "Shift+"),
        ] {
            if is_held {
                f.write_str(name)?;
            }
        }
        f.write_str(&self.word().unwrap_or_default())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Choices {
    pub size: Size,
    pub corner: Corner,
    pub background: Background,
    pub key: Key,
    /// Frames in between.
    pub generation: bool,
    /// Frames are held back until their time.
    pub pacing: bool,
    /// Our versions of parts of the engine.
    pub engine: bool,
    pub reshade: bool,
}

struct Kept {
    now: Choices,
    is_unsaved: bool,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept {
    now: Choices {
        size: Size::Off,
        corner: Corner::TopLeft,
        background: Background(60),
        key: Key::USUAL,
        generation: true,
        pacing: true,
        engine: true,
        reshade: true,
    },
    is_unsaved: false,
});

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

fn path() -> PathBuf {
    log::path().with_extension("settings")
}

pub fn get() -> Choices {
    kept().now
}

/// Changes something because the player wants it, and has the renderer look at it before its next frame. Somebody has to
/// [`save`] it later: this can be the game's main thread.
pub fn change(change: impl FnOnce(&mut Choices)) {
    let mut kept = kept();
    let before = kept.now;
    change(&mut kept.now);
    let is_new = kept.now != before;
    kept.is_unsaved |= is_new;
    let now = kept.now;
    drop(kept);
    let of_frames = |choices: Choices| (choices.generation, choices.pacing, choices.engine);
    if of_frames(now) != of_frames(before) {
        control::choose_again();
    }
}

impl Choices {
    pub fn next_size(&mut self) {
        self.size = self.size.next();
    }

    pub fn next_corner(&mut self) {
        self.corner = self.corner.next();
    }

    pub fn next_background(&mut self) {
        self.background = self.background.next();
    }

    pub fn size_name(self) -> &'static str {
        self.size.name()
    }

    pub fn corner_name(self) -> &'static str {
        self.corner.name()
    }

    pub fn background_name(self) -> &'static str {
        self.background.name()
    }

    /// Takes over a line of the file. What makes no sense stays as it was.
    fn read(&mut self, line: &str) {
        fn put<T: Named>(place: &mut T, value: &str) {
            if let Some(value) = T::read(value) {
                *place = value;
            }
        }
        let Some((name, value)) = line.trim().split_once('=') else {
            return;
        };
        match name {
            "display" => put(&mut self.size, value),
            "corner" => put(&mut self.corner, value),
            "background" => put(&mut self.background, value),
            "key" => self.key = Key::read(value).unwrap_or(self.key),
            "generation" => put(&mut self.generation, value),
            "pacing" => put(&mut self.pacing, value),
            "engine" => put(&mut self.engine, value),
            "reshade" => put(&mut self.reshade, value),
            _ => {}
        }
    }

    fn text(self) -> String {
        [
            ("display", self.size.name()),
            ("corner", self.corner.name()),
            ("background", self.background.name()),
            ("key", &self.key.to_string()),
            ("generation", self.generation.name()),
            ("pacing", self.pacing.name()),
            ("engine", self.engine.name()),
            ("reshade", self.reshade.name()),
        ]
        .map(|(name, value)| format!("{name}={value}\n"))
        .concat()
    }
}

/// Finds out what the player chose before. `FFXIVK_OVERLAY` is one of the names of [`Size`].
pub fn load() {
    let mut kept = kept();
    kept.now.pacing = pacing::is_wanted();
    if let Ok(size) = std::env::var("FFXIVK_OVERLAY") {
        kept.now.read(&format!("display={size}"));
    }
    if let Ok(text) = fs::read_to_string(path()) {
        for line in text.lines() {
            kept.now.read(line);
        }
    }
}

/// Writes down what is new.
pub fn save() {
    let mut kept = kept();
    if !std::mem::take(&mut kept.is_unsaved) {
        return;
    }
    let text = kept.now.text();
    drop(kept);
    let written = || -> io::Result<()> {
        // Whoever reads it finds the old one or the new one.
        let new = path().with_extension("settings.new");
        fs::write(&new, text)?;
        fs::rename(new, path())
    };
    if let Err(error) = written() {
        log::once(format_args!("the settings are not saved: {error}"));
    }
}
