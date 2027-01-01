//! What the player chose of everything that can change while the game runs.
//!
//! It is in `ffxivk.settings`, next to the log, with a `name=value` in each line. The launcher writes that file before the game
//! starts, and we write it when the player changes something in our panel. Both only replace the lines that they change, because the
//! launcher can stay open while the game runs. So for each line whoever wrote last is right, and the choices are still there at
//! the next start. Without the file, or for what it does not name, the environment variables count.
//!
//! `ffxivk.control` is stronger while it is there, see [`control`]: whoever measures needs to know what is on.

use crate::{control, dlss, log, overlay::numbers, pacing, techniques};
use std::{
    fmt, fs, io,
    path::PathBuf,
    sync::{Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::Duration,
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

/// Which way to go through the values of something.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    Back,
    On,
}

/// Something with a few values that have names, in the order in which a click goes through them.
pub trait Named: Copy + PartialEq + 'static {
    const ALL: &'static [(Self, &'static str)];

    fn name(self) -> &'static str {
        let known = Self::ALL.iter().find(|(value, _)| *value == self);
        known.map_or("", |(_, name)| name)
    }

    fn read(name: &str) -> Option<Self> {
        let known = Self::ALL.iter().find(|(_, known)| *known == name);
        known.map(|(value, _)| *value)
    }

    /// The one before or after it. The first and the last one are next to each other.
    fn turned(self, turn: Turn) -> Self {
        let count = Self::ALL.len();
        let by = match turn {
            Turn::On => 1,
            Turn::Back => count - 1,
        };
        let at = Self::ALL.iter().position(|(value, _)| *value == self);
        Self::ALL[at.map_or(0, |at| (at + by) % count)].0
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

/// What makes the picture of a frame out of the scene as the game draws it, in the place of DLSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upscaler {
    Fsr4,
    Fsr3,
    /// An antialiasing technique with this name, without any upscaling. It does not have to be there, see [`techniques`].
    Own(&'static str),
}

impl Upscaler {
    /// Before the names of techniques other than our own, which cannot be mistaken for something else then.
    const OTHER: &'static str = "aa:";

    pub fn label(self) -> &'static str {
        match self {
            Self::Fsr4 => "FSR 4",
            Self::Fsr3 => "FSR 3.1",
            Self::Own(name) => techniques::find(name).map_or(name, |known| known.label),
        }
    }

    /// All that there can be now, in the order in which a click goes through them.
    pub fn all() -> impl Iterator<Item = Self> {
        let ours = techniques::names().into_iter().map(Self::Own);
        [Self::Fsr4, Self::Fsr3].into_iter().chain(ours)
    }

    pub fn is_own(self) -> bool {
        matches!(self, Self::Own(_))
    }

    /// As the settings call it.
    fn name(self) -> String {
        match self {
            Self::Fsr4 => "fsr4".into(),
            Self::Fsr3 => "fsr3".into(),
            Self::Own(techniques::OURS) => techniques::OURS.into(),
            Self::Own(name) => format!("{}{name}", Self::OTHER),
        }
    }

    fn read(text: &str) -> Option<Self> {
        let other = text.strip_prefix(Self::OTHER);
        match text {
            "fsr4" => Some(Self::Fsr4),
            "fsr3" => Some(Self::Fsr3),
            techniques::OURS => Some(Self::Own(techniques::OURS)),
            // Its file can still come.
            _ => other
                .filter(|name| techniques::is_name(name))
                .map(|name| Self::Own(techniques::lasting(name))),
        }
    }
}

/// How large the scene is drawn before FSR makes it as large as the window. FSR 4 has another network for each of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// The game decides, and changes it while it runs if its dynamic resolution is on.
    Auto,
    Native,
    Quality,
    Balanced,
    Performance,
    Ultra,
}

impl Named for Preset {
    const ALL: &'static [(Self, &'static str)] = &[
        (Self::Auto, "auto"),
        (Self::Native, "native"),
        (Self::Quality, "quality"),
        (Self::Balanced, "balanced"),
        (Self::Performance, "performance"),
        (Self::Ultra, "ultra"),
    ];
}

impl Preset {
    /// AMD's names for them, as far as there is room.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "game decides",
            Self::Native => "native AA",
            Self::Quality => "quality",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Ultra => "ultra perf.",
        }
    }

    /// By how much each side of the window is longer than what is drawn. These are AMD's, too.
    pub const fn ratio(self) -> Option<f32> {
        match self {
            Self::Auto => None,
            Self::Native => Some(1.0),
            Self::Quality => Some(1.5),
            Self::Balanced => Some(1.7),
            Self::Performance => Some(2.0),
            Self::Ultra => Some(3.0),
        }
    }
}

/// What makes frames in between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generator {
    Amd,
    Apex,
}

impl Named for Generator {
    const ALL: &'static [(Self, &'static str)] = &[(Self::Amd, "amd"), (Self::Apex, "apex")];
}

impl Generator {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Amd => "AMD",
            Self::Apex => "Apex",
        }
    }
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
    pub upscaler: Upscaler,
    pub preset: Preset,
    /// Frames in between, and what makes them.
    pub generation: bool,
    pub generator: Generator,
    /// The driver holds the game back so that it does not begin with a frame too early (AMD's Anti-Lag 2).
    pub anti_lag: bool,
    /// Frames are held back until their time.
    pub pacing: bool,
    /// Our versions of parts of the engine.
    pub engine: bool,
    pub reshade: bool,
}

#[derive(Clone, Copy)]
struct Kept {
    now: Choices,
    /// Those that we read, or wrote down last.
    saved: Choices,
}

const USUAL: Choices = Choices {
    size: Size::Off,
    corner: Corner::TopLeft,
    background: Background(60),
    key: Key::USUAL,
    upscaler: Upscaler::Fsr4,
    preset: Preset::Auto,
    generation: true,
    generator: Generator::Amd,
    anti_lag: false,
    pacing: true,
    engine: true,
    reshade: true,
};

static KEPT: Mutex<Kept> = Mutex::new(Kept {
    now: USUAL,
    saved: USUAL,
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

/// Changes something because the player wants it, and has the renderer look at it before its next frame. Another thread [`save`]s it
/// right away: this is the game's main thread.
pub fn change(change: impl FnOnce(&mut Choices)) {
    let mut kept = kept();
    let before = kept.now;
    change(&mut kept.now);
    let now = kept.now;
    drop(kept);
    if now != before {
        numbers::wake();
    }
    let of_frames = |choices: Choices| {
        (
            choices.generation,
            choices.generator,
            choices.pacing,
            choices.engine,
        )
    };
    if of_frames(now) != of_frames(before) {
        control::choose_again();
    }
    let of_size = |choices: Choices| (choices.upscaler, choices.preset);
    if of_size(now) != of_size(before) {
        dlss::ask_again();
    }
}

impl Choices {
    pub fn turn_size(&mut self, turn: Turn) {
        self.size = self.size.turned(turn);
    }

    pub fn turn_corner(&mut self, turn: Turn) {
        self.corner = self.corner.turned(turn);
    }

    pub fn turn_background(&mut self, turn: Turn) {
        self.background = self.background.turned(turn);
    }

    pub fn turn_preset(&mut self, turn: Turn) {
        self.preset = self.preset.turned(turn);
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
            "upscaler" => self.upscaler = Upscaler::read(value).unwrap_or(self.upscaler),
            "preset" => put(&mut self.preset, value),
            "generation" => put(&mut self.generation, value),
            "generator" => put(&mut self.generator, value),
            "antilag" => put(&mut self.anti_lag, value),
            "pacing" => put(&mut self.pacing, value),
            "engine" => put(&mut self.engine, value),
            "reshade" => put(&mut self.reshade, value),
            _ => {}
        }
    }

    /// The names and values of all lines of the file.
    fn lines(self) -> [(&'static str, String); 12] {
        [
            ("display", self.size.name().into()),
            ("corner", self.corner.name().into()),
            ("background", self.background.name().into()),
            ("key", self.key.to_string()),
            ("upscaler", self.upscaler.name()),
            ("preset", self.preset.name().into()),
            ("generation", self.generation.name().into()),
            ("generator", self.generator.name().into()),
            ("antilag", self.anti_lag.name().into()),
            ("pacing", self.pacing.name().into()),
            ("engine", self.engine.name().into()),
            ("reshade", self.reshade.name().into()),
        ]
    }

    /// Replaces the lines of a file in which these are different from `before`, or adds them.
    fn written_into(self, file: &str, before: Self) -> String {
        let lines = self.lines().into_iter().zip(before.lines());
        let new: Vec<_> = lines
            .filter_map(|(now, before)| (now != before).then_some(now))
            .collect();
        let is_old = |line: &&str| {
            let name = line.trim().split_once('=').map(|(name, _)| name);
            !new.iter().any(|(new, _)| name == Some(*new))
        };
        let mut text = String::new();
        for line in file.lines().filter(is_old) {
            text.extend([line, "\n"]);
        }
        for (name, value) in &new {
            text.extend([*name, "=", value, "\n"]);
        }
        text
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
    kept.saved = kept.now;
}

/// Whoever saves has this until the file is there.
static SAVING: Mutex<()> = Mutex::new(());

/// Writes down what is new. When this returns, everything that was new before is in the file, also if another thread was at it.
pub fn save() {
    let _saving = SAVING.lock().unwrap_or_else(PoisonError::into_inner);
    // Nobody waits for the disk to know what the player chose.
    let Kept { now, saved } = *kept();
    if now == saved {
        return;
    }
    let written = || -> io::Result<()> {
        let old = match fs::read_to_string(path()) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
            text => text?,
        };
        // Whoever reads it finds the old one or the new one.
        let new = path().with_extension("settings.new");
        fs::write(&new, now.written_into(&old, saved))?;
        fs::rename(new, path())
    };
    match written() {
        Ok(()) => kept().saved = now,
        // The next time tries again.
        Err(error) => log::once(format_args!("the settings are not saved: {error}")),
    }
}

/// The same before the process ends, but never waits for long: after a crash, a thread can have been stopped while it was at it.
pub fn save_at_the_end() {
    const LONGEST: Duration = Duration::from_millis(500);
    // Whoever is at it can be writing down what the player has taken back since.
    let is_idle = SAVING.try_lock().is_ok();
    if is_idle && KEPT.try_lock().is_ok_and(|kept| kept.now == kept.saved) {
        return;
    }
    let (done, is_done) = mpsc::channel();
    let started = thread::Builder::new().spawn(move || {
        save();
        _ = done.send(());
    });
    if started.is_ok() {
        _ = is_done.recv_timeout(LONGEST);
    }
}
