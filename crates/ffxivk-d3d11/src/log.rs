//! Writes to `ffxivk.log`. What goes wrong while drawing would otherwise be there thousands of times a second, so each such
//! message is only written once.

use std::{
    collections::HashSet,
    fmt::Display,
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{LazyLock, Mutex, PoisonError},
    time::Instant,
};

struct Log {
    file: Option<File>,
    start: Instant,
    /// What was written only once.
    seen: HashSet<String>,
}

pub fn path() -> PathBuf {
    std::env::var_os("FFXIVK_LOG").map_or_else(|| "ffxivk.log".into(), PathBuf::from)
}

static LOG: LazyLock<Mutex<Log>> = LazyLock::new(|| {
    Mutex::new(Log {
        file: File::create(path()).ok(),
        start: Instant::now(),
        seen: HashSet::new(),
    })
});

/// More different messages than this are a sign that they have numbers in them that always change.
const MOST_MESSAGES: usize = 2000;

pub fn write(message: impl Display) {
    LOG.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .write(&message.to_string());
}

pub fn once(message: impl Display) {
    let message = message.to_string();
    let mut log = LOG.lock().unwrap_or_else(PoisonError::into_inner);
    if log.seen.len() < MOST_MESSAGES && !log.seen.contains(&message) {
        log.write(&message);
        log.seen.insert(message);
    }
}

impl Log {
    fn write(&mut self, message: &str) {
        let time = self.start.elapsed().as_secs_f32();
        if let Some(file) = &mut self.file {
            // Nobody can do anything about a log that cannot be written.
            _ = writeln!(file, "{time:9.3} {message}");
        }
    }
}
