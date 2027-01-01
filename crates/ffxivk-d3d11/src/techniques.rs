//! The antialiasing techniques that there are: our own, and those in the folder `antialiasing` next to the log.
//!
//! Each file `<name>.aa` there is a technique, see [`ffxivk_upscale::technique`]. A thread looks at the folder all the time. So a technique
//! that is new, changed or gone counts from one of the next frames on, without a new start of the game. One with the name of our own takes
//! its place. If something is wrong with a file, the log says what, and the technique stays as it was before.

use crate::{
    choices::{self, Upscaler},
    dlss,
    live::live,
    log,
    overlay::{input, numbers},
};
use ash::vk;
use ffxivk_backend::Result;
use ffxivk_upscale::technique::{self, BUILT_IN, Limits, MOST_BYTES, Package, Technique};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    fs,
    io::{self, Read as _},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, SystemTime},
};

/// The name of our own.
pub const OURS: &str = "ffxivk";
const ENDING: &str = "aa";
const EVERY: Duration = Duration::from_millis(500);

#[derive(Clone)]
pub struct Known {
    pub name: &'static str,
    /// What the player sees.
    pub label: &'static str,
    /// Another number for each one that was ever loaded.
    pub version: u64,
    pub technique: Arc<Technique>,
}

struct All {
    known: Vec<Known>,
    count: u64,
}

static ALL: Mutex<All> = Mutex::new(All {
    known: Vec::new(),
    count: 0,
});
/// The one that the player chose came or went.
static IS_ANOTHER: AtomicBool = AtomicBool::new(false);

fn all() -> MutexGuard<'static, All> {
    ALL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The same text, but it stays. There are only as many as there are different names.
pub fn lasting(text: &str) -> &'static str {
    static TEXTS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut texts = TEXTS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(known) = texts.iter().find(|known| **known == text) {
        return known;
    }
    let new: &'static str = Box::leak(text.into());
    texts.push(new);
    new
}

/// Whether a technique can have this name, which is that of its file and in the settings.
pub fn is_name(name: &str) -> bool {
    let is_part = |byte: u8| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'-');
    (1..=32).contains(&name.len()) && name.bytes().all(is_part)
}

/// In the order in which the player goes through them: our own first.
pub fn names() -> Vec<&'static str> {
    all().known.iter().map(|known| known.name).collect()
}

pub fn find(name: &str) -> Option<Known> {
    let all = all();
    all.known.iter().find(|known| known.name == name).cloned()
}

/// `id` is only for the log.
fn put(name: &str, id: &str, technique: Technique) {
    let label = lasting(&technique.label);
    let mut all = all();
    all.count += 1;
    let version = all.count;
    let new = Known {
        name: lasting(name),
        label,
        version,
        technique: Arc::new(technique),
    };
    let known = all.known.iter_mut().find(|known| known.name == name);
    // Whoever draws with the old one still has it.
    let old = known.map(|known| std::mem::replace(known, new.clone()));
    if old.is_none() {
        all.known.push(new);
        all.known
            .sort_by_key(|known| (known.name != OURS, known.name));
    }
    drop(all);
    log::write(format_args!(
        "antialiasing {name} ({id}): \"{label}\" is there, version {version}"
    ));
    if old.is_none() {
        tell(name);
    }
    numbers::wake();
}

fn remove(name: &str) {
    let mut all = all();
    let at = all.known.iter().position(|known| known.name == name);
    let old = at.map(|at| all.known.remove(at));
    drop(all);
    log::write(format_args!("antialiasing {name} is gone"));
    if old.is_some() {
        tell(name);
    }
    numbers::wake();
}

/// If this is the one that the player chose, the game may have to draw at another size. Only its main thread can see to that.
fn tell(name: &str) {
    if matches!(choices::get().upscaler, Upscaler::Own(chosen) if chosen == name) {
        IS_ANOTHER.store(true, Ordering::Relaxed);
        input::wake();
    }
}

/// Has the game ask for its size again if that is needed. Only for the game's main thread.
pub fn look() {
    if IS_ANOTHER.load(Ordering::Relaxed) && IS_ANOTHER.swap(false, Ordering::Relaxed) {
        dlss::ask_again();
    }
}

fn load(file: &[u8]) -> Result<Technique> {
    let gpu = live().device.gpu;
    let package = Package::read(file)?;
    let most = gpu.compute_limits();
    let limits = Limits {
        capabilities: &most.capabilities,
        written_images: most.written_images,
        group: most.group,
        threads: most.threads,
        shared: most.shared,
        small_groups: if gpu.has_small_groups() {
            most.subgroups
        } else {
            0
        },
    };
    // SAFETY: the device stays until the process ends, and `start` made sure that it has what our shaders use.
    unsafe { Technique::new(gpu.device(), &package, limits) }
}

/// Loads our own, and starts to look for others.
pub fn start() -> Result<()> {
    let gpu = live().device.gpu;
    // What the game's depth and motion are.
    let smooth = vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR;
    let can_read = [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::R16G16_SFLOAT,
    ]
    .iter()
    .all(|format| gpu.supports(*format, smooth));
    if !can_read || !gpu.has_small_numbers() || !gpu.has_free_images() || !gpu.has_group_sums() {
        return Err("the GPU does not have all that it needs".into());
    }
    put(OURS, BUILT_IN_ID, load(BUILT_IN)?);
    let folder = log::path().with_file_name("antialiasing");
    thread::Builder::new()
        .name("antialiasing".into())
        .spawn(move || watch(&folder))?;
    Ok(())
}

/// In the place of the id of a file.
const BUILT_IN_ID: &str = "built in";

/// Where a file is, and when and how large it was written.
type File = (PathBuf, Option<SystemTime>, u64);
type Files = BTreeMap<String, File>;

/// `last` is what was there the last time.
fn list(folder: &Path, last: &Files) -> io::Result<Files> {
    let mut files = Files::new();
    let entries = match fs::read_dir(folder) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(files),
        entries => entries?,
    };
    for entry in entries {
        let path = entry?.path();
        if path.extension() != Some(OsStr::new(ENDING)) {
            continue;
        }
        let name = path.file_stem().and_then(OsStr::to_str).unwrap_or_default();
        if !is_name(name) {
            log::once(format_args!(
                "antialiasing {name:?} has a name that cannot be"
            ));
            continue;
        }
        let file = match fs::metadata(&path) {
            Ok(about) => Some((path.clone(), about.modified().ok(), about.len())),
            // It went away in between, or is a link to nothing.
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            // It is there, and the next time knows more.
            Err(_) => last.get(name).cloned(),
        };
        files.extend(file.map(|file| (name.into(), file)));
    }
    Ok(files)
}

fn watch(folder: &Path) {
    let mut last = Files::new();
    // Which of them could not be read.
    let mut late = BTreeSet::new();
    loop {
        // If this fails just now, the next time knows.
        if let Ok(files) = list(folder, &last) {
            for name in last.keys().filter(|name| !files.contains_key(*name)) {
                late.remove(name);
                if name == OURS {
                    take(OURS, BUILT_IN_ID, BUILT_IN);
                } else {
                    remove(name);
                }
            }
            for (name, file) in &files {
                if last.get(name) == Some(file) && !late.contains(name) {
                    continue;
                }
                match read(&file.0) {
                    Ok(file) => {
                        late.remove(name);
                        take(name, technique::id(&file).unwrap_or("no id"), &file);
                    }
                    Err(error) => {
                        log::once(format_args!("antialiasing {name} cannot be read: {error}"));
                        late.insert(name.clone());
                    }
                }
            }
            last = files;
        }
        thread::sleep(EVERY);
    }
}

/// Makes a technique of this file, if it makes sense.
fn take(name: &str, id: &str, file: &[u8]) {
    match load(file) {
        Ok(technique) => put(name, id, technique),
        Err(error) => log::write(format_args!(
            "antialiasing {name} ({id}) is not taken: {error}"
        )),
    }
}

/// What is in a file, or a little more than there can be in one that makes sense.
fn read(path: &Path) -> io::Result<Vec<u8>> {
    let mut file = Vec::new();
    let most = MOST_BYTES as u64 + 1;
    fs::File::open(path)?.take(most).read_to_end(&mut file)?;
    Ok(file)
}
