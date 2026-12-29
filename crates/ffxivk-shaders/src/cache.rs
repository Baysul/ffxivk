//! On-disk cache for translated SPIR-V shaders.
//!
//! All entries live in one append-only file, compressed with LZ4 and keyed by the BLAKE3 hash of the descriptor set and DXBC
//! bytes. The file header carries the compiler binary's fingerprint so any compiler or binding change starts a fresh cache.
//! Only a small offset index stays in memory.

use crate::{Compiler, Result};
use bytemuck::allocation::pod_collect_to_vec;
use rustc_hash::FxHashMap;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::{Mutex, PoisonError, RwLock},
};

const MAGIC: [u8; 8] = *b"FFXIVKSC";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 48;
const ENTRY_HEADER_LEN: usize = 48;
/// Guard against corrupted lengths on disk.
const MAX_SHADER_BYTES: u32 = 16 << 20;
const SPIRV_MAGIC: u32 = 0x0723_0203;

#[derive(Clone, Copy)]
struct Entry {
    offset: u64,
    raw_bytes: u32,
    packed_bytes: u32,
    tag: [u8; 8],
}

struct FileState {
    file: File,
    /// Verified file length through the last valid entry known to this process.
    known_len: u64,
}

enum ReadOutcome {
    Hit(Vec<u32>),
    Corrupt,
    IoError,
}

pub struct DiskCache<C> {
    inner: C,
    header: [u8; HEADER_LEN],
    file: Mutex<FileState>,
    index: RwLock<FxHashMap<[u8; 32], Entry>>,
}

impl<C> DiskCache<C> {
    /// Opens or initializes the cache file at `path`. Returns the compiler back on I/O errors so callers can fall back to
    /// uncached compilation.
    pub fn open(
        inner: C,
        fingerprint: [u8; 32],
        path: &Path,
    ) -> std::result::Result<Self, (C, io::Error)> {
        let header = make_header(fingerprint);
        match open_file(header, path) {
            Ok((file, known_len, index)) => Ok(Self {
                inner,
                header,
                file: Mutex::new(FileState { file, known_len }),
                index: RwLock::new(index),
            }),
            Err(error) => Err((inner, error)),
        }
    }

    /// How many shaders are currently indexed in the cache.
    pub fn cached_count(&self) -> usize {
        self.index
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    fn read_cached(&self, key: &[u8; 32], entry: Entry) -> ReadOutcome {
        let mut packed = vec![0u8; entry.packed_bytes as usize];
        let read = {
            let mut state = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            // Shared OS lock coordinates with mandatory Windows/Wine `LockFileEx` exclusive locks during peer appends/resets.
            if state.file.lock_shared().is_err() {
                return ReadOutcome::IoError;
            }
            let result = (|| -> io::Result<()> {
                state.file.seek(SeekFrom::Start(entry.offset))?;
                state.file.read_exact(&mut packed)
            })();
            _ = state.file.unlock();
            result
        };
        if let Err(error) = read {
            return if error.kind() == io::ErrorKind::UnexpectedEof {
                ReadOutcome::Corrupt
            } else {
                ReadOutcome::IoError
            };
        }
        if entry_tag(key, entry.raw_bytes, entry.packed_bytes, &packed) != entry.tag {
            return ReadOutcome::Corrupt;
        }
        let Ok(raw) = lz4_flex::block::decompress(&packed, entry.raw_bytes as usize) else {
            return ReadOutcome::Corrupt;
        };
        if raw.len() != entry.raw_bytes as usize || !raw.len().is_multiple_of(4) {
            return ReadOutcome::Corrupt;
        }
        let spirv: Vec<u32> = pod_collect_to_vec(&raw);
        if spirv.first() != Some(&SPIRV_MAGIC) {
            return ReadOutcome::Corrupt;
        }
        ReadOutcome::Hit(spirv)
    }

    fn store(&self, key: [u8; 32], spirv: &[u32]) {
        let raw: &[u8] = bytemuck::cast_slice(spirv);
        let Ok(raw_bytes) = u32::try_from(raw.len()) else {
            return;
        };
        if !(20..=MAX_SHADER_BYTES).contains(&raw_bytes) {
            return;
        }
        let packed = lz4_flex::block::compress(raw);
        let Ok(packed_bytes) = u32::try_from(packed.len()) else {
            return;
        };
        if !(1..=MAX_SHADER_BYTES).contains(&packed_bytes) {
            return;
        }
        let tag = entry_tag(&key, raw_bytes, packed_bytes, &packed);
        let mut record = Vec::with_capacity(ENTRY_HEADER_LEN + packed.len());
        record.extend_from_slice(&key);
        record.extend_from_slice(&raw_bytes.to_le_bytes());
        record.extend_from_slice(&packed_bytes.to_le_bytes());
        record.extend_from_slice(&tag);
        record.extend_from_slice(&packed);

        let mut state = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        if self
            .index
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&key)
        {
            return;
        }
        if state.file.lock().is_err() {
            return;
        }
        let written = (|| -> io::Result<Option<u64>> {
            let mut current = [0u8; HEADER_LEN];
            state.file.seek(SeekFrom::Start(0))?;
            state.file.read_exact(&mut current)?;
            if current != self.header {
                return Err(io::Error::other("cache file belongs to another compiler"));
            }
            let file_len = state.file.metadata()?.len();
            if file_len < HEADER_LEN as u64 {
                return Err(io::Error::other("cache file header missing"));
            }
            // Resync if another process appended entries, reset the file, or crashed leaving a torn tail.
            if file_len != state.known_len {
                let known = state.known_len;
                if file_len > known {
                    let mut peer = FxHashMap::default();
                    let valid_len = scan_tail(&mut state.file, known, file_len, &mut peer)?;
                    self.index
                        .write()
                        .unwrap_or_else(PoisonError::into_inner)
                        .extend(peer);
                    state.known_len = valid_len;
                } else {
                    let mut fresh = FxHashMap::default();
                    let valid_len =
                        scan_tail(&mut state.file, HEADER_LEN as u64, file_len, &mut fresh)?;
                    *self.index.write().unwrap_or_else(PoisonError::into_inner) = fresh;
                    state.known_len = valid_len;
                }
                if self
                    .index
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .contains_key(&key)
                {
                    return Ok(None);
                }
            }
            let start = state.known_len;
            state.file.seek(SeekFrom::Start(start))?;
            if let Err(error) = state.file.write_all(&record) {
                // Roll back a partial write so later appends stay aligned.
                _ = state.file.set_len(start);
                return Err(error);
            }
            state.known_len = start + record.len() as u64;
            Ok(Some(start + ENTRY_HEADER_LEN as u64))
        })();
        _ = state.file.unlock();
        if let Ok(Some(offset)) = written {
            self.index
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(
                    key,
                    Entry {
                        offset,
                        raw_bytes,
                        packed_bytes,
                        tag,
                    },
                );
        }
    }
}

impl<C: Compiler> Compiler for DiskCache<C> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn compile(&self, dxbc: &[u8], set: u32) -> Result<Vec<u32>> {
        let key = shader_key(dxbc, set);
        let entry = self
            .index
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .copied();
        if let Some(entry) = entry {
            match self.read_cached(&key, entry) {
                ReadOutcome::Hit(spirv) => return Ok(spirv),
                ReadOutcome::IoError => return self.inner.compile(dxbc, set),
                ReadOutcome::Corrupt => {
                    // Drop the unreadable index entry so a fresh compilation can replace it.
                    let mut index = self.index.write().unwrap_or_else(PoisonError::into_inner);
                    if index
                        .get(&key)
                        .is_some_and(|now| now.offset == entry.offset)
                    {
                        index.remove(&key);
                    }
                }
            }
        }
        let spirv = self.inner.compile(dxbc, set)?;
        self.store(key, &spirv);
        Ok(spirv)
    }
}

fn shader_key(dxbc: &[u8], set: u32) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&set.to_le_bytes());
    hasher.update(dxbc);
    *hasher.finalize().as_bytes()
}

fn entry_tag(key: &[u8; 32], raw_bytes: u32, packed_bytes: u32, packed: &[u8]) -> [u8; 8] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(key);
    hasher.update(&raw_bytes.to_le_bytes());
    hasher.update(&packed_bytes.to_le_bytes());
    hasher.update(packed);
    let digest = hasher.finalize();
    let mut tag = [0u8; 8];
    tag.copy_from_slice(&digest.as_bytes()[..8]);
    tag
}

fn make_header(fingerprint: [u8; 32]) -> [u8; HEADER_LEN] {
    let mut header = [0u8; HEADER_LEN];
    header[..8].copy_from_slice(&MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header[16..48].copy_from_slice(&fingerprint);
    header
}

fn open_file(
    expected: [u8; HEADER_LEN],
    path: &Path,
) -> io::Result<(File, u64, FxHashMap<[u8; 32], Entry>)> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    file.lock()?;
    let scanned = scan_or_reset(&mut file, expected);
    _ = file.unlock();
    let (index, known_len) = scanned?;
    Ok((file, known_len, index))
}

fn scan_or_reset(
    file: &mut File,
    expected: [u8; HEADER_LEN],
) -> io::Result<(FxHashMap<[u8; 32], Entry>, u64)> {
    let len = file.metadata()?.len();
    let mut header = [0u8; HEADER_LEN];
    let matches = if len >= HEADER_LEN as u64 {
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut header)?;
        header == expected
    } else {
        false
    };
    if !matches {
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&expected)?;
        return Ok((FxHashMap::default(), HEADER_LEN as u64));
    }
    let mut index = FxHashMap::default();
    let valid_len = scan_tail(file, HEADER_LEN as u64, len, &mut index)?;
    Ok((index, valid_len))
}

/// Scans records from `start` through `len`, verifies the final record's payload hash (restoring any earlier entry on a
/// torn duplicate), trims any trailing partial record, and returns the verified file length.
fn scan_tail(
    file: &mut File,
    start: u64,
    len: u64,
    index: &mut FxHashMap<[u8; 32], Entry>,
) -> io::Result<u64> {
    let mut pos = start;
    let mut last: Option<(u64, [u8; 32], Entry, Option<Entry>)> = None;
    let mut raw_header = [0u8; ENTRY_HEADER_LEN];
    while len.saturating_sub(pos) >= ENTRY_HEADER_LEN as u64 {
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut raw_header)?;
        let mut key = [0u8; 32];
        key.copy_from_slice(&raw_header[..32]);
        let raw_bytes = u32::from_le_bytes(raw_header[32..36].try_into().unwrap());
        let packed_bytes = u32::from_le_bytes(raw_header[36..40].try_into().unwrap());
        let mut tag = [0u8; 8];
        tag.copy_from_slice(&raw_header[40..48]);
        let data_offset = pos + ENTRY_HEADER_LEN as u64;
        let Some(next) = data_offset.checked_add(u64::from(packed_bytes)) else {
            break;
        };
        let valid = (20..=MAX_SHADER_BYTES).contains(&raw_bytes)
            && raw_bytes.is_multiple_of(4)
            && (1..=MAX_SHADER_BYTES).contains(&packed_bytes)
            && next <= len;
        if !valid {
            break;
        }
        let entry = Entry {
            offset: data_offset,
            raw_bytes,
            packed_bytes,
            tag,
        };
        let prev = index.insert(key, entry);
        last = Some((pos, key, entry, prev));
        pos = next;
    }

    // Verify the final entry's payload hash so a torn write at the tail is trimmed cleanly.
    if let Some((entry_start, key, entry, prev)) = last {
        let mut packed = vec![0u8; entry.packed_bytes as usize];
        let ok = file.seek(SeekFrom::Start(entry.offset)).is_ok()
            && file.read_exact(&mut packed).is_ok()
            && entry_tag(&key, entry.raw_bytes, entry.packed_bytes, &packed) == entry.tag;
        if !ok {
            if let Some(previous) = prev {
                index.insert(key, previous);
            } else {
                index.remove(&key);
            }
            pos = entry_start;
        }
    }
    if pos < len {
        file.set_len(pos)?;
    }
    Ok(pos)
}
