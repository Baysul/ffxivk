//! Puts the recorded memory of the game where it was, so that the backend can read it as it does in the game.

use super::Result;
use ffxivk_frame::recording::Recording;
use std::{collections::BTreeMap, io, ptr};

const PAGE: u64 = 4096;

/// The mapped pages, by their first address, with the size of each run.
pub struct GameMemory(BTreeMap<u64, usize>);

impl GameMemory {
    /// Fails if this process has something there already.
    pub fn map(recording: &Recording) -> Result<Self> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (address, bytes) in recording.regions() {
            let start = address / PAGE * PAGE;
            let end = (address + bytes.len() as u64).next_multiple_of(PAGE);
            match runs.last_mut() {
                Some((_, last)) if start <= *last => *last = end.max(*last),
                _ => runs.push((start, end)),
            }
        }
        let mut mapped = Self(BTreeMap::new());
        for (start, end) in runs {
            let size = (end - start) as usize;
            // SAFETY: the flag makes it fail instead of replacing anything.
            let at = unsafe {
                libc::mmap(
                    ptr::with_exposed_provenance_mut(start as usize),
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if at == libc::MAP_FAILED {
                let error = io::Error::last_os_error();
                return Err(format!("the game's memory at {start:#x}: {error}").into());
            }
            mapped.0.insert(start, size);
        }
        for (address, bytes) in recording.regions() {
            // SAFETY: every region is in one of the runs, which are new and writable.
            unsafe {
                ptr::with_exposed_provenance_mut::<u8>(address as usize)
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
        }
        Ok(mapped)
    }
}

impl Drop for GameMemory {
    fn drop(&mut self) {
        for (start, size) in &self.0 {
            // SAFETY: this mapped it, and nobody holds on to what is there.
            unsafe { libc::munmap(ptr::with_exposed_provenance_mut(*start as usize), *size) };
        }
    }
}
