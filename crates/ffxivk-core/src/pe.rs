//! Minimal PE32+ reader: enough to find sections and translate addresses.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeError {
    Truncated,
    NotPe32Plus,
    MissingSection(&'static str),
}

impl fmt::Display for PeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("image is truncated"),
            Self::NotPe32Plus => f.write_str("not a PE32+ image"),
            Self::MissingSection(name) => write!(f, "section {name} is missing"),
        }
    }
}

impl std::error::Error for PeError {}

/// The `.text` section of an image, wherever its bytes live.
#[derive(Clone, Copy)]
pub struct Text<'a> {
    pub bytes: &'a [u8],
    pub rva: u32,
    pub image_base: u64,
    pub image_size: usize,
}

fn array<const N: usize>(data: &[u8], at: usize) -> Result<[u8; N], PeError> {
    data.get(at..)
        .and_then(|rest| rest.first_chunk::<N>())
        .copied()
        .ok_or(PeError::Truncated)
}

fn u16_at(data: &[u8], at: usize) -> Result<usize, PeError> {
    Ok(u16::from_le_bytes(array(data, at)?).into())
}

fn u32_at(data: &[u8], at: usize) -> Result<u32, PeError> {
    Ok(u32::from_le_bytes(array(data, at)?))
}

/// The headers of an image fit into its first page.
const HEADERS: usize = 0x1000;

/// The `.text` section of a loaded module, as it was at one moment. The module's own can change at any time.
pub struct Snapshot {
    bytes: Vec<u8>,
    rva: u32,
    image_base: u64,
    image_size: usize,
}

impl Snapshot {
    /// # Safety
    /// `base` is where a module of this process starts, which stays loaded.
    pub unsafe fn of_module(base: *const u8) -> Result<Self, PeError> {
        // SAFETY: the caller guarantees the module, and every module has a whole page of headers, which stay as they are.
        let headers = unsafe { std::slice::from_raw_parts(base, HEADERS) };
        let section = Section::find(headers)?;
        let start = base.wrapping_add(section.rva as usize);
        Ok(Self {
            // SAFETY: the section is a part of the module.
            bytes: unsafe { read_changing(start, section.virtual_size) },
            rva: section.rva,
            image_base: base.addr() as u64,
            image_size: section.image_size,
        })
    }

    pub fn text(&self) -> Text<'_> {
        Text {
            bytes: &self.bytes,
            rva: self.rva,
            image_base: self.image_base,
            image_size: self.image_size,
        }
    }
}

/// Copies memory that others can write to at the same time.
///
/// # Safety
/// There are that many bytes.
pub unsafe fn read_changing(from: *const u8, length: usize) -> Vec<u8> {
    const WORD: usize = size_of::<u64>();
    // Whole words where that is possible, because the code of a game is large.
    let words = if from.cast::<u64>().is_aligned() {
        length / WORD
    } else {
        0
    };
    let mut bytes = Vec::with_capacity(length);
    // SAFETY: the caller guarantees the bytes, and the words are aligned.
    unsafe {
        for index in 0..words {
            let word = from.cast::<u64>().add(index).read_volatile();
            bytes.extend_from_slice(&word.to_ne_bytes());
        }
        bytes.extend((words * WORD..length).map(|at| from.add(at).read_volatile()));
    }
    bytes
}

/// Where the header of `.text` says that it is.
struct Section {
    rva: u32,
    virtual_size: usize,
    raw_start: usize,
    raw_size: usize,
    image_base: u64,
    image_size: usize,
}

impl Section {
    fn find(data: &[u8]) -> Result<Self, PeError> {
        let pe = u32_at(data, 0x3C)? as usize;
        if array::<4>(data, pe)? != *b"PE\0\0" || u16_at(data, pe + 24)? != 0x20B {
            return Err(PeError::NotPe32Plus);
        }
        let section_count = u16_at(data, pe + 6)?;
        let table = pe + 24 + u16_at(data, pe + 20)?;
        let image_base = u64::from_le_bytes(array(data, pe + 48)?);
        let image_size = u32_at(data, pe + 80)? as usize;
        for index in 0..section_count {
            let header = table + index * 40;
            if array::<8>(data, header)? != *b".text\0\0\0" {
                continue;
            }
            return Ok(Self {
                rva: u32_at(data, header + 12)?,
                virtual_size: u32_at(data, header + 8)? as usize,
                raw_start: u32_at(data, header + 20)? as usize,
                raw_size: u32_at(data, header + 16)? as usize,
                image_base,
                image_size,
            });
        }
        Err(PeError::MissingSection(".text"))
    }
}

impl<'a> Text<'a> {
    /// Finds `.text` in an executable file as stored on disk.
    pub fn from_file(data: &'a [u8]) -> Result<Self, PeError> {
        let section = Section::find(data)?;
        let end = section.raw_start + section.virtual_size.min(section.raw_size);
        let bytes = data.get(section.raw_start..end);
        Ok(Self {
            bytes: bytes.ok_or(PeError::Truncated)?,
            rva: section.rva,
            image_base: section.image_base,
            image_size: section.image_size,
        })
    }

    /// The code from this place on.
    pub fn from(&self, rva: u32) -> Option<&'a [u8]> {
        self.bytes.get(rva.checked_sub(self.rva)? as usize..)
    }
}
