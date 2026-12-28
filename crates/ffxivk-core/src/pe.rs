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

impl<'a> Text<'a> {
    /// Finds `.text` in an executable file as stored on disk.
    pub fn from_file(data: &'a [u8]) -> Result<Self, PeError> {
        let pe = u32_at(data, 0x3C)? as usize;
        if array::<4>(data, pe)? != *b"PE\0\0" || u16_at(data, pe + 24)? != 0x20B {
            return Err(PeError::NotPe32Plus);
        }
        let section_count = u16_at(data, pe + 6)?;
        let table = pe + 24 + u16_at(data, pe + 20)?;
        let image_base = u64::from_le_bytes(array(data, pe + 48)?);
        for index in 0..section_count {
            let header = table + index * 40;
            if array::<8>(data, header)? != *b".text\0\0\0" {
                continue;
            }
            let virtual_size = u32_at(data, header + 8)?;
            let rva = u32_at(data, header + 12)?;
            let raw_size = u32_at(data, header + 16)?;
            let start = u32_at(data, header + 20)? as usize;
            let end = start + virtual_size.min(raw_size) as usize;
            let bytes = data.get(start..end).ok_or(PeError::Truncated)?;
            return Ok(Self {
                bytes,
                rva,
                image_base,
            });
        }
        Err(PeError::MissingSection(".text"))
    }
}
