//! Byte signatures with wildcards, resolved to exactly one address or refused.

use crate::pe::Text;
use std::fmt;

/// How the matched bytes lead to the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolve {
    /// The match is the first byte of the target.
    Start,
    /// A little-endian `rel32` at `offset`, relative to the end of an instruction `length` bytes long.
    Relative { offset: usize, length: usize },
}

/// `E8 rel32`: the signature matches a call site and the target is the callee.
pub const CALL: Resolve = Resolve::Relative {
    offset: 1,
    length: 5,
};

#[derive(Debug, Clone, Copy)]
pub struct Signature {
    pub name: &'static str,
    pub pattern: &'static str,
    pub resolve: Resolve,
}

/// A signature that leads to the offset of a field, which the game's code has as one byte.
#[derive(Debug, Clone, Copy)]
pub struct Field {
    pub name: &'static str,
    pub pattern: &'static str,
    /// Where in the pattern the byte is.
    pub offset: usize,
}

/// What the code of a function has to be before we replace it or count on what it does: its length and the FNV-1a hash of
/// its bytes. The displacements in it count as zero, because every build has others.
#[derive(Debug, Clone, Copy)]
pub struct Check {
    pub hash: u64,
    pub length: usize,
    /// Where the displacements are, in ascending order.
    pub displacements: &'static [usize],
}

impl Check {
    /// Whether this is what the code starts with.
    pub fn matches(&self, code: &[u8]) -> bool {
        const START: u64 = 0xCBF2_9CE4_8422_2325;
        const PRIME: u64 = 0x0100_0000_01B3;
        let Some(code) = code.get(..self.length) else {
            return false;
        };
        let mut displacements = self.displacements.iter().peekable();
        let hash = code.iter().enumerate().fold(START, |hash, (at, &byte)| {
            displacements.next_if(|&&start| at == start + size_of::<i32>());
            let is_left_out = displacements.peek().is_some_and(|&&start| at >= start);
            let byte = if is_left_out { 0 } else { byte };
            (hash ^ u64::from(byte)).wrapping_mul(PRIME)
        });
        hash == self.hash
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanError {
    BadPattern,
    NotFound,
    /// Two matches lead to different targets or offsets, so neither can be trusted.
    Ambiguous(u32, u32),
    /// The function there has other code than expected.
    OtherCode(u32),
}

impl fmt::Display for ScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadPattern => f.write_str("malformed pattern"),
            Self::NotFound => f.write_str("no match"),
            Self::Ambiguous(a, b) => write!(f, "ambiguous: {a:#x} and {b:#x}"),
            Self::OtherCode(rva) => write!(f, "the code at {rva:#x} is not what we know"),
        }
    }
}

impl std::error::Error for ScanError {}

fn parse(pattern: &str) -> Option<Vec<Option<u8>>> {
    pattern
        .split_ascii_whitespace()
        .map(|token| match token {
            "??" => Some(None),
            hex => u8::from_str_radix(hex, 16).ok().map(Some),
        })
        .collect()
}

/// Reads a number from every match, by the RVA of the match and its bytes. All of them have to be the same.
fn find(
    pattern: &str,
    text: Text<'_>,
    read: impl Fn(u32, &[u8]) -> Option<u32>,
) -> Result<u32, ScanError> {
    let pattern = parse(pattern).ok_or(ScanError::BadPattern)?;
    let Some(&Some(first)) = pattern.first() else {
        return Err(ScanError::BadPattern);
    };
    let mut found = None;
    for (at, window) in text.bytes.windows(pattern.len()).enumerate() {
        if window[0] != first
            || !pattern
                .iter()
                .zip(window)
                .all(|(want, have)| want.is_none_or(|w| w == *have))
        {
            continue;
        }
        let number = read(text.rva + at as u32, window).ok_or(ScanError::BadPattern)?;
        match found {
            Some(previous) if previous != number => {
                return Err(ScanError::Ambiguous(previous, number));
            }
            _ => found = Some(number),
        }
    }
    found.ok_or(ScanError::NotFound)
}

impl Signature {
    /// Returns the RVA of the only target the signature leads to.
    pub fn find(&self, text: Text<'_>) -> Result<u32, ScanError> {
        find(self.pattern, text, |here, window| match self.resolve {
            Resolve::Start => Some(here),
            Resolve::Relative { offset, length } => {
                let bytes = window.get(offset..)?.first_chunk::<4>()?;
                Some((here + length as u32).wrapping_add_signed(i32::from_le_bytes(*bytes)))
            }
        })
    }
}

impl Field {
    /// Returns the offset of the field.
    pub fn find(&self, text: Text<'_>) -> Result<u32, ScanError> {
        find(self.pattern, text, |_, window| {
            window.get(self.offset).map(|byte| u32::from(*byte))
        })
    }
}
