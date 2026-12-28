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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanError {
    BadPattern,
    NotFound,
    /// Two matches lead to different targets, so neither can be trusted.
    Ambiguous(u32, u32),
}

impl fmt::Display for ScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadPattern => f.write_str("malformed pattern"),
            Self::NotFound => f.write_str("no match"),
            Self::Ambiguous(a, b) => write!(f, "ambiguous: rva {a:#x} and {b:#x}"),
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

impl Signature {
    /// Returns the RVA of the only target the signature leads to.
    pub fn find(&self, text: Text<'_>) -> Result<u32, ScanError> {
        let pattern = parse(self.pattern).ok_or(ScanError::BadPattern)?;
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
            let here = text.rva + at as u32;
            let target = match self.resolve {
                Resolve::Start => here,
                Resolve::Relative { offset, length } => {
                    let bytes = window
                        .get(offset..)
                        .and_then(|rest| rest.first_chunk::<4>())
                        .ok_or(ScanError::BadPattern)?;
                    (here + length as u32).wrapping_add_signed(i32::from_le_bytes(*bytes))
                }
            };
            match found {
                Some(previous) if previous != target => {
                    return Err(ScanError::Ambiguous(previous, target));
                }
                _ => found = Some(target),
            }
        }
        found.ok_or(ScanError::NotFound)
    }
}
