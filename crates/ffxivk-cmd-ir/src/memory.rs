//! Access to the game's memory, live or recorded.

use crate::Address;
use bytemuck::AnyBitPattern;
use std::fmt;

/// Something that should be in memory, and is not: what, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Missing(pub &'static str, pub Address);

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is missing at {:#x}", self.0, self.1.0)
    }
}

impl std::error::Error for Missing {}

pub trait Memory {
    /// `None` when it is not there.
    fn bytes(&self, address: Address, size: usize) -> Option<&[u8]>;

    fn value<T: AnyBitPattern>(&self, address: Address) -> Option<T> {
        self.bytes(address, size_of::<T>())
            .map(bytemuck::pod_read_unaligned)
    }

    /// Item number `index` of an array.
    fn item<T: AnyBitPattern>(&self, array: Address, index: usize) -> Option<T> {
        self.value(array.offset(index.checked_mul(size_of::<T>())?))
    }

    /// `None` when any of the items is missing. A count of zero needs no address.
    fn array<T: AnyBitPattern>(&self, address: Address, count: u32) -> Option<Vec<T>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let bytes = self.bytes(address, count as usize * size_of::<T>())?;
        Some(
            bytes
                .chunks_exact(size_of::<T>())
                .map(bytemuck::pod_read_unaligned)
                .collect(),
        )
    }
}

/// The memory of the process that this runs in.
pub struct Live(());

impl Live {
    /// Windows never puts anything below this.
    const LOWEST: u64 = 0x10000;

    /// # Safety
    /// Every address that is read through this, apart from null and what is close to it, is valid for the size that is asked for, and nothing
    /// writes to it for as long as the result is in use. That holds for the queue while the engine's render thread runs
    /// it, and for what its commands point to.
    pub const unsafe fn new() -> Self {
        Self(())
    }
}

impl Memory for Live {
    #[inline]
    fn bytes(&self, address: Address, size: usize) -> Option<&[u8]> {
        if address.0 < Self::LOWEST {
            return None;
        }
        // SAFETY: whoever made this promised that the address is valid.
        Some(unsafe { std::slice::from_raw_parts(address.0 as *const u8, size) })
    }
}
