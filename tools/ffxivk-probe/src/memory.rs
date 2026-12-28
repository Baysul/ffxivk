//! Reads the game's memory without trusting any address.

use std::ffi::c_void;

unsafe extern "system" {
    safe fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(
        process: *mut c_void,
        address: *const c_void,
        buffer: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
}

/// Fills `target` from this address. Returns whether all of it was readable.
pub fn read(address: u64, target: &mut [u8]) -> bool {
    // SAFETY: the target is as long as stated, and a bad source address makes the call fail.
    let done = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            std::ptr::with_exposed_provenance(address as usize),
            target.as_mut_ptr().cast(),
            target.len(),
            std::ptr::null_mut(),
        )
    };
    done != 0
}

pub fn read_word(address: u64) -> Option<u64> {
    let mut word = [0; 8];
    read(address, &mut word).then(|| u64::from_le_bytes(word))
}
