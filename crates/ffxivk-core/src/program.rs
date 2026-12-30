//! The program that this process runs, and changes to its code.

use crate::{
    pe::{self, Snapshot, read_changing},
    signature::{Check, Field, Signature},
};
use std::{
    ffi::{CStr, c_void},
    ops::Deref,
    sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering},
};
use windows::Win32::System::{
    Diagnostics::Debug::FlushInstructionCache,
    LibraryLoader::GetModuleHandleW,
    Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_PROTECTION_FLAGS,
        PAGE_READWRITE, VirtualAlloc, VirtualProtect,
    },
    Threading::GetCurrentProcess,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The program of this process. Places in it are counted from its start.
///
/// Others can change its code at any time, so nothing here borrows it.
#[derive(Clone, Copy)]
pub struct Program {
    base: *mut u8,
    image_size: usize,
    /// Where its code is.
    code: u32,
    code_size: usize,
}

// SAFETY: the program stays where it is, for all threads.
unsafe impl Send for Program {}
// SAFETY: as above.
unsafe impl Sync for Program {}

/// The program, and a copy of its code to search in. What is found there is only a hint until the program itself is
/// checked.
pub struct Searched {
    program: Program,
    snapshot: Snapshot,
}

impl Deref for Searched {
    type Target = Program;

    fn deref(&self) -> &Program {
        &self.program
    }
}

/// `call rel32`
pub const CALL: u8 = 0xE8;
/// `jmp rel32`
pub const JUMP: u8 = 0xE9;
const LENGTH: usize = 5;

impl Searched {
    pub fn current() -> Result<Self> {
        // SAFETY: the process always has its own program.
        let module = unsafe { GetModuleHandleW(None) }?;
        let base = module.0.cast::<u8>();
        // SAFETY: the program stays loaded.
        let snapshot = unsafe { Snapshot::of_module(base) }?;
        let text = snapshot.text();
        let program = Program {
            base,
            image_size: text.image_size,
            code: text.rva,
            code_size: text.bytes.len(),
        };
        Ok(Self { program, snapshot })
    }

    /// Where a signature leads to.
    pub fn find(&self, signature: &Signature) -> Result<u32> {
        let found = signature.find(self.snapshot.text());
        Ok(found.map_err(|error| format!("{}: {error}", signature.name))?)
    }

    /// Where the program has a field of one of its structures.
    pub fn offset(&self, field: &Field) -> Result<u32> {
        let found = field.find(self.snapshot.text());
        Ok(found.map_err(|error| format!("{}: {error}", field.name))?)
    }

    /// Where a signature leads to, if the code there is as expected.
    pub fn find_checked(&self, (signature, check): &(Signature, Check)) -> Result<u32> {
        let place = self.find(signature)?;
        self.check(place, check)
            .map_err(|error| format!("{}: {error}", signature.name))?;
        Ok(place)
    }
}

impl Program {
    /// The code as it is now.
    pub fn read(&self, place: u32, length: usize) -> Option<Vec<u8>> {
        let start = place.checked_sub(self.code)? as usize;
        let is_inside = start.checked_add(length)? <= self.code_size;
        // SAFETY: this is a part of the program.
        is_inside.then(|| unsafe { read_changing(self.at(place), length) })
    }

    /// Whether the code is this one.
    pub fn matches(&self, place: u32, check: &Check) -> bool {
        let code = self.read(place, check.length);
        code.is_some_and(|code| check.matches(&code))
    }

    /// Fails if there is other code than expected.
    pub fn check(&self, place: u32, check: &Check) -> Result<()> {
        if self.matches(place, check) {
            return Ok(());
        }
        Err(format!("the code at {place:#x} is not what we know").into())
    }

    /// Where a displacement in the code leads to, if it is the end of its instruction.
    pub fn target(&self, displacement: u32) -> Result<u32> {
        const SIZE: u32 = size_of::<i32>() as u32;
        let bytes = self.read(displacement, SIZE as usize);
        let bytes = bytes.as_deref().and_then(<[u8]>::first_chunk);
        let by = i32::from_le_bytes(*bytes.ok_or("a displacement is outside of the code")?);
        Ok((displacement + SIZE).wrapping_add_signed(by))
    }

    /// Fails if these displacements do not all lead to the same place, and returns that.
    pub fn common_target(&self, displacements: &[u32]) -> Result<u32> {
        let mut targets = displacements.iter().map(|&at| self.target(at));
        let first = targets.next().ok_or("no displacements")??;
        for target in targets {
            if target? != first {
                return Err("code that should use the same thing does not".into());
            }
        }
        Ok(first)
    }

    /// The address of a place. It is only valid for a place that is inside of the program.
    pub fn at<T>(&self, place: u32) -> *mut T {
        self.base.wrapping_add(place as usize).cast()
    }

    /// The place of an address, if the program has at least `size` bytes from there on.
    pub fn place(&self, address: usize, size: usize) -> Option<u32> {
        let place = address.checked_sub(self.base.addr())?;
        let end = place.checked_add(size)?;
        (end <= self.image_size)
            .then(|| u32::try_from(place).ok())
            .flatten()
    }

    /// Puts code where the program's calls can reach it.
    pub fn place_near(&self, code: &[u8]) -> Result<*mut u8> {
        const PAGE: usize = 0x1000;
        const STEP: u64 = 0x1_0000;
        const TRIES: u64 = 0x4000;
        assert!(code.len() <= PAGE);
        let near = (1..TRIES)
            .filter_map(|step| (self.base.addr() as u64).checked_sub(step * STEP))
            .find_map(|address| {
                let at = std::ptr::with_exposed_provenance(address as usize);
                // SAFETY: this only asks for new memory.
                let memory = unsafe {
                    VirtualAlloc(Some(at), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                };
                (!memory.is_null()).then_some(memory.cast::<u8>())
            })
            .ok_or("no memory next to the program")?;
        let mut before = PAGE_PROTECTION_FLAGS::default();
        // SAFETY: the memory is new, and one page.
        unsafe {
            near.copy_from_nonoverlapping(code.as_ptr(), code.len());
            VirtualProtect(near.cast(), PAGE, PAGE_EXECUTE_READ, &mut before)?;
            FlushInstructionCache(GetCurrentProcess(), Some(near.cast()), PAGE)?;
        }
        Ok(near)
    }

    /// Changes the program's code.
    ///
    /// # Safety
    /// This is a place in the code that nothing runs now, and the new code makes sense there.
    pub unsafe fn write<const N: usize>(&self, place: u32, code: [u8; N]) -> Result<()> {
        let at = self.at::<[u8; N]>(place);
        // SAFETY: the caller guarantees it.
        unsafe { with_writable(at, PAGE_EXECUTE_READWRITE, || at.write_unaligned(code)) }
    }

    /// Puts a function of ours in the place of one of the program's.
    ///
    /// # Safety
    /// A function starts there that is not shorter than the jump, takes what ours takes, and is not running.
    pub unsafe fn replace(&self, place: u32, ours: *const ()) -> Result<()> {
        // SAFETY: the caller guarantees it.
        unsafe { self.write(place, jump(ours)) }
    }

    /// Has the program call this code in the place of some of its instructions, which are `N` bytes long.
    ///
    /// # Safety
    /// Nothing runs these whole instructions now and nothing jumps between them. The code does what they do, changes no
    /// other register that is still needed, and returns.
    pub unsafe fn call_instead<const N: usize>(&self, place: u32, code: &[u8]) -> Result<()> {
        const NOTHING: u8 = 0x90;
        let near = self.place_near(code)?;
        let mut call = [NOTHING; N];
        call[..LENGTH].copy_from_slice(&self.lead(CALL, place, near)?);
        // SAFETY: the caller guarantees it.
        unsafe { self.write(place, call) }
    }

    /// Leads a call to a function of ours, by its displacement.
    ///
    /// # Safety
    /// The displacement is that of a call, which nothing runs now, and ours takes what the function takes.
    pub unsafe fn call_function(&self, displacement: u32, ours: *const ()) -> Result<()> {
        let near = self.place_near(&jump(ours))?;
        // SAFETY: the caller guarantees it.
        unsafe { self.write(displacement - 1, self.lead(CALL, displacement - 1, near)?) }
    }

    /// Turns one instruction into a jump or a call to ours, even while others run it: they get the old one or the new one.
    /// `undo` runs before a jump arrives there. `check` fails if the code is not as it was when the caller looked at it,
    /// with everything that it leads to. If anybody changes the instruction after that, this fails, too.
    ///
    /// # Safety
    /// An instruction starts there that is not shorter than a jump, and the program expects from it what `undo` and
    /// ours do together.
    pub unsafe fn redirect(
        &self,
        place: u32,
        check: impl FnOnce() -> Result<()>,
        instruction: u8,
        undo: &[u8],
        ours: *const (),
    ) -> Result<()> {
        const WORD: usize = size_of::<u64>();
        let near = self.place_near(&[undo, &jump(ours)].concat())?;
        let lead = self.lead(instruction, place, near)?;
        let within = self.at::<u8>(place).addr() % WORD;
        if within + LENGTH > WORD {
            return Err("the instruction cannot be changed at once".into());
        }
        let at = self.at::<u8>(place).wrapping_sub(within).cast::<u64>();
        // SAFETY: the word is a part of the program and aligned.
        let old = unsafe { at.read_volatile() };
        check()?;
        let mut new = old.to_ne_bytes();
        new[within..within + LENGTH].copy_from_slice(&lead);
        let new = u64::from_ne_bytes(new);
        // SAFETY: as above, it can be written to then, and the caller guarantees the rest.
        let changed = unsafe {
            with_writable(at, PAGE_EXECUTE_READWRITE, || {
                let word = AtomicU64::from_ptr(at);
                word.compare_exchange(old, new, Ordering::AcqRel, Ordering::Relaxed)
            })
        }?;
        changed.map_err(|_| "somebody else changes the same code")?;
        Ok(())
    }

    /// The first instructions of a function, for when something else is in their place, and then the rest of it. They must
    /// not depend on where they are.
    pub fn continued(&self, first: &[u8], rest: u32) -> Result<*const ()> {
        let code = [first, &jump(self.at(rest))].concat();
        Ok(self.place_near(&code)?.cast_const().cast())
    }

    /// Changes a pointer that the program only reads, like one in a table of virtual functions.
    ///
    /// # Safety
    /// The pointer is there, and whoever reads it can use the new one as they use the old one.
    pub unsafe fn swap_pointer(&self, place: u32, old: *const (), new: *const ()) -> Result<()> {
        let at = self.at::<usize>(place);
        if !at.is_aligned() {
            return Err("a pointer is not aligned".into());
        }
        // SAFETY: the caller guarantees it, and nobody runs a pointer.
        let changed = unsafe {
            with_writable(at, PAGE_READWRITE, || {
                AtomicUsize::from_ptr(at).compare_exchange(
                    old.addr(),
                    new.expose_provenance(),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
            })
        }?;
        changed.map_err(|_| "there is another pointer")?;
        Ok(())
    }

    /// A jump or a call from this place.
    fn lead(&self, instruction: u8, from: u32, to: *const u8) -> Result<[u8; LENGTH]> {
        let next = self.at::<u8>(from).addr() + LENGTH;
        let by = i32::try_from(to.addr() as i64 - next as i64)?;
        let mut code = [instruction; LENGTH];
        code[1..].copy_from_slice(&by.to_le_bytes());
        Ok(code)
    }
}

/// Gives a DLL a function of ours in place of one that it takes from another DLL. `original` is set to that one before ours
/// can run.
///
/// # Safety
/// A 64-bit DLL starts at `base`, which stays loaded, and ours takes what the other function takes.
pub unsafe fn replace_import(
    base: *mut u8,
    name: &CStr,
    ours: *const (),
    original: &AtomicPtr<()>,
) -> Result<()> {
    // SAFETY: the caller guarantees the DLL.
    let place = unsafe { pe::import(base, name) };
    let place = place.ok_or_else(|| format!("{} is not imported", name.to_string_lossy()))?;
    let at = base.wrapping_add(place).cast::<*mut ()>();
    if !at.is_aligned() {
        return Err("a pointer is not aligned".into());
    }
    // SAFETY: it is in the DLL's table, which has only pointers, and nobody else changes it.
    unsafe {
        with_writable(at, PAGE_READWRITE, || {
            let at = AtomicPtr::from_ptr(at);
            original.store(at.load(Ordering::Relaxed), Ordering::Release);
            at.store(ours.cast_mut(), Ordering::Release);
        })
    }
}

/// Fails if what the code leads to is not what it was when the caller looked at it first.
pub fn same<T: PartialEq>(now: T, before: T) -> Result<()> {
    if now == before {
        return Ok(());
    }
    Err("the code leads somewhere else now".into())
}

/// `jmp [rip]`, and the address right after it.
fn jump(target: *const ()) -> [u8; 14] {
    let mut code = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    code[6..].copy_from_slice(&(target.expose_provenance() as u64).to_le_bytes());
    code
}

/// Gives a part of a loaded image this protection as long as `change` runs. If this fails, `change` did not run.
///
/// # Safety
/// The image has a `T` there, and others can do with it what they do, meanwhile, too.
unsafe fn with_writable<T, R>(
    at: *mut T,
    protection: PAGE_PROTECTION_FLAGS,
    change: impl FnOnce() -> R,
) -> Result<R> {
    let (at, size) = (at.cast::<c_void>(), size_of::<T>());
    let mut before = PAGE_PROTECTION_FLAGS::default();
    // SAFETY: the caller guarantees the memory, which gets back the protection that it had.
    unsafe {
        VirtualProtect(at, size, protection, &mut before)?;
        let changed = change();
        // It is done, so what fails now is no reason to say that it is not: the memory stays writable then, and x86
        // processors notice changed code by themselves.
        _ = VirtualProtect(at, size, before, &mut before);
        _ = FlushInstructionCache(GetCurrentProcess(), Some(at), size);
        Ok(changed)
    }
}
