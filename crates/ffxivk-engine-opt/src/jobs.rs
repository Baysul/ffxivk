//! `TaskManager::ExecuteJobList` has the workers run a list of tasks, and returns when they are done. The engine takes a
//! global lock for every single task, wakes all workers however few tasks there are, and has the main thread do nothing
//! but wait. This gives out the tasks with a counter, wakes as many workers as the work is worth, and has the calling
//! thread help.
//!
//! There is one entry for the whole list in the engine's queue. Each worker that takes it runs tasks until none is left.

use crate::Switch;
use ffxivk_core::{
    program::{JUMP, Result, Searched, same},
    signature::Check,
    targets::patches::EXECUTE_JOBS,
};
use std::{
    arch::x86_64::_rdtsc,
    cell::UnsafeCell,
    ffi::c_void,
    hint,
    mem::{offset_of, transmute},
    ptr,
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering},
    },
    thread,
};
use windows::Win32::{
    Foundation::HANDLE,
    System::Threading::{
        CRITICAL_SECTION, EnterCriticalSection, LeaveCriticalSection, ResetEvent, SetEvent,
        WaitForSingleObject,
    },
};

#[repr(C)]
struct Task {
    table: *const TaskTable,
}

/// The second argument is a part of the pool, at [`SHARED`].
type Run = unsafe extern "system" fn(*mut Task, *mut c_void);
type Other = unsafe extern "system" fn(*mut Task);

#[repr(C)]
struct TaskTable {
    destroy: Other,
    run: Run,
    unknown: Other,
}

#[repr(C)]
struct Worker {
    unknown_00: [u8; 0x35],
    is_skipped: bool,
    /// If it is not 0, the worker is awake or about to look at the queue.
    pending: AtomicI32,
    wake: HANDLE,
}

#[repr(C)]
struct Pool {
    unknown_00: u64,
    workers: *const *const Worker,
    worker_count: u32,
    unknown_14: [u8; 0x2C],
    /// An event for when all workers have nothing to do.
    idle: HANDLE,
}

/// What the workers give to each task, from the start of the pool.
const SHARED: usize = 0x38;

#[repr(C)]
struct Manager {
    unknown_00: u64,
    pool: Pool,
    unknown_50: [u8; 0x18],
    default_delta_time: *const f32,
}

/// A worker calls this with the lock of the queue to take an entry. The entry stays in the queue unless the last argument
/// becomes 0.
type Claim =
    unsafe extern "system" fn(*mut c_void, *const u64, *mut *mut c_void, *mut i32) -> *const Task;

#[repr(C)]
struct Entry {
    unknown_00: [u8; 0x38],
    claim: Claim,
    object: *mut c_void,
    /// We use the first number to tell our own entries apart.
    function: [u64; 2],
    direct: [u8; 0x20],
    delta_time: f32,
    context: *mut c_void,
    event: *mut c_void,
    has_context: bool,
}

const ENTRIES: u32 = 128;

#[repr(C)]
struct Queue {
    write: AtomicU32,
    read: AtomicU32,
    lock: UnsafeCell<CRITICAL_SECTION>,
    entries: UnsafeCell<[Entry; ENTRIES as usize]>,
}

const _: () = assert!(
    offset_of!(Worker, pending) == 0x38
        && offset_of!(Worker, wake) == 0x40
        && offset_of!(Pool, idle) == 0x40
        && offset_of!(Manager, default_delta_time) == 0x68
        && offset_of!(Entry, direct) == 0x58
        && offset_of!(Entry, has_context) == 0x90
        && size_of::<Entry>() == 0x98
        && offset_of!(Queue, entries) == 0x30
);

type Execute = unsafe extern "system" fn(*const Manager, *const f32, *const *mut Task, u32);

struct Engine {
    execute: Execute,
    queue: *const Queue,
}

// SAFETY: the queue stays where it is and is made for several threads.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

static ENGINE: OnceLock<Engine> = OnceLock::new();
pub static SWITCH: Switch = Switch::new();

/// On a cache line of its own, because several threads write to it all the time.
#[repr(align(64))]
struct Alone(AtomicU32);

/// The list that is being run. A worker that takes our entry gets the first field as its task.
#[repr(C)]
struct List {
    task: Task,
    tasks: AtomicPtr<*mut Task>,
    count: AtomicU32,
    /// Tells this list from earlier ones, of which an entry can still be in the queue. This and the next two only change
    /// with the lock of the queue.
    number: AtomicU64,
    /// How many workers can help.
    most_helpers: AtomicU32,
    /// How many did.
    helpers: AtomicU32,
    /// The next task that nobody has.
    next: Alone,
    /// How many workers are at it now.
    running: Alone,
}

// SAFETY: the pointers of its task are to constant functions.
unsafe impl Sync for List {}

static LIST: List = List {
    task: Task {
        table: &TaskTable {
            destroy: nothing,
            run: help,
            unknown: nothing,
        },
    },
    tasks: AtomicPtr::new(ptr::null_mut()),
    count: AtomicU32::new(0),
    number: AtomicU64::new(0),
    most_helpers: AtomicU32::new(0),
    helpers: AtomicU32::new(0),
    next: Alone(AtomicU32::new(0)),
    running: Alone(AtomicU32::new(0)),
};
/// For a worker that comes too late. Without any task, it would think that the queue is empty.
struct Nothing(Task);
// SAFETY: as above.
unsafe impl Sync for Nothing {}
static NOTHING: Nothing = Nothing(Task {
    table: &TaskTable {
        destroy: nothing,
        run: no_help,
        unknown: nothing,
    },
});

/// There is only one list at a time. Others go the engine's way.
static IS_BUSY: AtomicBool = AtomicBool::new(false);

/// How long a task took lately, in ticks of the processor.
static TICKS: AtomicU32 = AtomicU32::new(4000);
/// How much work it takes to be worth waking a worker: about 15 microseconds.
const TICKS_PER_HELPER: u64 = 50_000;

/// How often to look before the thread lets others run.
const SPINS: u32 = 2000;

unsafe extern "system" fn nothing(_: *mut Task) {}

unsafe extern "system" fn no_help(_: *mut Task, _: *mut c_void) {}

/// # Safety
/// The arguments are those of a [`Claim`], for an entry of ours.
unsafe extern "system" fn claim(
    _: *mut c_void,
    number: *const u64,
    _: *mut *mut c_void,
    left: *mut i32,
) -> *const Task {
    let helpers = LIST.helpers.load(Ordering::Relaxed);
    let most = LIST.most_helpers.load(Ordering::Relaxed);
    // SAFETY: the caller guarantees both pointers.
    unsafe {
        if number.read() != LIST.number.load(Ordering::Relaxed) || helpers >= most {
            left.write(0);
            return &raw const NOTHING.0;
        }
        LIST.helpers.store(helpers + 1, Ordering::Relaxed);
        LIST.running.0.fetch_add(1, Ordering::Relaxed);
        left.write((most - helpers - 1) as i32);
    }
    &raw const LIST.task
}

/// Runs tasks until none is left, and returns how many.
///
/// # Safety
/// The list has not ended, and `shared` is what a worker gives to its tasks.
unsafe fn work(shared: *mut c_void) -> u32 {
    let tasks = LIST.tasks.load(Ordering::Relaxed);
    let count = LIST.count.load(Ordering::Relaxed);
    for done in 0.. {
        let index = LIST.next.0.fetch_add(1, Ordering::Relaxed);
        if index >= count {
            return done;
        }
        // SAFETY: the caller of `execute` gave us this many tasks, and nobody else has this one.
        unsafe {
            let task = *tasks.add(index as usize);
            ((*(*task).table).run)(task, shared);
        }
    }
    unreachable!("the numbers of the tasks run out before")
}

/// # Safety
/// A worker calls it with the list that it claimed.
unsafe extern "system" fn help(_: *mut Task, shared: *mut c_void) {
    // SAFETY: the list does not end before this thread is done.
    unsafe { work(shared) };
    LIST.running.0.fetch_sub(1, Ordering::Release);
}

impl Queue {
    /// Runs something with the lock of the queue.
    fn with<R>(&self, work: impl FnOnce(&Self) -> R) -> R {
        // SAFETY: the engine has initialized the lock, which nothing leaves locked.
        unsafe { EnterCriticalSection(self.lock.get()) };
        let result = work(self);
        // SAFETY: as above.
        unsafe { LeaveCriticalSection(self.lock.get()) };
        result
    }

    /// Only with the lock.
    fn entry(&self, index: u32) -> *mut Entry {
        self.entries
            .get()
            .cast::<Entry>()
            .wrapping_add(index as usize)
    }

    /// Only with the lock.
    fn is_empty(&self) -> bool {
        self.read.load(Ordering::Acquire) == self.write.load(Ordering::Acquire)
    }

    fn start(&self, tasks: *const *mut Task, count: u32, most_helpers: u32, delta_time: f32) {
        self.with(|queue| {
            LIST.tasks.store(tasks.cast_mut(), Ordering::Relaxed);
            LIST.count.store(count, Ordering::Relaxed);
            LIST.most_helpers.store(most_helpers, Ordering::Relaxed);
            LIST.helpers.store(0, Ordering::Relaxed);
            LIST.next.0.store(0, Ordering::Relaxed);
            let number = LIST.number.fetch_add(1, Ordering::Relaxed) + 1;
            let write = queue.write.load(Ordering::Relaxed);
            let entry = queue.entry(write);
            // SAFETY: the lock is ours, so nobody else uses this free entry.
            unsafe {
                (*entry).claim = claim;
                (*entry).object = (&raw const LIST).cast_mut().cast();
                (*entry).function = [number, 0];
                (*entry).direct = [0; _];
                (*entry).delta_time = delta_time;
                (*entry).context = ptr::null_mut();
                (*entry).event = ptr::null_mut();
                (*entry).has_context = false;
            }
            queue.write.store((write + 1) % ENTRIES, Ordering::Release);
        });
    }

    /// Lets nobody else help, and waits for those who do.
    fn finish(&self) {
        self.with(|queue| {
            let is_queued =
                LIST.helpers.load(Ordering::Relaxed) < LIST.most_helpers.swap(0, Ordering::Relaxed);
            if !is_queued || queue.is_empty() {
                return;
            }
            let read = queue.read.load(Ordering::Relaxed);
            // SAFETY: the lock is ours, and there is an entry.
            let (object, number) = unsafe {
                let entry = queue.entry(read);
                ((*entry).object, (*entry).function[0])
            };
            // It can only be taken out if it is the next one.
            if ptr::eq(object.cast(), &raw const LIST)
                && number == LIST.number.load(Ordering::Relaxed)
            {
                queue.read.store((read + 1) % ENTRIES, Ordering::Release);
            }
        });
        let mut spins = 0;
        while LIST.running.0.load(Ordering::Acquire) != 0 {
            spins += 1;
            if spins < SPINS {
                hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

enum Wake {
    /// The worker is already running or was signaled cleanly.
    Awake,
    /// `SetEvent` failed permanently on a sleeping worker (`pending` was reset to 0).
    /// `transfer` is true if a competing producer incremented `pending` assuming this worker would wake.
    Failed { transfer: bool },
}

impl Worker {
    /// Has it look at the queue, now or once more after what it does.
    fn wake(&self) -> Wake {
        /// Then it looks once more in any case.
        const ENOUGH: i32 = 2;
        if self.pending.load(Ordering::Acquire) >= ENOUGH
            || self.pending.fetch_add(1, Ordering::AcqRel) != 0
        {
            return Wake::Awake;
        }
        for _ in 0..8 {
            // SAFETY: this is the worker's event.
            if unsafe { SetEvent(self.wake) }.is_ok() {
                return Wake::Awake;
            }
            hint::spin_loop();
        }
        // `0 -> 1` was ours and every `SetEvent` failed, so no producer signaled this worker's auto-reset event while
        // `pending > 0`. In the native worker loop (`0x14005fcf0`), a worker that reached `pending == 0` stays blocked in
        // `WaitForSingleObject(self.wake, INFINITE)` until signaled, so it cannot be executing. Resetting `pending` to 0
        // preserves the native counter invariant (`0x140061280`) instead of stranding the pool.
        let stolen = self.pending.swap(0, Ordering::AcqRel);
        Wake::Failed {
            transfer: stolen > 1,
        }
    }
}

impl Pool {
    /// # Safety
    /// This is the engine's pool.
    unsafe fn workers(&self) -> impl Iterator<Item = &Worker> {
        // SAFETY: the pool has an array of this many workers, which it keeps.
        let workers =
            unsafe { std::slice::from_raw_parts(self.workers, self.worker_count as usize) };
        // SAFETY: as above.
        workers.iter().map(|&worker| unsafe { &*worker })
    }

    /// Wakes some of the workers that sleep. If none does, all of them look at the queue once more, as with the engine's
    /// function. Returns whether at least one healthy worker is awake/signaled with no unresolved transfer.
    ///
    /// # Safety
    /// As above.
    unsafe fn wake(&self, count: u32) -> bool {
        let workers = || {
            // SAFETY: the caller guarantees this is the engine's pool.
            unsafe { self.workers() }
                .enumerate()
                .filter(|(_, worker)| !worker.is_skipped)
        };
        let mut woke = 0usize;
        let mut any_awake = false;
        let mut failed_mask = 0u64;
        let mut needs_transfer = false;
        for (index, worker) in workers() {
            if worker.pending.load(Ordering::Acquire) != 0 {
                continue;
            }
            match worker.wake() {
                Wake::Awake => {
                    woke += 1;
                    any_awake = true;
                    needs_transfer = false;
                    if woke >= count as usize {
                        break;
                    }
                }
                Wake::Failed { transfer } => {
                    if index < 64 {
                        failed_mask |= 1 << index;
                    }
                    needs_transfer |= transfer;
                }
            }
        }
        // If no sleeping worker was woken, bump all remaining healthy workers (as the engine does).
        if woke == 0 {
            for (index, worker) in workers() {
                if index < 64 && failed_mask & (1 << index) != 0 {
                    continue;
                }
                match worker.wake() {
                    Wake::Awake => {
                        any_awake = true;
                        needs_transfer = false;
                    }
                    Wake::Failed { transfer } => {
                        if index < 64 {
                            failed_mask |= 1 << index;
                        }
                        needs_transfer |= transfer;
                    }
                }
            }
        }
        // If any failed wake cleared a competing producer's increment after our last successful wake, wake/bump a healthy
        // worker strictly after `swap(0)` so the competing producer's queued work cannot be stranded.
        while needs_transfer {
            let mut transferred = false;
            needs_transfer = false;
            for (index, worker) in workers() {
                if index < 64 && failed_mask & (1 << index) != 0 {
                    continue;
                }
                match worker.wake() {
                    Wake::Awake => {
                        any_awake = true;
                        transferred = true;
                        break;
                    }
                    Wake::Failed { transfer } => {
                        if index < 64 {
                            failed_mask |= 1 << index;
                        }
                        needs_transfer |= transfer;
                    }
                }
            }
            if !transferred {
                return false;
            }
        }
        any_awake
    }

    /// Waits until everything is done that was in the queue, too, as the engine's function does. That one only looks at the
    /// workers.
    ///
    /// # Safety
    /// As above.
    unsafe fn wait(&self, queue: &Queue) {
        /// Bounded recovery attempts if every worker is idle while the queue remains nonempty.
        const MOST_FAILED_WAKES: u32 = 16;
        let is_idle = || {
            // SAFETY: the caller guarantees it.
            let mut workers = unsafe { self.workers() };
            workers.all(|worker| worker.pending.load(Ordering::Acquire) == 0)
        };
        let mut spins = 0u32;
        let mut failed_wakes = 0u32;
        // Someone can have taken the last entry between the first two looks.
        while !(is_idle() && queue.with(Queue::is_empty) && is_idle()) {
            spins += 1;
            if spins < SPINS {
                hint::spin_loop();
            } else {
                // If every worker is idle while entries remain (e.g., an earlier wake transfer failed across all workers),
                // retry waking with a fresh failure mask, and stop spinning if the pool's events are permanently unusable.
                if is_idle() && !queue.with(Queue::is_empty) {
                    // SAFETY: the caller guarantees this is the engine's pool.
                    if unsafe { self.wake(1) } {
                        failed_wakes = 0;
                    } else {
                        failed_wakes += 1;
                        if failed_wakes >= MOST_FAILED_WAKES {
                            // Every worker's wake handle failed repeatedly while jobs remain queued. Neither we nor the
                            // native scheduler can complete them; fail explicitly rather than returning with unfinished jobs.
                            std::process::abort();
                        }
                    }
                }
                // Bounded wait so a missed idle signal never hangs forever.
                // SAFETY: this is the pool's event, which the last worker sets.
                unsafe { WaitForSingleObject(self.idle, 1) };
            }
        }
    }
}

/// # Safety
/// The arguments are those of the engine's function: the manager, the time since the last frame or null, and the tasks.
unsafe extern "system" fn execute(
    manager: *const Manager,
    delta_time: *const f32,
    tasks: *const *mut Task,
    count: u32,
) {
    let engine = ENGINE.get().expect("it is there before this is called");
    if !SWITCH.is_on() || i32::try_from(count).is_err() || IS_BUSY.swap(true, Ordering::Acquire) {
        // SAFETY: this is the function for these arguments.
        unsafe { (engine.execute)(manager, delta_time, tasks, count) };
        return;
    }
    // SAFETY: the caller guarantees the manager and the tasks, and the queue is the one that the workers use.
    unsafe {
        let (queue, pool) = (&*engine.queue, &(*manager).pool);
        let ticks = u64::from(TICKS.load(Ordering::Relaxed));
        let useful = u64::from(count) * ticks / TICKS_PER_HELPER;
        let awake = pool.workers().filter(|worker| !worker.is_skipped).count();
        let most = awake.min(count as usize) as u64;
        let helpers = useful.min(most).max(1) as u32;
        let delta_time = if delta_time.is_null() {
            (*manager).default_delta_time
        } else {
            delta_time
        };
        // If this fails, the wait below only ends early and goes on looking.
        _ = ResetEvent(pool.idle);
        queue.start(tasks, count, helpers, *delta_time);
        let woke_any = pool.wake(helpers);

        let start = _rdtsc();
        let done = work(
            (&raw const *pool)
                .wrapping_byte_add(SHARED)
                .cast_mut()
                .cast(),
        );
        if done > 0 {
            /// Longer ones are not measured, but interrupted.
            const LONGEST: u64 = 40_000_000;
            let measured = (_rdtsc().saturating_sub(start) / u64::from(done)).min(LONGEST);
            let average = (ticks * 7 + measured) / 8;
            TICKS.store(average.max(1) as u32, Ordering::Relaxed);
        }
        queue.finish();
        pool.wait(queue);
        if !woke_any {
            // No worker ran to signal `pool.idle`, and `pool.wait` just established quiescence (all workers idle and queue
            // empty). Restore the manual-reset idle event so a later native wait cannot block on it.
            _ = SetEvent(pool.idle);
        }
    }
    IS_BUSY.store(false, Ordering::Release);
}

const WAKE_ALL: Check = Check {
    hash: 0xD627_96B4_48F8_67A8,
    length: 0x66,
    displacements: &[0x50],
};

/// # Safety
/// As for [`install`](crate::install).
pub unsafe fn install(program: &Searched) -> Result<()> {
    let function = program.find_checked(&EXECUTE_JOBS)?;
    let find_queue = || -> Result<u32> {
        let queue = program.common_target(&[0x92, 0x99, 0x127, 0x132].map(|at| function + at))?;
        let lock = program.common_target(&[function + 0x86, function + 0xA4])?;
        if lock != queue + offset_of!(Queue, lock) as u32 {
            return Err("the lock of the queue is somewhere else".into());
        }
        // This says what the fields of a worker are.
        program.check(program.target(function + 0x141)?, &WAKE_ALL)?;
        Ok(queue)
    };
    let queue = find_queue()?;

    /// Where the function starts to run if there are any tasks.
    const START: u32 = 9;
    // mov r11, rsp; mov [r11 + 0x20], rsi; push rdi; sub rsp, 0x100
    const FIRST: [u8; 0xF] = [
        0x4C, 0x8B, 0xDC, 0x49, 0x89, 0x73, 0x20, 0x57, 0x48, 0x81, 0xEC, 0, 1, 0, 0,
    ];
    /// Where `sub` is.
    const PLACE: u32 = 0x11;
    // pop rdi
    const UNDO: [u8; 1] = [0x5F];
    let whole = program.continued(&FIRST, function + START + FIRST.len() as u32)?;
    // SAFETY: these are the two functions and the queue, and ours does what the engine's does.
    unsafe {
        let engine = Engine {
            execute: transmute::<*const (), Execute>(whole),
            queue: program.at(queue),
        };
        assert!(ENGINE.set(engine).is_ok(), "this runs once");
        program.redirect(
            function + PLACE,
            || {
                program.check(function, &EXECUTE_JOBS.1)?;
                same(find_queue()?, queue)
            },
            JUMP,
            &UNDO,
            execute as *const (),
        )
    }
}
