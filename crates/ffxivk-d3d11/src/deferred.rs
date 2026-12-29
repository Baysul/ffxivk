//! Deferred contexts: they note what to do, and the immediate context does it later. Plugins that draw in the world, such as
//! those with Pictomancy, use them.

use crate::{immediate::Immediate, live::State, objects::BufferObject};
use ffxivk_backend::resource::Buffer;
use std::{
    cell::UnsafeCell,
    collections::HashMap,
    ffi::c_void,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

/// Something to do later, maybe more than once.
pub type Command = Box<dyn Fn(&mut State) + Send + Sync>;

/// Something of D3D11 that a command holds on to.
pub struct Shared<T>(pub T);

// SAFETY: D3D11's objects can be used from every thread, and ours are.
unsafe impl<T> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Shared<T> {}

/// What the CPU writes to a buffer while a context notes commands.
struct Contents(UnsafeCell<Vec<u8>>);

// SAFETY: whoever maps the buffer writes to it before the commands run, as D3D11 asks for. After that, it is only read.
unsafe impl Send for Contents {}
// SAFETY: as above.
unsafe impl Sync for Contents {}

pub struct Recording {
    pub bound: Immediate,
    /// A copy of `bound` for draws. `None` once that changed.
    snapshot: Option<Arc<Shared<Immediate>>>,
    commands: Vec<Command>,
    /// By the address of the buffer.
    mapped: HashMap<usize, Arc<Contents>>,
}

pub struct Deferred(Mutex<Recording>);

impl Deferred {
    pub fn new(bound: Immediate) -> Self {
        Self(Mutex::new(Recording {
            bound,
            snapshot: None,
            commands: Vec::new(),
            mapped: HashMap::new(),
        }))
    }

    pub fn lock(&self) -> MutexGuard<'_, Recording> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Recording {
    pub fn push(&mut self, command: impl Fn(&mut State) + Send + Sync + 'static) {
        self.commands.push(Box::new(command));
    }

    /// Something is about to be bound.
    pub fn change(&mut self) -> &mut Immediate {
        self.snapshot = None;
        &mut self.bound
    }

    /// What is bound now, for a command.
    pub fn snapshot(&mut self) -> Arc<Shared<Immediate>> {
        self.snapshot
            .get_or_insert_with(|| Arc::new(Shared(self.bound.clone())))
            .clone()
    }

    /// Memory for new contents of a buffer, or the same as before if they are only added to. `None` if there were none.
    pub fn map(&mut self, object: &BufferObject, is_new: bool) -> Option<*mut c_void> {
        let buffer: &Arc<Buffer> = &object.buffer;
        let key = Arc::as_ptr(buffer).addr();
        if is_new {
            let data = vec![0; buffer.size as usize];
            let contents = Arc::new(Contents(UnsafeCell::new(data)));
            self.mapped.insert(key, contents.clone());
            let buffer = buffer.clone();
            self.push(move |state| {
                // SAFETY: nobody writes to it any more.
                let data = unsafe { &*contents.0.get() };
                state.on("an upload", |building| {
                    building.update_buffer(&buffer, 0, data)
                });
            });
        }
        let contents = self.mapped.get(&key)?;
        // SAFETY: this only makes a pointer. No command reads the data yet.
        Some(unsafe { (*contents.0.get()).as_mut_ptr() }.cast())
    }

    /// Hands out the commands so far.
    pub fn finish(&mut self) -> Vec<Command> {
        self.mapped.clear();
        std::mem::take(&mut self.commands)
    }
}
