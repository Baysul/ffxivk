//! Threads that compile shaders and pipelines.

use crate::device::{Device, lock};
use std::{
    collections::VecDeque,
    io,
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread,
};

type Job = Box<dyn FnOnce(&'static Device) + Send>;

/// When to do a job: those of an earlier kind go first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum When {
    /// Someone waits for it.
    Now,
    /// Someone will need it.
    Soon,
    /// It only makes things faster.
    Later,
}

#[derive(Default)]
struct Jobs {
    /// By [`When`].
    waiting: [VecDeque<Job>; 3],
    running: usize,
    /// How many of them are for [`When::Later`].
    running_later: usize,
}

#[derive(Default)]
pub(crate) struct Workers {
    jobs: Mutex<Jobs>,
    added: Condvar,
    done: Condvar,
}

/// Cores that are left for the game.
const SPARE_CORES: usize = 2;
/// The most jobs for [`When::Later`] at once. Nobody waits for them, and the game needs its cores when a scene starts.
const MOST_LATER: usize = 3;

impl Workers {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fails if not even one thread starts. With fewer than wanted, it only takes longer.
    pub fn start(&'static self, device: &'static Device) -> io::Result<()> {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        for number in 0..cores.saturating_sub(SPARE_CORES).max(1) {
            let started = thread::Builder::new()
                .name(format!("ffxivk-compile-{number}"))
                .spawn(move || self.work(device));
            if number == 0 {
                started?;
            }
        }
        Ok(())
    }

    fn work(&self, device: &'static Device) {
        let mut jobs = lock(&self.jobs);
        loop {
            let kinds = if jobs.running_later < MOST_LATER {
                3
            } else {
                2
            };
            let mut waiting = jobs.waiting[..kinds].iter_mut().enumerate();
            let next = waiting.find_map(|(kind, jobs)| Some((kind, jobs.pop_front()?)));
            if let Some((kind, job)) = next {
                let later = usize::from(kind == When::Later as usize);
                jobs.running += 1;
                jobs.running_later += later;
                drop(jobs);
                job(device);
                jobs = lock(&self.jobs);
                jobs.running -= 1;
                jobs.running_later -= later;
                self.done.notify_all();
            } else {
                jobs = wait(&self.added, jobs);
            }
        }
    }

    pub fn add(&self, when: When, job: impl FnOnce(&'static Device) + Send + 'static) {
        lock(&self.jobs).waiting[when as usize].push_back(Box::new(job));
        self.added.notify_one();
    }

    /// Waits until there is nothing left to do.
    pub fn finish(&self) {
        let mut jobs = lock(&self.jobs);
        while jobs.running != 0 || jobs.waiting.iter().any(|jobs| !jobs.is_empty()) {
            jobs = wait(&self.done, jobs);
        }
    }
}

fn wait<'a>(changed: &Condvar, jobs: MutexGuard<'a, Jobs>) -> MutexGuard<'a, Jobs> {
    changed.wait(jobs).unwrap_or_else(PoisonError::into_inner)
}
