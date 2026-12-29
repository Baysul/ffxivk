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
    /// How many of them are for [`When::Soon`] and [`When::Later`].
    running_soon: usize,
    running_later: usize,
}

impl Jobs {
    fn next(&mut self) -> Option<(When, Job)> {
        if let Some(job) = self.waiting[When::Now as usize].pop_front() {
            return Some((When::Now, job));
        }
        if self.running_soon < MOST_SOON
            && let Some(job) = self.waiting[When::Soon as usize].pop_front()
        {
            return Some((When::Soon, job));
        }
        if self.running_later < MOST_LATER
            && let Some(job) = self.waiting[When::Later as usize].pop_front()
        {
            return Some((When::Later, job));
        }
        None
    }

    fn has_runnable(&self) -> bool {
        !self.waiting[When::Now as usize].is_empty()
            || (self.running_soon < MOST_SOON && !self.waiting[When::Soon as usize].is_empty())
            || (self.running_later < MOST_LATER && !self.waiting[When::Later as usize].is_empty())
    }
}

#[derive(Default)]
pub(crate) struct Workers {
    jobs: Mutex<Jobs>,
    added: Condvar,
    done: Condvar,
}

/// Cores that are left for the game.
const SPARE_CORES: usize = 2;
/// The most jobs for [`When::Soon`] at once, so shader compilation at startup does not starve the game or plugins.
const MOST_SOON: usize = 4;
/// The most jobs for [`When::Later`] at once. Nobody waits for them, and the game needs its cores when a scene starts.
const MOST_LATER: usize = 2;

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
            if let Some((when, job)) = jobs.next() {
                jobs.running += 1;
                match when {
                    When::Now => {}
                    When::Soon => jobs.running_soon += 1,
                    When::Later => jobs.running_later += 1,
                }
                drop(jobs);
                job(device);
                jobs = lock(&self.jobs);
                jobs.running -= 1;
                match when {
                    When::Now => {}
                    When::Soon => jobs.running_soon -= 1,
                    When::Later => jobs.running_later -= 1,
                }
                if jobs.has_runnable() {
                    self.added.notify_one();
                }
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
