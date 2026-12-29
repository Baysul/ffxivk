//! Questions to the GPU: how many samples pass the depth test, and what time it is.

use crate::{
    Device, Result,
    device::{Garbage, lock},
    turn::{Held, Turn},
};
use ash::vk;
use ffxivk_gpu::gpu::Gpu;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Counts samples.
    Occlusion,
    /// In nanoseconds.
    Timestamp,
}

/// The most answers of one query. One that never ends would need more and more.
pub(crate) const MOST_OF_ONE: usize = 512;

/// How many answers of a kind there can be at once.
const MOST: u32 = 4096;

struct Pool {
    handle: vk::QueryPool,
    free: Mutex<Vec<u32>>,
}

impl Pool {
    fn new(gpu: &Gpu, kind: vk::QueryType) -> Result<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(kind)
            .query_count(MOST);
        Ok(Self {
            // SAFETY: the info is complete.
            handle: unsafe { gpu.device().create_query_pool(&info, None) }?,
            free: Mutex::new((0..MOST).rev().collect()),
        })
    }
}

pub(crate) struct Pools {
    occlusion: Pool,
    timestamp: Pool,
}

impl Pools {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            occlusion: Pool::new(gpu, vk::QueryType::OCCLUSION)?,
            timestamp: Pool::new(gpu, vk::QueryType::TIMESTAMP)?,
        })
    }

    const fn of(&self, kind: Kind) -> &Pool {
        match kind {
            Kind::Occlusion => &self.occlusion,
            Kind::Timestamp => &self.timestamp,
        }
    }

    /// The GPU is done with this one.
    pub fn give_back(&self, kind: Kind, number: u32) {
        lock(&self.of(kind).free).push(number);
    }
}

/// One number that the GPU writes.
pub(crate) struct Answer {
    device: &'static Device,
    kind: Kind,
    pub pool: vk::QueryPool,
    pub number: u32,
}

impl Drop for Answer {
    fn drop(&mut self) {
        self.device
            .discard([Garbage::Answer(self.kind, self.number)]);
    }
}

impl Device {
    pub(crate) fn answer(&'static self, kind: Kind) -> Result<Arc<Answer>> {
        let pool = self.queries.of(kind);
        let number = lock(&pool.free).pop().ok_or("too many open queries")?;
        // SAFETY: the GPU is done with it, or never had it, and nobody else has it.
        unsafe { self.gpu.device().reset_query_pool(pool.handle, number, 1) };
        Ok(Arc::new(Answer {
            device: self,
            kind,
            pool: pool.handle,
            number,
        }))
    }
}

/// `ID3D11Query`, for the kinds that the GPU has to answer.
pub struct Query {
    pub kind: Kind,
    /// Their sum is the result. An occlusion query has several if other ones begin or end in between, or if commands are
    /// submitted.
    pub(crate) answers: Held<Vec<Arc<Answer>>>,
    /// The result, once somebody asked for it. The answers are free again then.
    known: Held<Option<u64>>,
}

impl Query {
    pub const fn new(kind: Kind) -> Self {
        Self {
            kind,
            answers: Held::new(Vec::new()),
            known: Held::new(None),
        }
    }

    /// Asks anew.
    pub(crate) fn restart(&self, turn: &mut Turn, answers: Vec<Arc<Answer>>) {
        *self.answers.get_mut(turn) = answers;
        *self.known.get_mut(turn) = None;
    }

    /// The GPU has to be done with the frame in which it ended.
    pub fn result(&self, turn: &mut Turn) -> Result<u64> {
        if let Some(known) = *self.known.get(turn) {
            return Ok(known);
        }
        let mut sum = 0;
        for answer in self.answers.get(turn) {
            let mut value = [0_u64];
            // SAFETY: the pool is alive, and it was reset before the GPU wrote to it.
            unsafe {
                answer.device.gpu.device().get_query_pool_results(
                    answer.pool,
                    answer.number,
                    &mut value,
                    vk::QueryResultFlags::TYPE_64,
                )
            }?;
            sum += match self.kind {
                Kind::Occlusion => value[0],
                Kind::Timestamp => answer.device.gpu.nanoseconds(value[0]),
            };
        }
        self.answers.get_mut(turn).clear();
        *self.known.get_mut(turn) = Some(sum);
        Ok(sum)
    }
}
