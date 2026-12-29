//! Which steps of a frame have to wait for others.
//!
//! D3D11 promises that everything happens in order. The GPU needs to be told where that matters: where one step reads what
//! another wrote, or writes what another read or wrote. Images stay in one layout, so a barrier does not have to name them:
//! it is about all memory, but only about some ways to use it.

use ash::vk;

/// A way in which the GPU uses a resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Use {
    /// As a render target, which is read, too.
    Color,
    Depth,
    /// By the shaders from vertices to triangles.
    ReadByGeometry,
    ReadByPixels,
    ReadByCompute,
    WrittenByCompute,
    CopySource,
    CopyTarget,
    /// Group counts.
    Arguments,
    /// Vertices and indices.
    Vertices,
}

impl Use {
    const ALL: [Self; 10] = [
        Self::Color,
        Self::Depth,
        Self::ReadByGeometry,
        Self::ReadByPixels,
        Self::ReadByCompute,
        Self::WrittenByCompute,
        Self::CopySource,
        Self::CopyTarget,
        Self::Arguments,
        Self::Vertices,
    ];

    pub const fn writes(self) -> bool {
        matches!(
            self,
            Self::Color | Self::Depth | Self::WrittenByCompute | Self::CopyTarget
        )
    }

    const fn bit(self) -> u16 {
        1 << self as u8
    }

    fn stages(self) -> vk::PipelineStageFlags2 {
        use vk::PipelineStageFlags2 as Stages;
        match self {
            Self::Color => Stages::COLOR_ATTACHMENT_OUTPUT,
            Self::Depth => Stages::EARLY_FRAGMENT_TESTS | Stages::LATE_FRAGMENT_TESTS,
            Self::ReadByGeometry => Stages::PRE_RASTERIZATION_SHADERS,
            Self::ReadByPixels => Stages::FRAGMENT_SHADER,
            Self::ReadByCompute | Self::WrittenByCompute => Stages::COMPUTE_SHADER,
            Self::CopySource | Self::CopyTarget => Stages::ALL_TRANSFER,
            Self::Arguments => Stages::DRAW_INDIRECT,
            Self::Vertices => Stages::VERTEX_INPUT,
        }
    }

    fn access(self) -> vk::AccessFlags2 {
        use vk::AccessFlags2 as Access;
        match self {
            Self::Color => Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE,
            Self::Depth => {
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE
            }
            Self::ReadByGeometry | Self::ReadByPixels | Self::ReadByCompute => {
                Access::SHADER_READ | Access::UNIFORM_READ
            }
            Self::WrittenByCompute => Access::SHADER_READ | Access::SHADER_WRITE,
            Self::CopySource => Access::TRANSFER_READ,
            // A copy from one part of a resource to another reads it, too.
            Self::CopyTarget => Access::TRANSFER_READ | Access::TRANSFER_WRITE,
            Self::Arguments => Access::INDIRECT_COMMAND_READ,
            Self::Vertices => Access::VERTEX_ATTRIBUTE_READ | Access::INDEX_READ,
        }
    }
}

const USES: usize = Use::ALL.len();

/// The number of a step, counted over all frames. Zero is before the first.
type Number = u64;

/// When a resource was last used in which way.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Uses {
    /// The last time that it was written, in any way. Most textures never are. It is next to those of `last` that every draw
    /// looks at.
    written: Number,
    last: [Number; USES],
}

impl Uses {
    /// The last step that used it in any way. Zero if none did.
    pub fn latest(&self) -> Number {
        self.last.into_iter().fold(self.written, Number::max)
    }
}

/// A set of uses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Set(u16);

impl Set {
    fn uses(self) -> impl Iterator<Item = Use> {
        Use::ALL
            .into_iter()
            .filter(move |one| self.0 & one.bit() != 0)
    }
}

/// What a step waits for: uses of steps before it, and those of its own and of later steps that wait.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Barrier {
    before: Set,
    after: Set,
}

impl Barrier {
    pub const fn is_empty(&self) -> bool {
        self.after.0 == 0
    }

    pub fn memory(&self) -> vk::MemoryBarrier2<'static> {
        let mut barrier = vk::MemoryBarrier2::default();
        for one in self.before.uses() {
            barrier.src_stage_mask |= one.stages();
            // Only writes have to be made visible. For the rest it is enough to wait.
            if one.writes() {
                barrier.src_access_mask |= one.access();
            }
        }
        for one in self.after.uses() {
            barrier.dst_stage_mask |= one.stages();
            barrier.dst_access_mask |= one.access();
        }
        barrier
    }
}

/// Keeps track of the barriers. It goes on from frame to frame, because the queue does.
pub struct Tracker {
    step: Number,
    /// By the first use and then the second: the last step with a barrier between the two in front of it.
    barriers: [[Number; USES]; USES],
}

impl Default for Tracker {
    fn default() -> Self {
        Self {
            step: 1,
            barriers: [[0; USES]; USES],
        }
    }
}

/// A resource that a step writes and uses in another way, too. No order would be right.
#[derive(Debug)]
pub struct Conflict;

impl Tracker {
    /// The number of the current step.
    pub const fn step(&self) -> Number {
        self.step
    }

    /// Notes that the current step uses a resource, and adds what that has to wait for to the step's barrier. After a
    /// conflict, that can be more than it needs, and the resource is as it was.
    pub fn note(&self, uses: &mut Uses, now: Use, barrier: &mut Barrier) -> Result<(), Conflict> {
        if uses.last[now as usize] == self.step {
            return Ok(());
        }
        if !now.writes() && uses.written == 0 {
            uses.last[now as usize] = self.step;
            return Ok(());
        }
        for before in Use::ALL {
            let last = uses.last[before as usize];
            if last == 0 || !(before.writes() || now.writes()) {
                continue;
            }
            if last == self.step {
                return Err(Conflict);
            }
            if self.barriers[before as usize][now as usize] <= last {
                barrier.before.0 |= before.bit();
                barrier.after.0 |= now.bit();
            }
        }
        if now.writes() {
            uses.written = self.step;
        }
        uses.last[now as usize] = self.step;
        Ok(())
    }

    /// Whether the current step writes to a resource.
    pub const fn is_written(&self, uses: &Uses) -> bool {
        uses.written == self.step
    }

    /// The same as [`Self::note`] for a part of a resource, when the current step uses another part of it in another way.
    pub fn note_apart(&self, uses: &mut Uses, now: Use, barrier: &mut Barrier) {
        for before in Use::ALL {
            let last = uses.last[before as usize];
            if last == 0 || !(before.writes() || now.writes()) {
                continue;
            }
            // What the current step does with the other part hides when that use was before it.
            if last == self.step || self.barriers[before as usize][now as usize] <= last {
                barrier.before.0 |= before.bit();
                barrier.after.0 |= now.bit();
            }
        }
        if now.writes() {
            uses.written = self.step;
        }
        uses.last[now as usize] = self.step;
    }

    /// Goes on after a step that failed, and that nobody runs. Some resources can have it as their last use. They wait for
    /// what was before it all the same, because no barrier was noted.
    pub const fn skip(&mut self) {
        self.step += 1;
    }

    /// Ends the current step, which has this barrier in front of it.
    pub fn next(&mut self, barrier: &Barrier) {
        for before in barrier.before.uses() {
            for after in barrier.after.uses() {
                self.barriers[before as usize][after as usize] = self.step;
            }
        }
        self.step += 1;
    }
}
