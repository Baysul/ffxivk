//! Builds the frame pass by pass, so that each one can be compared.

use super::{Result, objects::Table};
use ffxivk_backend::{
    Frame,
    builder::{Builder, Building},
    turn::Turn,
};
use ffxivk_cmd_ir::{
    Address, CommandType, Memory,
    command::Callback,
    context::{self, Bound, Context, CopyPart, Groups, Renderer},
    object::ShaderBuffer,
    queue::Command,
};
use ffxivk_frame::{Call, passes::Pass, recording::Recording};
use std::{iter::Peekable, ops::Range};

/// The recorded calls, which say what the engine uploads before each piece of work, and to which pass that belongs.
struct Passes<'a, C: Iterator> {
    builder: &'a mut Builder,
    turn: &'a mut Turn,
    recording: &'a Recording,
    table: &'a Table,
    calls: Peekable<C>,
    passes: &'a [Pass],
    /// Whether what a pass leaves is compared before the next one runs.
    are_compared: bool,
    /// The first step of each pass so far.
    starts: Vec<usize>,
}

/// Whether this call is a piece of work, which a command stands for.
const fn is_work(call: &Call) -> bool {
    matches!(
        call,
        Call::Draw { .. }
            | Call::DrawInstanced { .. }
            | Call::DrawIndexed { .. }
            | Call::DrawIndexedInstanced { .. }
            | Call::Dispatch { .. }
            | Call::DispatchIndirect { .. }
            | Call::ClearRenderTarget { .. }
            | Call::ClearDepthStencil { .. }
            | Call::CopyResource { .. }
            | Call::CopyRegion { .. }
    )
}

impl<'a, C: Iterator<Item = (usize, (&'a Call, &'a [u8]))>> Passes<'a, C> {
    fn building(&mut self) -> Building<'_, Recording, Table> {
        self.builder.with(self.turn, self.recording, self.table)
    }

    /// Uploads what the engine uploads before the next piece of work, and starts a new pass if it belongs to one.
    fn next(&mut self) -> Result<()> {
        loop {
            let (index, (call, data)) = self
                .calls
                .next()
                .ok_or("more work in the queue than in the calls")?;
            if is_work(call) {
                while self
                    .passes
                    .get(self.starts.len())
                    .is_some_and(|pass| *pass.calls.start() <= index)
                {
                    let start = self.builder.split(self.are_compared);
                    self.starts.push(start);
                }
                return Ok(());
            }
            match call {
                Call::Write { resource, .. }
                | Call::Update {
                    resource,
                    region: None,
                    ..
                } => {
                    let buffer = self.table.buffers.get(resource);
                    let buffer = buffer.ok_or("only buffers can be replaced so far")?;
                    buffer.replace(self.turn, data)?;
                }
                Call::Update { .. }
                | Call::ClearUnorderedAccessUint { .. }
                | Call::ClearUnorderedAccessFloat { .. }
                | Call::GenerateMips { .. } => {
                    return Err("no recorded frame has needed this so far".into());
                }
                _ => {}
            }
        }
    }
}

impl<'a, C: Iterator<Item = (usize, (&'a Call, &'a [u8]))>> Renderer for Passes<'a, C> {
    type Error = Box<dyn std::error::Error>;

    fn draw(&mut self, bound: &Bound, draw: context::Draw) -> Result<()> {
        self.next()?;
        self.building().draw(bound, draw)
    }

    fn dispatch(&mut self, bound: &Bound, groups: Groups) -> Result<()> {
        self.next()?;
        self.building().dispatch(bound, groups)
    }

    fn clear_color(&mut self, view: Address, color: [f32; 4]) -> Result<()> {
        self.next()?;
        self.building().clear_color(view, color)
    }

    fn clear_depth(
        &mut self,
        view: Address,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> Result<()> {
        self.next()?;
        self.building().clear_depth(view, depth, stencil)
    }

    fn copy_part(&mut self, copy: CopyPart) -> Result<()> {
        self.next()?;
        self.building().copy_part(copy)
    }

    fn copy_all(&mut self, destination: Address, source: Address) -> Result<()> {
        self.next()?;
        self.building().copy_all(destination, source)
    }

    fn callback(&mut self, bound: &Bound, callback: &Callback) -> Result<()> {
        self.building().callback(bound, callback)
    }

    fn other(&mut self, command: Command) -> Result<()> {
        if command.kind != CommandType::Query {
            return Err(format!("{:?} is not a part of any recording", command.kind).into());
        }
        Ok(())
    }
}

/// The whole frame, and the steps of each pass.
pub struct Built {
    pub frame: Frame,
    pub steps: Vec<Range<usize>>,
    pub mismatches: usize,
}

/// Runs the recorded queue, whose commands go to `renderer`. `frame` is the number of the engine's buffered frame.
fn run_queue<R: Renderer<Error = Box<dyn std::error::Error>>>(
    recording: &Recording,
    frame: usize,
    memory: &impl Memory,
    renderer: &mut R,
) -> Result<()> {
    let engine = Address(recording.info.immediate_context);
    let mut context = Context::new(ShaderBuffer::RECORDED);
    context.run(memory, &recording.queue(), engine, frame, renderer)
}

/// Builds the frame as the game's render thread would, with buffers as they are after all uploads. The GPU never gets it.
pub fn build_at_once(
    builder: &mut Builder,
    turn: &mut Turn,
    (recording, frame): (&Recording, usize),
    memory: &impl Memory,
    table: &Table,
) -> Result<Frame> {
    // SAFETY: the GPU has nothing to do.
    unsafe { builder.next_frame() };
    run_queue(
        recording,
        frame,
        memory,
        &mut builder.with(turn, memory, table),
    )?;
    builder.take()
}

pub fn build(
    builder: &mut Builder,
    turn: &mut Turn,
    (recording, frame): (&Recording, usize),
    table: &Table,
    passes: &[Pass],
    are_compared: bool,
) -> Result<Built> {
    let mut all = Passes {
        builder,
        turn,
        recording,
        table,
        calls: recording.calls().enumerate().peekable(),
        passes,
        are_compared,
        starts: Vec::new(),
    };
    run_queue(recording, frame, recording, &mut all)?;
    if let Some((index, _)) = all.calls.find(|(_, (call, _))| is_work(call)) {
        return Err(format!("call {index} and what follows are not in the queue").into());
    }
    let mut starts = all.starts;
    let mismatches = all.builder.mismatches;
    let frame = all.builder.take()?;
    starts.push(frame.steps.len());
    Ok(Built {
        frame,
        steps: starts.windows(2).map(|two| two[0]..two[1]).collect(),
        mismatches,
    })
}
