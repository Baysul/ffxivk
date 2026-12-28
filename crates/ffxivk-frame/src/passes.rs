//! Splits a frame into passes, with the resources that each one reads and writes.

use crate::{Call, ObjectKind, Stage, recording::Recording};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::RangeInclusive,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Work {
    /// Draws and clears with the same render targets.
    Draws,
    Dispatch,
    /// A copy or an upload to a texture.
    Copy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pass {
    pub work: Work,
    /// From the first draw, dispatch, clear or copy to the last, by index among the calls.
    pub calls: RangeInclusive<usize>,
    pub draws: usize,
    /// The resources that are bound to be read, whether or not the shaders do. Constants, vertices and indices are left
    /// out.
    pub reads: BTreeSet<u64>,
    /// The resources that can be written to.
    pub writes: BTreeSet<u64>,
    pub shaders: BTreeSet<(Stage, u64)>,
}

/// The file that holds what a resource contained after a pass, all parts in order and without padding.
pub fn reference_file(pass: usize, resource: u64) -> String {
    format!("{pass:03}-{resource:x}.bin")
}

#[derive(Default)]
struct State {
    shaders: BTreeMap<Stage, u64>,
    /// By stage and slot.
    views: BTreeMap<(Stage, u32), u64>,
    unordered: BTreeMap<u32, u64>,
    targets: Vec<u64>,
    depth: u64,
}

impl State {
    /// The shaders that a draw or a dispatch runs.
    fn running(&self, compute: bool) -> impl Iterator<Item = (Stage, u64)> {
        self.shaders
            .iter()
            .map(|(stage, shader)| (*stage, *shader))
            .filter(move |(stage, shader)| *shader != 0 && (*stage == Stage::Compute) == compute)
    }
}

pub fn passes(recording: &Recording) -> Vec<Pass> {
    let shown: HashMap<u64, u64> = recording
        .objects
        .iter()
        .filter(|object| object.resource != 0)
        .map(|object| (object.address, object.resource))
        .collect();
    let is_texture: HashMap<u64, bool> = recording
        .objects
        .iter()
        .map(|object| {
            let texture = matches!(
                object.kind,
                ObjectKind::Texture1D | ObjectKind::Texture2D | ObjectKind::Texture3D
            );
            (object.address, texture)
        })
        .collect();
    let resource = |view: &u64| shown.get(view).copied();

    let mut passes: Vec<Pass> = Vec::new();
    let mut state = State::default();
    for (index, (call, _)) in recording.calls().enumerate() {
        let (work, reads, writes, compute) = match call {
            Call::ClearState => {
                state = State::default();
                continue;
            }
            Call::SetShader { stage, shader } => {
                state.shaders.insert(*stage, *shader);
                continue;
            }
            Call::SetShaderResources {
                stage,
                first,
                views,
            } => {
                for (slot, view) in (*first..).zip(views) {
                    state.views.insert((*stage, slot), *view);
                }
                continue;
            }
            Call::SetUnorderedAccessViews { first, views, .. } => {
                for (slot, view) in (*first..).zip(views) {
                    state.unordered.insert(slot, *view);
                }
                continue;
            }
            Call::SetRenderTargets { targets, depth } => {
                state.targets.clone_from(targets);
                state.depth = *depth;
                continue;
            }
            Call::Draw { .. }
            | Call::DrawIndexed { .. }
            | Call::DrawInstanced { .. }
            | Call::DrawIndexedInstanced { .. } => {
                let writes = state.targets.iter().chain([&state.depth]);
                (
                    Work::Draws,
                    Vec::new(),
                    writes.filter_map(resource).collect(),
                    Some(false),
                )
            }
            Call::Dispatch { .. } | Call::DispatchIndirect { .. } => {
                let writes = state.unordered.values().filter_map(resource).collect();
                let reads = match call {
                    Call::DispatchIndirect { arguments, .. } => vec![*arguments],
                    _ => Vec::new(),
                };
                (Work::Dispatch, reads, writes, Some(true))
            }
            Call::ClearRenderTarget { view, .. } | Call::ClearDepthStencil { view, .. } => (
                Work::Draws,
                Vec::new(),
                Vec::from_iter(resource(view)),
                None,
            ),
            Call::ClearUnorderedAccessUint { view, .. }
            | Call::ClearUnorderedAccessFloat { view, .. }
            | Call::GenerateMips { view } => {
                (Work::Copy, Vec::new(), Vec::from_iter(resource(view)), None)
            }
            Call::CopyResource {
                destination,
                source,
            }
            | Call::CopyRegion {
                destination,
                source,
                ..
            } => (Work::Copy, vec![*source], vec![*destination], None),
            Call::Update { resource, .. } if is_texture.get(resource) == Some(&true) => {
                (Work::Copy, Vec::new(), vec![*resource], None)
            }
            _ => continue,
        };
        let continues = passes.last().is_some_and(|pass| {
            pass.work == Work::Draws
                && work == Work::Draws
                && writes.iter().all(|resource| pass.writes.contains(resource))
        });
        if !continues {
            passes.push(Pass {
                work,
                calls: index..=index,
                draws: 0,
                reads: BTreeSet::new(),
                writes: BTreeSet::new(),
                shaders: BTreeSet::new(),
            });
        }
        let Some(pass) = passes.last_mut() else {
            continue;
        };
        pass.calls = *pass.calls.start()..=index;
        pass.reads.extend(reads);
        pass.writes.extend(writes);
        if let Some(compute) = compute {
            pass.draws += 1;
            for (stage, shader) in state.running(compute) {
                pass.shaders.insert((stage, shader));
                let views = state.views.range((stage, 0)..=(stage, u32::MAX));
                pass.reads
                    .extend(views.filter_map(|(_, view)| resource(view)));
            }
        }
    }
    passes
}
