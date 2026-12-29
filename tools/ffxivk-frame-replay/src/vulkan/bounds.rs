//! Checks on the CPU that what draws and dispatches read is there, before the GPU gets to see them. What shaders read
//! through descriptors is checked by the GPU.

use super::Result;
use ash::vk;
use ffxivk_backend::{
    Frame,
    frame::{Draw, Groups, Step, Work},
    pipelines::StreamRead,
};
use ffxivk_gpu::{group_counts, memory::Slice};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
};

/// What a buffer holds now.
///
/// # Safety
/// The GPU is not writing to it, and it is in memory that the CPU can reach.
unsafe fn contents(slice: &Slice) -> &[u8] {
    // SAFETY: the caller guarantees it.
    unsafe { slice.read() }
}

/// Problems by kind, with how often each occurs and where first.
#[derive(Default)]
pub struct Report {
    pub problems: BTreeMap<String, (usize, String)>,
    pub checked: usize,
}

impl Report {
    fn add(&mut self, what: String, place: &str) {
        self.problems
            .entry(what)
            .or_insert_with(|| (0, place.to_owned()))
            .0 += 1;
    }
}

/// The least and the greatest vertex number of index data, by the address of its buffer, its place in there, its size, its
/// type and whether the highest number restarts a strip. `None` when the data is not all there.
type Numbers = HashMap<(u64, u64, usize, vk::IndexType, bool), Option<[u32; 2]>>;

/// Checks the steps of each pass.
///
/// # Safety
/// The GPU has nothing to do.
pub unsafe fn check(frame: &Frame, passes: &[Range<usize>]) -> Report {
    let mut report = Report::default();
    let mut numbers = Numbers::new();
    for (pass, steps) in passes.iter().enumerate() {
        let mut number = 0;
        for step in &frame.steps[steps.clone()] {
            match &step.work {
                Work::Render { draws, .. } => {
                    for draw in &frame.draws[draws.clone()] {
                        let place = format!("pass {pass}, draw {number}");
                        number += 1;
                        report.checked += 1;
                        // SAFETY: the caller guarantees it.
                        unsafe { vertices(frame, draw, &mut numbers, &place, &mut report) };
                    }
                }
                Work::Dispatch { groups, .. } => {
                    report.checked += 1;
                    if let Groups::Direct(groups) = groups
                        && !group_counts::fits(*groups)
                    {
                        report.add("too many groups".into(), &format!("pass {pass}"));
                    }
                }
                _ => {}
            }
        }
    }
    report
}

/// Checks the group counts that a pass is about to take from a buffer. Shaders wrote them, so this has to wait until the
/// passes before are done.
///
/// # Safety
/// The GPU has nothing to do.
pub unsafe fn check_indirect(steps: &[Step]) -> Result<()> {
    let mut has_run = false;
    for step in steps {
        match &step.work {
            Work::CheckGroups { .. } if has_run => {
                return Err("a pass that could write its own group counts".into());
            }
            Work::CheckGroups { asked, .. } => {
                // SAFETY: the caller guarantees it, and all buffers are in memory that the CPU can reach.
                let (counts, _) = unsafe { contents(asked) }.as_chunks();
                let counts = [0, 1, 2].map(|at| u32::from_le_bytes(counts[at]));
                if !group_counts::fits(counts) {
                    return Err(format!("{counts:?} groups").into());
                }
            }
            Work::Dispatch { .. } => has_run = true,
            _ => {}
        }
    }
    Ok(())
}

/// Checks that the indices are there, and the vertices that they name.
///
/// # Safety
/// The GPU has nothing to do.
unsafe fn vertices(
    frame: &Frame,
    draw: &Draw,
    numbers: &mut Numbers,
    place: &str,
    report: &mut Report,
) {
    let counts = &draw.counts;
    if counts.count == 0 || counts.instances == 0 {
        return;
    }
    let [first_vertex, last_vertex] = if let Some(indices) = &draw.indices {
        let width: u64 = if indices.kind == vk::IndexType::UINT32 {
            4
        } else {
            2
        };
        let start = u64::from(counts.first) * width;
        let bytes = counts.count as usize * width as usize;
        /// `D3D_PRIMITIVE_TOPOLOGY`
        const STRIPS: [u32; 2] = [3, 5];
        let restarts = STRIPS.contains(&draw.topology);
        let key = (indices.slice.address, start, bytes, indices.kind, restarts);
        let range = *numbers.entry(key).or_insert_with(|| {
            let start = start as usize;
            // SAFETY: the caller guarantees it, and all buffers are in memory that the CPU can reach.
            let data = unsafe { contents(&indices.slice) }.get(start..start + bytes)?;
            let highest = if width == 2 { 0xFFFF } else { u32::MAX };
            let numbers = data
                .chunks_exact(width as usize)
                .map(|bytes| match bytes {
                    [a, b] => u32::from(u16::from_le_bytes([*a, *b])),
                    [a, b, c, d] => u32::from_le_bytes([*a, *b, *c, *d]),
                    _ => unreachable!("an index has 2 or 4 bytes"),
                })
                .collect::<Vec<_>>();
            if !restarts && numbers.contains(&highest) {
                report.add("the highest index, which D3D11 cuts lists at".into(), place);
            }
            let numbers = numbers
                .into_iter()
                .filter(|number| !(restarts && *number == highest));
            Some(numbers.fold([u32::MAX, 0], |[least, most], number| {
                [least.min(number), most.max(number)]
            }))
        });
        let Some(range) = range else {
            report.add("indices past the end of their buffer".into(), place);
            return;
        };
        range.map(|number| i64::from(number) + i64::from(counts.base_vertex))
    } else {
        let first = i64::from(counts.first);
        [first, first + i64::from(counts.count) - 1]
    };
    let last_instance = i64::from(counts.instances) - 1;
    for StreamRead {
        stream: number,
        per_instance,
        bytes,
    } in &draw.pipeline.reads
    {
        let [first, last] = if *per_instance {
            [0, last_instance]
        } else {
            [first_vertex, last_vertex]
        };
        let streams = &frame.vertex_buffers[draw.vertex_buffers.clone()];
        let Some(stream) = streams.get(*number as usize) else {
            report.add(format!("stream {number} is not bound"), place);
            continue;
        };
        let end = last * stream.stride as i64 + i64::from(*bytes);
        if first < 0 || end > stream.slice.size as i64 {
            report.add(
                format!("stream {number} read outside of it"),
                &format!(
                    "{place}: {} vertices, numbers {first} to {last}, stride {}, size {}, attribute end {bytes}",
                    counts.count, stream.stride, stream.slice.size
                ),
            );
        }
    }
}
