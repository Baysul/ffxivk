//! Checks on the CPU that what draws and dispatches read is there, before the GPU gets to see them. What shaders read
//! through descriptors is checked by the GPU.

use super::{
    Result,
    objects::{Objects, Origin},
    prepare::{Draw, Groups, Prepared, Step, StreamRead},
};
use ash::vk;
use ffxivk_frame::{Moment, passes::Pass, recording::Recording};
use ffxivk_gpu::memory::Slice;
use std::collections::{BTreeMap, HashMap};

/// The most groups of a dispatch in one direction, on every device.
const MOST_GROUPS: u32 = 65535;
/// More groups than this in one dispatch have to be a mistake: it is twice the pixels of the screen. They would keep the
/// GPU busy for so long that the kernel resets it.
const MOST_GROUPS_IN_ALL: u64 = 1 << 22;

/// What the slices hold that buffers have been in, by address.
pub struct Contents<'a> {
    slices: HashMap<u64, &'a [u8]>,
}

impl<'a> Contents<'a> {
    pub fn new(objects: &Objects<'_>, recording: &'a Recording) -> Self {
        let calls: Vec<_> = recording.calls().map(|(_, data)| data).collect();
        let data = |origin: &Origin| match origin {
            Origin::Before(buffer) => recording
                .contents(*buffer, Moment::Before)
                .map(|parts| parts[0].1),
            Origin::Call(call) => calls.get(*call).copied(),
        };
        let slices = objects.placed.iter();
        Self {
            slices: slices
                .filter_map(|(origin, slice)| Some((slice.address, data(origin)?)))
                .collect(),
        }
    }

    fn of(&self, slice: &Slice) -> Option<&'a [u8]> {
        self.slices.get(&slice.address).copied()
    }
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

pub fn check(prepared: &Prepared, contents: &Contents<'_>) -> Report {
    let mut report = Report::default();
    let mut numbers = Numbers::new();
    for (pass, steps) in prepared.steps.iter().enumerate() {
        let mut number = 0;
        for step in steps {
            match step {
                Step::Render { draws, .. } => {
                    for draw in &prepared.draws[draws.clone()] {
                        let place = format!("pass {pass}, draw {number}");
                        number += 1;
                        report.checked += 1;
                        vertices(prepared, contents, draw, &mut numbers, &place, &mut report);
                    }
                }
                Step::Dispatch { groups, .. } => {
                    let place = format!("pass {pass}");
                    report.checked += 1;
                    match groups {
                        Groups::Direct(groups) if !is_sane(*groups) => {
                            report.add("too many groups".into(), &place);
                        }
                        Groups::Indirect { slice, offset, .. }
                            if offset % 4 != 0 || offset + 12 > slice.size =>
                        {
                            report.add("group counts past the end of their buffer".into(), &place);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    report
}

fn is_sane(groups: [u32; 3]) -> bool {
    let all: u64 = groups.iter().map(|count| u64::from(*count)).product();
    groups.iter().all(|count| *count <= MOST_GROUPS) && all <= MOST_GROUPS_IN_ALL
}

/// Checks the group counts that a pass is about to take from a buffer. Shaders wrote them, so this has to wait until the
/// passes before are done.
pub fn check_indirect(objects: &mut Objects<'_>, pass: &Pass, steps: &[Step]) -> Result<()> {
    for step in steps {
        let Step::Dispatch {
            groups: Groups::Indirect { buffer, offset, .. },
            ..
        } = step
        else {
            continue;
        };
        if pass.writes.contains(buffer) {
            return Err("a pass that writes its own group counts".into());
        }
        let contents = objects.read([*buffer].into_iter())?;
        let (counts, _) = contents[buffer][*offset as usize..].as_chunks();
        let counts = [0, 1, 2].map(|at| u32::from_le_bytes(counts[at]));
        if !is_sane(counts) {
            return Err(format!("{counts:?} groups").into());
        }
    }
    Ok(())
}

/// Checks that the indices are there, and the vertices that they name.
fn vertices(
    prepared: &Prepared,
    contents: &Contents<'_>,
    draw: &Draw,
    numbers: &mut Numbers,
    place: &str,
    report: &mut Report,
) {
    let counts = &draw.counts;
    if counts.vertices == 0 || counts.instances == 0 {
        return;
    }
    let [first_vertex, last_vertex] = if let Some(indices) = &draw.indices {
        let width: u64 = if indices.kind == vk::IndexType::UINT32 {
            4
        } else {
            2
        };
        let start = indices.offset + u64::from(counts.first) * width;
        let bytes = counts.vertices as usize * width as usize;
        let restarts = matches!(
            draw.topology,
            vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::LINE_STRIP
        );
        let key = (indices.slice.address, start, bytes, indices.kind, restarts);
        let range = *numbers.entry(key).or_insert_with(|| {
            let start = start as usize;
            let data = contents.of(&indices.slice)?.get(start..start + bytes)?;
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
        [first, first + i64::from(counts.vertices) - 1]
    };
    let first_instance = i64::from(counts.first_instance);
    let last_instance = first_instance + i64::from(counts.instances) - 1;
    for StreamRead {
        binding,
        per_instance,
        bytes,
    } in &prepared.reads[draw.pipeline]
    {
        let [first, last] = if *per_instance {
            [first_instance, last_instance]
        } else {
            [first_vertex, last_vertex]
        };
        let stream = draw.vertex_buffers.start + *binding as usize;
        let Some(stream) = prepared.vertex_buffers[..draw.vertex_buffers.end].get(stream) else {
            report.add(format!("stream {binding} is not bound"), place);
            continue;
        };
        let end = last * stream.stride as i64 + i64::from(*bytes);
        if first < 0 || end > stream.size as i64 {
            report.add(
                format!("stream {binding} read outside of it"),
                &format!(
                    "{place}: {} vertices, numbers {first} to {last}, stride {}, size {}, attribute end {bytes}",
                    counts.vertices, stream.stride, stream.size
                ),
            );
        }
    }
}
