//! A recording, loaded for replay.

use crate::{
    Call, Contents, End, FILE_NAME, Info, Moment, Object, Part, Reader, Record,
    shaders::{self, Shader},
};
use ffxivk_cmd_ir::{
    Address, CommandType, Memory,
    command::DrawIndexed,
    object::{BUFFERED, IndexBuffer, VertexBuffer},
    queue::Queue,
    state::VertexStream,
};
use memmap2::Mmap;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io,
    ops::Range,
    path::Path,
};

pub struct Recording {
    file: Mmap,
    pub info: Info,
    /// Where in the file the game's memory is, by address. Regions may overlap.
    memory: BTreeMap<u64, Range<usize>>,
    /// The longest region.
    longest: u64,
    /// By address, in the order in which the calls need them.
    pub objects: Vec<Object>,
    contents: HashMap<(u64, Moment), (Vec<Part>, Range<usize>)>,
    calls: Vec<(Call, Range<usize>)>,
    /// `None` when the recording was cut short.
    pub end: Option<End>,
    buffered_frame: Option<u32>,
    /// By the address of the D3D11 object. Empty when the table of shaders is missing.
    pub shaders: HashMap<u64, Shader>,
}

impl Recording {
    pub fn load(directory: &Path) -> io::Result<Self> {
        // SAFETY: the file is only read, and nothing changes a finished recording.
        let file = unsafe { Mmap::map(&File::open(directory.join(FILE_NAME))?) }?;
        let mut info = None;
        let mut memory: BTreeMap<u64, Range<usize>> = BTreeMap::new();
        let mut longest = 0;
        let mut objects = Vec::new();
        let mut contents = HashMap::new();
        let mut calls = Vec::new();
        let mut end = None;
        let mut buffered_frame = None;
        for record in Reader::new(&file)? {
            let (record, data) = record?;
            let start = data.as_ptr().addr() - file.as_ptr().addr();
            let range = start..start + data.len();
            match record {
                Record::Info(found) => info = Some(found),
                Record::Memory { address } => {
                    longest = longest.max(data.len() as u64);
                    let kept = memory.entry(address).or_default();
                    if kept.len() < range.len() {
                        *kept = range;
                    }
                }
                Record::Object(object) => objects.push(object),
                Record::Contents(Contents {
                    resource,
                    moment,
                    parts,
                }) => {
                    contents.insert((resource, moment), (parts, range));
                }
                Record::Call(call) => calls.push((call, range)),
                Record::End(found) => end = Some(found),
                Record::BufferedFrame(found) => buffered_frame = Some(found),
            }
        }
        Ok(Self {
            info: info.ok_or_else(|| io::Error::other("the recording has no beginning"))?,
            memory,
            longest,
            objects,
            contents,
            calls,
            end,
            buffered_frame,
            shaders: if directory.join(shaders::TABLE).exists() {
                shaders::load(directory)?
            } else {
                HashMap::new()
            },
            file,
        })
    }

    /// The commands that `ProcessCommands` got.
    pub const fn queue(&self) -> Queue {
        Queue {
            device: Address(self.info.device),
            entries: Address(self.info.entries),
            entry_count: self.info.entry_count,
        }
    }

    /// Which of the engine's buffers belong to this frame. Older recordings do not say, but their calls only refer to
    /// those. `None` when that leaves more than one, or none.
    pub fn buffered_frame(&self) -> Option<usize> {
        if let Some(frame) = self.buffered_frame {
            return Some(frame as usize);
        }
        let known: HashSet<u64> = self.objects.iter().map(|object| object.address).collect();
        let mut found = [0_usize; BUFFERED];
        let mut count = |buffers: Option<[Address; BUFFERED]>| {
            for (count, buffer) in found.iter_mut().zip(buffers.into_iter().flatten()) {
                *count += usize::from(known.contains(&buffer.0));
            }
        };
        for command in crate::queue::commands(self).unwrap_or_default() {
            if !matches!(
                command.kind,
                CommandType::DrawIndexed | CommandType::DrawIndexedInstanced
            ) {
                continue;
            }
            let Some(draw) = self.value::<DrawIndexed>(command.payload) else {
                continue;
            };
            let indices = self.value::<IndexBuffer>(draw.state.index_buffer);
            count(indices.map(|indices| indices.buffers));
            let streams = self
                .array::<VertexStream>(draw.state.vertex_streams, draw.state.vertex_stream_count);
            for stream in streams.unwrap_or_default() {
                let vertices = self.value::<VertexBuffer>(stream.buffer);
                count(vertices.map(|vertices| vertices.buffers));
            }
        }
        let most = found.iter().copied().max()?;
        let mut best = (0..BUFFERED).filter(|frame| found[*frame] == most);
        best.next().filter(|_| best.next().is_none())
    }

    /// All that was saved of the game's memory, by address. Regions may overlap.
    pub fn regions(&self) -> impl Iterator<Item = (u64, &[u8])> {
        self.memory
            .iter()
            .map(|(address, range)| (*address, &self.file[range.clone()]))
    }

    /// The calls in order, each with its data.
    pub fn calls(&self) -> impl ExactSizeIterator<Item = (&Call, &[u8])> {
        self.calls
            .iter()
            .map(|(call, range)| (call, &self.file[range.clone()]))
    }

    /// The parts of a resource with their data.
    pub fn contents(&self, resource: u64, moment: Moment) -> Option<Vec<(Part, &[u8])>> {
        let (parts, range) = self.contents.get(&(resource, moment))?;
        let mut data = &self.file[range.clone()];
        parts
            .iter()
            .map(|part| {
                let (part_data, rest) = data.split_at_checked(part.size as usize)?;
                data = rest;
                Some((*part, part_data))
            })
            .collect()
    }
}

/// What the game's memory held.
impl Memory for Recording {
    fn bytes(&self, address: Address, size: usize) -> Option<&[u8]> {
        let earliest = address.0.saturating_sub(self.longest);
        self.memory
            .range(earliest..=address.0)
            .rev()
            .find_map(|(start, range)| {
                let from = (address.0 - start) as usize;
                self.file[range.clone()].get(from..from.checked_add(size)?)
            })
    }
}
