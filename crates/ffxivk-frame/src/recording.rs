//! A recording, loaded for replay.

use crate::{
    Call, Contents, End, FILE_NAME, Info, Moment, Object, Part, Reader, Record,
    shaders::{self, Shader},
};
use bytemuck::AnyBitPattern;
use ffxivk_cmd_ir::Address;
use memmap2::Mmap;
use std::{
    collections::{BTreeMap, HashMap},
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
            shaders: if directory.join(shaders::TABLE).exists() {
                shaders::load(directory)?
            } else {
                HashMap::new()
            },
            file,
        })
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

    /// What the game's memory held.
    pub fn bytes(&self, address: Address, size: usize) -> Option<&[u8]> {
        let earliest = address.0.saturating_sub(self.longest);
        self.memory
            .range(earliest..=address.0)
            .rev()
            .find_map(|(start, range)| {
                let from = (address.0 - start) as usize;
                self.file[range.clone()].get(from..from.checked_add(size)?)
            })
    }

    pub fn value<T: AnyBitPattern>(&self, address: Address) -> Option<T> {
        self.bytes(address, size_of::<T>())
            .map(bytemuck::pod_read_unaligned)
    }

    /// `None` when any of the items is missing. A count of zero needs no address.
    pub fn array<T: AnyBitPattern>(&self, address: Address, count: u32) -> Option<Vec<T>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let bytes = self.bytes(address, count as usize * size_of::<T>())?;
        Some(
            bytes
                .chunks_exact(size_of::<T>())
                .map(bytemuck::pod_read_unaligned)
                .collect(),
        )
    }
}
