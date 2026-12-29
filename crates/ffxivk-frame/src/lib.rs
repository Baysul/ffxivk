//! A recorded frame: the render command queue as the game handed it over, every D3D11 call the game made of it, and
//! what the resources held before and after.
//!
//! A recording is a file of its own, `frame.bin`, next to the shader files it refers to; see [`shaders`]. It starts with
//! [`MAGIC`]. Records follow, each as two little-endian lengths (`u32` and `u64`), a [`Record`] in postcard form and raw
//! data. What the data is depends on the record.

pub mod call;
pub mod format;
pub mod pairing;
pub mod passes;
pub mod queue;
pub mod recording;
pub mod shaders;

pub use call::{Call, Stage};
use serde::{Deserialize, Serialize};
use std::io::{self, Write};

pub const MAGIC: [u8; 8] = *b"FFXIVKF1";
pub const FILE_NAME: &str = "frame.bin";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Record {
    /// Always the first record.
    Info(Info),
    /// The data is what the game's memory held at this address just before the queue ran.
    Memory { address: u64 },
    /// A D3D11 object that a call refers to, before the first such call.
    Object(Object),
    /// The data is the contents of a resource, one part after another.
    Contents(Contents),
    /// The data is only used by the calls that say so.
    Call(Call),
    /// Always the last record of a complete recording.
    End(End),
    /// Which of the engine's [buffered](ffxivk_cmd_ir::object::BUFFERED) objects belong to this frame. Older recordings do
    /// not have it.
    BufferedFrame(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Info {
    pub game_version: String,
    /// Where the game's executable was loaded.
    pub module_base: u64,
    /// The engine's device, its immediate context, and the list passed to `ProcessCommands`.
    pub device: u64,
    pub immediate_context: u64,
    pub entries: u64,
    pub entry_count: u32,
    /// File names of the modules in the process, to tell what else had its hands on the frame.
    pub modules: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Object {
    pub address: u64,
    pub kind: ObjectKind,
    /// For views, the resource they show.
    pub resource: u64,
    /// The structure that `GetDesc` returns, as laid out by d3d11.h. Empty for shaders and input layouts.
    #[serde(with = "serde_bytes")]
    pub description: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ObjectKind {
    Buffer,
    Texture1D,
    Texture2D,
    Texture3D,
    ShaderResourceView,
    RenderTargetView,
    DepthStencilView,
    UnorderedAccessView,
    Sampler,
    BlendState,
    DepthStencilState,
    RasterizerState,
    InputLayout,
    Shader(Stage),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contents {
    pub resource: u64,
    pub moment: Moment,
    /// By subresource index. A buffer has one.
    pub parts: Vec<Part>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Moment {
    /// Before anything in the queue touched the resource.
    Before,
    /// After the queue ran. Only for resources that it can have written to.
    After,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    pub row_pitch: u32,
    pub depth_pitch: u32,
    /// Bytes in the record's data.
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct End {
    pub calls: u64,
    /// Whatever keeps the recording from being complete.
    pub problems: Vec<String>,
}

pub struct Writer<W> {
    out: W,
}

impl<W: Write> Writer<W> {
    pub fn new(mut out: W) -> io::Result<Self> {
        out.write_all(&MAGIC)?;
        Ok(Self { out })
    }

    pub fn write(&mut self, record: &Record, data: &[u8]) -> io::Result<()> {
        self.begin(record, data.len() as u64)?;
        self.data(data)
    }

    /// Starts a record whose data follows in pieces through [`Self::data`], `length` bytes in all.
    pub fn begin(&mut self, record: &Record, length: u64) -> io::Result<()> {
        let record = postcard::to_stdvec(record).map_err(io::Error::other)?;
        self.out.write_all(&(record.len() as u32).to_le_bytes())?;
        self.out.write_all(&length.to_le_bytes())?;
        self.out.write_all(&record)
    }

    pub fn data(&mut self, data: &[u8]) -> io::Result<()> {
        self.out.write_all(data)
    }

    pub fn finish(mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// Goes through the records of a file in memory. Stops after the first error.
pub struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(file: &'a [u8]) -> io::Result<Self> {
        match file.strip_prefix(&MAGIC) {
            Some(rest) => Ok(Self { rest }),
            None => Err(invalid("not a recorded frame, or one of another version")),
        }
    }

    fn take(&mut self, length: u64) -> io::Result<&'a [u8]> {
        let (taken, rest) = usize::try_from(length)
            .ok()
            .and_then(|length| self.rest.split_at_checked(length))
            .ok_or_else(|| invalid("the recording ends in the middle of a record"))?;
        self.rest = rest;
        Ok(taken)
    }

    fn record(&mut self) -> io::Result<(Record, &'a [u8])> {
        let mut record_length = [0; 4];
        record_length.copy_from_slice(self.take(4)?);
        let mut data_length = [0; 8];
        data_length.copy_from_slice(self.take(8)?);
        let record = self.take(u32::from_le_bytes(record_length).into())?;
        let record = postcard::from_bytes(record).map_err(io::Error::other)?;
        Ok((record, self.take(u64::from_le_bytes(data_length))?))
    }
}

impl<'a> Iterator for Reader<'a> {
    type Item = io::Result<(Record, &'a [u8])>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let record = self.record();
        if record.is_err() {
            self.rest = &[];
        }
        Some(record)
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
