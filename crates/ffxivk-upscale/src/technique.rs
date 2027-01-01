//! Antialiasing techniques that are files, so that one can be changed or added while the game runs.
//!
//! A technique is a few compute shaders that run one after the other, and the images that they need between them and from one frame to the
//! next. All of that is in one file. It begins with lines of text:
//!
//! ```text
//! ffxivk technique 1
//! name <what the player sees>
//! id <anything>
//! image <name> <format> <size> once|keep|pair
//! pass <shader> <size> [threads 32] reads <images> writes <images>
//! shader <name> <bytes>
//! data
//! ```
//!
//! The `id` can be left out. The renderer's log says it, so that whoever made the file finds the answer to it.
//!
//! After that come the SPIR-V codes of the shaders in the order of their lines. `tools/publish-technique.sh` makes such a file. Empty lines
//! and those with a `#` mean nothing here. The launcher shows the player what is after `# about:`, which should be one short line.
//!
//! - A size is that of the picture times a number (`1`, `2`, `1/2`), rounded up, or a fixed one (`8x8`).
//! - What is in an image that is there `once` only counts until the end of the frame. One to `keep` still has it in the next frame. A `pair`
//!   has two that take turns: `near` is that of this frame, and `near.last` that of the last one.
//! - Every technique can read `color`, `depth` (what is near is 1), `stencil` and `motion`, and has to write the `output`.
//! - The bindings of a shader are the images that it reads and then those that it writes, in the order of its line. It gets [`Constants`].
//!
//! Whatever does not fit together is an error before anything runs. What a shader does is up to whoever made it.

use crate::{
    compute::{self, Image, Options, Shader, Used},
    fsr::Result,
};
use ash::{Device, vk};

/// Our own, which is always there.
pub const BUILT_IN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ffxivk.aa"));

const FIRST_LINE: &str = "ffxivk technique 1";
/// More than this are a mistake.
pub const MOST_BYTES: usize = 4 << 20;
const MOST_IMAGES: usize = 24;
const MOST_PASSES: usize = 16;
const MOST_BINDINGS: usize = 16;
const LONGEST_NAME: usize = 16;

/// What the shaders get with each frame. They can leave out what is at the end.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Constants {
    pub size: [i32; 2],
    /// Where this frame's jitter put what belongs at a pixel's centre, in pixels, never more than half of one.
    pub jitter: [f32; 2],
    /// Makes pixels of the motion, which says where something was one frame ago.
    pub motion_scale: [f32; 2],
    /// What came before has nothing to do with it.
    pub is_new: u32,
    /// Counts the frames.
    pub frame: u32,
    pub last_jitter: [f32; 2],
    /// Since the last frame, in milliseconds.
    pub elapsed: f32,
    pub reserved: [u32; 21],
}
/// Every GPU has room for this much.
const PUSHED: u32 = 128;
const _: () = assert!(size_of::<Constants>() == PUSHED as usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Rgba16f,
    Rgba8,
    Rgb10a2,
    Rg16f,
    R16f,
    R32f,
    R32ui,
    Rg32ui,
}

impl Format {
    const ALL: [(&'static str, Self); 8] = [
        ("rgba16f", Self::Rgba16f),
        ("rgba8", Self::Rgba8),
        ("rgb10a2", Self::Rgb10a2),
        ("rg16f", Self::Rg16f),
        ("r16f", Self::R16f),
        ("r32f", Self::R32f),
        ("r32ui", Self::R32ui),
        ("rg32ui", Self::Rg32ui),
    ];

    /// What SPIR-V calls it.
    const fn number(self) -> u32 {
        match self {
            Self::Rgba16f => 2,
            Self::R32f => 3,
            Self::Rgba8 => 4,
            Self::Rg16f => 7,
            Self::R16f => 9,
            Self::Rgb10a2 => 11,
            Self::R32ui => 33,
            Self::Rg32ui => 35,
        }
    }

    const fn is_whole(self) -> bool {
        matches!(self, Self::R32ui | Self::Rg32ui)
    }
}

/// Of an image, or of what a pass runs for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    /// The picture's, times the first number and divided by the second one.
    Part(u32, u32),
    Fixed([u32; 2]),
}

impl Size {
    fn read(text: &str) -> Option<Self> {
        let number = |text: &str, most: u32| {
            let number = text.parse().ok()?;
            (1..=most).contains(&number).then_some(number)
        };
        if let Some((width, height)) = text.split_once('x') {
            return Some(Self::Fixed([number(width, 4096)?, number(height, 4096)?]));
        }
        let (times, by) = text.split_once('/').unwrap_or((text, "1"));
        Some(Self::Part(number(times, 4)?, number(by, 64)?))
    }

    pub fn of(self, picture: [u32; 2]) -> [u32; 2] {
        match self {
            Self::Part(times, by) => picture.map(|length| (length * times).div_ceil(by)),
            Self::Fixed(size) => size,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lasting {
    Once,
    Keep,
    Pair,
}

/// An image that a technique needs.
#[derive(Debug, Clone)]
pub struct Kept {
    name: String,
    pub format: Format,
    pub size: Size,
    lasting: Lasting,
}

impl Kept {
    /// How many there have to be: the one of the last frame, and that of this one.
    pub fn count(&self) -> usize {
        if self.lasting == Lasting::Pair { 2 } else { 1 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Color,
    Depth,
    Stencil,
    Motion,
    Output,
    Kept(usize),
    /// Of a pair, that of the last frame.
    Last(usize),
}

struct Pass<'a> {
    code: &'a [u8],
    size: Size,
    is_small: bool,
    reads: Vec<Source>,
    /// Which of these have whole numbers.
    whole: Vec<bool>,
    writes: Vec<Source>,
    needs: Needs,
}

/// A file that makes sense.
pub struct Package<'a> {
    label: &'a str,
    images: Vec<Kept>,
    passes: Vec<Pass<'a>>,
}

fn is_name(name: &str) -> bool {
    let is_part = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-';
    (1..=32).contains(&name.len()) && name.bytes().all(is_part)
}

/// What the file calls itself, also if the rest makes no sense.
pub fn id(file: &[u8]) -> Option<&str> {
    let lines = file.split(|byte| *byte == b'\n');
    let mut lines = lines.take_while(|line| *line != b"data");
    let id = lines.find_map(|line| line.strip_prefix(b"id "))?;
    std::str::from_utf8(id).ok().filter(|id| is_name(id))
}

impl<'a> Package<'a> {
    pub fn read(file: &'a [u8]) -> Result<Self> {
        if file.len() > MOST_BYTES {
            return Err("the file is too large".into());
        }
        let mut rest = file;
        let mut lines = Vec::new();
        loop {
            let end = rest.iter().position(|byte| *byte == b'\n');
            let end = end.ok_or("there is no line that says `data`")?;
            let line = std::str::from_utf8(&rest[..end])?.trim();
            rest = &rest[end + 1..];
            if line == "data" {
                break;
            }
            if !line.is_empty() && !line.starts_with('#') {
                lines.push(line);
            }
        }
        if lines.first() != Some(&FIRST_LINE) {
            return Err(format!("it does not begin with `{FIRST_LINE}`").into());
        }
        let mut shaders = Vec::new();
        let mut label = None;
        let mut images = Vec::new();
        for line in &lines[1..] {
            let (kind, value) = line.split_once(' ').unwrap_or((line, ""));
            match kind {
                "name" => label = Some(value.trim()),
                "image" => images.push(read_image(value).ok_or_else(|| wrong(line))?),
                "shader" => {
                    let (name, size) = value.split_once(' ').ok_or_else(|| wrong(line))?;
                    let code = rest.split_at_checked(size.trim().parse()?);
                    let (code, after) = code.ok_or("the file is cut off")?;
                    rest = after;
                    shaders.push((name, code));
                }
                "pass" | "id" => {}
                _ => return Err(wrong(line)),
            }
        }
        if !rest.is_empty() {
            return Err("there is something after the last shader".into());
        }
        let label = label.filter(|label| {
            let count = label.chars().count();
            (1..=LONGEST_NAME).contains(&count) && !label.chars().any(char::is_control)
        });
        let label = label.ok_or_else(|| format!("no name of up to {LONGEST_NAME} letters"))?;
        let is_twice = |at: usize| {
            let image: &Kept = &images[at];
            images[..at].iter().any(|other| other.name == image.name)
        };
        if images.len() > MOST_IMAGES || (0..images.len()).any(is_twice) {
            return Err("too many images, or two with the same name".into());
        }
        let passes = lines[1..]
            .iter()
            .filter_map(|line| Some((line, line.strip_prefix("pass ")?)));
        // What some pass wrote already.
        let mut filled = vec![false; images.len()];
        let passes = passes
            .map(|(line, value)| {
                read_pass(value, &images, &mut filled, &shaders)
                    .map_err(|error| format!("`{line}`: {error}").into())
            })
            .collect::<Result<Vec<_>>>()?;
        if passes.is_empty() || passes.len() > MOST_PASSES {
            return Err("no passes, or too many".into());
        }
        // One that lasts can be read before it is written, but somebody has to write it at all.
        let mut reads = passes.iter().flat_map(|pass| &pass.reads);
        let is_empty = |source: &&Source| matches!(source, Source::Kept(at) | Source::Last(at) if !filled[*at]);
        if let Some(Source::Kept(at) | Source::Last(at)) = reads.find(is_empty) {
            let name = &images[*at].name;
            return Err(format!("a pass reads {name}, and none writes it").into());
        }
        if !passes
            .iter()
            .any(|pass| pass.writes.contains(&Source::Output))
        {
            return Err("nothing writes the output".into());
        }
        Ok(Self {
            label,
            images,
            passes,
        })
    }
}

fn wrong(line: &str) -> Box<dyn std::error::Error> {
    format!("`{line}` makes no sense").into()
}

fn read_image(value: &str) -> Option<Kept> {
    let words: Vec<_> = value.split_whitespace().collect();
    let [name, format, size, lasting] = words[..] else {
        return None;
    };
    let is_taken = ["color", "depth", "stencil", "motion", "output"].contains(&name);
    let format = Format::ALL.iter().find(|(known, _)| *known == format)?.1;
    let lasting = match lasting {
        "once" => Lasting::Once,
        "keep" => Lasting::Keep,
        "pair" => Lasting::Pair,
        _ => return None,
    };
    (is_name(name) && !is_taken).then_some(Kept {
        name: name.into(),
        format,
        size: Size::read(size)?,
        lasting,
    })
}

fn read_pass<'a>(
    value: &str,
    images: &[Kept],
    filled: &mut [bool],
    shaders: &[(&str, &'a [u8])],
) -> Result<Pass<'a>> {
    let mut words = value.split_whitespace().peekable();
    let name = words.next().ok_or("no shader")?;
    let shader = shaders.iter().find(|(known, _)| *known == name);
    let (_, code) = shader.ok_or("this shader is not in the file")?;
    let size = words.next().and_then(Size::read).ok_or("no size")?;
    let is_small = words.next_if_eq(&"threads").is_some();
    if is_small && words.next() != Some("32") {
        return Err("only 32 threads can be asked for".into());
    }
    if words.next() != Some("reads") {
        return Err("`reads` is missing".into());
    }
    let find = |name: &str| -> Result<Source> {
        let kept = |name: &str| images.iter().position(|image| image.name == name);
        let source = match name {
            "color" => Some(Source::Color),
            "depth" => Some(Source::Depth),
            "stencil" => Some(Source::Stencil),
            "motion" => Some(Source::Motion),
            "output" => Some(Source::Output),
            _ => match name.strip_suffix(".last") {
                Some(pair) => kept(pair)
                    .filter(|at| images[*at].lasting == Lasting::Pair)
                    .map(Source::Last),
                None => kept(name).map(Source::Kept),
            },
        };
        source.ok_or_else(|| format!("there is no image {name}").into())
    };
    let mut reads = Vec::new();
    let mut has_writes = false;
    for word in words.by_ref() {
        if word == "writes" {
            has_writes = true;
            break;
        }
        reads.push(find(word)?);
    }
    let writes = words.map(find).collect::<Result<Vec<_>>>()?;
    if !has_writes || writes.is_empty() || reads.len() + writes.len() > MOST_BINDINGS {
        return Err("it writes nothing, or has too many images".into());
    }
    if reads.contains(&Source::Output) {
        return Err("the output is only there to be written".into());
    }
    let can_write = |source: &Source| matches!(source, Source::Output | Source::Kept(_));
    let is_twice = |at: usize| writes[..at].contains(&writes[at]) || reads.contains(&writes[at]);
    if !writes.iter().all(can_write) || (0..writes.len()).any(is_twice) {
        return Err("it writes something that it reads, or that nobody may write".into());
    }
    // One to keep has what the last frame left, if there was one, which the shader has to ask for.
    let is_filled = |source: &Source| match source {
        Source::Kept(at) => filled[*at] || images[*at].lasting == Lasting::Keep,
        Source::Output => false,
        _ => true,
    };
    if let Some(Source::Kept(at)) = reads.iter().find(|source| !is_filled(source)) {
        let name = &images[*at].name;
        return Err(format!("nothing is in {name} yet").into());
    }
    let see = |source: &Source| {
        let format = match source {
            Source::Kept(at) | Source::Last(at) => Some(images[*at].format),
            _ => None,
        };
        Seen {
            is_whole: format.map_or(*source == Source::Stencil, Format::is_whole),
            format,
            is_filled: is_filled(source),
        }
    };
    let [seen, written] = [&reads, &writes].map(|all| all.iter().map(see).collect::<Vec<_>>());
    let needs = check(code, &seen, &written)?;
    let whole = seen.iter().map(|seen| seen.is_whole).collect();
    for source in &writes {
        if let Source::Kept(at) = source {
            filled[*at] = true;
        }
    }
    Ok(Pass {
        code,
        size,
        is_small,
        reads,
        whole,
        writes,
        needs,
    })
}

/// What a shader finds at one of its bindings.
struct Seen {
    /// Whole numbers, and not fractions.
    is_whole: bool,
    /// If it is always the same.
    format: Option<Format>,
    /// Something is in it before this pass.
    is_filled: bool,
}

/// The instructions of a shader that [`check`] needs, each with its number and its operands.
struct Code<'a>(Vec<(u32, &'a [u32])>);

mod op {
    pub const CAPABILITY: u32 = 17;
    pub const EXTENSION: u32 = 10;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_IMAGE: u32 = 25;
    pub const TYPE_SAMPLED_IMAGE: u32 = 27;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION_PARAMETER: u32 = 55;
    pub const VARIABLE: u32 = 59;
    pub const IMAGE_TEXEL_POINTER: u32 = 60;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const ATOMIC_LOAD: u32 = 227;
    pub const ATOMIC_STORE: u32 = 228;
    pub const ATOMIC_EXCHANGE: u32 = 229;
    pub const EXECUTION_MODE_ID: u32 = 331;
}

impl<'a> Code<'a> {
    fn read(words: &'a [u32]) -> Result<Self> {
        const MAGIC: u32 = 0x0723_0203;
        const HEADER: usize = 5;
        if words.len() <= HEADER || words[0] != MAGIC {
            return Err("the shader is not SPIR-V".into());
        }
        let mut parts = Vec::new();
        let mut at = HEADER;
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            let part = words.get(at + 1..at + length);
            let part = part.ok_or("the shader is cut off")?;
            parts.push((words[at] & 0xFFFF, part));
            at += length;
        }
        Ok(Self(parts))
    }

    fn all(&self, kind: u32) -> impl Iterator<Item = &'a [u32]> {
        let parts = self.0.iter().filter(move |(one, _)| *one == kind);
        parts.map(|(_, part)| *part)
    }

    /// The operands after the number of this type.
    fn is(&self, kind: u32, id: u32) -> Option<&'a [u32]> {
        let part = self.all(kind).find(|part| part.first() == Some(&id));
        part.map(|part| &part[1..])
    }

    fn decoration(&self, id: u32, kind: u32) -> Option<&'a [u32]> {
        let mut all = self.all(op::DECORATE);
        let part = all.find(|part| part.len() >= 2 && part[..2] == [id, kind]);
        part.map(|part| &part[2..])
    }

    /// What a pointer points to.
    fn seen(&self, pointer: u32) -> Option<u32> {
        self.is(op::TYPE_POINTER, pointer)?.get(1).copied()
    }

    /// Whether several threads exchange something else than whole numbers at the same place. There is no capability for fractions, but the
    /// GPU has to be asked.
    fn has_strange_atomics(&self) -> bool {
        const POINTERS: [u32; 5] = [
            op::FUNCTION_PARAMETER,
            op::VARIABLE,
            op::IMAGE_TEXEL_POINTER,
            op::ACCESS_CHAIN,
            op::IN_BOUNDS_ACCESS_CHAIN,
        ];
        let places = self.0.iter().filter_map(|(kind, part)| match *kind {
            op::ATOMIC_STORE => part.first(),
            op::ATOMIC_LOAD | op::ATOMIC_EXCHANGE => part.get(2),
            _ => None,
        });
        let mut are_whole = places.map(|place| {
            let mut all = self.0.iter();
            let made = |(kind, part): &&(u32, &[u32])| {
                POINTERS.contains(kind) && part.get(1) == Some(place)
            };
            let kind = all
                .find(made)
                .and_then(|(_, part)| self.seen(*part.first()?));
            kind.is_some_and(|kind| self.is(op::TYPE_INT, kind).is_some())
        });
        are_whole.any(|is_whole| !is_whole)
    }

    /// How many bytes a number or a vector of them has.
    fn numbers(&self, id: u32) -> Option<u32> {
        if let Some([kind, count]) = self.is(op::TYPE_VECTOR, id) {
            return self.number(*kind)?.checked_mul(*count);
        }
        self.number(id)
    }

    fn number(&self, id: u32) -> Option<u32> {
        let int = self.is(op::TYPE_INT, id).and_then(|part| part.first());
        let float = || self.is(op::TYPE_FLOAT, id).and_then(|part| part.first());
        Some(int.or_else(float)? / 8)
    }

    /// How many bytes something takes that the threads of a group share, at most. `None` for what we do not know.
    fn shared(&self, id: u32, depth: u32) -> Option<u32> {
        if depth > 8 {
            return None;
        }
        if self.is(op::TYPE_BOOL, id).is_some() {
            return Some(4);
        }
        // Vectors of three can take the room of four.
        if let Some([kind, count]) = self.is(op::TYPE_VECTOR, id) {
            return self.number(*kind)?.checked_mul(count.next_power_of_two());
        }
        if let Some([kind, count]) = self.is(op::TYPE_ARRAY, id) {
            let mut constants = self.all(op::CONSTANT);
            let count = constants.find(|part| part.get(1) == Some(count))?;
            return self.shared(*kind, depth + 1)?.checked_mul(*count.get(2)?);
        }
        if let Some(members) = self.is(op::TYPE_STRUCT, id) {
            return members.iter().try_fold(0_u32, |sum, member| {
                sum.checked_add(self.shared(*member, depth + 1)?.next_multiple_of(16))
            });
        }
        self.number(id)
    }
}

/// What a shader needs from the GPU.
#[derive(Debug)]
struct Needs {
    /// By their numbers in SPIR-V.
    capabilities: Vec<u32>,
    group: [u32; 2],
    /// Bytes that the threads of a group share.
    shared: u32,
}

/// Whether this is a compute shader that reads and writes these images, in this order, and gets nothing else but [`Constants`]. If the
/// file and the shader disagree, the GPU would read from anywhere.
fn check(code: &[u8], reads: &[Seen], writes: &[Seen]) -> Result<Needs> {
    const GL_COMPUTE: u32 = 5;
    const LOCAL_SIZE: u32 = 17;
    const NON_WRITABLE: u32 = 24;
    const NON_READABLE: u32 = 25;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    const OFFSET: u32 = 35;
    /// Storage classes.
    const IMAGES: u32 = 0;
    const INPUTS: u32 = 1;
    const SHARED: u32 = 4;
    const PRIVATE: u32 = 6;
    const FUNCTION: u32 = 7;
    const PUSHED_CONSTANTS: u32 = 9;
    let (words, tail) = code.as_chunks::<4>();
    let words: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    if !tail.is_empty() {
        return Err("the shader is not SPIR-V".into());
    }
    let code = Code::read(&words)?;
    let entries: Vec<_> = code.all(op::ENTRY_POINT).collect();
    let main = u32::from_le_bytes(*b"main");
    let is_main = matches!(entries[..], [[GL_COMPUTE, _, name, 0, ..]] if *name == main);
    if !is_main {
        return Err("the shader is not a compute shader with one `main`".into());
    }
    // Each of these could need something from the GPU that nobody asked it for.
    if let Some(name) = code.all(op::EXTENSION).next() {
        let name: Vec<_> = name.iter().flat_map(|word| word.to_le_bytes()).collect();
        let name = String::from_utf8_lossy(&name);
        let name = name.trim_end_matches('\0');
        return Err(
            format!("the shader uses {name}, and SPIR-V's extensions do not work here").into(),
        );
    }
    let mut modes = code.all(op::EXECUTION_MODE);
    let group = match (modes.next(), modes.next()) {
        (Some([_, LOCAL_SIZE, x @ 1..=64, y @ 1..=64, 1]), None) => [*x, *y],
        _ => return Err("the shader has no usual size of its groups, or an unusual mode".into()),
    };
    if code.all(op::EXECUTION_MODE_ID).next().is_some() {
        return Err("the shader has an unusual mode".into());
    }
    if code.has_strange_atomics() {
        return Err("threads can only exchange whole numbers in one step".into());
    }
    let mut shared = 0_u32;
    let mut has_written = vec![false; writes.len()];
    for part in code.all(op::VARIABLE) {
        let [pointer, id, class, ..] = *part else {
            return Err("the shader has something without a type".into());
        };
        let seen = code
            .seen(pointer)
            .ok_or("the shader has something without a type")?;
        match class {
            IMAGES => {}
            INPUTS | PRIVATE | FUNCTION => continue,
            SHARED => {
                let size = code
                    .shared(seen, 0)
                    .ok_or("the threads share something unusual")?;
                // Each can begin at a new line of 16 bytes.
                let sum = shared.checked_add(size.next_multiple_of(16));
                shared = sum.ok_or("the threads share too much")?;
                continue;
            }
            PUSHED_CONSTANTS => {
                check_constants(&code, seen, OFFSET)?;
                continue;
            }
            _ => return Err("the shader wants a buffer, and there are only images".into()),
        }
        let binding = code.decoration(id, BINDING).and_then(|part| part.first());
        let binding = *binding.ok_or("an image of the shader has no binding")? as usize;
        if code
            .decoration(id, DESCRIPTOR_SET)
            .is_some_and(|set| set != [0])
        {
            return Err("the shader has another set of images than the first".into());
        }
        let wrong = || format!("the shader has something else at binding {binding}");
        // An image that is read comes with a sampler.
        let sampled = code
            .is(op::TYPE_SAMPLED_IMAGE, seen)
            .and_then(|part| part.first());
        let image = code.is(op::TYPE_IMAGE, *sampled.unwrap_or(&seen));
        // Its numbers, dimension, whether it is there to be compared with (0: no, 2: nobody knows), arrays, samples, whether shaders
        // write to it, and its format.
        let Some([kind, 1, 0 | 2, 0, 0, access, format, ..]) = image else {
            return Err(wrong().into());
        };
        let is_whole = code.is(op::TYPE_INT, *kind) == Some(&[32, 0]);
        let is_float = code.is(op::TYPE_FLOAT, *kind).and_then(|part| part.first()) == Some(&32);
        let fits = |place: &Seen| is_whole == place.is_whole && is_float != place.is_whole;
        if let Some(place) = reads.get(binding) {
            if sampled.is_none() || *access != 1 || !fits(place) {
                return Err(wrong().into());
            }
            continue;
        }
        let at = binding - reads.len();
        let place = writes.get(at).ok_or_else(wrong)?;
        // What is not known before has to work with every format.
        let known = place.format.map_or(0, Format::number);
        if sampled.is_some() || *access != 2 || !fits(place) || *format != 0 && *format != known {
            return Err(wrong().into());
        }
        if code.decoration(id, NON_WRITABLE).is_some() {
            return Err(format!("binding {binding} is `readonly`, and has to be written").into());
        }
        if code.decoration(id, NON_READABLE).is_none() && !place.is_filled {
            let error = "nothing is in it yet, so it has to be `writeonly`";
            return Err(format!("binding {binding}: {error}").into());
        }
        has_written[at] = true;
    }
    if has_written.contains(&false) {
        return Err("the shader does not write everything that it should".into());
    }
    let capabilities = code.all(op::CAPABILITY).flatten().copied().collect();
    Ok(Needs {
        capabilities,
        group,
        shared,
    })
}

/// Whether a shader only wants constants that it gets: numbers and vectors, all of them inside of [`Constants`].
fn check_constants(code: &Code<'_>, block: u32, offset: u32) -> Result<()> {
    let members = code.is(op::TYPE_STRUCT, block);
    let members = members.ok_or("the constants are not a block")?;
    for (index, member) in members.iter().enumerate() {
        let mut places = code.all(op::MEMBER_DECORATE).filter_map(|part| match part {
            [one, at, kind, place] if [*one, *at, *kind] == [block, index as u32, offset] => {
                Some(*place)
            }
            _ => None,
        });
        let place = places.next().ok_or("a constant has no place")?;
        let size = code.numbers(*member);
        let size = size.ok_or("constants can only be numbers and vectors")?;
        if place.checked_add(size).is_none_or(|end| end > PUSHED) {
            return Err("the shader wants more constants than there are".into());
        }
    }
    Ok(())
}

/// What a frame is made from, and where it goes.
pub struct Inputs {
    pub color: Image,
    pub depth: Image,
    /// Not every depth has it.
    pub stencil: Option<Image>,
    pub motion: Image,
    pub output: Image,
}

struct Step {
    shader: Shader,
    size: Size,
    images: Vec<Source>,
}

/// What the GPU can do.
#[derive(Debug, Clone, Copy)]
pub struct Limits<'a> {
    /// The SPIR-V capabilities that it has.
    pub capabilities: &'a [u32],
    /// How many images a shader can write to.
    pub written_images: u32,
    /// The threads of a group: on each axis, and all of them.
    pub group: [u32; 2],
    pub threads: u32,
    /// Bytes that they can share.
    pub shared: u32,
    /// How many times 32 threads a group can have if they run 32 at a time. 0 if that cannot be asked for, or makes no difference.
    pub small_groups: u32,
}

/// A technique that can run.
pub struct Technique {
    device: Device,
    pub label: String,
    /// What it needs for each view.
    pub images: Vec<Kept>,
    steps: Vec<Step>,
}

impl Technique {
    /// # Safety
    /// The device outlives this, and has these limits and what else the shaders use.
    pub unsafe fn new(device: &Device, package: &Package<'_>, limits: Limits<'_>) -> Result<Self> {
        let steps = package.passes.iter().map(|pass| {
            let [reads, writes] = [&pass.reads, &pass.writes].map(|images| images.len() as u32);
            let Needs {
                ref capabilities,
                group,
                shared,
            } = pass.needs;
            let mut wanted = capabilities.iter();
            if let Some(one) = wanted.find(|one| !limits.capabilities.contains(one)) {
                let error = format!("the GPU does not have what SPIR-V calls capability {one}");
                return Err(error.into());
            }
            let threads = group[0] * group[1];
            if writes > limits.written_images {
                return Err("the GPU cannot write to so many images at once".into());
            }
            if (0..2).any(|axis| group[axis] > limits.group[axis])
                || threads > limits.threads
                || shared > limits.shared
            {
                let error = format!("groups of {group:?} that share {shared} bytes");
                return Err(format!("{error} are too much for the GPU").into());
            }
            let is_small = pass.is_small && threads.div_ceil(32) <= limits.small_groups;
            let options = Options {
                images: [reads, writes],
                constants: PUSHED,
                threads: is_small.then_some(32),
                group,
                whole: &pass.whole,
            };
            Ok(Step {
                // SAFETY: the caller guarantees the device, and the package that the shader has these bindings.
                shader: unsafe { Shader::with(device, pass.code, options) }?,
                size: pass.size,
                images: [&*pass.reads, &pass.writes].concat(),
            })
        });
        Ok(Self {
            device: device.clone(),
            label: package.label.into(),
            images: package.images.clone(),
            steps: steps.collect::<Result<_>>()?,
        })
    }

    /// Whether it needs to know what kind of thing is at each pixel.
    pub fn reads_stencil(&self) -> bool {
        let mut steps = self.steps.iter();
        steps.any(|step| step.images.contains(&Source::Stencil))
    }

    /// `kept` are its [`Self::images`], for a pair the one of the last frame first. `used` gets what the passes use, also the first ones
    /// if a later one fails. It has to stay until the GPU is done with the commands, or until they are thrown away.
    ///
    /// # Safety
    /// As for [`Shader::record`], and all of them have the sizes and formats that this wants.
    pub unsafe fn record(
        &self,
        commands: vk::CommandBuffer,
        inputs: &Inputs,
        kept: &[Vec<Image>],
        constants: &Constants,
        used: &mut Vec<Used>,
    ) -> Result<()> {
        let find = |source: &Source| match *source {
            Source::Color => Some(inputs.color),
            Source::Depth => Some(inputs.depth),
            Source::Stencil => inputs.stencil,
            Source::Motion => Some(inputs.motion),
            Source::Output => Some(inputs.output),
            Source::Kept(at) => kept.get(at)?.last().copied(),
            Source::Last(at) => kept.get(at)?.first().copied(),
        };
        let stage = vk::PipelineStageFlags2::COMPUTE_SHADER;
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(stage)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(stage)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_SAMPLED_READ
                    | vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )];
        let info = vk::DependencyInfo::default().memory_barriers(&barriers);
        let picture = constants.size.map(|length| length.max(1) as u32);
        for (index, step) in self.steps.iter().enumerate() {
            let images: Option<Vec<_>> = step.images.iter().map(find).collect();
            let images = images.ok_or("an image is missing")?;
            // SAFETY: the caller guarantees the images, and each pass waits for those before it.
            unsafe {
                if index > 0 {
                    self.device.cmd_pipeline_barrier2(commands, &info);
                }
                let size = step.size.of(picture);
                let constants = compute::bytes(constants);
                used.push(step.shader.record(commands, &images, constants, size)?);
            }
        }
        Ok(())
    }
}
