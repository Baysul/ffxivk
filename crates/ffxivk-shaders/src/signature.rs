//! The input signature of a DXBC shader.

/// Bytes of an element. They start after the count and a constant.
const ELEMENT: usize = 24;
const ELEMENTS: usize = 8;
/// Where an element has the kind of its numbers.
const KIND: usize = 12;

/// What the numbers of an input are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Unsigned = 1,
    Signed = 2,
    Float = 3,
}

/// One input: a semantic and the register it arrives in, which is also its location in the SPIR-V.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub semantic: String,
    pub index: u32,
    pub register: u32,
    pub kind: Kind,
}

/// `None` when the container has no signature that can be read.
pub fn inputs(dxbc: &[u8]) -> Option<Vec<Input>> {
    let data = dxbc.get(find(dxbc)?..)?;
    (0..word(data, 0)? as usize)
        .map(|element| {
            let at = ELEMENTS + element * ELEMENT;
            let name = data.get(word(data, at)? as usize..)?;
            let length = name.iter().position(|byte| *byte == 0)?;
            Some(Input {
                semantic: String::from_utf8(name[..length].to_vec()).ok()?,
                index: word(data, at + 4)?,
                register: word(data, at + 16)?,
                kind: match word(data, at + KIND)? {
                    1 => Kind::Unsigned,
                    2 => Kind::Signed,
                    3 => Kind::Float,
                    _ => return None,
                },
            })
        })
        .collect()
}

/// The same shader with the kinds of `inputs`, which are those of [`inputs`] in their order. Its code stays as it is,
/// because registers in DXBC are bits without a kind.
pub fn with_kinds(dxbc: &[u8], inputs: &[Input]) -> Option<Vec<u8>> {
    let mut changed = dxbc.to_vec();
    let start = find(dxbc)? + ELEMENTS + KIND;
    for (element, input) in inputs.iter().enumerate() {
        let at = start + element * ELEMENT;
        let kind = changed.get_mut(at..at + 4)?;
        kind.copy_from_slice(&(input.kind as u32).to_le_bytes());
    }
    Some(changed)
}

/// Where the data of the signature starts.
fn find(dxbc: &[u8]) -> Option<usize> {
    /// Where a container has the number of its chunks. Their offsets follow.
    const CHUNK_COUNT: usize = 28;
    /// The name and size of a chunk, before its data.
    const CHUNK_HEADER: usize = 8;
    (0..word(dxbc, CHUNK_COUNT)? as usize).find_map(|chunk| {
        let at = word(dxbc, CHUNK_COUNT + 4 + chunk * 4)? as usize;
        let is_signature = dxbc.get(at..)?.starts_with(b"ISGN");
        is_signature.then_some(at + CHUNK_HEADER)
    })
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}
