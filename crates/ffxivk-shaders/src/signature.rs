//! The input signature of a DXBC shader.

/// One input: a semantic and the register it arrives in, which is also its location in the SPIR-V.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub semantic: String,
    pub index: u32,
    pub register: u32,
}

/// `None` when the container has no signature that can be read.
pub fn inputs(dxbc: &[u8]) -> Option<Vec<Input>> {
    /// Where a container has the number of its chunks. Their offsets follow.
    const CHUNK_COUNT: usize = 28;
    /// The name and size of a chunk, before its data.
    const CHUNK_HEADER: usize = 8;
    /// Bytes of an element. They start after the count and a constant.
    const ELEMENT: usize = 24;
    const ELEMENTS: usize = 8;

    let word =
        |bytes: &[u8], at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    let chunk = (0..word(dxbc, CHUNK_COUNT)? as usize).find_map(|chunk| {
        let at = word(dxbc, CHUNK_COUNT + 4 + chunk * 4)? as usize;
        let chunk = dxbc.get(at..)?;
        chunk.starts_with(b"ISGN").then_some(chunk)
    })?;
    let data = chunk.get(CHUNK_HEADER..)?;
    (0..word(data, 0)? as usize)
        .map(|element| {
            let at = ELEMENTS + element * ELEMENT;
            let name = data.get(word(data, at)? as usize..)?;
            let length = name.iter().position(|byte| *byte == 0)?;
            Some(Input {
                semantic: String::from_utf8(name[..length].to_vec()).ok()?,
                index: word(data, at + 4)?,
                register: word(data, at + 16)?,
            })
        })
        .collect()
}
