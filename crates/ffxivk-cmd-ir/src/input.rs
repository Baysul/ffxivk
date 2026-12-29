//! What the engine makes an `ID3D11InputLayout` from.

use crate::{
    Address, Memory, Missing,
    object::{
        MISSING_INPUT_FORMAT, MOST_ELEMENTS, SEMANTICS, VertexDeclaration, VertexElement,
        VertexShader,
    },
};

/// One of `D3D11_INPUT_ELEMENT_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputElement {
    /// Name and index.
    pub semantic: (&'static str, u32),
    /// A `DXGI_FORMAT`.
    pub format: u32,
    pub stream: u32,
    pub offset: u32,
    pub per_instance: bool,
}

/// The elements for a declaration and a vertex shader. Bit `n` of `per_instance` is about element `n` of the declaration.
pub fn elements(
    memory: &impl Memory,
    declaration: Address,
    shader: Address,
    per_instance: u32,
) -> Result<Vec<InputElement>, Missing> {
    let unusual = Missing("a meaning for the vertex declaration", declaration);
    let missing = Missing("a vertex declaration", declaration);
    let declaration: VertexDeclaration = memory.value(declaration).ok_or(missing)?;
    let shader: VertexShader = memory.value(shader).ok_or(Missing("a shader", shader))?;
    if declaration.element_count > MOST_ELEMENTS {
        return Err(unusual);
    }
    let listed = memory
        .array::<VertexElement>(declaration.elements, declaration.element_count)
        .ok_or(Missing("vertex elements", declaration.elements))?;
    let mut elements = Vec::new();
    let mut inputs = 0_u32;
    for (index, element) in listed.iter().enumerate() {
        let semantic = SEMANTICS.get(usize::from(element.semantic));
        let semantic = *semantic.ok_or(unusual.clone())?;
        inputs |= 1 << element.semantic;
        elements.push(InputElement {
            semantic,
            format: element.dxgi_format().ok_or(unusual.clone())?,
            stream: element.stream.into(),
            offset: element.offset.into(),
            per_instance: per_instance >> index & 1 != 0,
        });
    }
    for (number, semantic) in SEMANTICS.iter().enumerate().take(16) {
        if shader.declared_inputs & !inputs & 1 << number != 0 {
            elements.push(InputElement {
                semantic: *semantic,
                format: MISSING_INPUT_FORMAT,
                stream: 0,
                offset: 0,
                per_instance: false,
            });
        }
    }
    Ok(elements)
}
