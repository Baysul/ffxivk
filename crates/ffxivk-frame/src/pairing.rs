//! Which command each recorded D3D11 draw and dispatch came from. Agreement on all of them means that the queue is
//! understood, and that the recording is whole.

use crate::{
    Call, Stage,
    queue::{self, Command, Missing},
    recording::Recording,
};
use ffxivk_cmd_ir::{
    Address, CommandType,
    command::{Dispatch, DispatchIndirect, Draw, DrawIndexed},
    object::{
        HELPER_DECLARATIONS, HELPER_VERTEX_SHADERS, MISSING_INPUT_FORMAT, SEMANTICS, SHADER_OBJECT,
        VertexDeclaration, VertexElement, VertexShader,
    },
    state::{DrawState, VertexStream},
};
use std::collections::HashMap;

/// How a D3D11 draw or dispatch came about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Command(Command),
    /// The engine drew by itself, for a clear or a copy, with this one of its helper vertex shaders.
    Helper(usize),
    /// Neither. `expected` is the next command that was still to come.
    Unknown {
        expected: Option<Command>,
    },
}

/// One of `D3D11_INPUT_ELEMENT_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputElement {
    pub semantic: (&'static str, u32),
    pub format: u32,
    pub stream: u32,
    pub offset: u32,
    pub per_instance: bool,
}

/// What an `ID3D11InputLayout` was made from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputLayout {
    pub elements: Vec<InputElement>,
    /// The code of a vertex shader that it fits.
    pub code: Vec<u8>,
}

#[derive(Debug, Default)]
pub struct Pairing {
    /// For each draw and dispatch, the index of the call and where it came from.
    pub sources: Vec<(usize, Source)>,
    /// Draws and dispatches in the queue that no call was found for.
    pub left_over: usize,
    /// By the address of the D3D11 object.
    pub layouts: HashMap<u64, InputLayout>,
}

/// A command that should become one call.
struct Expected {
    command: Command,
    /// The D3D11 objects of the vertex and pixel shader, or of the compute shader.
    shaders: [u64; 2],
    call: Counts,
}

/// The numbers of a draw or dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Counts {
    Draw([u32; 2]),
    Indexed([u32; 3]),
    Instanced([u32; 4]),
    Dispatch([u32; 3]),
    Indirect(u32),
}

impl Counts {
    fn of(call: &Call) -> Option<Self> {
        Some(match *call {
            Call::Draw {
                vertices,
                first_vertex,
            } => Self::Draw([vertices, first_vertex]),
            Call::DrawIndexed {
                indices,
                first_index,
                base_vertex,
            } => Self::Indexed([indices, first_index, base_vertex as u32]),
            Call::DrawIndexedInstanced {
                indices,
                instances,
                first_index,
                base_vertex,
                ..
            } => Self::Instanced([indices, instances, first_index, base_vertex as u32]),
            Call::Dispatch { groups } => Self::Dispatch(groups),
            Call::DispatchIndirect { offset, .. } => Self::Indirect(offset),
            _ => return None,
        })
    }
}

/// The D3D11 object of an engine shader, or zero for none.
fn shader_object(recording: &Recording, shader: Address, stage: Stage) -> Result<u64, Missing> {
    if shader.is_null() {
        return Ok(0);
    }
    if stage == Stage::Vertex {
        recording
            .value::<VertexShader>(shader)
            .map(|shader| shader.object.0)
    } else {
        recording.value(Address(shader.0 + SHADER_OBJECT as u64))
    }
    .ok_or(Missing("a shader", shader))
}

fn draw_state(recording: &Recording, command: Command) -> Option<DrawState> {
    match command.kind {
        CommandType::Draw => recording
            .value::<Draw>(command.payload)
            .map(|draw| draw.state),
        CommandType::DrawIndexed | CommandType::DrawIndexedInstanced => recording
            .value::<DrawIndexed>(command.payload)
            .map(|draw| draw.state),
        _ => None,
    }
}

fn expected(recording: &Recording) -> Result<Vec<Expected>, Missing> {
    let mut expected = Vec::new();
    for command in queue::commands(recording)? {
        let missing = Missing("a command", command.payload);
        let call = match command.kind {
            CommandType::Draw => {
                let draw: Draw = recording.value(command.payload).ok_or(missing)?;
                Counts::Draw([draw.vertex_count, draw.first_vertex])
            }
            CommandType::DrawIndexed => {
                let draw: DrawIndexed = recording.value(command.payload).ok_or(missing)?;
                Counts::Indexed([draw.index_count, draw.first_index, draw.base_vertex as u32])
            }
            CommandType::DrawIndexedInstanced => {
                let draw: DrawIndexed = recording.value(command.payload).ok_or(missing)?;
                Counts::Instanced([
                    draw.index_count,
                    draw.instance_count,
                    draw.first_index,
                    draw.base_vertex as u32,
                ])
            }
            CommandType::Dispatch => {
                let dispatch: Dispatch = recording.value(command.payload).ok_or(missing)?;
                let shader = shader_object(recording, dispatch.shader, Stage::Compute)?;
                expected.push(Expected {
                    command,
                    shaders: [shader, 0],
                    call: Counts::Dispatch(dispatch.group_count()),
                });
                continue;
            }
            CommandType::DispatchIndirect => {
                let dispatch: DispatchIndirect = recording.value(command.payload).ok_or(missing)?;
                let shader = shader_object(recording, dispatch.shader, Stage::Compute)?;
                expected.push(Expected {
                    command,
                    shaders: [shader, 0],
                    call: Counts::Indirect(dispatch.arguments_offset),
                });
                continue;
            }
            _ => continue,
        };
        let Some(state) = draw_state(recording, command) else {
            continue;
        };
        if state.vertex_shader.is_null() || state.pixel_shader.is_null() {
            continue;
        }
        expected.push(Expected {
            command,
            shaders: [
                shader_object(recording, state.vertex_shader, Stage::Vertex)?,
                shader_object(recording, state.pixel_shader, Stage::Pixel)?,
            ],
            call,
        });
    }
    Ok(expected)
}

/// The input layout that the engine makes for a declaration and a vertex shader. Bit `n` of `per_instance` is about
/// element `n`.
fn input_layout(
    recording: &Recording,
    declaration: Address,
    shader: Address,
    per_instance: u32,
) -> Result<InputLayout, Missing> {
    let missing = Missing("a vertex declaration", declaration);
    let declaration: VertexDeclaration = recording.value(declaration).ok_or(missing.clone())?;
    let shader: VertexShader = recording.value(shader).ok_or(Missing("a shader", shader))?;
    let code = recording
        .bytes(shader.code, shader.shader.code_size as usize)
        .ok_or(Missing("a vertex shader's code", shader.code))?;
    let listed = recording
        .array::<VertexElement>(declaration.elements, declaration.element_count)
        .ok_or(Missing("vertex elements", declaration.elements))?;
    let mut elements = Vec::new();
    let mut inputs = 0_u32;
    for (index, element) in listed.iter().enumerate() {
        inputs |= 1 << element.semantic;
        elements.push(InputElement {
            semantic: *SEMANTICS
                .get(usize::from(element.semantic))
                .ok_or(missing.clone())?,
            format: element.dxgi_format().ok_or(missing.clone())?,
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
    Ok(InputLayout {
        elements,
        code: code.to_vec(),
    })
}

/// Which elements of a draw's declaration step once per instance.
fn per_instance(recording: &Recording, state: &DrawState, instanced: bool) -> Result<u32, Missing> {
    if !instanced {
        return Ok(0);
    }
    let missing = Missing("a vertex declaration", state.vertex_declaration);
    let declaration: VertexDeclaration = recording
        .value(state.vertex_declaration)
        .ok_or(missing.clone())?;
    let shader: VertexShader = recording
        .value(state.vertex_shader)
        .ok_or(Missing("a shader", state.vertex_shader))?;
    let elements = recording
        .array::<VertexElement>(declaration.elements, declaration.element_count)
        .ok_or(missing)?;
    let streams = recording
        .array::<VertexStream>(state.vertex_streams, state.vertex_stream_count)
        .ok_or(Missing("vertex streams", state.vertex_streams))?;
    let read = shader.used_inputs & declaration.inputs;
    let mut flags = 0;
    for (index, element) in elements.iter().enumerate() {
        let stream = streams.get(usize::from(element.stream));
        if read >> element.semantic & 1 != 0 && stream.is_some_and(VertexStream::layout_flag) {
            flags |= 1 << index;
        }
    }
    Ok(flags)
}

pub fn pair(recording: &Recording) -> Result<Pairing, Missing> {
    let context = recording.info.immediate_context;
    let mut helpers = Vec::new();
    for (shader, declaration) in HELPER_VERTEX_SHADERS.into_iter().zip(HELPER_DECLARATIONS) {
        let at = |offset: usize| -> Result<Address, Missing> {
            let at = Address(context + offset as u64);
            recording
                .value(at)
                .ok_or(Missing("the immediate context", at))
        };
        let (shader, declaration) = (at(shader)?, at(declaration)?);
        let object = shader_object(recording, shader, Stage::Vertex)?;
        helpers.push((object, shader, declaration));
    }

    let expected = expected(recording)?;
    let mut expected = expected.iter().peekable();
    let mut pairing = Pairing::default();
    let (mut vertex, mut pixel, mut compute, mut layout) = (0, 0, 0, 0);
    for (index, (call, _)) in recording.calls().enumerate() {
        match call {
            Call::SetShader { stage, shader } => match stage {
                Stage::Vertex => vertex = *shader,
                Stage::Pixel => pixel = *shader,
                Stage::Compute => compute = *shader,
                _ => {}
            },
            Call::SetInputLayout { layout: set } => layout = *set,
            Call::ClearState => (vertex, pixel, compute, layout) = (0, 0, 0, 0),
            _ => {}
        }
        let Some(counts) = Counts::of(call) else {
            continue;
        };
        let shaders = match counts {
            Counts::Dispatch(_) | Counts::Indirect(_) => [compute, 0],
            _ => [vertex, pixel],
        };
        let source = if let Some(next) =
            expected.next_if(|next| next.shaders == shaders && next.call == counts)
        {
            Source::Command(next.command)
        } else if let Some(helper) = helpers
            .iter()
            .position(|(object, ..)| *object != 0 && *object == vertex)
        {
            Source::Helper(helper)
        } else {
            Source::Unknown {
                expected: expected.peek().map(|next| next.command),
            }
        };
        pairing.sources.push((index, source));

        if layout == 0 || pairing.layouts.contains_key(&layout) {
            continue;
        }
        let made = match source {
            Source::Command(command) => match draw_state(recording, command) {
                Some(state) => {
                    let instanced = command.kind == CommandType::DrawIndexedInstanced;
                    let flags = per_instance(recording, &state, instanced)?;
                    input_layout(
                        recording,
                        state.vertex_declaration,
                        state.vertex_shader,
                        flags,
                    )?
                }
                None => continue,
            },
            Source::Helper(helper) => {
                let (_, shader, declaration) = helpers[helper];
                input_layout(recording, declaration, shader, 0)?
            }
            Source::Unknown { .. } => continue,
        };
        pairing.layouts.insert(layout, made);
    }
    pairing.left_over = expected.count();
    Ok(pairing)
}
