//! Runs the recorded calls and compares the outcome.

use crate::{
    Result,
    device::{self, Objects},
};
use ffxivk_frame::{
    Call, Moment, Stage, call::Region, format::Shape, pairing, passes, recording::Recording,
};
use std::{collections::BTreeMap, fs, path::Path};
use windows::{
    Win32::Graphics::{Direct3D::D3D_PRIMITIVE_TOPOLOGY, Direct3D11::*, Dxgi::Common::DXGI_FORMAT},
    core::Interface,
};

/// Saves the resources that differ to `output`, as they were recorded and as they are now.
pub fn run(recording: &Recording, output: Option<&Path>) -> Result<()> {
    let (device, context) = device::create()?;
    let pairing = pairing::pair(recording)?;
    let (objects, problems) = Objects::new(&device, &context, recording, &pairing.layouts);
    println!(
        "{} of {} objects made",
        recording.objects.len() - problems.len(),
        recording.objects.len()
    );
    let mut counted: BTreeMap<String, usize> = BTreeMap::new();
    for problem in problems {
        *counted.entry(problem).or_default() += 1;
    }
    for (call, data) in recording.calls() {
        // SAFETY: every pointer passed on is to data that the recording holds or to a local.
        if let Err(error) = unsafe { run_call(&context, &objects, call, data) } {
            *counted.entry(error.to_string()).or_default() += 1;
        }
    }
    for (problem, count) in counted {
        println!("PROBLEM: {count} x {problem}");
    }
    println!("{} calls run", recording.calls().len());
    compare(&device, &context, &objects, recording, output)
}

/// Saves what each pass wrote, to compare another renderer with.
pub fn write_reference(recording: &Recording, output: &Path) -> Result<()> {
    let (device, context) = device::create()?;
    let pairing = pairing::pair(recording)?;
    let (objects, problems) = Objects::new(&device, &context, recording, &pairing.layouts);
    if let Some(problem) = problems.first() {
        return Err(problem.as_str().into());
    }
    fs::create_dir_all(output)?;
    let mut calls = recording.calls();
    let mut done = 0;
    for (number, pass) in passes::passes(recording).iter().enumerate() {
        let next = pass.calls.end() + 1;
        for (call, data) in calls.by_ref().take(next - done) {
            // SAFETY: every pointer passed on is to data that the recording holds or to a local.
            unsafe { run_call(&context, &objects, call, data) }?;
        }
        done = next;
        for address in &pass.writes {
            let (resource, shape) = &objects.resources[address];
            let parts = read(&device, &context, resource, *shape)?;
            fs::write(
                output.join(passes::reference_file(number, *address)),
                parts.concat(),
            )?;
        }
    }
    Ok(())
}

fn optional<T: Clone>(
    objects: &std::collections::HashMap<u64, T>,
    addresses: &[u64],
) -> Vec<Option<T>> {
    addresses
        .iter()
        .map(|address| objects.get(address).cloned())
        .collect()
}

fn region(region: Option<Region>) -> Option<D3D11_BOX> {
    region.map(|[left, top, front, right, bottom, back]| D3D11_BOX {
        left,
        top,
        front,
        right,
        bottom,
        back,
    })
}

/// # Safety
/// `data` belongs to `call`.
unsafe fn run_call(
    context: &ID3D11DeviceContext,
    objects: &Objects,
    call: &Call,
    data: &[u8],
) -> Result<()> {
    let resource = |address: &u64| {
        objects
            .resources
            .get(address)
            .ok_or("a call needs a resource that is missing")
    };
    let buffer =
        |address: &u64| -> Option<ID3D11Buffer> { objects.resources.get(address)?.0.cast().ok() };
    let buffers = |addresses: &[u64]| -> Vec<_> { addresses.iter().map(buffer).collect() };
    // SAFETY: the calls are those that the game made, on equal objects.
    unsafe {
        match call {
            Call::ClearState => context.ClearState(),
            Call::SetShader { stage, shader } => match stage {
                Stage::Vertex => context.VSSetShader(objects.vertex_shaders.get(shader), None),
                Stage::Hull => context.HSSetShader(objects.hull_shaders.get(shader), None),
                Stage::Domain => context.DSSetShader(objects.domain_shaders.get(shader), None),
                Stage::Geometry => {
                    context.GSSetShader(objects.geometry_shaders.get(shader), None);
                }
                Stage::Pixel => context.PSSetShader(objects.pixel_shaders.get(shader), None),
                Stage::Compute => context.CSSetShader(objects.compute_shaders.get(shader), None),
            },
            Call::SetConstantBuffers {
                stage,
                first,
                buffers: addresses,
            } => {
                let buffers = buffers(addresses);
                let buffers = Some(&buffers[..]);
                match stage {
                    Stage::Vertex => context.VSSetConstantBuffers(*first, buffers),
                    Stage::Hull => context.HSSetConstantBuffers(*first, buffers),
                    Stage::Domain => context.DSSetConstantBuffers(*first, buffers),
                    Stage::Geometry => context.GSSetConstantBuffers(*first, buffers),
                    Stage::Pixel => context.PSSetConstantBuffers(*first, buffers),
                    Stage::Compute => context.CSSetConstantBuffers(*first, buffers),
                }
            }
            Call::SetShaderResources {
                stage,
                first,
                views,
            } => {
                let views = optional(&objects.resource_views, views);
                let views = Some(&views[..]);
                match stage {
                    Stage::Vertex => context.VSSetShaderResources(*first, views),
                    Stage::Hull => context.HSSetShaderResources(*first, views),
                    Stage::Domain => context.DSSetShaderResources(*first, views),
                    Stage::Geometry => context.GSSetShaderResources(*first, views),
                    Stage::Pixel => context.PSSetShaderResources(*first, views),
                    Stage::Compute => context.CSSetShaderResources(*first, views),
                }
            }
            Call::SetSamplers {
                stage,
                first,
                samplers,
            } => {
                let samplers = optional(&objects.samplers, samplers);
                let samplers = Some(&samplers[..]);
                match stage {
                    Stage::Vertex => context.VSSetSamplers(*first, samplers),
                    Stage::Hull => context.HSSetSamplers(*first, samplers),
                    Stage::Domain => context.DSSetSamplers(*first, samplers),
                    Stage::Geometry => context.GSSetSamplers(*first, samplers),
                    Stage::Pixel => context.PSSetSamplers(*first, samplers),
                    Stage::Compute => context.CSSetSamplers(*first, samplers),
                }
            }
            Call::SetUnorderedAccessViews {
                first,
                views,
                initial_counts,
            } => {
                let views = optional(&objects.unordered, views);
                let counts = (!initial_counts.is_empty()).then_some(initial_counts.as_ptr());
                context.CSSetUnorderedAccessViews(
                    *first,
                    views.len() as u32,
                    Some(views.as_ptr()),
                    counts,
                );
            }
            Call::SetInputLayout { layout } => {
                context.IASetInputLayout(objects.layouts.get(layout));
            }
            Call::SetVertexBuffers {
                first,
                buffers: addresses,
                strides,
                offsets,
            } => {
                let buffers = buffers(addresses);
                context.IASetVertexBuffers(
                    *first,
                    buffers.len() as u32,
                    Some(buffers.as_ptr()),
                    Some(strides.as_ptr()),
                    Some(offsets.as_ptr()),
                );
            }
            Call::SetIndexBuffer {
                buffer: address,
                format,
                offset,
            } => context.IASetIndexBuffer(
                buffer(address).as_ref(),
                DXGI_FORMAT(*format as i32),
                *offset,
            ),
            Call::SetTopology { topology } => {
                context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(*topology as i32));
            }
            Call::SetRenderTargets { targets, depth } => {
                let targets = optional(&objects.targets, targets);
                context.OMSetRenderTargets(Some(&targets), objects.depths.get(depth));
            }
            Call::SetBlendState {
                state,
                factor,
                sample_mask,
            } => context.OMSetBlendState(objects.blends.get(state), Some(factor), *sample_mask),
            Call::SetDepthStencilState { state, reference } => {
                context.OMSetDepthStencilState(objects.depth_states.get(state), *reference);
            }
            Call::SetRasterizerState { state } => {
                context.RSSetState(objects.rasterizers.get(state));
            }
            Call::SetViewports { viewports } => {
                let viewports: Vec<_> = viewports
                    .iter()
                    .map(|[x, y, width, height, nearest, farthest]| D3D11_VIEWPORT {
                        TopLeftX: *x,
                        TopLeftY: *y,
                        Width: *width,
                        Height: *height,
                        MinDepth: *nearest,
                        MaxDepth: *farthest,
                    })
                    .collect();
                context.RSSetViewports(Some(&viewports));
            }
            Call::SetScissors { scissors } => {
                let scissors: Vec<_> = scissors
                    .iter()
                    .map(
                        |[left, top, right, bottom]| windows::Win32::Foundation::RECT {
                            left: *left,
                            top: *top,
                            right: *right,
                            bottom: *bottom,
                        },
                    )
                    .collect();
                context.RSSetScissorRects(Some(&scissors));
            }
            Call::Draw {
                vertices,
                first_vertex,
            } => context.Draw(*vertices, *first_vertex),
            Call::DrawIndexed {
                indices,
                first_index,
                base_vertex,
            } => context.DrawIndexed(*indices, *first_index, *base_vertex),
            Call::DrawInstanced {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => context.DrawInstanced(*vertices, *instances, *first_vertex, *first_instance),
            Call::DrawIndexedInstanced {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => context.DrawIndexedInstanced(
                *indices,
                *instances,
                *first_index,
                *base_vertex,
                *first_instance,
            ),
            Call::Dispatch { groups: [x, y, z] } => context.Dispatch(*x, *y, *z),
            Call::DispatchIndirect { arguments, offset } => {
                let arguments = buffer(arguments).ok_or("indirect arguments are missing")?;
                context.DispatchIndirect(&arguments, *offset);
            }
            Call::ClearRenderTarget { view, color } => {
                if let Some(view) = objects.targets.get(view) {
                    context.ClearRenderTargetView(view, color);
                }
            }
            Call::ClearDepthStencil {
                view,
                flags,
                depth,
                stencil,
            } => {
                if let Some(view) = objects.depths.get(view) {
                    context.ClearDepthStencilView(view, *flags, *depth, *stencil);
                }
            }
            Call::ClearUnorderedAccessUint { view, values } => {
                if let Some(view) = objects.unordered.get(view) {
                    context.ClearUnorderedAccessViewUint(view, values);
                }
            }
            Call::ClearUnorderedAccessFloat { view, values } => {
                if let Some(view) = objects.unordered.get(view) {
                    context.ClearUnorderedAccessViewFloat(view, values);
                }
            }
            Call::CopyResource {
                destination,
                source,
            } => context.CopyResource(&resource(destination)?.0, &resource(source)?.0),
            Call::CopyRegion {
                destination,
                destination_part,
                at: [x, y, z],
                source,
                source_part,
                region: from,
            } => {
                let from = region(*from);
                context.CopySubresourceRegion(
                    &resource(destination)?.0,
                    *destination_part,
                    *x,
                    *y,
                    *z,
                    &resource(source)?.0,
                    *source_part,
                    from.as_ref().map(std::ptr::from_ref),
                );
            }
            Call::Update {
                resource: address,
                part,
                region: to,
                row_pitch,
                depth_pitch,
            } => {
                let to = region(*to);
                context.UpdateSubresource(
                    &resource(address)?.0,
                    *part,
                    to.as_ref().map(std::ptr::from_ref),
                    data.as_ptr().cast(),
                    *row_pitch,
                    *depth_pitch,
                );
            }
            Call::Write {
                resource: address,
                part,
                kind,
                row_pitch,
                depth_pitch,
            } => {
                let (resource, shape) = resource(address)?;
                let mut to = D3D11_MAPPED_SUBRESOURCE::default();
                context.Map(resource, *part, D3D11_MAP(*kind as i32), 0, Some(&mut to))?;
                let [row, rows, slices] = shape.extent(*part, None);
                for slice in 0..slices {
                    for line in 0..rows {
                        let from = slice * *depth_pitch as usize + line * *row_pitch as usize;
                        let at = slice * to.DepthPitch as usize + line * to.RowPitch as usize;
                        to.pData
                            .cast::<u8>()
                            .add(at)
                            .copy_from_nonoverlapping(data[from..from + row].as_ptr(), row);
                    }
                }
                context.Unmap(resource, *part);
            }
            Call::GenerateMips { view } => {
                if let Some(view) = objects.resource_views.get(view) {
                    context.GenerateMips(view);
                }
            }
        }
    }
    Ok(())
}

/// Reads a resource back, part by part without padding.
fn read(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    resource: &ID3D11Resource,
    shape: Shape,
) -> Result<Vec<Vec<u8>>> {
    let read = D3D11_CPU_ACCESS_READ.0 as u32;
    // SAFETY: the staging copy has the same shape, and each part is read while it is mapped.
    unsafe {
        let staging: ID3D11Resource = match shape {
            Shape::Buffer { bytes } => {
                let description = D3D11_BUFFER_DESC {
                    ByteWidth: bytes,
                    Usage: D3D11_USAGE_STAGING,
                    CPUAccessFlags: read,
                    ..Default::default()
                };
                let mut made = None;
                device.CreateBuffer(&description, None, Some(&mut made))?;
                made.ok_or("nothing made")?.cast()?
            }
            Shape::Texture { .. } => {
                if let Ok(texture) = resource.cast::<ID3D11Texture2D>() {
                    let mut d = D3D11_TEXTURE2D_DESC::default();
                    texture.GetDesc(&mut d);
                    (d.Usage, d.CPUAccessFlags) = (D3D11_USAGE_STAGING, read);
                    (d.BindFlags, d.MiscFlags) = (0, 0);
                    let mut made = None;
                    device.CreateTexture2D(&d, None, Some(&mut made))?;
                    made.ok_or("nothing made")?.cast()?
                } else {
                    let texture: ID3D11Texture3D = resource.cast()?;
                    let mut d = D3D11_TEXTURE3D_DESC::default();
                    texture.GetDesc(&mut d);
                    (d.Usage, d.CPUAccessFlags) = (D3D11_USAGE_STAGING, read);
                    (d.BindFlags, d.MiscFlags) = (0, 0);
                    let mut made = None;
                    device.CreateTexture3D(&d, None, Some(&mut made))?;
                    made.ok_or("nothing made")?.cast()?
                }
            }
        };
        context.CopyResource(&staging, resource);
        let mut parts = Vec::new();
        for part in 0..shape.parts() {
            let mut from = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, part, D3D11_MAP_READ, 0, Some(&mut from))?;
            let size = shape.data_size(part, None, from.RowPitch, from.DepthPitch);
            let data = std::slice::from_raw_parts(from.pData.cast::<u8>(), size);
            parts.push(shape.tight(part, data, from.RowPitch, from.DepthPitch));
            context.Unmap(&staging, part);
        }
        Ok(parts)
    }
}

fn compare(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    objects: &Objects,
    recording: &Recording,
    output: Option<&Path>,
) -> Result<()> {
    let (mut same, mut different) = (0, Vec::new());
    for object in &recording.objects {
        let Some(after) = recording.contents(object.address, Moment::After) else {
            continue;
        };
        let Some((resource, shape)) = objects.resources.get(&object.address) else {
            different.push(format!("{:#x} was not made", object.address));
            continue;
        };
        let unit = match shape {
            Shape::Buffer { .. } => 4,
            Shape::Texture { block, .. } => block.bytes as usize,
        };
        let (mut wrong, mut total) = (0, 0);
        let (mut before, mut now) = (Vec::new(), Vec::new());
        for (part, ((recorded, data), replayed)) in after
            .iter()
            .zip(read(device, context, resource, *shape)?)
            .enumerate()
        {
            let recorded = shape.tight(part as u32, data, recorded.row_pitch, recorded.depth_pitch);
            total += recorded.len() / unit;
            wrong += recorded
                .chunks(unit)
                .zip(replayed.chunks(unit))
                .filter(|(a, b)| a != b)
                .count();
            if output.is_some() {
                before.extend(recorded);
                now.extend(replayed);
            }
        }
        if wrong == 0 {
            same += 1;
        } else {
            if let Some(output) = output {
                let file = |name| output.join(format!("{:x}-{name}.bin", object.address));
                fs::write(file("recorded"), before)?;
                fs::write(file("replayed"), now)?;
            }
            different.push(format!(
                "{:#x}: {wrong} of {total} texels or words differ, {shape:?}",
                object.address
            ));
        }
    }
    println!(
        "resources that the frame wrote: {same} the same to the last bit, {} different",
        different.len()
    );
    for line in different {
        println!("  {line}");
    }
    Ok(())
}
