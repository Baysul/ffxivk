//! What is set on the context when the queue starts. Overlays draw between two frames and can leave something behind.

use std::ffi::c_void;
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{Direct3D11::*, Dxgi::Common::DXGI_FORMAT_UNKNOWN},
    },
    core::Interface,
};

const TARGETS: usize = D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT as usize;
const STREAMS: usize = D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT as usize;
const CONSTANT_BUFFERS: usize = D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT as usize;
const RESOURCES: usize = D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT as usize;
const SAMPLERS: usize = D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT as usize;
const UNORDERED: usize = D3D11_PS_CS_UAV_REGISTER_COUNT as usize;
const VIEWPORTS: usize = D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE as usize;

/// Sets everything that is set already once more. It changes nothing, but interception sees the calls, so that a
/// recording starts with them.
///
/// # Safety
/// `context` is an `ID3D11DeviceContext`, and no other thread uses it.
pub unsafe fn set_again(context: *mut c_void) {
    // SAFETY: the caller guarantees the context, and every out pointer is to a local with room for what is asked.
    unsafe {
        let Some(context) = ID3D11DeviceContext::from_raw_borrowed(&context) else {
            return;
        };

        context.IASetInputLayout(context.IAGetInputLayout().ok().as_ref());
        let mut buffers = [const { None }; STREAMS];
        let (mut strides, mut offsets) = ([0; STREAMS], [0; STREAMS]);
        context.IAGetVertexBuffers(
            0,
            STREAMS as u32,
            Some(buffers.as_mut_ptr()),
            Some(strides.as_mut_ptr()),
            Some(offsets.as_mut_ptr()),
        );
        context.IASetVertexBuffers(
            0,
            STREAMS as u32,
            Some(buffers.as_ptr()),
            Some(strides.as_ptr()),
            Some(offsets.as_ptr()),
        );
        let (mut buffer, mut format, mut offset) = (None, DXGI_FORMAT_UNKNOWN, 0);
        context.IAGetIndexBuffer(Some(&mut buffer), Some(&mut format), Some(&mut offset));
        context.IASetIndexBuffer(buffer.as_ref(), format, offset);
        context.IASetPrimitiveTopology(context.IAGetPrimitiveTopology());

        macro_rules! stage {
            ($get_shader:ident, $set_shader:ident, $get_buffers:ident, $set_buffers:ident,
             $get_views:ident, $set_views:ident, $get_samplers:ident, $set_samplers:ident) => {
                let mut shader = None;
                context.$get_shader(&mut shader, None, None);
                context.$set_shader(shader.as_ref(), None);
                let mut buffers = [const { None }; CONSTANT_BUFFERS];
                context.$get_buffers(0, Some(&mut buffers));
                context.$set_buffers(0, Some(&buffers));
                let mut views = [const { None }; RESOURCES];
                context.$get_views(0, Some(&mut views));
                context.$set_views(0, Some(&views));
                let mut samplers = [const { None }; SAMPLERS];
                context.$get_samplers(0, Some(&mut samplers));
                context.$set_samplers(0, Some(&samplers));
            };
        }
        #[rustfmt::skip]
        let () = {
            stage!(VSGetShader, VSSetShader, VSGetConstantBuffers, VSSetConstantBuffers,
                   VSGetShaderResources, VSSetShaderResources, VSGetSamplers, VSSetSamplers);
            stage!(HSGetShader, HSSetShader, HSGetConstantBuffers, HSSetConstantBuffers,
                   HSGetShaderResources, HSSetShaderResources, HSGetSamplers, HSSetSamplers);
            stage!(DSGetShader, DSSetShader, DSGetConstantBuffers, DSSetConstantBuffers,
                   DSGetShaderResources, DSSetShaderResources, DSGetSamplers, DSSetSamplers);
            stage!(GSGetShader, GSSetShader, GSGetConstantBuffers, GSSetConstantBuffers,
                   GSGetShaderResources, GSSetShaderResources, GSGetSamplers, GSSetSamplers);
            stage!(PSGetShader, PSSetShader, PSGetConstantBuffers, PSSetConstantBuffers,
                   PSGetShaderResources, PSSetShaderResources, PSGetSamplers, PSSetSamplers);
            stage!(CSGetShader, CSSetShader, CSGetConstantBuffers, CSSetConstantBuffers,
                   CSGetShaderResources, CSSetShaderResources, CSGetSamplers, CSSetSamplers);
        };
        let mut views = [const { None }; UNORDERED];
        context.CSGetUnorderedAccessViews(0, Some(&mut views));
        // -1 keeps the counter of a view.
        let counts = [u32::MAX; UNORDERED];
        context.CSSetUnorderedAccessViews(
            0,
            UNORDERED as u32,
            Some(views.as_ptr()),
            Some(counts.as_ptr()),
        );

        let (mut targets, mut depth) = ([const { None }; TARGETS], None);
        context.OMGetRenderTargets(Some(&mut targets), Some(&mut depth));
        context.OMSetRenderTargets(Some(&targets), depth.as_ref());
        let (mut state, mut factor, mut mask) = (None, [0.0; 4], 0);
        context.OMGetBlendState(Some(&mut state), Some(&mut factor), Some(&mut mask));
        context.OMSetBlendState(state.as_ref(), Some(&factor), mask);
        let (mut state, mut reference) = (None, 0);
        context.OMGetDepthStencilState(Some(&mut state), Some(&mut reference));
        context.OMSetDepthStencilState(state.as_ref(), reference);

        context.RSSetState(context.RSGetState().ok().as_ref());
        let (mut viewports, mut count) = ([D3D11_VIEWPORT::default(); VIEWPORTS], VIEWPORTS as u32);
        context.RSGetViewports(&mut count, Some(viewports.as_mut_ptr()));
        context.RSSetViewports(Some(&viewports[..count as usize]));
        let (mut scissors, mut count) = ([RECT::default(); VIEWPORTS], VIEWPORTS as u32);
        context.RSGetScissorRects(&mut count, Some(scissors.as_mut_ptr()));
        context.RSSetScissorRects(Some(&scissors[..count as usize]));
    }
}
