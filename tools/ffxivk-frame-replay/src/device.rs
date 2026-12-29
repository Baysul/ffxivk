//! Makes the objects of a recording anew on a D3D11 device.

use crate::Result;
use ffxivk_frame::{
    Moment, Object, ObjectKind, Part, Stage,
    format::{self, Shape},
    pairing::InputLayout,
    recording::Recording,
};
use std::{collections::HashMap, env, ffi::CString};
use windows::{
    Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_1},
            Direct3D11::*,
            Dxgi::{Common::DXGI_FORMAT, CreateDXGIFactory1, IDXGIFactory1},
        },
        UI::WindowsAndMessaging::GetDesktopWindow,
    },
    core::{Interface, PCSTR},
};

/// Sharing and GDI flags of resources, which only mean something in the game's process.
const SHARING: i32 = D3D11_RESOURCE_MISC_SHARED.0
    | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX.0
    | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0
    | D3D11_RESOURCE_MISC_GDI_COMPATIBLE.0;

/// The new objects, by the address that the old ones had.
#[derive(Default)]
pub struct Objects {
    pub resources: HashMap<u64, (ID3D11Resource, Shape)>,
    pub resource_views: HashMap<u64, ID3D11ShaderResourceView>,
    pub targets: HashMap<u64, ID3D11RenderTargetView>,
    pub depths: HashMap<u64, ID3D11DepthStencilView>,
    pub unordered: HashMap<u64, ID3D11UnorderedAccessView>,
    pub samplers: HashMap<u64, ID3D11SamplerState>,
    pub blends: HashMap<u64, ID3D11BlendState>,
    pub depth_states: HashMap<u64, ID3D11DepthStencilState>,
    pub rasterizers: HashMap<u64, ID3D11RasterizerState>,
    pub layouts: HashMap<u64, ID3D11InputLayout>,
    pub vertex_shaders: HashMap<u64, ID3D11VertexShader>,
    pub hull_shaders: HashMap<u64, ID3D11HullShader>,
    pub domain_shaders: HashMap<u64, ID3D11DomainShader>,
    pub geometry_shaders: HashMap<u64, ID3D11GeometryShader>,
    pub pixel_shaders: HashMap<u64, ID3D11PixelShader>,
    pub compute_shaders: HashMap<u64, ID3D11ComputeShader>,
}

/// DXVK first draws with pipelines that are quick to link, and replaces them with optimized ones when those are ready.
/// The two can round differently. The game has been running for a while, so a replay needs the optimized ones.
const DXVK_SETTINGS: &str = "dxvk.enableGraphicsPipelineLibrary=False";

/// Call it before there is a second thread.
pub fn create() -> Result<(ID3D11Device, ID3D11DeviceContext)> {
    if env::var_os("DXVK_CONFIG").is_none() {
        // SAFETY: there is only this thread, as the caller guarantees.
        unsafe { env::set_var("DXVK_CONFIG", DXVK_SETTINGS) };
    }
    let (mut device, mut context) = (None, None);
    // SAFETY: all out pointers are locals.
    unsafe {
        // Wine waits for itself forever when Vulkan is the first to need the desktop.
        GetDesktopWindow();
        // Ours only knows devices for a certain adapter.
        let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
        D3D11CreateDevice(
            &factory.EnumAdapters(0)?,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_FLAG(0),
            Some(&[D3D_FEATURE_LEVEL_11_1]),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )?;
    }
    Ok((device.ok_or("no device")?, context.ok_or("no context")?))
}

/// The recorded structure of an object.
fn description<T: Copy>(object: &Object) -> Result<T> {
    if object.description.len() != size_of::<T>() {
        return Err(format!("{:?} with a description of another size", object.kind).into());
    }
    // SAFETY: the size is right, and the recorder took the bytes from a structure of this type.
    Ok(unsafe { object.description.as_ptr().cast::<T>().read_unaligned() })
}

fn initial(parts: &[(Part, &[u8])]) -> Vec<D3D11_SUBRESOURCE_DATA> {
    parts
        .iter()
        .map(|(part, data)| D3D11_SUBRESOURCE_DATA {
            pSysMem: data.as_ptr().cast(),
            SysMemPitch: part.row_pitch,
            SysMemSlicePitch: part.depth_pitch,
        })
        .collect()
}

impl Objects {
    /// Returns the objects, and what could not be made.
    pub fn new(
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        recording: &Recording,
        layouts: &HashMap<u64, InputLayout>,
    ) -> (Self, Vec<String>) {
        let mut objects = Self::default();
        let mut problems = Vec::new();
        for object in &recording.objects {
            // SAFETY: descriptions and contents come from the recording and are checked for size.
            let made = unsafe {
                match object.kind {
                    ObjectKind::Buffer
                    | ObjectKind::Texture1D
                    | ObjectKind::Texture2D
                    | ObjectKind::Texture3D => objects.resource(device, context, recording, object),
                    ObjectKind::Shader(stage) => objects.shader(device, recording, object, stage),
                    ObjectKind::InputLayout => objects.layout(device, object, layouts),
                    _ => objects.view_or_state(device, object),
                }
            };
            if let Err(error) = made {
                problems.push(format!("{:?}: {error}", object.kind));
            }
        }
        (objects, problems)
    }

    unsafe fn resource(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        recording: &Recording,
        object: &Object,
    ) -> Result<()> {
        let shape =
            format::shape(object.kind, &object.description).ok_or("an unusual kind of resource")?;
        let parts = recording
            .contents(object.address, Moment::Before)
            .ok_or("the contents are missing")?;
        if parts.len() != shape.parts() as usize
            || parts.iter().zip(0..).any(|((part, data), index)| {
                data.len() < shape.data_size(index, None, part.row_pitch, part.depth_pitch)
            })
        {
            return Err("the contents are too short".into());
        }
        let data = initial(&parts);
        // Everything but a buffer or an immutable texture gets its contents by a copy, which works for depth, too.
        // SAFETY: there is data for every part.
        let resource = unsafe {
            match object.kind {
                ObjectKind::Buffer => {
                    let mut d: D3D11_BUFFER_DESC = description(object)?;
                    d.MiscFlags &= !(SHARING as u32);
                    let mut made = None;
                    device.CreateBuffer(&d, Some(data.as_ptr()), Some(&mut made))?;
                    made.ok_or("nothing made")?.cast()?
                }
                ObjectKind::Texture1D => {
                    let d: D3D11_TEXTURE1D_DESC = description(object)?;
                    let mut made = None;
                    device.CreateTexture1D(&d, Some(data.as_ptr()), Some(&mut made))?;
                    made.ok_or("nothing made")?.cast()?
                }
                ObjectKind::Texture2D => {
                    let mut d: D3D11_TEXTURE2D_DESC = description(object)?;
                    d.MiscFlags &= !(SHARING as u32);
                    let mut made = None;
                    if d.Usage == D3D11_USAGE_IMMUTABLE {
                        device.CreateTexture2D(&d, Some(data.as_ptr()), Some(&mut made))?;
                        made.ok_or("nothing made")?.cast()?
                    } else {
                        device.CreateTexture2D(&d, None, Some(&mut made))?;
                        let texture: ID3D11Resource = made.ok_or("nothing made")?.cast()?;
                        (d.Usage, d.BindFlags, d.MiscFlags) = (D3D11_USAGE_STAGING, 0, 0);
                        d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE.0 as u32;
                        let mut staging = None;
                        device.CreateTexture2D(&d, Some(data.as_ptr()), Some(&mut staging))?;
                        context.CopyResource(&texture, &staging.ok_or("nothing made")?);
                        texture
                    }
                }
                _ => {
                    let d: D3D11_TEXTURE3D_DESC = description(object)?;
                    let mut made = None;
                    device.CreateTexture3D(&d, Some(data.as_ptr()), Some(&mut made))?;
                    made.ok_or("nothing made")?.cast()?
                }
            }
        };
        self.resources.insert(object.address, (resource, shape));
        Ok(())
    }

    unsafe fn view_or_state(&mut self, device: &ID3D11Device, object: &Object) -> Result<()> {
        let address = object.address;
        let shown = || {
            self.resources
                .get(&object.resource)
                .map(|(resource, _)| resource)
                .ok_or("its resource is missing")
        };
        // SAFETY: each description has the type that the recorder read it as.
        unsafe {
            macro_rules! make {
                ($map:ident, $method:ident($($argument:expr),*)) => {{
                    let mut made = None;
                    device.$method($($argument,)* Some(&mut made))?;
                    self.$map.insert(address, made.ok_or("nothing made")?);
                }};
            }
            match object.kind {
                ObjectKind::ShaderResourceView => {
                    let d: D3D11_SHADER_RESOURCE_VIEW_DESC = description(object)?;
                    make!(resource_views, CreateShaderResourceView(shown()?, Some(&d)));
                }
                ObjectKind::RenderTargetView => {
                    let d: D3D11_RENDER_TARGET_VIEW_DESC = description(object)?;
                    make!(targets, CreateRenderTargetView(shown()?, Some(&d)));
                }
                ObjectKind::DepthStencilView => {
                    let d: D3D11_DEPTH_STENCIL_VIEW_DESC = description(object)?;
                    make!(depths, CreateDepthStencilView(shown()?, Some(&d)));
                }
                ObjectKind::UnorderedAccessView => {
                    let d: D3D11_UNORDERED_ACCESS_VIEW_DESC = description(object)?;
                    make!(unordered, CreateUnorderedAccessView(shown()?, Some(&d)));
                }
                ObjectKind::Sampler => {
                    let d: D3D11_SAMPLER_DESC = description(object)?;
                    make!(samplers, CreateSamplerState(&d));
                }
                ObjectKind::BlendState => {
                    let d: D3D11_BLEND_DESC = description(object)?;
                    make!(blends, CreateBlendState(&d));
                }
                ObjectKind::DepthStencilState => {
                    let d: D3D11_DEPTH_STENCIL_DESC = description(object)?;
                    make!(depth_states, CreateDepthStencilState(&d));
                }
                ObjectKind::RasterizerState => {
                    let d: D3D11_RASTERIZER_DESC = description(object)?;
                    make!(rasterizers, CreateRasterizerState(&d));
                }
                _ => {}
            }
        }
        Ok(())
    }

    unsafe fn shader(
        &mut self,
        device: &ID3D11Device,
        recording: &Recording,
        object: &Object,
        stage: Stage,
    ) -> Result<()> {
        let address = object.address;
        let code = &recording
            .shaders
            .get(&address)
            .ok_or("its code is missing")?
            .dxbc;
        // SAFETY: the code is whatever the game made its shader from.
        unsafe {
            macro_rules! make {
                ($map:ident, $method:ident) => {{
                    let mut made = None;
                    device.$method(code, None, Some(&mut made))?;
                    self.$map.insert(address, made.ok_or("nothing made")?);
                }};
            }
            match stage {
                Stage::Vertex => make!(vertex_shaders, CreateVertexShader),
                Stage::Hull => make!(hull_shaders, CreateHullShader),
                Stage::Domain => make!(domain_shaders, CreateDomainShader),
                Stage::Geometry => make!(geometry_shaders, CreateGeometryShader),
                Stage::Pixel => make!(pixel_shaders, CreatePixelShader),
                Stage::Compute => make!(compute_shaders, CreateComputeShader),
            }
        }
        Ok(())
    }

    unsafe fn layout(
        &mut self,
        device: &ID3D11Device,
        object: &Object,
        layouts: &HashMap<u64, InputLayout>,
    ) -> Result<()> {
        let layout = layouts
            .get(&object.address)
            .ok_or("no draw tells what is in it")?;
        let names: Vec<CString> = layout
            .elements
            .iter()
            .map(|element| CString::new(element.semantic.0))
            .collect::<std::result::Result<_, _>>()?;
        let elements: Vec<_> = layout
            .elements
            .iter()
            .zip(&names)
            .map(|(element, name)| D3D11_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: element.semantic.1,
                Format: DXGI_FORMAT(element.format as i32),
                InputSlot: element.stream,
                AlignedByteOffset: element.offset,
                InputSlotClass: D3D11_INPUT_CLASSIFICATION(element.per_instance.into()),
                InstanceDataStepRate: element.per_instance.into(),
            })
            .collect();
        // The engine keeps 8 bytes before the container.
        let start = layout
            .code
            .windows(4)
            .position(|bytes| bytes == b"DXBC")
            .ok_or("the shader is not DXBC")?;
        let mut made = None;
        // SAFETY: the names outlive the call.
        unsafe { device.CreateInputLayout(&elements, &layout.code[start..], Some(&mut made)) }?;
        self.layouts
            .insert(object.address, made.ok_or("nothing made")?);
        Ok(())
    }
}
