//! `ID3D11Device`, for the game and for plugins.

use crate::{
    context::ContextObject,
    interfaces::{IDXGIVkSwapChain, IDXGIVkSwapChainFactory, IDXGIVkSwapChainFactory_Impl},
    listener,
    live::live,
    log,
    objects::{
        BlendObject, Body, BufferObject, ComputeShaderObject, DepthStateObject, DepthTargetObject,
        DomainShaderObject, GeometryShaderObject, HullShaderObject, InputLayoutObject, Mapped,
        Ours, PixelShaderObject, QueryObject, RasterizerObject, ResourceViewObject, SamplerObject,
        TargetObject, Texture1DObject, Texture2DObject, Texture3DObject, UnorderedViewObject,
        VertexShaderObject, address, body, buffer,
    },
    present::Presenter,
    sharing,
};
use ash::vk;
use ffxivk_backend::{
    device::{Dimension, FRAMES},
    own::Layout,
    query,
    resource::{Buffer, Texture, View},
    shader::Shader,
};
use ffxivk_cmd_ir::{
    Address,
    description::Blend,
    input::InputElement,
    object::SEMANTICS,
    shape::{Block, Shape},
    state::Stage,
};
use ffxivk_gpu::format;
use std::{
    borrow::Cow,
    collections::HashMap,
    ffi::c_void,
    fmt::Display,
    path::PathBuf,
    ptr,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};
use windows::{
    Win32::{
        Foundation::{E_INVALIDARG, E_NOTIMPL, E_POINTER, HANDLE, S_FALSE},
        Graphics::{
            Direct3D::{D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0},
            Direct3D11::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{ComObject, GUID, HRESULT, IUnknown, Interface, OutRef, PSTR, Ref, Result, implement},
};

#[implement(ID3D11Device, IDXGIDevice1, IDXGIVkSwapChainFactory)]
pub struct DeviceObject {
    adapter: IDXGIAdapter,
    flags: u32,
}

/// The one device of the process, which is never freed.
struct Shared(ID3D11Device, ID3D11DeviceContext);

// SAFETY: D3D11 allows every thread to use the device, and ours lets one thread at a time use the context.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

static DEVICE: OnceLock<Shared> = OnceLock::new();

/// `None` before there is one.
pub fn device() -> Option<ID3D11Device> {
    DEVICE.get().map(|shared| shared.0.clone())
}

pub fn context() -> Option<ID3D11DeviceContext> {
    DEVICE.get().map(|shared| shared.1.clone())
}

/// Makes the device for the game.
pub fn create(adapter: IDXGIAdapter, flags: u32) -> ID3D11Device {
    let shared = DEVICE.get_or_init(|| {
        let device = ComObject::new(DeviceObject { adapter, flags });
        let context = ID3D11DeviceContext1::from(ContextObject::immediate()).into();
        listener::remember(&context);
        Shared(device.to_interface(), context)
    });
    shared.0.clone()
}

/// What something is made with, or nothing with a line in the log.
fn or_log<T, E: Display>(what: &str, made: std::result::Result<T, E>) -> Option<T> {
    made.inspect_err(|error| log::once(format_args!("{what}: {error}")))
        .ok()
}

/// The 32-bit words of a description.
///
/// # Safety
/// `T` is one of D3D11's descriptions, which only have 32-bit numbers and no padding, and has `N` of them.
unsafe fn words<const N: usize, T>(description: &T) -> &[u32; N] {
    const { assert!(size_of::<T>() == N * 4 && align_of::<T>() == 4) };
    // SAFETY: the caller guarantees the type.
    unsafe { &*ptr::from_ref(description).cast() }
}

/// The reverse of [`words`].
///
/// # Safety
/// As for [`words`].
unsafe fn from_words<const N: usize, T: Copy>(words: &[u32; N]) -> T {
    const { assert!(size_of::<T>() == N * 4 && align_of::<T>() == 4) };
    // SAFETY: the caller guarantees the type.
    unsafe { *words.as_ptr().cast() }
}

/// Borrow the caller's mip levels until the upload is queued. Only rows or slices with padding need repacking.
///
/// # Safety
/// `data` is null, or has as many items as the texture has parts. Their bytes must stay readable and unchanged for `'a`.
unsafe fn initial<'a>(
    shape: Shape,
    data: *const D3D11_SUBRESOURCE_DATA,
) -> ffxivk_backend::Result<Option<Vec<Cow<'a, [u8]>>>> {
    if data.is_null() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(shape.parts() as usize);
    for part in 0..shape.parts() {
        // SAFETY: the caller guarantees the items and their data.
        unsafe {
            let item = &*data.add(part as usize);
            if item.pSysMem.is_null() {
                return Err("a part without data".into());
            }
            let (row, slice) = (item.SysMemPitch, item.SysMemSlicePitch);
            let size = shape.data_size(part, None, row, slice);
            let bytes = std::slice::from_raw_parts(item.pSysMem.cast(), size);
            let [width, rows, slices] = shape.extent(part, None);
            let tight = (rows == 1 || row as usize == width)
                && (slices == 1 || slice as usize == width * rows);
            out.push(if tight {
                Cow::Borrowed(bytes)
            } else {
                Cow::Owned(shape.tight(part, bytes, row, slice))
            });
        }
    }
    Ok(Some(out))
}

/// # Safety
/// As for [`initial`], and `words` describes a texture of this dimension.
unsafe fn texture(
    dimension: Dimension,
    words: &[u32],
    is_staging: bool,
    data: *const D3D11_SUBRESOURCE_DATA,
) -> Body {
    let make = || -> ffxivk_backend::Result<Body> {
        let device = live().device;
        if is_staging {
            let shape = match dimension {
                Dimension::One => Shape::texture_1d(words),
                Dimension::Two => Shape::texture_2d(words),
                Dimension::Three => Shape::texture_3d(words),
            };
            let shape = shape.ok_or("an unusual kind of texture")?;
            // SAFETY: the caller guarantees the data.
            let data = unsafe { initial(shape, data) }?.map(|parts| parts.concat());
            let staging = device.create_staging(shape, data.as_deref())?;
            return Ok(Body::Staging(Arc::new(staging)));
        }
        let texture = device.create_texture(dimension, words)?;
        // SAFETY: the caller guarantees the data.
        if let Some(data) = unsafe { initial(texture.shape, data) }? {
            device.fill_parts(&texture, &data)?;
        }
        Ok(Body::Image(device.share(texture)))
    };
    let made = make().inspect_err(|error| _ = live().is_loss(&**error));
    or_log(&format!("a texture {dimension:?} {words:?}"), made).unwrap_or(Body::Nothing)
}

/// The dimension of a resource as views name it, with its format, mips and layers.
struct Whole {
    /// 1 for a buffer, 2 to 4 for textures.
    kind: u32,
    format: u32,
    mips: u32,
    layers: u32,
    is_cube: bool,
    /// Elements of a buffer.
    elements: u32,
}

/// Describes a resource to views that name nothing.
fn whole(resource: &ID3D11Resource) -> Whole {
    let mut whole = Whole {
        kind: 0,
        format: 0,
        mips: 1,
        layers: 1,
        is_cube: false,
        elements: 0,
    };
    // SAFETY: the pointers lead to variables here, and the casts fail if the resource is of another kind.
    unsafe {
        if let Ok(buffer) = resource.cast::<ID3D11Buffer>() {
            let mut d = D3D11_BUFFER_DESC::default();
            buffer.GetDesc(&mut d);
            whole.kind = 1;
            whole.elements = d.ByteWidth.checked_div(d.StructureByteStride).unwrap_or(0);
        } else if let Ok(texture) = resource.cast::<ID3D11Texture2D>() {
            let mut d = D3D11_TEXTURE2D_DESC::default();
            texture.GetDesc(&mut d);
            (whole.kind, whole.format) = (3, d.Format.0 as u32);
            (whole.mips, whole.layers) = (d.MipLevels, d.ArraySize);
            whole.is_cube = d.MiscFlags & D3D11_RESOURCE_MISC_TEXTURECUBE.0 as u32 != 0;
        } else if let Ok(texture) = resource.cast::<ID3D11Texture3D>() {
            let mut d = D3D11_TEXTURE3D_DESC::default();
            texture.GetDesc(&mut d);
            (whole.kind, whole.format, whole.mips) = (4, d.Format.0 as u32, d.MipLevels);
        } else if let Ok(texture) = resource.cast::<ID3D11Texture1D>() {
            let mut d = D3D11_TEXTURE1D_DESC::default();
            texture.GetDesc(&mut d);
            (whole.kind, whole.format) = (2, d.Format.0 as u32);
            (whole.mips, whole.layers) = (d.MipLevels, d.ArraySize);
        }
    }
    whole
}

/// Copies a description, or makes one that shows everything. `make` gets the resource for that.
///
/// # Safety
/// `description` is null or valid, and `T` is as [`words`] needs it.
unsafe fn view_words<const N: usize, T>(
    resource: &ID3D11Resource,
    description: *const T,
    make: impl FnOnce(&Whole) -> [u32; N],
) -> [u32; N] {
    // SAFETY: the caller guarantees the pointer and the type.
    let description = unsafe { description.as_ref().map(|it| *words::<N, T>(it)) };
    let mut words = description.unwrap_or_else(|| make(&whole(resource)));
    if words[0] == 0 {
        words[0] = whole(resource).format;
    }
    words
}

const ALL: u32 = u32::MAX;

/// Targets of this format are not supported.
const B8G8R8X8: u32 = 88;

macro_rules! shaders {
    ($($method:ident($interface:ident) $object:ident $stage:ident;)*) => {$(
        fn $method(
            &self,
            code: *const c_void,
            length: usize,
            _: Ref<ID3D11ClassLinkage>,
            to: OutRef<$interface>,
        ) -> Result<()> {
            if to.is_null() {
                return Err(S_FALSE.into());
            }
            // SAFETY: the caller has to give a pointer to that much code.
            let shader = unsafe { shader(Stage::$stage, code, length) }?;
            to.write(Some($object { shader }.keep()))
        }
    )*};
}

/// # Safety
/// The code is null or has that length.
unsafe fn shader(
    stage: Stage,
    code: *const c_void,
    length: usize,
) -> Result<Option<&'static Shader>> {
    if code.is_null() {
        return Err(E_INVALIDARG.into());
    }
    // SAFETY: the caller guarantees it.
    let code: &[u8] = unsafe { std::slice::from_raw_parts(code.cast(), length) };
    save(stage, code);
    Ok(or_log(
        &format!("a {stage:?} shader"),
        live().device.create_shader(stage, code),
    ))
}

/// Writes a shader to the directory `FFXIVK_SHADERS`, if there is one, to look for mistakes in how it is compiled.
fn save(stage: Stage, code: &[u8]) {
    static DIRECTORY: OnceLock<Option<PathBuf>> = OnceLock::new();
    let directory = DIRECTORY.get_or_init(|| std::env::var_os("FFXIVK_SHADERS").map(PathBuf::from));
    let Some((directory, checksum)) = directory.as_ref().zip(code.get(4..20)) else {
        return;
    };
    let name: String = checksum.iter().map(|byte| format!("{byte:02x}")).collect();
    let path = directory.join(format!("{name}-{stage:?}.dxbc"));
    if !path.exists() {
        // It is only for looking at.
        _ = std::fs::write(path, code);
    }
}

macro_rules! states {
    ($($method:ident($description:ident, $interface:ident) $object:ident;)*) => {$(
        fn $method(&self, description: *const $description, to: OutRef<$interface>) -> Result<()> {
            if to.is_null() {
                return Err(S_FALSE.into());
            }
            // SAFETY: the caller has to give a pointer that is valid.
            let description = *unsafe { description.as_ref() }.ok_or(E_INVALIDARG)?;
            to.write(Some($object { description }.keep()))
        }
    )*};
}

impl ID3D11Device_Impl for DeviceObject_Impl {
    fn CreateBuffer(
        &self,
        description: *const D3D11_BUFFER_DESC,
        data: *const D3D11_SUBRESOURCE_DATA,
        to: OutRef<ID3D11Buffer>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: the caller has to give pointers that are valid, and as much data as the buffer is long.
        let (description, data) = unsafe {
            let description = *description.as_ref().ok_or(E_INVALIDARG)?;
            let size = description.ByteWidth as usize;
            let data = data.as_ref();
            if data.is_some_and(|data| data.pSysMem.is_null()) {
                return Err(E_INVALIDARG.into());
            }
            let data = data.map(|data| std::slice::from_raw_parts(data.pSysMem.cast(), size));
            (description, data)
        };
        // SAFETY: the description only has 32-bit numbers.
        let made = live()
            .device
            .create_buffer(unsafe { words(&description) }, data)
            .inspect_err(|error| _ = live().is_loss(&**error));
        let made = or_log(&format!("a buffer {description:?}"), made);
        live().check()?;
        let made = made.ok_or(E_INVALIDARG)?;
        let buffer = Arc::new(made);
        to.write(Some(
            BufferObject {
                buffer,
                description,
            }
            .keep(),
        ))
    }

    fn CreateTexture1D(
        &self,
        description: *const D3D11_TEXTURE1D_DESC,
        data: *const D3D11_SUBRESOURCE_DATA,
        to: OutRef<ID3D11Texture1D>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: the caller has to give pointers that are valid. The description only has 32-bit numbers.
        unsafe {
            let mut description = *description.as_ref().ok_or(E_INVALIDARG)?;
            let is_staging = description.Usage == D3D11_USAGE_STAGING;
            let words = words::<8, _>(&description);
            let body = texture(Dimension::One, words, is_staging, data);
            live().check()?;
            description.MipLevels = mips(&body, description.MipLevels);
            let mapped = Mapped::new(description.Usage);
            to.write(Some(
                Texture1DObject {
                    body,
                    mapped,
                    description,
                }
                .keep(),
            ))
        }
    }

    fn CreateTexture2D(
        &self,
        description: *const D3D11_TEXTURE2D_DESC,
        data: *const D3D11_SUBRESOURCE_DATA,
        to: OutRef<ID3D11Texture2D>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: as above.
        unsafe {
            let mut description = *description.as_ref().ok_or(E_INVALIDARG)?;
            let is_staging = description.Usage == D3D11_USAGE_STAGING;
            let words = words::<11, _>(&description);
            let body = texture(Dimension::Two, words, is_staging, data);
            live().check()?;
            description.MipLevels = mips(&body, description.MipLevels);
            let mapped = Mapped::new(description.Usage);
            to.write(Some(
                Texture2DObject {
                    body,
                    mapped,
                    description,
                }
                .keep(),
            ))
        }
    }

    fn CreateTexture3D(
        &self,
        description: *const D3D11_TEXTURE3D_DESC,
        data: *const D3D11_SUBRESOURCE_DATA,
        to: OutRef<ID3D11Texture3D>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: as above.
        unsafe {
            let mut description = *description.as_ref().ok_or(E_INVALIDARG)?;
            let is_staging = description.Usage == D3D11_USAGE_STAGING;
            let words = words::<9, _>(&description);
            let body = texture(Dimension::Three, words, is_staging, data);
            live().check()?;
            description.MipLevels = mips(&body, description.MipLevels);
            let mapped = Mapped::new(description.Usage);
            to.write(Some(
                Texture3DObject {
                    body,
                    mapped,
                    description,
                }
                .keep(),
            ))
        }
    }

    fn CreateShaderResourceView(
        &self,
        resource: Ref<ID3D11Resource>,
        description: *const D3D11_SHADER_RESOURCE_VIEW_DESC,
        to: OutRef<ID3D11ShaderResourceView>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        let object = address(resource.as_ref());
        let resource = resource.ok()?;
        // SAFETY: the caller has to give pointers that are valid. The description only has 32-bit numbers.
        let words = unsafe {
            view_words::<6, _>(resource, description, |whole| {
                let Whole { mips, layers, .. } = *whole;
                match (whole.kind, layers) {
                    (1, _) => [0, 1, 0, whole.elements, 0, 0],
                    (2, 1) => [0, 2, 0, mips, 0, 0],
                    (2, _) => [0, 3, 0, mips, 0, layers],
                    (4, _) => [0, 8, 0, mips, 0, 0],
                    (_, 6) if whole.is_cube => [0, 9, 0, mips, 0, 0],
                    (_, _) if whole.is_cube => [0, 10, 0, mips, 0, layers / 6],
                    (_, 1) => [0, 4, 0, mips, 0, 0],
                    _ => [0, 5, 0, mips, 0, layers],
                }
            })
        };
        let made = view(
            object,
            |buffer| live().device.create_buffer_view(buffer, &words),
            |texture| live().device.create_resource_view(texture, &words),
        )
        .inspect_err(|error| _ = live().is_loss(&**error));
        let view = or_log(&format!("a view for shaders {words:?}"), made);
        live().check()?;
        to.write(Some(
            ResourceViewObject {
                view,
                resource: resource.clone(),
                // SAFETY: as above.
                description: unsafe { from_words(&words) },
            }
            .keep(),
        ))
    }

    fn CreateUnorderedAccessView(
        &self,
        resource: Ref<ID3D11Resource>,
        description: *const D3D11_UNORDERED_ACCESS_VIEW_DESC,
        to: OutRef<ID3D11UnorderedAccessView>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        let object = address(resource.as_ref());
        let resource = resource.ok()?;
        // SAFETY: as above.
        let words = unsafe {
            view_words::<5, _>(resource, description, |whole| match whole.kind {
                1 => [0, 1, 0, whole.elements, 0],
                2 => [0, 2, 0, 0, 0],
                4 => [0, 8, 0, 0, ALL],
                _ if whole.layers == 1 => [0, 4, 0, 0, 0],
                _ => [0, 5, 0, 0, whole.layers],
            })
        };
        let made = view(
            object,
            |buffer| live().device.create_unordered_buffer_view(buffer, &words),
            |texture| live().device.create_unordered_view(texture, &words),
        )
        .inspect_err(|error| _ = live().is_loss(&**error));
        let view = or_log(&format!("a view for shaders to write to {words:?}"), made);
        live().check()?;
        to.write(Some(
            UnorderedViewObject {
                view,
                resource: resource.clone(),
                // SAFETY: as above.
                description: unsafe { from_words(&words) },
            }
            .keep(),
        ))
    }

    fn CreateRenderTargetView(
        &self,
        resource: Ref<ID3D11Resource>,
        description: *const D3D11_RENDER_TARGET_VIEW_DESC,
        to: OutRef<ID3D11RenderTargetView>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        let object = address(resource.as_ref());
        let resource = resource.ok()?;
        // SAFETY: as above.
        let words = unsafe {
            view_words::<5, _>(resource, description, |whole| match whole.kind {
                2 => [0, 2, 0, 0, 0],
                4 => [0, 8, 0, 0, ALL],
                _ if whole.layers == 1 => [0, 4, 0, 0, 0],
                _ => [0, 5, 0, 0, whole.layers],
            })
        };
        // SAFETY: the caller has to give a resource that is alive.
        let target = match unsafe { body(object) } {
            Some((Body::Image(texture), _)) => live().device.create_target(texture, &words),
            _ => Err("not a texture that can be drawn to".into()),
        }
        .inspect_err(|error| _ = live().is_loss(&**error));
        let target = or_log(&format!("a target {words:?}"), target);
        live().check()?;
        to.write(Some(
            TargetObject {
                target,
                resource: resource.clone(),
                // SAFETY: as above.
                description: unsafe { from_words(&words) },
            }
            .keep(),
        ))
    }

    fn CreateDepthStencilView(
        &self,
        resource: Ref<ID3D11Resource>,
        description: *const D3D11_DEPTH_STENCIL_VIEW_DESC,
        to: OutRef<ID3D11DepthStencilView>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        let object = address(resource.as_ref());
        let resource = resource.ok()?;
        // SAFETY: as above.
        let words = unsafe {
            view_words::<6, _>(resource, description, |whole| match whole.kind {
                2 => [0, 1, 0, 0, 0, 0],
                _ if whole.layers == 1 => [0, 3, 0, 0, 0, 0],
                _ => [0, 4, 0, 0, 0, whole.layers],
            })
        };
        // SAFETY: the caller has to give a resource that is alive.
        let target = match unsafe { body(object) } {
            Some((Body::Image(texture), _)) => live().device.create_depth_target(texture, &words),
            _ => Err("not a texture that can be drawn to".into()),
        }
        .inspect_err(|error| _ = live().is_loss(&**error));
        let target = or_log(&format!("a depth target {words:?}"), target);
        live().check()?;
        to.write(Some(
            DepthTargetObject {
                target,
                resource: resource.clone(),
                // SAFETY: as above.
                description: unsafe { from_words(&words) },
            }
            .keep(),
        ))
    }

    fn CreateInputLayout(
        &self,
        elements: *const D3D11_INPUT_ELEMENT_DESC,
        count: u32,
        _: *const c_void,
        _: usize,
        to: OutRef<ID3D11InputLayout>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        let elements = if count == 0 {
            &[]
        } else if elements.is_null() {
            return Err(E_INVALIDARG.into());
        } else {
            // SAFETY: the caller has to give a pointer to that many.
            unsafe { std::slice::from_raw_parts(elements, count as usize) }
        };
        // SAFETY: the caller has to give names that are valid.
        let layout = or_log("an input layout", unsafe { layout(elements) });
        to.write(Some(InputLayoutObject { layout }.keep()))
    }

    fn CreateBlendState(
        &self,
        description: *const D3D11_BLEND_DESC,
        to: OutRef<ID3D11BlendState>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        // SAFETY: the caller has to give a pointer that is valid.
        let description = *unsafe { description.as_ref() }.ok_or(E_INVALIDARG)?;
        let state = live().device.blend_state(&blend_words(&description));
        to.write(Some(BlendObject { description, state }.keep()))
    }

    fn CreateSamplerState(
        &self,
        description: *const D3D11_SAMPLER_DESC,
        to: OutRef<ID3D11SamplerState>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: the caller has to give a pointer that is valid. The description only has 32-bit numbers.
        let (description, sampler) = unsafe {
            let description = *description.as_ref().ok_or(E_INVALIDARG)?;
            let sampler = live().device.create_sampler(words(&description));
            (description, sampler)
        };
        let sampler = sampler.inspect_err(|error| _ = live().is_loss(&**error));
        let sampler = or_log(&format!("a sampler {description:?}"), sampler);
        live().check()?;
        let object = SamplerObject {
            description,
            sampler,
        };
        to.write(Some(object.keep()))
    }

    shaders! {
        CreateVertexShader(ID3D11VertexShader) VertexShaderObject Vertex;
        CreateGeometryShader(ID3D11GeometryShader) GeometryShaderObject Geometry;
        CreatePixelShader(ID3D11PixelShader) PixelShaderObject Pixel;
        CreateHullShader(ID3D11HullShader) HullShaderObject Hull;
        CreateDomainShader(ID3D11DomainShader) DomainShaderObject Domain;
        CreateComputeShader(ID3D11ComputeShader) ComputeShaderObject Compute;
    }

    states! {
        CreateDepthStencilState(D3D11_DEPTH_STENCIL_DESC, ID3D11DepthStencilState) DepthStateObject;
        CreateRasterizerState(D3D11_RASTERIZER_DESC, ID3D11RasterizerState) RasterizerObject;
    }

    fn CreateGeometryShaderWithStreamOutput(
        &self,
        _: *const c_void,
        _: usize,
        _: *const D3D11_SO_DECLARATION_ENTRY,
        _: u32,
        _: *const u32,
        _: u32,
        _: u32,
        _: Ref<ID3D11ClassLinkage>,
        _: OutRef<ID3D11GeometryShader>,
    ) -> Result<()> {
        log::once("a geometry shader that writes to buffers");
        Err(E_NOTIMPL.into())
    }

    fn CreateClassLinkage(&self) -> Result<ID3D11ClassLinkage> {
        Err(E_NOTIMPL.into())
    }

    fn CreateQuery(
        &self,
        description: *const D3D11_QUERY_DESC,
        to: OutRef<ID3D11Query>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: the caller has to give a pointer that is valid.
        let object = make_query(unsafe { description.as_ref() })?;
        let object: ID3D11Predicate = object;
        to.write(Some(object.cast()?))
    }

    fn CreatePredicate(
        &self,
        description: *const D3D11_QUERY_DESC,
        to: OutRef<ID3D11Predicate>,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        live().check()?;
        // SAFETY: as above.
        to.write(Some(make_query(unsafe { description.as_ref() })?))
    }

    fn CreateCounter(&self, _: *const D3D11_COUNTER_DESC, _: OutRef<ID3D11Counter>) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn CreateDeferredContext(&self, _: u32, to: OutRef<ID3D11DeviceContext>) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        let context = ID3D11DeviceContext1::from(ContextObject::deferred());
        to.write(Some(context.into()))
    }

    fn OpenSharedResource(
        &self,
        handle: HANDLE,
        kind: *const GUID,
        to: *mut *mut c_void,
    ) -> Result<()> {
        if to.is_null() {
            return Err(S_FALSE.into());
        }
        // SAFETY: the caller guarantees the pointers.
        unsafe {
            to.write(ptr::null_mut());
            live().check()?;
            let adapter = self.adapter.GetDesc()?.AdapterLuid;
            let opened = sharing::open(handle, adapter);
            let opened = opened.inspect_err(|error| _ = live().is_loss(&**error));
            let opened = or_log("a texture of another process", opened);
            live().check()?;
            let (body, mut description) = opened.ok_or(E_INVALIDARG)?;
            description.MipLevels = mips(&body, description.MipLevels);
            let mapped = Mapped::new(description.Usage);
            let texture: ID3D11Texture2D = Texture2DObject {
                body,
                mapped,
                description,
            }
            .keep();
            texture.query(kind, to).ok()
        }
    }

    fn CheckFormatSupport(&self, format: DXGI_FORMAT) -> Result<u32> {
        use vk::ImageUsageFlags as Usage;
        let format = format.0 as u32;
        let is_depth = matches!(format, 40 | 44 | 45 | 55);
        let Some(image) = format::image(format, is_depth) else {
            log::once(format_args!(
                "asked about the format {format}, which we do not know"
            ));
            return Err(E_INVALIDARG.into());
        };
        let mut support = D3D11_FORMAT_SUPPORT_TEXTURE1D.0
            | D3D11_FORMAT_SUPPORT_TEXTURE2D.0
            | D3D11_FORMAT_SUPPORT_TEXTURE3D.0
            | D3D11_FORMAT_SUPPORT_TEXTURECUBE.0
            | D3D11_FORMAT_SUPPORT_MIP.0
            | D3D11_FORMAT_SUPPORT_CPU_LOCKABLE.0;
        // Views of formats that leave open what the numbers are have to name another one.
        let is_open = format == 44 || !format::family(format).is_empty();
        let allows = |usage| !is_open && live().device.allows(image, usage);
        if allows(Usage::SAMPLED) && !is_depth {
            support |= D3D11_FORMAT_SUPPORT_SHADER_LOAD.0 | D3D11_FORMAT_SUPPORT_SHADER_SAMPLE.0;
        }
        if is_depth && allows(Usage::DEPTH_STENCIL_ATTACHMENT) {
            support |= D3D11_FORMAT_SUPPORT_DEPTH_STENCIL.0;
        }
        if !is_depth && allows(Usage::COLOR_ATTACHMENT) && format != B8G8R8X8 {
            support |= D3D11_FORMAT_SUPPORT_RENDER_TARGET.0;
            if live().device.can_blend(image) {
                support |= D3D11_FORMAT_SUPPORT_BLENDABLE.0;
            }
        }
        let is_compressed = matches!(format, 70..=84 | 94..=99);
        if !is_depth && !is_open && !is_compressed {
            support |= D3D11_FORMAT_SUPPORT_IA_VERTEX_BUFFER.0;
        }
        if !is_depth && allows(Usage::STORAGE) {
            support |= D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW.0;
        }
        Ok(support as u32)
    }

    fn CheckMultisampleQualityLevels(&self, _: DXGI_FORMAT, samples: u32) -> Result<u32> {
        Ok(u32::from(samples == 1))
    }

    fn CheckCounterInfo(&self, to: *mut D3D11_COUNTER_INFO) {
        if !to.is_null() {
            // SAFETY: the caller has to give a pointer that is valid.
            unsafe { to.write(D3D11_COUNTER_INFO::default()) };
        }
    }

    fn CheckCounter(
        &self,
        _: *const D3D11_COUNTER_DESC,
        _: *mut D3D11_COUNTER_TYPE,
        _: *mut u32,
        _: PSTR,
        _: *mut u32,
        _: PSTR,
        _: *mut u32,
        _: PSTR,
        _: *mut u32,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn CheckFeatureSupport(
        &self,
        feature: D3D11_FEATURE,
        to: *mut c_void,
        size: u32,
    ) -> Result<()> {
        if feature == D3D11_FEATURE_SHADER_MIN_PRECISION_SUPPORT
            && size as usize == size_of::<D3D11_FEATURE_DATA_SHADER_MIN_PRECISION_SUPPORT>()
            && !to.is_null()
        {
            // All numbers have 32 bits.
            let precision = D3D11_FEATURE_DATA_SHADER_MIN_PRECISION_SUPPORT::default();
            // SAFETY: the caller has to give a pointer to as much memory as it says.
            unsafe {
                to.cast::<D3D11_FEATURE_DATA_SHADER_MIN_PRECISION_SUPPORT>()
                    .write(precision)
            };
            return Ok(());
        }
        if feature != D3D11_FEATURE_THREADING
            || size as usize != size_of::<D3D11_FEATURE_DATA_THREADING>()
            || to.is_null()
        {
            log::once(format_args!("asked about the feature {}", feature.0));
            return Err(E_INVALIDARG.into());
        }
        let threading = D3D11_FEATURE_DATA_THREADING {
            DriverConcurrentCreates: true.into(),
            DriverCommandLists: false.into(),
        };
        // SAFETY: the caller has to give a pointer to as much memory as it says.
        unsafe { to.cast::<D3D11_FEATURE_DATA_THREADING>().write(threading) };
        Ok(())
    }

    fn GetPrivateData(&self, _: *const GUID, size: *mut u32, _: *mut c_void) -> Result<()> {
        no_private_data(size)
    }

    fn SetPrivateData(&self, _: *const GUID, _: u32, _: *const c_void) -> Result<()> {
        Ok(())
    }

    fn SetPrivateDataInterface(&self, _: *const GUID, _: Ref<IUnknown>) -> Result<()> {
        Ok(())
    }

    fn GetFeatureLevel(&self) -> D3D_FEATURE_LEVEL {
        D3D_FEATURE_LEVEL_11_0
    }

    fn GetCreationFlags(&self) -> u32 {
        self.flags
    }

    fn GetDeviceRemovedReason(&self) -> Result<()> {
        live().problem().map_or(Ok(()), |code| Err(code.into()))
    }

    fn GetImmediateContext(&self, to: OutRef<ID3D11DeviceContext>) {
        // The caller cannot be told about a null pointer.
        _ = to.write(context());
    }

    fn SetExceptionMode(&self, _: u32) -> Result<()> {
        Ok(())
    }

    fn GetExceptionMode(&self) -> u32 {
        0
    }
}

/// The mips of a texture, for which the description can say zero.
fn mips(body: &Body, described: u32) -> u32 {
    let shape = match body {
        Body::Image(texture) => texture.shape,
        Body::Staging(staging) => staging.shape,
        Body::Nothing => return described,
    };
    match shape {
        Shape::Texture { mips, .. } => mips,
        Shape::Buffer { .. } => described,
    }
}

/// The words of `D3D11_BLEND_DESC`. The masks at the ends of its parts are followed by padding.
fn blend_words(d: &D3D11_BLEND_DESC) -> Blend {
    let mut words = [0; 66];
    words[0] = u32::from(d.AlphaToCoverageEnable.as_bool());
    words[1] = u32::from(d.IndependentBlendEnable.as_bool());
    let (targets, _) = words[2..].as_chunks_mut();
    // Without independent blending, all have the state of the first, and nobody has to fill in the others.
    let used = if d.IndependentBlendEnable.as_bool() {
        d.RenderTarget.len()
    } else {
        1
    };
    for (words, d) in targets.iter_mut().zip(&d.RenderTarget[..used]) {
        let mask = u32::from(d.RenderTargetWriteMask) & D3D11_COLOR_WRITE_ENABLE_ALL.0 as u32;
        // Without blending, the rest has no effect, and equal states should have equal words.
        *words = if d.BlendEnable.as_bool() {
            [
                1,
                d.SrcBlend.0 as u32,
                d.DestBlend.0 as u32,
                d.BlendOp.0 as u32,
                d.SrcBlendAlpha.0 as u32,
                d.DestBlendAlpha.0 as u32,
                d.BlendOpAlpha.0 as u32,
                mask,
            ]
        } else {
            [0, 2, 1, 1, 2, 1, 1, mask]
        };
    }
    words
}

/// The same name with a lifetime that never ends.
fn semantic(name: &str) -> &'static str {
    static OTHERS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let is_same = |known: &&'static str| known.eq_ignore_ascii_case(name);
    if let Some((known, _)) = SEMANTICS.iter().find(|(known, _)| is_same(known)) {
        return known;
    }
    let mut others = OTHERS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(known) = others.iter().copied().find(|known| is_same(known)) {
        return known;
    }
    let name: &'static str = Box::leak(name.into());
    others.push(name);
    name
}

/// # Safety
/// The names are strings that end with a zero.
unsafe fn layout(elements: &[D3D11_INPUT_ELEMENT_DESC]) -> ffxivk_backend::Result<&'static Layout> {
    // Where the next element of each stream starts if it does not say so.
    let mut ends = HashMap::new();
    let mut listed = Vec::with_capacity(elements.len());
    for element in elements {
        let format = element.Format.0 as u32;
        let bytes = Block::of(format).ok_or_else(|| format!("vertex format {format}"))?;
        let end = ends.entry(element.InputSlot).or_insert(0);
        let offset = if element.AlignedByteOffset == D3D11_APPEND_ALIGNED_ELEMENT {
            u32::next_multiple_of(*end, bytes.bytes.min(4))
        } else {
            element.AlignedByteOffset
        };
        *end = offset
            .checked_add(bytes.bytes)
            .ok_or("an element far away")?;
        let per_instance = element.InputSlotClass == D3D11_INPUT_PER_INSTANCE_DATA;
        if per_instance && element.InstanceDataStepRate != 1 {
            return Err("an element for several instances".into());
        }
        listed.push(InputElement {
            // SAFETY: the caller guarantees it.
            semantic: (
                semantic(&unsafe { element.SemanticName.to_string() }?),
                element.SemanticIndex,
            ),
            format,
            stream: element.InputSlot,
            offset,
            per_instance,
        });
    }
    Ok(live().device.layout(listed))
}

/// Makes a view of either kind of resource.
fn view(
    object: Address,
    of_buffer: impl FnOnce(&Arc<Buffer>) -> ffxivk_backend::Result<View>,
    of_texture: impl FnOnce(&Arc<Texture>) -> ffxivk_backend::Result<View>,
) -> ffxivk_backend::Result<View> {
    // SAFETY: the caller of D3D11 has to give a resource that is alive.
    unsafe {
        if let Some(buffer) = buffer(object) {
            return of_buffer(&buffer.buffer);
        }
        match body(object) {
            Some((Body::Image(texture), _)) => of_texture(texture),
            Some(_) => Err("a texture that shaders cannot use".into()),
            None => Err("a resource that is not ours".into()),
        }
    }
}

fn make_query(description: Option<&D3D11_QUERY_DESC>) -> Result<ID3D11Predicate> {
    let description = *description.ok_or(E_INVALIDARG)?;
    let kind = match description.Query {
        D3D11_QUERY_OCCLUSION | D3D11_QUERY_OCCLUSION_PREDICATE => Some(query::Kind::Occlusion),
        D3D11_QUERY_TIMESTAMP => Some(query::Kind::Timestamp),
        D3D11_QUERY_EVENT | D3D11_QUERY_TIMESTAMP_DISJOINT => None,
        other => {
            log::once(format_args!("a query of the kind {}", other.0));
            None
        }
    };
    let object = QueryObject {
        description,
        frame: AtomicU64::new(0),
        query: kind.map(|kind| Arc::new(query::Query::new(kind))),
    };
    Ok(object.keep())
}

fn no_private_data(size: *mut u32) -> Result<()> {
    if !size.is_null() {
        // SAFETY: the caller has to give a pointer that is valid.
        unsafe { size.write(0) };
    }
    Err(DXGI_ERROR_NOT_FOUND.into())
}

impl IDXGIObject_Impl for DeviceObject_Impl {
    fn SetPrivateData(&self, _: *const GUID, _: u32, _: *const c_void) -> Result<()> {
        Ok(())
    }

    fn SetPrivateDataInterface(&self, _: *const GUID, _: Ref<IUnknown>) -> Result<()> {
        Ok(())
    }

    fn GetPrivateData(&self, _: *const GUID, size: *mut u32, _: *mut c_void) -> Result<()> {
        no_private_data(size)
    }

    fn GetParent(&self, kind: *const GUID, to: *mut *mut c_void) -> Result<()> {
        // SAFETY: the caller has to give pointers that are valid.
        unsafe { self.adapter.query(kind, to) }.ok()
    }
}

impl IDXGIDevice_Impl for DeviceObject_Impl {
    fn GetAdapter(&self) -> Result<IDXGIAdapter> {
        Ok(self.adapter.clone())
    }

    fn CreateSurface(
        &self,
        _: *const DXGI_SURFACE_DESC,
        _: u32,
        _: DXGI_USAGE,
        _: *const DXGI_SHARED_RESOURCE,
        _: *mut Option<IDXGISurface>,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn QueryResourceResidency(
        &self,
        _: *const Option<IUnknown>,
        _: *mut DXGI_RESIDENCY,
        _: u32,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn SetGPUThreadPriority(&self, _: i32) -> Result<()> {
        Ok(())
    }

    fn GetGPUThreadPriority(&self) -> Result<i32> {
        Ok(0)
    }
}

impl IDXGIDevice1_Impl for DeviceObject_Impl {
    fn SetMaximumFrameLatency(&self, frames: u32) -> Result<()> {
        // Zero is D3D11's default.
        let frames = if frames == 0 { FRAMES } else { frames };
        log::once(format_args!("at most {frames} frames of latency"));
        live().latency.store(frames as usize, Ordering::Relaxed);
        Ok(())
    }

    fn GetMaximumFrameLatency(&self) -> Result<u32> {
        Ok(live().latency.load(Ordering::Relaxed) as u32)
    }
}

impl IDXGIVkSwapChainFactory_Impl for DeviceObject_Impl {
    unsafe fn CreateSwapChain(
        &self,
        surfaces: *mut c_void,
        description: *const DXGI_SWAP_CHAIN_DESC1,
        to: *mut *mut c_void,
    ) -> HRESULT {
        if let Some(problem) = live().problem() {
            return problem;
        }
        // SAFETY: DXGI gives valid pointers.
        let (description, surfaces) = unsafe {
            let Some(description) = description.as_ref().filter(|_| !to.is_null()) else {
                return E_POINTER;
            };
            (*description, surfaces)
        };
        // SAFETY: as above.
        match unsafe { Presenter::new(self.adapter.clone(), surfaces, description) } {
            Ok(presenter) => {
                let presenter: IDXGIVkSwapChain = presenter.into();
                // SAFETY: as above.
                unsafe { to.write(presenter.into_raw()) };
                HRESULT(0)
            }
            Err(error) => {
                log::write(format_args!("no swap chain: {error}"));
                live().problem().unwrap_or(DXGI_ERROR_UNSUPPORTED)
            }
        }
    }
}
