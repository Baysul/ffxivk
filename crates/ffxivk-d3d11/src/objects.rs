//! Our D3D11 objects, which the game holds and hands back by address.

use crate::device;
use ffxivk_backend::{
    builder::Objects,
    own::{self, Layout},
    query::Query,
    resource::{Buffer, Staging, Target, Texture, View},
    shader::Shader,
};
use ffxivk_cmd_ir::Address;
use std::{
    ffi::c_void,
    ops::Range,
    ptr,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};
use windows::{
    Win32::Graphics::{Direct3D11::*, Dxgi::DXGI_ERROR_NOT_FOUND},
    core::{GUID, IUnknown, Interface, OutRef, Ref, Result, implement},
};

/// A kind of object of ours. All of a kind start with the same pointer, which nobody else's objects have.
pub trait Ours: FromRaw + Sized {
    fn vtable() -> &'static AtomicUsize;

    /// Makes a COM object of it.
    fn keep<I: Interface>(self) -> I
    where
        Self: Into<I>,
    {
        let object: I = self.into();
        // SAFETY: every COM object starts with the pointer to its vtable.
        let vtable = unsafe { object.as_raw().cast::<usize>().read() };
        Self::vtable().store(vtable, Ordering::Release);
        object
    }
}

/// Finds one of our objects by its address.
///
/// # Safety
/// The address is null, or that of a COM object that stays alive for as long as the result is in use.
pub unsafe fn find<'a, T: Ours>(object: Address) -> Option<&'a T> {
    let object: *const c_void = ptr::with_exposed_provenance(object.0 as usize);
    if object.is_null() {
        return None;
    }
    // SAFETY: the caller guarantees the object, and only ours have this vtable. The object is then in the form that
    // `implement` gives it.
    unsafe {
        let vtable = object.cast::<usize>().read();
        // It is zero before the first one of a kind.
        let ours = T::vtable().load(Ordering::Acquire);
        (ours != 0 && vtable == ours).then(|| T::from_raw(object))
    }
}

macro_rules! objects {
    ($($(#[$note:meta])* $name:ident $implementation:ident: $interface:ident { $($(#[$field_note:meta])* $field:ident: $kind:ty),* $(,)? })*) => {$(
        $(#[$note])*
        #[implement($interface)]
        pub struct $name {
            $($(#[$field_note])* pub $field: $kind,)*
        }

        impl Ours for $name {
            fn vtable() -> &'static AtomicUsize {
                static VTABLE: AtomicUsize = AtomicUsize::new(0);
                &VTABLE
            }
        }

        impl FromRaw for $name {
            unsafe fn from_raw<'a>(object: *const c_void) -> &'a Self {
                // SAFETY: the caller guarantees the kind of the object.
                unsafe { &**object.cast::<$implementation>() }
            }
        }

        impl ID3D11DeviceChild_Impl for $implementation {
            fn GetDevice(&self, to: OutRef<ID3D11Device>) {
                // The caller cannot be told about a null pointer.
                _ = to.write(device::device());
            }

            fn GetPrivateData(&self, _: *const GUID, size: *mut u32, _: *mut c_void) -> Result<()> {
                if !size.is_null() {
                    // SAFETY: the caller has to give a pointer that is valid.
                    unsafe { size.write(0) };
                }
                Err(DXGI_ERROR_NOT_FOUND.into())
            }

            fn SetPrivateData(&self, _: *const GUID, _: u32, _: *const c_void) -> Result<()> {
                Ok(())
            }

            fn SetPrivateDataInterface(&self, _: *const GUID, _: Ref<IUnknown>) -> Result<()> {
                Ok(())
            }
        }
    )*};
}

/// Gets the object from what the game holds.
pub trait FromRaw {
    /// # Safety
    /// This is an object of this kind, and it stays alive for as long as the result is in use.
    unsafe fn from_raw<'a>(object: *const c_void) -> &'a Self;
}

/// Gives objects that have a description in D3D11 their `GetDesc`.
macro_rules! described {
    ($($implementation:ident: $interface:ident -> $description:ty;)*) => {$(
        impl $interface for $implementation {
            fn GetDesc(&self, to: *mut $description) {
                if !to.is_null() {
                    // SAFETY: the caller has to give a pointer that is valid.
                    unsafe { to.write(self.description) };
                }
            }
        }
    )*};
}

/// What a texture is made of.
pub enum Body {
    Image(Arc<Texture>),
    Staging(Arc<Staging>),
    /// We cannot make it. The game gets an object all the same, and draws with it are left out.
    Nothing,
}

/// The parts of a texture that the CPU is writing to.
pub struct Mapped {
    /// Whether it can (`D3D11_USAGE_DYNAMIC`).
    pub is_dynamic: bool,
    parts: Mutex<Vec<(u32, Vec<u8>)>>,
}

impl Mapped {
    pub fn new(usage: D3D11_USAGE) -> Self {
        Self {
            is_dynamic: usage == D3D11_USAGE_DYNAMIC,
            parts: Mutex::default(),
        }
    }

    pub fn parts(&self) -> MutexGuard<'_, Vec<(u32, Vec<u8>)>> {
        self.parts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

objects! {
    BufferObject BufferObject_Impl: ID3D11Buffer {
        buffer: Arc<Buffer>,
        description: D3D11_BUFFER_DESC,
    }
    Texture1DObject Texture1DObject_Impl: ID3D11Texture1D {
        body: Body,
        mapped: Mapped,
        description: D3D11_TEXTURE1D_DESC,
    }
    Texture2DObject Texture2DObject_Impl: ID3D11Texture2D {
        body: Body,
        mapped: Mapped,
        description: D3D11_TEXTURE2D_DESC,
    }
    Texture3DObject Texture3DObject_Impl: ID3D11Texture3D {
        body: Body,
        mapped: Mapped,
        description: D3D11_TEXTURE3D_DESC,
    }
    /// Views and shaders are `None` when we cannot make them, as in [`Body::Nothing`].
    ResourceViewObject ResourceViewObject_Impl: ID3D11ShaderResourceView {
        view: Option<View>,
        resource: ID3D11Resource,
        description: D3D11_SHADER_RESOURCE_VIEW_DESC,
    }
    UnorderedViewObject UnorderedViewObject_Impl: ID3D11UnorderedAccessView {
        view: Option<View>,
        resource: ID3D11Resource,
        description: D3D11_UNORDERED_ACCESS_VIEW_DESC,
    }
    TargetObject TargetObject_Impl: ID3D11RenderTargetView {
        target: Option<Target>,
        resource: ID3D11Resource,
        description: D3D11_RENDER_TARGET_VIEW_DESC,
    }
    DepthTargetObject DepthTargetObject_Impl: ID3D11DepthStencilView {
        target: Option<Target>,
        resource: ID3D11Resource,
        description: D3D11_DEPTH_STENCIL_VIEW_DESC,
    }
    VertexShaderObject VertexShaderObject_Impl: ID3D11VertexShader { shader: Option<&'static Shader> }
    HullShaderObject HullShaderObject_Impl: ID3D11HullShader { shader: Option<&'static Shader> }
    DomainShaderObject DomainShaderObject_Impl: ID3D11DomainShader { shader: Option<&'static Shader> }
    GeometryShaderObject GeometryShaderObject_Impl: ID3D11GeometryShader { shader: Option<&'static Shader> }
    PixelShaderObject PixelShaderObject_Impl: ID3D11PixelShader { shader: Option<&'static Shader> }
    ComputeShaderObject ComputeShaderObject_Impl: ID3D11ComputeShader { shader: Option<&'static Shader> }
    /// The queue has what input layouts and states are made from, so these are only for draws outside of it.
    InputLayoutObject InputLayoutObject_Impl: ID3D11InputLayout { layout: Option<&'static Layout> }
    BlendObject BlendObject_Impl: ID3D11BlendState {
        description: D3D11_BLEND_DESC,
        state: own::BlendState,
    }
    DepthStateObject DepthStateObject_Impl: ID3D11DepthStencilState { description: D3D11_DEPTH_STENCIL_DESC }
    RasterizerObject RasterizerObject_Impl: ID3D11RasterizerState { description: D3D11_RASTERIZER_DESC }
    SamplerObject SamplerObject_Impl: ID3D11SamplerState {
        description: D3D11_SAMPLER_DESC,
        /// `None` when we cannot make it.
        sampler: Option<own::Sampler>,
    }
    QueryObject QueryObject_Impl: ID3D11Predicate {
        description: D3D11_QUERY_DESC,
        /// The frame after which there is a result, or zero while there is none: before the query ends for the first time,
        /// and from each new beginning to the end.
        frame: AtomicU64,
        /// `None` if the GPU has nothing to say about it.
        query: Option<Arc<Query>>,
    }
}

described! {
    BufferObject_Impl: ID3D11Buffer_Impl -> D3D11_BUFFER_DESC;
    Texture1DObject_Impl: ID3D11Texture1D_Impl -> D3D11_TEXTURE1D_DESC;
    Texture2DObject_Impl: ID3D11Texture2D_Impl -> D3D11_TEXTURE2D_DESC;
    Texture3DObject_Impl: ID3D11Texture3D_Impl -> D3D11_TEXTURE3D_DESC;
    ResourceViewObject_Impl: ID3D11ShaderResourceView_Impl -> D3D11_SHADER_RESOURCE_VIEW_DESC;
    UnorderedViewObject_Impl: ID3D11UnorderedAccessView_Impl -> D3D11_UNORDERED_ACCESS_VIEW_DESC;
    TargetObject_Impl: ID3D11RenderTargetView_Impl -> D3D11_RENDER_TARGET_VIEW_DESC;
    DepthTargetObject_Impl: ID3D11DepthStencilView_Impl -> D3D11_DEPTH_STENCIL_VIEW_DESC;
    BlendObject_Impl: ID3D11BlendState_Impl -> D3D11_BLEND_DESC;
    DepthStateObject_Impl: ID3D11DepthStencilState_Impl -> D3D11_DEPTH_STENCIL_DESC;
    RasterizerObject_Impl: ID3D11RasterizerState_Impl -> D3D11_RASTERIZER_DESC;
    SamplerObject_Impl: ID3D11SamplerState_Impl -> D3D11_SAMPLER_DESC;
    QueryObject_Impl: ID3D11Query_Impl -> D3D11_QUERY_DESC;
}

macro_rules! resources {
    ($($implementation:ident: $dimension:ident;)*) => {$(
        impl ID3D11Resource_Impl for $implementation {
            fn GetType(&self, to: *mut D3D11_RESOURCE_DIMENSION) {
                if !to.is_null() {
                    // SAFETY: the caller has to give a pointer that is valid.
                    unsafe { to.write($dimension) };
                }
            }

            fn SetEvictionPriority(&self, _: u32) {}

            fn GetEvictionPriority(&self) -> u32 {
                0
            }
        }
    )*};
}

resources! {
    BufferObject_Impl: D3D11_RESOURCE_DIMENSION_BUFFER;
    Texture1DObject_Impl: D3D11_RESOURCE_DIMENSION_TEXTURE1D;
    Texture2DObject_Impl: D3D11_RESOURCE_DIMENSION_TEXTURE2D;
    Texture3DObject_Impl: D3D11_RESOURCE_DIMENSION_TEXTURE3D;
}

macro_rules! views {
    ($($implementation:ident)*) => {$(
        impl ID3D11View_Impl for $implementation {
            fn GetResource(&self, to: OutRef<ID3D11Resource>) {
                // The caller cannot be told about a null pointer.
                _ = to.write(Some(self.resource.clone()));
            }
        }
    )*};
}

views! {
    ResourceViewObject_Impl UnorderedViewObject_Impl TargetObject_Impl DepthTargetObject_Impl
}

impl ID3D11VertexShader_Impl for VertexShaderObject_Impl {}
impl ID3D11HullShader_Impl for HullShaderObject_Impl {}
impl ID3D11DomainShader_Impl for DomainShaderObject_Impl {}
impl ID3D11GeometryShader_Impl for GeometryShaderObject_Impl {}
impl ID3D11PixelShader_Impl for PixelShaderObject_Impl {}
impl ID3D11ComputeShader_Impl for ComputeShaderObject_Impl {}
impl ID3D11InputLayout_Impl for InputLayoutObject_Impl {}
impl ID3D11Predicate_Impl for QueryObject_Impl {}

impl ID3D11Asynchronous_Impl for QueryObject_Impl {
    fn GetDataSize(&self) -> u32 {
        match self.description.Query {
            D3D11_QUERY_EVENT | D3D11_QUERY_OCCLUSION_PREDICATE => 4,
            D3D11_QUERY_TIMESTAMP_DISJOINT => {
                size_of::<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>() as u32
            }
            D3D11_QUERY_PIPELINE_STATISTICS => {
                size_of::<D3D11_QUERY_DATA_PIPELINE_STATISTICS>() as u32
            }
            _ => 8,
        }
    }
}

/// What a view shows of its resource. All of a buffer counts as one level and one layer.
#[derive(Debug)]
pub struct Part {
    resource: Address,
    levels: Range<u32>,
    layers: Range<u32>,
}

impl Part {
    fn new(resource: &ID3D11Resource, levels: [u32; 2], layers: [u32; 2]) -> Self {
        let range = |[first, count]: [u32; 2]| first..first.saturating_add(count);
        Self {
            resource: address(Some(resource)),
            levels: range(levels),
            layers: range(layers),
        }
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        let meet = |a: &Range<u32>, b: &Range<u32>| a.start < b.end && b.start < a.end;
        self.resource == other.resource
            && meet(&self.levels, &other.levels)
            && meet(&self.layers, &other.layers)
    }
}

/// What a view of any kind shows.
///
/// # Safety
/// As for [`find`].
pub unsafe fn part(view: Address) -> Option<Part> {
    const ALL: [u32; 2] = [0, u32::MAX];
    // SAFETY: the caller guarantees the object, and each member of a description is the one that its dimension names.
    unsafe {
        if let Some(view) = find::<ResourceViewObject>(view) {
            let d = &view.description.Anonymous;
            let (levels, layers) = match view.description.ViewDimension.0 {
                2 | 4 | 8 => ([d.Texture2D.MostDetailedMip, d.Texture2D.MipLevels], ALL),
                3 | 5 => {
                    let d = &d.Texture2DArray;
                    (
                        [d.MostDetailedMip, d.MipLevels],
                        [d.FirstArraySlice, d.ArraySize],
                    )
                }
                9 => (
                    [d.TextureCube.MostDetailedMip, d.TextureCube.MipLevels],
                    ALL,
                ),
                10 => {
                    let d = &d.TextureCubeArray;
                    let faces = d.NumCubes.saturating_mul(6);
                    (
                        [d.MostDetailedMip, d.MipLevels],
                        [d.First2DArrayFace, faces],
                    )
                }
                _ => (ALL, ALL),
            };
            return Some(Part::new(&view.resource, levels, layers));
        }
        if let Some(view) = find::<TargetObject>(view) {
            let d = &view.description.Anonymous;
            let (level, layers) = match view.description.ViewDimension.0 {
                3 | 5 => {
                    let d = &d.Texture2DArray;
                    (d.MipSlice, [d.FirstArraySlice, d.ArraySize])
                }
                _ => (d.Texture2D.MipSlice, ALL),
            };
            return Some(Part::new(&view.resource, [level, 1], layers));
        }
        if let Some(view) = find::<DepthTargetObject>(view) {
            let d = &view.description.Anonymous;
            let (level, layers) = match view.description.ViewDimension.0 {
                2 | 4 => {
                    let d = &d.Texture2DArray;
                    (d.MipSlice, [d.FirstArraySlice, d.ArraySize])
                }
                _ => (d.Texture2D.MipSlice, ALL),
            };
            return Some(Part::new(&view.resource, [level, 1], layers));
        }
        let view = find::<UnorderedViewObject>(view)?;
        let d = &view.description.Anonymous;
        let (levels, layers) = match view.description.ViewDimension.0 {
            2 | 4 | 8 => ([d.Texture2D.MipSlice, 1], ALL),
            3 | 5 => {
                let d = &d.Texture2DArray;
                ([d.MipSlice, 1], [d.FirstArraySlice, d.ArraySize])
            }
            _ => (ALL, ALL),
        };
        Some(Part::new(&view.resource, levels, layers))
    }
}

/// The address of an object that came as an argument.
pub fn address<I: Interface>(object: Option<&I>) -> Address {
    Address(object.map_or(0, |object| object.as_raw().addr() as u64))
}

/// What a texture of ours is made of, and what the CPU is writing to it.
///
/// # Safety
/// As for [`find`].
pub unsafe fn body<'a>(object: Address) -> Option<(&'a Body, &'a Mapped)> {
    // SAFETY: the caller guarantees the object.
    unsafe {
        if let Some(texture) = find::<Texture2DObject>(object) {
            return Some((&texture.body, &texture.mapped));
        }
        if let Some(texture) = find::<Texture3DObject>(object) {
            return Some((&texture.body, &texture.mapped));
        }
        find::<Texture1DObject>(object).map(|texture| (&texture.body, &texture.mapped))
    }
}

/// # Safety
/// As for [`find`].
pub unsafe fn buffer<'a>(object: Address) -> Option<&'a BufferObject> {
    // SAFETY: the caller guarantees the object.
    unsafe { find(object) }
}

/// # Safety
/// As for [`find`].
pub unsafe fn query<'a>(object: Address) -> Option<&'a QueryObject> {
    // SAFETY: the caller guarantees the object.
    unsafe { find(object) }
}

/// Finds objects by dereferencing what the engine holds.
pub struct Pointers(());

impl Pointers {
    /// # Safety
    /// Every address that this is asked for is null, or that of a COM object that stays alive until the call is over that
    /// this is used in. That holds for what the engine's commands name while the engine runs them.
    pub const unsafe fn new() -> Self {
        Self(())
    }
}

impl Objects for Pointers {
    fn buffer(&self, object: Address) -> Option<&Arc<Buffer>> {
        // SAFETY: whoever made this guarantees the object.
        unsafe { buffer(object) }.map(|buffer| &buffer.buffer)
    }

    fn texture(&self, object: Address) -> Option<&Arc<Texture>> {
        // SAFETY: as above.
        match unsafe { body(object) } {
            Some((Body::Image(texture), _)) => Some(texture),
            _ => None,
        }
    }

    fn staging(&self, object: Address) -> Option<&Arc<Staging>> {
        // SAFETY: as above.
        match unsafe { body(object) } {
            Some((Body::Staging(staging), _)) => Some(staging),
            _ => None,
        }
    }

    fn view(&self, object: Address) -> Option<&View> {
        // SAFETY: as above.
        unsafe {
            if let Some(view) = find::<ResourceViewObject>(object) {
                return view.view.as_ref();
            }
            find::<UnorderedViewObject>(object)?.view.as_ref()
        }
    }

    fn target(&self, object: Address) -> Option<&Target> {
        // SAFETY: as above.
        unsafe {
            if let Some(target) = find::<TargetObject>(object) {
                return target.target.as_ref();
            }
            find::<DepthTargetObject>(object)?.target.as_ref()
        }
    }

    fn shader(&self, object: Address) -> Option<&'static Shader> {
        // SAFETY: as above.
        unsafe {
            find::<VertexShaderObject>(object)
                .map(|object| object.shader)
                .or_else(|| find::<PixelShaderObject>(object).map(|object| object.shader))
                .or_else(|| find::<ComputeShaderObject>(object).map(|object| object.shader))
                .or_else(|| find::<GeometryShaderObject>(object).map(|object| object.shader))
                .or_else(|| find::<HullShaderObject>(object).map(|object| object.shader))
                .or_else(|| find::<DomainShaderObject>(object).map(|object| object.shader))
                .flatten()
        }
    }
}
