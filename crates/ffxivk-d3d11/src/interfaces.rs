//! How DXVK's DXGI asks a device for something that shows images. vkd3d-proton implements these, too.

#![expect(non_snake_case, reason = "these are DXVK's names")]

use ash::vk;
use std::ffi::c_void;
use windows::{
    Win32::{
        Foundation::{HANDLE, RECT},
        Graphics::Dxgi::{Common::*, *},
    },
    core::{GUID, HRESULT, IUnknown, interface},
};

/// The adapters of DXVK's DXGI have it.
#[interface("3a6d8f2c-b0e8-4ab4-b4dc-4fd24891bfa5")]
pub unsafe trait IDXGIVkInteropAdapter: IUnknown {
    pub unsafe fn GetVulkanHandles(
        &self,
        instance: *mut vk::Instance,
        physical: *mut vk::PhysicalDevice,
    );
}

#[interface("1e7895a1-1bc3-4f9c-a670-290a4bc9581a")]
pub unsafe trait IDXGIVkSurfaceFactory: IUnknown {
    pub unsafe fn CreateSurface(
        &self,
        instance: vk::Instance,
        physical: vk::PhysicalDevice,
        surface: *mut vk::SurfaceKHR,
    ) -> i32;
}

#[interface("e4a9059e-b569-46ab-8de7-501bd2bc7f7a")]
pub unsafe trait IDXGIVkSwapChain: IUnknown {
    unsafe fn GetDesc(&self, to: *mut DXGI_SWAP_CHAIN_DESC1) -> HRESULT;
    unsafe fn GetAdapter(&self, kind: *const GUID, to: *mut *mut c_void) -> HRESULT;
    unsafe fn GetDevice(&self, kind: *const GUID, to: *mut *mut c_void) -> HRESULT;
    unsafe fn GetImage(&self, number: u32, kind: *const GUID, to: *mut *mut c_void) -> HRESULT;
    unsafe fn GetImageIndex(&self) -> u32;
    unsafe fn GetFrameLatency(&self) -> u32;
    unsafe fn GetFrameLatencyEvent(&self) -> HANDLE;
    unsafe fn ChangeProperties(
        &self,
        description: *const DXGI_SWAP_CHAIN_DESC1,
        nodes: *const u32,
        queues: *const *mut c_void,
    ) -> HRESULT;
    unsafe fn SetPresentRegion(&self, region: *const RECT) -> HRESULT;
    unsafe fn SetGammaControl(&self, count: u32, points: *const DXGI_RGB) -> HRESULT;
    unsafe fn SetFrameLatency(&self, latency: u32) -> HRESULT;
    unsafe fn Present(
        &self,
        interval: u32,
        flags: u32,
        parameters: *const DXGI_PRESENT_PARAMETERS,
    ) -> HRESULT;
    unsafe fn CheckColorSpaceSupport(&self, space: DXGI_COLOR_SPACE_TYPE) -> u32;
    unsafe fn SetColorSpace(&self, space: DXGI_COLOR_SPACE_TYPE) -> HRESULT;
    unsafe fn SetHDRMetaData(&self, data: *const c_void) -> HRESULT;
}

#[interface("e7d6c3ca-23a0-4e08-9f2f-ea5231df6633")]
pub unsafe trait IDXGIVkSwapChainFactory: IUnknown {
    unsafe fn CreateSwapChain(
        &self,
        surfaces: *mut c_void,
        description: *const DXGI_SWAP_CHAIN_DESC1,
        to: *mut *mut c_void,
    ) -> HRESULT;
}
