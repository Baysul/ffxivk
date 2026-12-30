//! Textures that another process made for others to read, such as `Browsingway`'s web pages.
//!
//! Each has a number that works in every process. Wine keeps D3D11's description next to it, in the form that Windows has, and
//! DXVK writes it when it makes the texture. The memory itself is shared by Vulkan, under the same number. Nothing says when the
//! other process is done with a picture, which is the same with DXVK.

use crate::objects::Body;
use ffxivk_backend::Result;
use std::{ptr, sync::OnceLock};
use windows::{
    Wdk::Graphics::Direct3D::{
        D3DDDI_OPENALLOCATIONINFO2, D3DKMT_CREATEDEVICE, D3DKMT_DESTROYALLOCATION,
        D3DKMT_OPENADAPTERFROMLUID, D3DKMT_OPENRESOURCE, D3DKMT_QUERYRESOURCEINFO,
        D3DKMTCreateDevice, D3DKMTDestroyAllocation, D3DKMTOpenAdapterFromLuid,
        D3DKMTOpenResource2, D3DKMTQueryResourceInfo,
    },
    Win32::{
        Foundation::{HANDLE, LUID},
        Graphics::Direct3D11::{
            D3D11_BIND_DEPTH_STENCIL, D3D11_RESOURCE_DIMENSION_TEXTURE2D,
            D3D11_RESOURCE_MISC_TILED, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
        },
    },
};

/// Where things are in what Wine keeps, in numbers of 32 bits: its size and version first, whether somebody has to lock the
/// texture, and what kind of resource it is, with D3D11's own description after that.
mod places {
    pub const SIZE: usize = 0;
    pub const VERSION: usize = 1;
    pub const HAS_LOCK: usize = 7;
    pub const DIMENSION: usize = 14;
    pub const DESCRIPTION: usize = 15;
    pub const COUNT: usize = 26;
}
/// With more, it is from Direct3D 12.
const VERSION: u32 = 4;
/// The most that anybody keeps there.
const ROOM: usize = 66;

/// The system's own name for our GPU. It stays until the process ends.
fn device(adapter: LUID) -> Result<u32> {
    static DEVICE: OnceLock<Option<u32>> = OnceLock::new();
    let make = || {
        let mut open = D3DKMT_OPENADAPTERFROMLUID {
            AdapterLuid: adapter,
            ..Default::default()
        };
        let mut create = D3DKMT_CREATEDEVICE::default();
        // SAFETY: the pointers lead to variables here.
        unsafe {
            D3DKMTOpenAdapterFromLuid(&mut open).ok().ok()?;
            create.Anonymous.hAdapter = open.hAdapter;
            D3DKMTCreateDevice(&mut create).ok().ok()?;
        }
        Some(create.hDevice)
    };
    let device = *DEVICE.get_or_init(make);
    Ok(device.ok_or("the system does not know the GPU")?)
}

/// The system does not give the number of a texture to another one while this is there.
struct Open(D3DKMT_DESTROYALLOCATION);

impl Drop for Open {
    fn drop(&mut self) {
        // SAFETY: this was opened, and is closed once.
        _ = unsafe { D3DKMTDestroyAllocation(&self.0) };
    }
}

/// What the system keeps for a shared texture.
fn describe(number: u32, adapter: LUID) -> Result<(D3D11_TEXTURE2D_DESC, Open)> {
    let device = device(adapter)?;
    let mut kept = [0_u32; ROOM];
    let mut query = D3DKMT_QUERYRESOURCEINFO {
        hDevice: device,
        hGlobalShare: number,
        ..Default::default()
    };
    // SAFETY: the pointers lead to variables here, with the sizes that it says.
    let open = unsafe {
        D3DKMTQueryResourceInfo(&mut query).ok()?;
        let size = query.PrivateRuntimeDataSize as usize;
        if !(places::COUNT * 4..=ROOM * 4).contains(&size) || query.NumAllocations > 1 {
            return Err(format!(
                "{size} bytes of description for {} pieces of memory",
                query.NumAllocations
            )
            .into());
        }
        let mut allocation = D3DDDI_OPENALLOCATIONINFO2::default();
        let mut open = D3DKMT_OPENRESOURCE {
            hDevice: device,
            hGlobalShare: number,
            NumAllocations: 1,
            pPrivateRuntimeData: kept.as_mut_ptr().cast(),
            PrivateRuntimeDataSize: size as u32,
            ..Default::default()
        };
        open.Anonymous.pOpenAllocationInfo2 = &raw mut allocation;
        D3DKMTOpenResource2(&mut open).ok()?;
        // Only the description is wanted. Vulkan opens the memory by itself.
        Open(D3DKMT_DESTROYALLOCATION {
            hDevice: device,
            hResource: open.hResource,
            ..Default::default()
        })
    };
    let is_known = kept[places::SIZE] as usize == places::COUNT * 4
        && kept[places::VERSION] == VERSION
        && kept[places::DIMENSION] == D3D11_RESOURCE_DIMENSION_TEXTURE2D.0 as u32;
    if !is_known {
        return Err(format!(
            "another kind of resource: {:?}",
            &kept[..places::DESCRIPTION]
        )
        .into());
    }
    if kept[places::HAS_LOCK] != 0 {
        return Err("a texture that has to be locked".into());
    }
    const { assert!(size_of::<D3D11_TEXTURE2D_DESC>() == (places::COUNT - places::DESCRIPTION) * 4) };
    // SAFETY: the description only has numbers of 32 bits, and all of them are there.
    let description = unsafe {
        ptr::from_ref(&kept[places::DESCRIPTION])
            .cast::<D3D11_TEXTURE2D_DESC>()
            .read()
    };
    // D3D11 shares nothing else. With any of these, the memory could look different from what we expect.
    let is_usual = description.Usage == D3D11_USAGE_DEFAULT
        && description.CPUAccessFlags == 0
        && description.BindFlags & D3D11_BIND_DEPTH_STENCIL.0 as u32 == 0
        && description.MiscFlags & D3D11_RESOURCE_MISC_TILED.0 as u32 == 0;
    if !is_usual {
        return Err(format!("an unusual shared texture: {description:?}").into());
    }
    Ok((description, open))
}

/// Opens a texture by the number that `IDXGIResource::GetSharedHandle` gave to the other process.
pub fn open(handle: HANDLE, adapter: LUID) -> Result<(Body, D3D11_TEXTURE2D_DESC)> {
    /// Handles without these bits only work in the process that they are from.
    const GLOBAL: usize = 0xC000_0000;
    if handle.0.addr() & GLOBAL == 0 {
        return Err("a handle that is not for other processes".into());
    }
    let number = u32::try_from(handle.0.addr())?;
    let (description, _open) = describe(number, adapter)?;
    // SAFETY: as in `describe`.
    let words = unsafe {
        std::slice::from_raw_parts(
            ptr::from_ref(&description).cast::<u32>(),
            size_of_val(&description) / 4,
        )
    };
    // SAFETY: this is how DXVK describes what it shares, and nobody else shares anything here.
    let texture = unsafe { crate::live::live().device.open_texture(words, number) }?;
    Ok((Body::Image(texture), description))
}
