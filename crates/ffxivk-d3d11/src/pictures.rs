//! Saves what the game shows. With `FFXIVK_PICTURES=<folder>`, the back buffer goes there every few seconds, which is the
//! only way to see it where no window can show it.

use crate::device;
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
use windows::{
    Win32::Graphics::{
        Direct3D11::*,
        Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM},
    },
    core::Result,
};

const EVERY: Duration = Duration::from_secs(5);

pub struct Pictures {
    folder: Option<PathBuf>,
    last: Instant,
    /// A copy that the GPU may still be making.
    copy: Option<ID3D11Texture2D>,
    count: usize,
}

impl Pictures {
    pub fn new() -> Self {
        Self {
            folder: std::env::var_os("FFXIVK_PICTURES")
                .filter(|folder| !folder.is_empty())
                .map(PathBuf::from),
            last: Instant::now(),
            copy: None,
            count: 0,
        }
    }

    /// The game has finished this frame. Nobody may have the context's state now.
    pub fn frame(&mut self, back_buffer: &ID3D11Texture2D) {
        if self.folder.is_none() || self.last.elapsed() < EVERY {
            return;
        }
        // It is only for looking at, so nobody has to know when it fails.
        if let Some(copy) = self.copy.take() {
            self.last = Instant::now();
            _ = self.save(&copy);
        } else {
            // The next frame saves it, so that this one does not have to wait.
            self.copy = copy(back_buffer).ok();
        }
    }

    fn save(&mut self, copy: &ID3D11Texture2D) -> Result<()> {
        let context = device::context().ok_or_else(windows::core::Error::empty)?;
        let mut description = D3D11_TEXTURE2D_DESC::default();
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let mut texels = Vec::new();
        // SAFETY: the texture is one that the CPU can read, and has as many rows as its description says.
        unsafe {
            copy.GetDesc(&mut description);
            context.Map(copy, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            for row in 0..description.Height as usize {
                let start = mapped
                    .pData
                    .cast::<u8>()
                    .add(row * mapped.RowPitch as usize);
                let bytes = description.Width as usize * 4;
                texels.extend_from_slice(std::slice::from_raw_parts(start, bytes));
            }
            context.Unmap(copy, 0);
        }
        // Bitmaps have blue first.
        if description.Format == DXGI_FORMAT_R8G8B8A8_UNORM {
            for texel in texels.as_chunks_mut::<4>().0 {
                texel.swap(0, 2);
            }
        }
        if let Some(folder) = &self.folder {
            let path = folder.join(format!("picture-{:03}.bmp", self.count));
            let head = head(description.Width, description.Height, texels.len());
            _ = std::fs::write(path, [&head[..], &texels].concat());
            self.count += 1;
        }
        Ok(())
    }
}

/// Copies the back buffer to memory for the CPU.
fn copy(back_buffer: &ID3D11Texture2D) -> Result<ID3D11Texture2D> {
    let missing = windows::core::Error::empty;
    let device = device::device().ok_or_else(missing)?;
    let context = device::context().ok_or_else(missing)?;
    let mut description = D3D11_TEXTURE2D_DESC::default();
    let mut copy = None;
    // SAFETY: the pointers lead to variables here.
    unsafe {
        back_buffer.GetDesc(&mut description);
        if ![DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM].contains(&description.Format) {
            return Err(missing());
        }
        description.Usage = D3D11_USAGE_STAGING;
        description.BindFlags = 0;
        description.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
        device.CreateTexture2D(&description, None, Some(&mut copy))?;
        let copy = copy.ok_or_else(missing)?;
        context.CopyResource(&copy, back_buffer);
        Ok(copy)
    }
}

/// The start of a bitmap file: `BITMAPFILEHEADER` and `BITMAPINFOHEADER`.
fn head(width: u32, height: u32, bytes: usize) -> Vec<u8> {
    const HEAD: u32 = 54;
    let mut head = b"BM".to_vec();
    head.extend((HEAD + bytes as u32).to_le_bytes());
    head.extend([0; 4]);
    head.extend(HEAD.to_le_bytes());
    head.extend(40_u32.to_le_bytes());
    head.extend(width.to_le_bytes());
    // From the top down.
    head.extend((-(height as i32)).to_le_bytes());
    // One plane, and 32 bits.
    head.extend([1, 0, 32, 0]);
    head.resize(HEAD as usize, 0);
    head
}
