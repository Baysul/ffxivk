//! Apex's library for frames in between, in the running game. It has no licence, so the user has to put it there.

use crate::{
    between::Kind,
    exit,
    live::{State, live},
    log,
    stretch::{image, stretch},
    tones::Picture,
    upscale::{self, Frame, dimensions, resource},
};
use ash::vk;
use ffxivk_backend::{Result, resource::Texture};
use ffxivk_upscale::{
    apex::{Generator, Library, Pictures, Scene, Vulkan},
    compute::Image,
    ffx,
};
use std::{
    os::windows::ffi::OsStrExt as _,
    path::{Path, PathBuf},
    sync::Arc,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_FLOAT,
};

/// Where it can be, from the folder with the game's program: as it comes, and where OptiScaler wants it.
const PLACES: [&str; 2] = [
    "Apex Neural Rendering FG/dlssg/nvngx_dlssg.dll",
    "OptiScaler/custom/Apex Neural Rendering FG/dlssg/nvngx_dlssg.dll",
];
/// It never gives back what it took for a size, and that is much. So there is an end to new sizes.
const MOST_SIZES: usize = 4;

/// The library, which is only loaded when somebody wants it.
pub struct Apex {
    path: PathBuf,
    library: Option<&'static Library>,
    /// How many there are, also those that nobody uses any more.
    sizes: usize,
    /// It does not work.
    has_failed: bool,
}

/// One for a size, with all of its pictures. It must not go away, because the library can still know its pictures.
pub struct Maker {
    library: &'static Library,
    generator: Generator,
    finished: Picture,
    depth: Picture,
    motion: Picture,
    _unused: Picture,
    near: f32,
    is_new: bool,
}

/// The folder with the game's program.
fn folder() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.to_owned())
}

impl Apex {
    /// Finds it, without loading it. `FFXIVK_APEX=off` says that nobody may have it.
    pub fn find() -> Option<Self> {
        if std::env::var_os("FFXIVK_APEX").is_some_and(|wanted| wanted == "off") {
            return None;
        }
        let folder = folder()?;
        let mut paths = PLACES.iter().map(|place| folder.join(place));
        let path = paths.find(|path| path.is_file())?;
        log::write(format_args!("Apex is at {}", path.display()));
        Some(Self {
            path,
            library: None,
            sizes: 0,
            has_failed: false,
        })
    }

    pub const fn works(&self) -> bool {
        !self.has_failed
    }

    pub const fn fail(&mut self) {
        self.has_failed = true;
    }

    fn library(&mut self) -> Result<&'static Library> {
        if let Some(library) = self.library {
            return Ok(library);
        }
        let gpu = live().device.gpu;
        if !gpu.has_small_numbers() {
            return Err("the GPU does not have all that Apex needs".into());
        }
        let vulkan = Vulkan {
            device: gpu.device(),
            instance: gpu.instance().handle(),
            physical: gpu.physical(),
            get_instance_proc_addr: gpu.entry().static_fn().get_instance_proc_addr,
            get_device_proc_addr: gpu.instance().fp_v1_0().get_device_proc_addr,
        };
        let folder = self.path.parent().unwrap_or(Path::new("."));
        let folder: Vec<_> = folder.as_os_str().encode_wide().collect();
        // SAFETY: the user put this file there, and it is Apex's. The device stays until the process ends, and has every feature that
        // the GPU has.
        let library = unsafe { Library::load(self.path.as_os_str(), &folder, vulkan) }?;
        // It stays until the process ends, too.
        Ok(self.library.insert(Box::leak(Box::new(library))))
    }

    /// Makes one for this size. `without_ui` and `between` are those of the caller, who never drops them either.
    pub fn maker(
        &mut self,
        state: &mut State,
        size: [u32; 2],
        [without_ui, between]: [&Picture; 2],
    ) -> Result<Maker> {
        if self.sizes >= MOST_SIZES {
            return Err("the window had too many sizes for Apex".into());
        }
        let library = self.library()?;
        let color = DXGI_FORMAT_R8G8B8A8_UNORM;
        let finished = Picture::of(size, color)?;
        let depth = Picture::of(size, DXGI_FORMAT_R32_FLOAT)?;
        let motion = Picture::of(size, DXGI_FORMAT_R16G16_FLOAT)?;
        let unused = Picture::of(size, color)?;
        let all = [&finished, without_ui, &depth, &motion, between, &unused];
        let mut textures = Vec::new();
        for picture in all {
            textures.push(picture.texture()?);
        }
        let see = |index: usize| -> Image { image(&textures[index]) };
        let pictures = Pictures {
            finished: see(0),
            without_ui: see(1),
            depth: see(2),
            motion: see(3),
            between: see(4),
            unused: see(5),
        };
        self.sizes += 1;
        let mut generator = None;
        // SAFETY: the pictures have this size and stay, and the state sees to it that nothing else uses them now.
        unsafe {
            state.insert([&textures[0]], |commands| {
                // From here on, the library has something to clean up.
                if !exit::without_cleaning() {
                    return Err("the game would end with an error after it".into());
                }
                generator = Some(library.generator(commands, size, &pictures)?);
                Ok(())
            })?;
        }
        log::write(format_args!("frames in between for {size:?}: Apex"));
        Ok(Maker {
            library,
            generator: generator.ok_or("Apex made nothing")?,
            finished,
            depth,
            motion,
            _unused: unused,
            near: 0.0,
            is_new: true,
        })
    }
}

impl Maker {
    /// The next frame starts again, because the one before was left out.
    pub const fn forget(&mut self) {
        self.generator.forget();
    }

    /// Keeps the depth and the motion of a frame.
    pub fn prepare(&mut self, state: &mut State, frame: &Frame, kind: Kind) -> Result<()> {
        if !kind.is_inverted || kind.has_jittered_motion {
            return Err("this depth or motion is not for Apex".into());
        }
        let drawn = frame.size;
        let moving = if kind.has_whole_motion {
            kind.output
        } else {
            drawn
        };
        for (texture, least) in [(&frame.depth, drawn), (&frame.motion, moving)] {
            resource(texture, ffx::usage::READ_ONLY, dimensions(least))?;
        }
        let part =
            |axis: usize| frame.motion_scale[axis] * kind.output[axis] as f32 / moving[axis] as f32;
        let scene = Scene {
            depth: image(&frame.depth),
            motion: image(&frame.motion),
            depth_size: drawn,
            motion_size: moving,
            motion_scale: [part(0), part(1)],
        };
        let (depth, motion) = (self.depth.texture()?, self.motion.texture()?);
        let to = [image(&depth), image(&motion)];
        let library = self.library;
        let mut used = None;
        // SAFETY: the textures stay until the GPU is done, and the state sees to it that nothing else uses them then.
        let done = unsafe {
            state.insert([&frame.depth, &frame.motion, &depth, &motion], |commands| {
                used = Some(library.convert(commands, &scene, to, kind.output)?);
                Ok(())
            })
        };
        live().device.discard_later(used);
        done?;
        // The one that is not the farthest.
        let (far, near) = upscale::planes(kind.is_inverted);
        self.near = near.min(far);
        self.is_new = frame.is_new_scene;
        Ok(())
    }

    /// Makes the frame between the last finished one and this one. Returns whether there was a last one.
    pub fn generate(
        &mut self,
        state: &mut State,
        size: [u32; 2],
        finished: &Arc<Texture>,
        [without_ui, between]: [&Arc<Texture>; 2],
    ) -> Result<bool> {
        let copy = self.finished.texture()?;
        let (depth, motion) = (self.depth.texture()?, self.motion.texture()?);
        let mut is_there = false;
        // SAFETY: as in `prepare`. The library's own pictures all have this size.
        unsafe {
            state.insert(
                [finished, &copy, without_ui, between, &depth, &motion],
                |commands| {
                    let images = [finished.image(), copy.image()];
                    stretch(commands, images, [size; 2], vk::Filter::NEAREST);
                    is_there = self.generator.generate(
                        self.library,
                        commands,
                        upscale::FOV_VERTICAL,
                        self.near,
                        self.is_new,
                    )?;
                    Ok(())
                },
            )?;
        }
        Ok(is_there)
    }
}
