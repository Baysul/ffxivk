//! An antialiasing technique in the running game.

use crate::{
    live::{State, live},
    log,
    stretch::{image, stretch_frame},
    techniques::Known,
    tones::Picture,
    upscale::{Frame, dimensions, resource},
};
use ash::vk;
use ffxivk_backend::{Result, resource::Texture};
use ffxivk_upscale::{
    compute::Image,
    ffx::{self, Dimensions},
    technique::{Constants, Format, Inputs},
};
use std::{sync::Arc, time::Instant};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16_FLOAT,
    DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT,
    DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_UINT,
};

const fn formats(format: Format) -> (vk::Format, DXGI_FORMAT) {
    match format {
        Format::Rgba16f => (
            vk::Format::R16G16B16A16_SFLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ),
        Format::Rgba8 => (vk::Format::R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM),
        Format::Rgb10a2 => (
            vk::Format::A2B10G10R10_UNORM_PACK32,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ),
        Format::Rg16f => (vk::Format::R16G16_SFLOAT, DXGI_FORMAT_R16G16_FLOAT),
        Format::R16f => (vk::Format::R16_SFLOAT, DXGI_FORMAT_R16_FLOAT),
        Format::R32f => (vk::Format::R32_SFLOAT, DXGI_FORMAT_R32_FLOAT),
        Format::R32ui => (vk::Format::R32_UINT, DXGI_FORMAT_R32_UINT),
        Format::Rg32ui => (vk::Format::R32G32_UINT, DXGI_FORMAT_R32G32_UINT),
    }
}

/// For one view, with what is left of its last frame.
pub struct Resolve {
    known: Known,
    size: [u32; 2],
    /// The pictures below are those of the last frame, and not only memory that nobody wrote to.
    has_history: bool,
    /// For each image of the technique one, or for a pair that of the last frame and that of this one.
    pictures: Vec<Vec<Picture>>,
    /// How many frames there were, with the jitter and the time of the last one.
    frame: u32,
    last_jitter: [f32; 2],
    last: Option<Instant>,
}

impl Resolve {
    pub fn new(known: Known, size: [u32; 2]) -> Result<Self> {
        // Not every GPU can have the large ones for every window.
        let usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let make = |kept: &ffxivk_upscale::technique::Kept| -> Result<Vec<Picture>> {
            let (format, dxgi) = formats(kept.format);
            let size = kept.size.of(size);
            if !live().device.gpu.can_make(format, size, usage) {
                return Err(format!("the GPU has no {format:?} of {size:?}").into());
            }
            (0..kept.count()).map(|_| Picture::of(size, dxgi)).collect()
        };
        let pictures = known.technique.images.iter().map(make);
        Ok(Self {
            pictures: pictures.collect::<Result<_>>()?,
            known,
            size,
            has_history: false,
            frame: 0,
            last_jitter: [0.0; 2],
            last: None,
        })
    }

    /// `motion` is the part of the motion vectors that has to be there.
    pub fn run(
        &mut self,
        state: &mut State,
        frame: &Frame,
        color: &Arc<Texture>,
        output: &Arc<Texture>,
        motion: Dimensions,
        is_new: bool,
    ) -> Result<()> {
        // Only if this frame gets through is there one for the next.
        let has_history = std::mem::take(&mut self.has_history);
        if Arc::ptr_eq(color, output) {
            return Err("a picture cannot be made from itself".into());
        }
        let drawn = dimensions(frame.size);
        for (texture, usage, least) in [
            (color, ffx::usage::READ_ONLY, drawn),
            (&frame.depth, ffx::usage::READ_ONLY, drawn),
            (&frame.motion, ffx::usage::READ_ONLY, motion),
            (output, ffx::usage::UNORDERED_ACCESS, dimensions(self.size)),
        ] {
            resource(texture, usage, least)?;
        }
        if frame.size != self.size {
            log::once("the game draws smaller, so there is no antialiasing");
            return stretch_frame(state, frame, self.size);
        }
        let gpu = live().device.gpu;
        let anything = vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT;
        if !gpu.supports(output.format(), anything) {
            return Err("shaders cannot write to this picture".into());
        }
        let smooth = vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR;
        if ![&frame.depth, &frame.motion]
            .iter()
            .all(|texture| gpu.supports(texture.format(), smooth))
        {
            return Err("shaders cannot read between the pixels of this depth or motion".into());
        }
        let kinds = vk::ImageAspectFlags::STENCIL;
        let stencil = frame.depth.aspects().contains(kinds).then(|| Image {
            aspect: kinds,
            ..image(&frame.depth)
        });
        if stencil.is_none() && self.known.technique.reads_stencil() {
            return Err("this depth has no stencil".into());
        }
        let textures = self.pictures.iter().map(|pictures| {
            let textures = pictures.iter().map(Picture::texture);
            textures.collect::<Result<Vec<_>>>()
        });
        let textures = textures.collect::<Result<Vec<_>>>()?;
        let kept: Vec<Vec<_>> = textures
            .iter()
            .map(|textures| textures.iter().map(|texture| image(texture)).collect())
            .collect();
        let inputs = Inputs {
            color: image(color),
            depth: image(&frame.depth),
            stencil,
            motion: image(&frame.motion),
            output: image(output),
        };
        // It never is more than half a pixel.
        let jitter = frame.jitter.map(|part| {
            if part.is_finite() {
                part.clamp(-0.5, 0.5)
            } else {
                0.0
            }
        });
        let now = Instant::now();
        let elapsed = self
            .last
            .map_or(1.0 / 60.0, |last| (now - last).as_secs_f32());
        let constants = Constants {
            size: self.size.map(|length| length as i32),
            jitter,
            motion_scale: frame.motion_scale,
            is_new: (is_new || frame.is_new_scene || !has_history).into(),
            frame: self.frame,
            last_jitter: self.last_jitter,
            elapsed: elapsed * 1000.0,
            ..Constants::default()
        };
        let given = [color, &frame.depth, &frame.motion, output];
        let all: Vec<_> = given.into_iter().chain(textures.iter().flatten()).collect();
        // Also what the first passes use when a later one fails: the commands are still being recorded then.
        let mut used = Vec::new();
        let technique = &self.known.technique;
        // SAFETY: the textures stay until the GPU is done, and the state sees to it that nothing else uses them then. They were made for
        // this technique.
        let done = unsafe {
            state.insert(all, |commands| {
                technique.record(commands, &inputs, &kept, &constants, &mut used)
            })
        };
        live().device.discard_later(used);
        done?;
        if self.frame == 0 {
            log::write(format_args!(
                "antialiasing {}, version {}, is at work",
                self.known.name, self.known.version
            ));
        }
        for pictures in &mut self.pictures {
            pictures.reverse();
        }
        self.has_history = true;
        self.frame = self.frame.wrapping_add(1);
        (self.last_jitter, self.last) = (jitter, Some(now));
        Ok(())
    }
}
