//! Our own display over the game's picture, with a panel for what the player can change while the game runs.
//!
//! It is drawn onto the images of the window, after the finished frame was copied there. So frames in between have it as sharp
//! as the others, and the game's screenshots do not have it. While there is nothing to see, nothing of this runs but
//! [`numbers::frame`] and the look for the key.

pub mod input;
mod look;
pub mod numbers;
mod panel;
pub mod upscaling;

use crate::{
    choices::{self, Size},
    engine::ENGINE,
    live::{MEMORY, POINTERS, State, live},
    log,
};
use ash::vk;
use ffxivk_backend::{Result, device::Dimension, resource::View};
use ffxivk_gpu::triangles::{Corner, Drawing, Onto, Painter};
use look::Sight;
use numbers::Numbers;
pub use panel::Facts;
use std::{
    slice,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// How often there are new numbers. The curves move with every frame, but nobody can read numbers that do.
const OFTEN: Duration = Duration::from_millis(250);
/// How long it still counts that there was a frame in between.
const LATELY: Duration = Duration::from_secs(1);
/// A window that is less high than this is minimized, or something else that nobody reads.
const LEAST_HEIGHT: u32 = 240;

/// Whether there is something to see in the next frame.
pub fn is_visible() -> bool {
    choices::get().size != Size::Off || panel::is_open()
}

/// Has the panel listen for its key, at the first frame of the game's window.
///
/// # Safety
/// The engine shows a frame, on this thread, and nothing of ours is locked.
pub unsafe fn listen() {
    static HAS_TRIED: AtomicBool = AtomicBool::new(false);
    if HAS_TRIED.swap(true, Ordering::Relaxed) {
        return;
    }
    let window = || {
        let engine = ENGINE.get().ok_or("the engine is unknown")?;
        // SAFETY: the caller guarantees it.
        Ok::<_, Box<dyn std::error::Error>>(unsafe { engine.swap_chain()?.GetDesc() }?.OutputWindow)
    };
    match window() {
        Ok(window) => input::listen(window),
        Err(error) => log::write(format_args!("the overlay hears nothing: {error}")),
    }
}

/// What makes the triangles, and what they are drawn with.
pub struct Overlay {
    look: look::Painter,
    /// The texture with the letters, and whether some are missing in it.
    letters: Option<View>,
    is_missing_some: bool,
    painter: Option<Painter>,
    numbers: Numbers,
    counted: Option<Instant>,
    /// When there was a frame in between.
    had_between: Option<Instant>,
}

/// A window's picture that it is drawn to.
#[derive(Clone, Copy)]
pub struct Canvas {
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    /// The window makes light of the colours before it mixes them.
    pub is_srgb: bool,
}

impl Overlay {
    pub fn new() -> Self {
        Self {
            look: look::Painter::new(),
            letters: None,
            is_missing_some: true,
            painter: None,
            numbers: Numbers::default(),
            counted: None,
            had_between: None,
        }
    }

    /// Prepares what there is to see in this frame. `is_doubled` says whether there is one in between, too.
    pub fn paint(
        &mut self,
        state: &mut State,
        canvas: Canvas,
        facts: Facts,
        is_doubled: bool,
    ) -> Option<Drawing> {
        let drawing = self.try_paint(state, canvas, facts, is_doubled);
        drawing.unwrap_or_else(|error| {
            log::once(format_args!("there is no overlay: {error}"));
            _ = live().is_loss(&*error);
            None
        })
    }

    fn try_paint(
        &mut self,
        state: &mut State,
        canvas: Canvas,
        facts: Facts,
        is_doubled: bool,
    ) -> Result<Option<Drawing>> {
        let now = Instant::now();
        if is_doubled {
            self.had_between = Some(now);
        }
        let vk::Extent2D { width, height } = canvas.extent;
        if height < LEAST_HEIGHT {
            return Ok(None);
        }
        let choices = choices::get();
        let panel = panel::panel(facts);
        let is_shown = choices.size != Size::Off;
        if !is_shown && panel.is_none() {
            return Ok(None);
        }
        if self.counted.is_none_or(|counted| now - counted >= OFTEN) {
            self.numbers = numbers::numbers();
            self.counted = Some(now);
        }
        let (curve, curves) = if is_shown {
            (numbers::curve(), numbers::curves())
        } else {
            Default::default()
        };
        let sight = Sight {
            choices,
            numbers: &self.numbers,
            curve: &curve,
            curves: &curves,
            shows_more: self.had_between.is_some_and(|last| now - last < LATELY),
            panel: panel.as_ref(),
        };
        let size = [width as f32, height as f32];
        let mut painting = self.look.paint(size, &sight);
        panel::drawn(size, painting.areas, painting.rows);
        self.is_missing_some |= self.look.has_new_letters();
        if self.is_missing_some {
            let (size, texels) = self.look.letters();
            self.letters = Some(letters(size, &texels)?);
            self.is_missing_some = false;
        }
        if painting.indices.is_empty() {
            return Ok(None);
        }
        if canvas.is_srgb {
            painting.corners.iter_mut().for_each(make_light);
        }
        if self
            .painter
            .as_ref()
            .is_none_or(|painter| painter.format != canvas.format)
        {
            let new = live().device.painter(canvas.format)?;
            if let Some(old) = self.painter.replace(new) {
                live().device.discard_later(old);
            }
        }
        let letters = self.letters.as_ref().ok_or("no letters")?;
        let mut building = state.builder.with(&mut state.turn, &MEMORY, &POINTERS);
        Ok(Some(Drawing {
            corners: building.upload(bytes(&painting.corners))?,
            indices: building.upload(bytes(&painting.indices))?,
            count: painting.indices.len() as u32,
            letters: building.number(letters)?,
        }))
    }

    /// Draws it.
    ///
    /// # Safety
    /// As for [`Painter::record`]. The drawing is one of this frame, for a picture in this format.
    pub unsafe fn record(&self, commands: vk::CommandBuffer, onto: Onto, drawing: &Drawing) {
        if let Some(painter) = &self.painter {
            // SAFETY: the caller guarantees it.
            unsafe { painter.record(commands, onto, drawing) };
        }
    }
}

impl Drop for Overlay {
    fn drop(&mut self) {
        // The GPU can still be drawing with it.
        if let Some(painter) = self.painter.take() {
            live().device.discard_later(painter);
        }
    }
}

/// Only for corners and indices, which have no gaps between their fields.
fn bytes<T: Copy>(all: &[T]) -> &[u8] {
    const { assert!(size_of::<T>() == size_of::<Corner>() || size_of::<T>() == size_of::<u32>()) };
    // SAFETY: every byte is there.
    unsafe { slice::from_raw_parts(all.as_ptr().cast(), size_of_val(all)) }
}

/// A texture for shaders, with four bytes for each texel.
fn letters([width, height]: [usize; 2], texels: &[u8]) -> Result<View> {
    const R8G8B8A8_UNORM: u32 = 28;
    /// `D3D11_BIND_SHADER_RESOURCE`, and `D3D11_BIND_RENDER_TARGET` so that it never moves to other memory: nobody would keep
    /// our draws apart from that.
    const BIND: u32 = 0x08 | 0x20;
    const FLAT: u32 = 4;
    let device = live().device;
    // `D3D11_TEXTURE2D_DESC`: one mip level, one layer and one sample.
    let words = [
        width as u32,
        height as u32,
        1,
        1,
        R8G8B8A8_UNORM,
        1,
        0,
        0,
        BIND,
        0,
        0,
    ];
    let texture = device.create_texture(Dimension::Two, &words)?;
    device.fill(&texture, texels)?;
    device.create_resource_view(&device.share(texture), &[R8G8B8A8_UNORM, FLAT, 0, 1, 0, 0])
}

/// Changes a colour for a window that mixes light and not colours, so that it looks about the same there.
fn make_light(corner: &mut Corner) {
    let [red, green, blue, alpha] = corner.color.map(|part| f32::from(part) / 255.0);
    if alpha == 0.0 {
        return;
    }
    // What is behind it gets as dark as it would without light.
    let new_alpha = 1.0 - (1.0 - alpha).powf(2.2);
    let light = |part: f32| (part / alpha).min(1.0).powf(2.2) * new_alpha;
    let color = [light(red), light(green), light(blue), new_alpha];
    corner.color = color.map(|part| (part * 255.0).round() as u8);
}
