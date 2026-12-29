//! Upscaling before the game's tone mapping.
//!
//! The game calls its upscaler after tone mapping. An upscaler works better with light than with what a screen shows: a
//! bright spot counts for as much as it is. So tone mapping, and the two filters that can follow it, are kept back until
//! it is clear what comes next. If that is the upscaler, it gets the picture from before them, and they are drawn again on
//! top of what it makes. Whatever else comes next gets the picture as the game made it.

use crate::{
    device,
    live::{MEMORY, POINTERS, State},
    objects::address,
};
use ffxivk_backend::{Result, builder::Objects as _, resource::Texture};
use ffxivk_cmd_ir::{
    Address, Memory as _,
    context::{Bound, Constants, Data, Draw, Renderer as _},
    description,
    state::Stage,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use windows::Win32::Graphics::{
    Direct3D11::*,
    Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC},
};

/// One of the game's shaders.
struct Known {
    /// How its checksum starts.
    checksum: [u8; 4],
    /// How many slots for constants it uses, from the first one on.
    constants: usize,
}

/// `VSSampling1`, which covers the viewport.
const COVER: Known = Known {
    checksum: [0xDA, 0x13, 0x72, 0xAA],
    constants: 1,
};
const TONE_MAPPING: Known = Known {
    checksum: [0x47, 0x3C, 0x73, 0x0F],
    constants: 2,
};
/// `Saturate` and `ColorFilter_DarkBlend`. Like tone mapping, they make each pixel from the one at the same place.
const FILTERS: [Known; 2] = [
    Known {
        checksum: [0x4B, 0x92, 0x29, 0x76],
        constants: 0,
    },
    Known {
        checksum: [0x4B, 0x1D, 0x97, 0xEC],
        constants: 4,
    },
];

/// The constants of [`COVER`]: the scale and offset of the position, the same for the texture, and the depth.
type Cover = [[f32; 4]; 3];
const WHOLE: [f32; 4] = [1.0, 1.0, 0.0, 0.0];

/// How many upscalers there are to keep the draws for.
static WANTED: AtomicUsize = AtomicUsize::new(0);

/// Draws are kept back for as long as there is one of these.
pub struct Wanted(());

impl Wanted {
    pub fn new() -> Self {
        WANTED.fetch_add(1, Ordering::Relaxed);
        Self(())
    }
}

impl Drop for Wanted {
    fn drop(&mut self) {
        WANTED.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The draws from tone mapping on that nobody has drawn yet.
#[derive(Default)]
pub struct Tones {
    draws: Vec<Kept>,
}

struct Kept {
    bound: Bound,
    draw: Draw,
    cover: Cover,
    /// The texture that it reads, and the one that it draws to.
    from: Arc<Texture>,
    to: Arc<Texture>,
    /// What `bound` has in its constants. The game can change its own before this is drawn.
    _constants: Vec<Box<[u8]>>,
}

impl Kept {
    /// `None` if this is not one of the draws that can wait.
    fn new(bound: &Bound, draw: Draw, last: Option<&Self>) -> Option<Self> {
        /// Enough to cover a viewport.
        const MOST_VERTICES: u32 = 6;
        /// `D3D_PRIMITIVE_TOPOLOGY`
        const TRIANGLES: u32 = 4;
        const STRIP: u32 = 5;
        // First what is quick to find out, because this looks at every draw.
        if bound.target_count != 1 || draw.instances != 1 || draw.count > MOST_VERTICES {
            return None;
        }
        let is_whole = match bound.topology {
            TRIANGLES => draw.count.is_multiple_of(3),
            STRIP => draw.count >= 3,
            _ => false,
        };
        let shader = |stage: Stage| bound.stages[stage as usize].shader;
        let is = |stage, known: &Known| {
            let shader = POINTERS.shader(shader(stage));
            shader.is_some_and(|shader| shader.is(known.checksum))
        };
        let pixel = match last {
            None => Some(&TONE_MAPPING).filter(|known| is(Stage::Pixel, known)),
            Some(_) => FILTERS.iter().find(|known| is(Stage::Pixel, known)),
        }?;
        let has_others = [Stage::Geometry, Stage::Hull, Stage::Domain]
            .iter()
            .any(|stage| shader(*stage).0 != 0);
        if !is_whole || !is(Stage::Vertex, &COVER) || has_others || !is_plain(bound) {
            return None;
        }
        let from = POINTERS.view(bound.stages[Stage::Pixel as usize].views[0])?;
        let from = from.texture()?;
        let to = POINTERS.target(bound.targets[0])?.texture();
        if last.is_some_and(|last| !Arc::ptr_eq(&last.to, from)) {
            return None;
        }
        let mut bound = bound.clone();
        let mut copies = Vec::new();
        for (stage, known) in [(Stage::Vertex, &COVER), (Stage::Pixel, pixel)] {
            let (used, rest) = bound.stages[stage as usize]
                .constants
                .split_at_mut(known.constants);
            // These are leftovers.
            rest.fill(Constants::default());
            for constants in used {
                match constants.data {
                    Data::Nothing => {}
                    Data::Memory(from) => {
                        let copy: Box<[u8]> = MEMORY.bytes(from, constants.size as usize)?.into();
                        let place = copy.as_ptr().expose_provenance();
                        constants.data = Data::Memory(Address(place as u64));
                        copies.push(copy);
                    }
                    Data::Buffer(_) | Data::Own => return None,
                }
            }
        }
        let cover = match bound.stages[Stage::Vertex as usize].constants[0] {
            Constants {
                data: Data::Memory(from),
                size,
            } if size as usize >= size_of::<Cover>() => MEMORY.value(from)?,
            _ => return None,
        };
        Some(Self {
            from: from.clone(),
            to: to.clone(),
            bound,
            draw,
            cover,
            _constants: copies,
        })
    }

    /// Whether it covers the first pixels of its target, of this size, with the same ones of its texture.
    ///
    /// The engine has all viewports start half a pixel later, and moves what it draws back by that.
    fn covers(&self, size: [u32; 2]) -> bool {
        /// Of a pixel.
        const CLOSE: f32 = 0.01;
        let [position, texture, _] = self.cover;
        let [left, top, width, height, ..] = self.bound.viewports[0];
        let (start, length) = ([left, top], [width, height]);
        // What is outside of the viewport is not drawn. It ends at whole pixels.
        let is_whole = (0..2).all(|axis| {
            (0.0..1.0).contains(&start[axis]) && start[axis] + length[axis] >= size[axis] as f32
        });
        let first = [0, 1].map(|axis| start[axis] + position[axis + 2] * length[axis]);
        let covered = [0, 1].map(|axis| position[axis] * length[axis] - size[axis] as f32);
        let Some(whole) = self.from.flat_size() else {
            return false;
        };
        let scale = [0, 1].map(|axis| texture[axis] * whole[axis] as f32 - size[axis] as f32);
        let offset = [0, 1].map(|axis| texture[axis + 2] * whole[axis] as f32);
        is_whole
            && first
                .iter()
                .chain(&covered)
                .chain(&scale)
                .chain(&offset)
                .all(|difference| difference.abs() < CLOSE)
    }
}

/// Whether a draw replaces what it draws to, everywhere in its viewport.
fn is_plain(bound: &Bound) -> bool {
    /// The first target, and red, green and blue of its channels.
    const FIRST: usize = 2;
    const CHANNELS: usize = FIRST + 7;
    const COLORS: u32 = 0b111;
    /// Of the rasterizer's description, with what fills triangles.
    const FILL: usize = 0;
    const SOLID: u32 = 3;
    const SCISSOR: usize = 7;
    let blend = description::blend(&bound.blend, bound.independent_blend);
    let (depth, _) = description::depth_stencil(bound.depth_state, bound.stencil_state);
    let rasterizer = description::rasterizer(bound.rasterizer);
    bound.viewport_count == 1
        && blend[FIRST] == 0
        && blend[CHANNELS] & COLORS == COLORS
        && [depth[0], depth[3]] == [0, 0]
        && rasterizer[FILL] == SOLID
        && rasterizer[SCISSOR] == 0
        && bound.streams.iter().all(|stream| stream.data != Data::Own)
}

impl Tones {
    /// Takes a draw if it can wait.
    pub fn keep(&mut self, bound: &Bound, draw: Draw) -> bool {
        if WANTED.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let kept = Kept::new(bound, draw, self.draws.last());
        let is_kept = kept.is_some();
        self.draws.extend(kept);
        is_kept
    }

    pub const fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    /// Whether any of them reads this buffer.
    pub fn uses(&self, buffer: Address) -> bool {
        self.draws.iter().any(|kept| {
            let mut streams = kept.bound.streams.iter();
            kept.bound.index_buffer == buffer
                || streams.any(|stream| stream.data == Data::Buffer(buffer))
        })
    }

    /// Whether they make the first pixels of this texture, of this size, from the same ones of the first one's.
    ///
    /// # Errors
    /// With the reason.
    pub fn check(&self, to: &Arc<Texture>, size: [u32; 2]) -> Result<()> {
        let last = self.draws.last().ok_or("nothing maps tones before it")?;
        if !Arc::ptr_eq(&last.to, to) {
            return Err("tone mapping makes another texture".into());
        }
        match self.draws.iter().find(|kept| !kept.covers(size)) {
            None => Ok(()),
            Some(kept) => Err(format!(
                "{size:?} is not what tone mapping covers: {:?} from {:?}, with {:?}",
                kept.bound.viewports[0],
                kept.from.flat_size(),
                kept.cover
            )
            .into()),
        }
    }

    /// What the first of them reads.
    pub fn light(&self) -> Option<Address> {
        let first = self.draws.first()?;
        Some(first.bound.stages[Stage::Pixel as usize].views[0])
    }

    /// Draws them as the game wants it.
    pub fn draw(&self, state: &mut State) {
        for kept in &self.draws {
            state.on("tone mapping", |building| {
                building.draw(&kept.bound, kept.draw)
            });
        }
        // The constants go with these draws, and something else can get their place.
        state.builder.forget();
    }

    /// Draws them from the first of these textures to the second one, back, and so on, all of them. Returns the last one.
    pub fn draw_again<'a>(&self, state: &mut State, pair: [&'a Picture; 2]) -> Result<&'a Picture> {
        let [mut from, mut to] = pair;
        for kept in &self.draws {
            let mut bound = kept.bound.clone();
            let [.., depth] = kept.cover;
            for (own, value) in bound
                .own
                .iter_mut()
                .zip([WHOLE, WHOLE, depth].as_flattened())
            {
                *own = *value;
            }
            bound.stages[Stage::Vertex as usize].constants[0] = Constants {
                data: Data::Own,
                size: size_of::<Cover>() as u32,
            };
            bound.stages[Stage::Pixel as usize].views[0] = address(Some(&from.shown));
            bound.targets[0] = address(Some(&to.target));
            bound.depth = Address(0);
            let [.., nearest, farthest] = bound.viewports[0];
            let [width, height] = to.size.map(|length| length as f32);
            bound.viewports[0] = [0.0, 0.0, width, height, nearest, farthest];
            state.attempt("tone mapping", |building| building.draw(&bound, kept.draw))?;
            (from, to) = (to, from);
        }
        // As above.
        state.builder.forget();
        Ok(from)
    }
}

/// A texture of ours for light.
pub struct Picture {
    texture: ID3D11Texture2D,
    shown: ID3D11ShaderResourceView,
    written: ID3D11UnorderedAccessView,
    target: ID3D11RenderTargetView,
    size: [u32; 2],
}

// SAFETY: D3D11's objects can be used from every thread, and ours are.
unsafe impl Send for Picture {}

impl Picture {
    pub fn new(size: [u32; 2]) -> Result<Self> {
        let device = device::device().ok_or("there is no device")?;
        let [width, height] = size;
        let uses =
            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET;
        let description = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: uses.0 as u32,
            ..Default::default()
        };
        let missing = "a texture for light is missing";
        let (mut texture, mut shown, mut written, mut target) = Default::default();
        // SAFETY: the description is valid, and the views are for a texture that allows them.
        unsafe {
            device.CreateTexture2D(&raw const description, None, Some(&raw mut texture))?;
            let texture: &ID3D11Texture2D = texture.as_ref().ok_or(missing)?;
            device.CreateShaderResourceView(texture, None, Some(&raw mut shown))?;
            device.CreateUnorderedAccessView(texture, None, Some(&raw mut written))?;
            device.CreateRenderTargetView(texture, None, Some(&raw mut target))?;
        }
        let made = Self {
            texture: texture.ok_or(missing)?,
            shown: shown.ok_or(missing)?,
            written: written.ok_or(missing)?,
            target: target.ok_or(missing)?,
            size,
        };
        // D3D11's objects are there even if Vulkan's are not.
        let views = [address(Some(&made.shown)), made.written()];
        let is_complete = views.iter().all(|view| POINTERS.view(*view).is_some())
            && POINTERS.target(address(Some(&made.target))).is_some()
            && POINTERS.texture(made.address()).is_some();
        if !is_complete {
            return Err(missing.into());
        }
        Ok(made)
    }

    pub fn texture(&self) -> Result<Arc<Texture>> {
        let texture = POINTERS.texture(self.address());
        Ok(texture.ok_or("a texture for light is lost")?.clone())
    }

    /// Of the texture.
    pub fn address(&self) -> Address {
        address(Some(&self.texture))
    }

    /// Of the view for shaders to write to.
    pub fn written(&self) -> Address {
        address(Some(&self.written))
    }
}
