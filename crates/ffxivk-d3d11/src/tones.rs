//! Upscaling before the game's tone mapping.
//!
//! The game calls its upscaler after tone mapping. An upscaler works better with light than with what a screen shows: a
//! bright spot counts for as much as it is. So tone mapping, and the two filters that can follow it, are kept back until
//! it is clear what comes next. If that is the upscaler, it gets the picture from before them, and they are drawn again on
//! top of what it makes. Whatever else comes next gets the picture as the game made it.

use crate::{
    device,
    live::{MEMORY, POINTERS, State, live},
    objects::address,
};
use ash::vk;
use ffxivk_backend::{Result, builder::Objects as _, resource::Texture};
use ffxivk_cmd_ir::{
    Address, Memory as _,
    context::{Bound, Constants, CopyPart, Data, Draw, Groups, Renderer as _},
    description, input,
    state::Stage,
};
use ffxivk_gpu::pipeline::Register;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use windows::Win32::Graphics::{
    Direct3D11::*,
    Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC},
};

/// One of the game's shaders.
struct Known {
    /// How its checksum starts.
    checksum: [u8; 4],
    /// How many slots for constants it uses, from the first one on.
    constants: usize,
    /// How many texture resource slots it uses, from the first one on.
    views: usize,
}

/// `VSSampling1`, which covers the viewport.
const COVER: Known = Known {
    checksum: [0xDA, 0x13, 0x72, 0xAA],
    constants: 1,
    views: 0,
};
const TONE_MAPPING: Known = Known {
    checksum: [0x47, 0x3C, 0x73, 0x0F],
    constants: 2,
    views: 2,
};
/// `Saturate` and `ColorFilter_DarkBlend`. Like tone mapping, they make each pixel from the one at the same place.
const FILTERS: [Known; 2] = [
    Known {
        checksum: [0x4B, 0x92, 0x29, 0x76],
        constants: 0,
        views: 1,
    },
    Known {
        checksum: [0x4B, 0x1D, 0x97, 0xEC],
        constants: 4,
        views: 2,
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

/// The draws from tone mapping on that nobody has drawn yet, plus an optional trailing copy to the upscaler's input.
#[derive(Default)]
pub struct Tones {
    draws: Vec<Kept>,
    copy: Option<KeptCopy>,
}

struct KeptCopy {
    copy: CopyPart,
    to: Arc<Texture>,
}

impl KeptCopy {
    fn covers(&self, from_size: [u32; 2], size: [u32; 2]) -> bool {
        let Some(target) = self.to.flat_size() else {
            return false;
        };
        let fits_target = (0..2).all(|axis| target[axis] >= size[axis]);
        let fits_region = match self.copy.region {
            None => from_size[0] <= target[0] && from_size[1] <= target[1],
            Some([left, top, right, bottom]) => {
                left == 0
                    && top == 0
                    && u32::try_from(right).is_ok_and(|right| {
                        right >= size[0] && right <= from_size[0] && right <= target[0]
                    })
                    && u32::try_from(bottom).is_ok_and(|bottom| {
                        bottom >= size[1] && bottom <= from_size[1] && bottom <= target[1]
                    })
            }
        };
        fits_target && fits_region
    }
}

struct Kept {
    bound: Bound,
    draw: Draw,
    cover: Cover,
    /// The texture that it reads, and the one that it draws to.
    from: Arc<Texture>,
    to: Arc<Texture>,
    /// Any additional textures read by this draw (e.g. tone-map / color-filter LUTs).
    extra: Vec<Arc<Texture>>,
    /// What `bound` has in its constants. The game can change its own before this is drawn.
    _constants: Vec<Box<[u8]>>,
}

impl Kept {
    /// `None` if this is not one of the draws that can wait.
    fn new(bound: &Bound, draw: Draw, draws: &[Self]) -> Option<Self> {
        let last = draws.last();
        // First what is quick to find out, because this looks at every draw.
        if !is_square(bound, draw) {
            return None;
        }
        let shader = |stage: Stage| bound.stages[stage as usize].shader;
        let is = |stage, known: &Known| {
            let shader = POINTERS.shader(shader(stage));
            shader.is_some_and(|shader| shader.is(known.checksum))
        };
        let pixel = match last {
            None => Some(&TONE_MAPPING).filter(|known| is(Stage::Pixel, known)),
            Some(_) => FILTERS.iter().find(|known| is(Stage::Pixel, known)),
        }?;
        if !is(Stage::Vertex, &COVER) || !is_plain(bound) || !has_corners(bound) {
            return None;
        }
        let pixel_views = &bound.stages[Stage::Pixel as usize].views;
        let from_view = POINTERS.view(pixel_views[0])?;
        let from = from_view.texture()?;
        let mut extra = Vec::new();
        for &view in &pixel_views[1..pixel.views] {
            if !view.is_null() {
                let texture = POINTERS.view(view)?.texture()?;
                extra.push(texture.clone());
            }
        }
        let target = POINTERS.target(bound.targets[0])?;
        let to = target.texture();
        // `draw_again` replays into `Picture` (`R16G16B16A16_SFLOAT`), so targets and intermediate views must match to avoid
        // skipping UNORM clamping or sRGB conversion.
        if to.format() != vk::Format::R16G16B16A16_SFLOAT
            || target.format() != vk::Format::R16G16B16A16_SFLOAT
            || (last.is_some() && from_view.format() != Some(vk::Format::R16G16B16A16_SFLOAT))
        {
            return None;
        }
        if last.is_some_and(|last| !Arc::ptr_eq(&last.to, from)) {
            return None;
        }
        if !has_room(bound, to.flat_size()?) {
            return None;
        }
        // `tones.draw` runs before `draw_again`, so neither draw's `to` may alias any `extra` (LUT) texture in either direction.
        if extra.iter().any(|extra| Arc::ptr_eq(extra, to))
            || draws
                .iter()
                .any(|kept| kept.extra.iter().any(|extra| Arc::ptr_eq(extra, to)))
            || draws
                .iter()
                .any(|kept| extra.iter().any(|extra| Arc::ptr_eq(extra, &kept.to)))
        {
            return None;
        }
        let mut bound = bound.clone();
        // Depth/stencil tests are off (`is_plain`), and any bound DSV was verified not to clip `to`.
        bound.depth = Address(0);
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
        let cover = cover(&bound)?;
        Some(Self {
            from: from.clone(),
            to: to.clone(),
            extra,
            bound,
            draw,
            cover,
            _constants: copies,
        })
    }

    /// Whether it covers the first pixels of its target, of this size, with the same ones of its texture.
    fn covers(&self, size: [u32; 2]) -> bool {
        covers_with(&self.bound, &self.cover, [&self.from, &self.to], size)
    }
}

/// What [`COVER`] gets. `None` if that does not draw anything.
fn cover(bound: &Bound) -> Option<Cover> {
    let cover: Cover = match bound.stages[Stage::Vertex as usize].constants[0] {
        Constants {
            data: Data::Memory(from),
            size,
            ..
        } if size as usize >= size_of::<Cover>() => MEMORY.value(from)?,
        _ => return None,
    };
    // `VSSampling1` outputs `cb0[2].x` as clip depth; clipped quads would leave the target untouched.
    let is_clipped =
        description::rasterizer(bound.rasterizer)[6] != 0 && !(0.0..=1.0).contains(&cover[2][0]);
    (!is_clipped).then_some(cover)
}

/// As [`covers`], with these constants.
///
/// The engine has all viewports start half a pixel later, and moves what it draws back by that.
fn covers_with(bound: &Bound, cover: &Cover, [from, to]: [&Texture; 2], size: [u32; 2]) -> bool {
    /// Of a pixel.
    const CLOSE: f32 = 0.01;
    let [position, texture, _] = cover;
    let [left, top, width, height, ..] = bound.viewports[0];
    let (start, length) = ([left, top], [width, height]);
    // What is outside of the viewport is not drawn. It ends at whole pixels.
    let is_whole = (0..2).all(|axis| {
        (0.0..1.0).contains(&start[axis]) && start[axis] + length[axis] >= size[axis] as f32
    });
    let first = [0, 1].map(|axis| start[axis] + position[axis + 2] * length[axis]);
    let covered = [0, 1].map(|axis| position[axis] * length[axis] - size[axis] as f32);
    let (Some(whole), Some(target)) = (from.flat_size(), to.flat_size()) else {
        return false;
    };
    let has_all = (0..2).all(|axis| whole[axis] >= size[axis] && target[axis] >= size[axis]);
    let scale = [0, 1].map(|axis| texture[axis] * whole[axis] as f32 - size[axis] as f32);
    let offset = [0, 1].map(|axis| texture[axis + 2] * whole[axis] as f32);
    is_whole
        && has_all
        && first
            .iter()
            .chain(&covered)
            .chain(&scale)
            .chain(&offset)
            .all(|difference| difference.abs() < CLOSE)
}

/// Whether this can be the one square that the engine covers a viewport with. Quick to find out.
pub fn is_square(bound: &Bound, draw: Draw) -> bool {
    const VERTICES: u32 = 4;
    /// `D3D_PRIMITIVE_TOPOLOGY`
    const STRIP: u32 = 5;
    (bound.target_count, bound.topology) == (1, STRIP)
        && !draw.indexed
        && (draw.count, draw.instances, draw.first, draw.base_vertex) == (VERTICES, 1, 0, 0)
}

/// Whether such a draw is with this pixel shader, and replaces all of its viewport.
pub fn is_full(bound: &Bound, pixel: [u8; 4]) -> bool {
    let is = |stage: Stage, checksum| {
        let shader = POINTERS.shader(bound.stages[stage as usize].shader);
        shader.is_some_and(|shader| shader.is(checksum))
    };
    is(Stage::Pixel, pixel)
        && is(Stage::Vertex, COVER.checksum)
        && is_plain(bound)
        && has_corners(bound)
}

/// Whether such a draw covers the first pixels of what it draws to, of this size, with the same ones of what it reads.
pub fn covers(bound: &Bound, [from, to]: [&Texture; 2], size: [u32; 2]) -> bool {
    has_room(bound, size)
        && cover(bound).is_some_and(|cover| covers_with(bound, &cover, [from, to], size))
}

/// Whether the corners of a draw with [`COVER`] are those of the whole square, and nothing changes that on the way to the
/// pixels.
fn has_corners(bound: &Bound) -> bool {
    const CORNER: u32 = size_of::<[f32; 4]>() as u32;
    let has_others = [Stage::Geometry, Stage::Hull, Stage::Domain]
        .iter()
        .any(|stage| !bound.stages[*stage as usize].shader.is_null());
    let corners = bound.streams[0];
    let Data::Buffer(vertices) = corners.data else {
        return false;
    };
    let winding = POINTERS.buffer(vertices);
    let winding = winding.map_or(0, |vertices| vertices.unit_quad());
    !has_others
        && (corners.stride, corners.offset) == (CORNER, 0)
        && winding != 0
        && is_drawn(bound, winding)
        && has_quad_layout(bound)
}

/// Whether what is bound for depth is large enough. Otherwise, it cuts off a part of the draw.
fn has_room(bound: &Bound, size: [u32; 2]) -> bool {
    bound.depth.is_null()
        || POINTERS.target(bound.depth).is_some_and(|depth| {
            let extent = depth.extent();
            (0..2).all(|axis| extent[axis] >= size[axis])
        })
}

/// Whether a draw replaces what it draws to, everywhere in its viewport.
fn is_plain(bound: &Bound) -> bool {
    /// The first target, and all four RGBA channels so replay textures do not preserve stale alpha.
    const FIRST: usize = 2;
    const CHANNELS: usize = FIRST + 7;
    const COLORS: u32 = 0b1111;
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

/// Whether the unit quad with this screen-space winding (`-1` CCW, `1` CW) survives the rasterizer's culling.
fn is_drawn(bound: &Bound, winding: i8) -> bool {
    const CULL: usize = 1;
    const FRONT_CCW: usize = 2;
    const CULL_NONE: u32 = 1;
    const CULL_FRONT: u32 = 2;
    const CULL_BACK: u32 = 3;
    let rasterizer = description::rasterizer(bound.rasterizer);
    let is_front = (rasterizer[FRONT_CCW] != 0) == (winding < 0);
    match rasterizer[CULL] {
        CULL_NONE => true,
        CULL_BACK => is_front,
        CULL_FRONT => !is_front,
        _ => false,
    }
}

/// Whether `VSSampling1`'s `POSITION0` input reads `[f32; 4]` from stream 0 at offset 0, per vertex.
fn has_quad_layout(bound: &Bound) -> bool {
    /// `DXGI_FORMAT_R32G32B32A32_FLOAT`
    const FLOAT4: u32 = 2;
    let Ok(elements) = input::elements(
        &MEMORY,
        bound.declaration,
        bound.vertex_shader,
        bound.per_instance,
    ) else {
        return false;
    };
    elements
        .iter()
        .find(|element| {
            element.semantic.0.eq_ignore_ascii_case("POSITION") && element.semantic.1 == 0
        })
        .is_some_and(|element| {
            element.format == FLOAT4
                && element.stream == 0
                && element.offset == 0
                && !element.per_instance
        })
}

impl Tones {
    /// Takes a draw if it can wait.
    pub fn keep(&mut self, bound: &Bound, draw: Draw) -> bool {
        if WANTED.load(Ordering::Relaxed) == 0 || self.copy.is_some() {
            return false;
        }
        let kept = Kept::new(bound, draw, &self.draws);
        let is_kept = kept.is_some();
        self.draws.extend(kept);
        is_kept
    }

    /// Keeps a trailing copy of the last tone-mapped texture (the engine copies between its two color buffers before DLSS).
    pub fn keep_copy(&mut self, copy: CopyPart) -> bool {
        if self.copy.is_some()
            || copy.source_part != 0
            || copy.destination_part != 0
            || copy.at != [0, 0]
        {
            return false;
        }
        let Some(last) = self.draws.last() else {
            return false;
        };
        let (Some(from), Some(to)) = (
            POINTERS.texture(copy.source),
            POINTERS.texture(copy.destination),
        ) else {
            return false;
        };
        if !Arc::ptr_eq(&last.to, from)
            || Arc::ptr_eq(from, to)
            || from.format() != to.format()
            || self
                .draws
                .iter()
                .any(|kept| kept.extra.iter().any(|extra| Arc::ptr_eq(extra, to)))
        {
            return false;
        }
        self.copy = Some(KeptCopy {
            copy,
            to: to.clone(),
        });
        true
    }

    /// Whether a compute dispatch touches none of the textures or buffers used by these kept commands, so it can run ahead
    /// of them without changing any result.
    pub fn is_disjoint_dispatch(&self, bound: &Bound, groups: Groups) -> bool {
        let touches_texture = |texture: &Arc<Texture>| {
            self.draws.iter().any(|kept| {
                Arc::ptr_eq(&kept.from, texture)
                    || Arc::ptr_eq(&kept.to, texture)
                    || kept.extra.iter().any(|extra| Arc::ptr_eq(extra, texture))
            }) || self
                .copy
                .as_ref()
                .is_some_and(|copy| Arc::ptr_eq(&copy.to, texture))
        };
        let touches_buffer = |buffer: &Arc<ffxivk_backend::resource::Buffer>| {
            self.draws.iter().any(|kept| {
                kept.bound.streams.iter().any(|stream| {
                    matches!(stream.data, Data::Buffer(addr)
                        if POINTERS.buffer(addr).is_some_and(|b| Arc::ptr_eq(b, buffer)))
                }) || POINTERS
                    .buffer(kept.bound.index_buffer)
                    .is_some_and(|b| Arc::ptr_eq(b, buffer))
            })
        };
        if let Groups::Indirect { arguments, .. } = groups {
            let Some(buffer) = POINTERS.buffer(arguments) else {
                return false;
            };
            if touches_buffer(buffer) {
                return false;
            }
        }
        let bindings = &bound.stages[Stage::Compute as usize];
        let Some(shader) = POINTERS.shader(bindings.shader) else {
            return false;
        };
        if shader.stage != Stage::Compute {
            return false;
        }
        let Ok(slots) = shader.slots(live().device) else {
            return false;
        };
        for slot in slots {
            match slot.register {
                Register::Constants(number) => {
                    let Some(constants) = bindings.constants.get(number as usize) else {
                        return false;
                    };
                    if let Data::Buffer(addr) = constants.data {
                        let Some(buffer) = POINTERS.buffer(addr) else {
                            return false;
                        };
                        if touches_buffer(buffer) {
                            return false;
                        }
                    }
                }
                Register::Resource(number) => {
                    let Some(&addr) = bindings.views.get(number as usize) else {
                        return false;
                    };
                    if addr.is_null() {
                        continue;
                    }
                    let Some(view) = POINTERS.view(addr) else {
                        return false;
                    };
                    if view.texture().is_some_and(touches_texture)
                        || view.buffer().is_some_and(touches_buffer)
                    {
                        return false;
                    }
                }
                Register::Unordered(number) => {
                    let Some(&addr) = bound.unordered.get(number as usize) else {
                        return false;
                    };
                    if addr.is_null() {
                        continue;
                    }
                    let Some(view) = POINTERS.view(addr) else {
                        return false;
                    };
                    if view.texture().is_some_and(touches_texture)
                        || view.buffer().is_some_and(touches_buffer)
                    {
                        return false;
                    }
                }
                Register::Sampler(_) => {}
            }
        }
        true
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
        let final_to = self.copy.as_ref().map_or(&last.to, |copy| &copy.to);
        if !Arc::ptr_eq(final_to, to) {
            return Err("tone mapping makes another texture".into());
        }
        if let Some(copy) = &self.copy
            && !last
                .to
                .flat_size()
                .is_some_and(|from_size| copy.covers(from_size, size))
        {
            return Err(format!(
                "{size:?} is not what the copy after tone mapping covers: {:?} to {:?}",
                copy.copy.region,
                copy.to.flat_size()
            )
            .into());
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

    /// Draws them as the game wants it. Returns whether nothing is left out.
    pub fn draw(&self, state: &mut State) -> bool {
        let mut is_whole = true;
        for kept in &self.draws {
            is_whole &= state.on("tone mapping", |building| {
                building.draw_checked(&kept.bound, kept.draw)
            });
        }
        // The constants go with these draws, and something else can get their place.
        state.builder.forget();
        if let Some(kept) = &self.copy {
            is_whole &= state.on("tone mapping", |building| building.copy_part(kept.copy));
        }
        is_whole
    }

    /// Draws them from the first of these textures to the second one, back, and so on, all of them. Returns the last one.
    pub fn draw_again<'a>(&self, state: &mut State, pair: [&'a Picture; 2]) -> Result<&'a Picture> {
        let last = self.draw_over(state, pair);
        // As above, and also after a failure.
        state.builder.forget();
        last
    }

    fn draw_over<'a>(&self, state: &mut State, pair: [&'a Picture; 2]) -> Result<&'a Picture> {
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
                offset: 0,
            };
            bound.stages[Stage::Pixel as usize].views[0] = address(Some(&from.shown));
            bound.targets[0] = address(Some(&to.target));
            bound.depth = Address(0);
            let [.., nearest, farthest] = bound.viewports[0];
            let [width, height] = to.size.map(|length| length as f32);
            bound.viewports[0] = [0.0, 0.0, width, height, nearest, farthest];
            state.attempt("tone mapping", |building| {
                building.draw_checked(&bound, kept.draw)
            })?;
            (from, to) = (to, from);
        }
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
    /// For light.
    pub fn new(size: [u32; 2]) -> Result<Self> {
        Self::of(size, DXGI_FORMAT_R16G16B16A16_FLOAT)
    }

    pub fn of(size: [u32; 2], format: DXGI_FORMAT) -> Result<Self> {
        let device = device::device().ok_or("there is no device")?;
        let [width, height] = size;
        let uses =
            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET;
        let description = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: uses.0 as u32,
            ..Default::default()
        };
        let missing = "a texture of ours is missing";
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
        Ok(texture.ok_or("a texture of ours is lost")?.clone())
    }

    /// Of the texture.
    pub fn address(&self) -> Address {
        address(Some(&self.texture))
    }

    /// Of the view for shaders to read.
    pub fn shown(&self) -> Address {
        address(Some(&self.shown))
    }

    /// Of the view to draw to.
    pub fn target(&self) -> Address {
        address(Some(&self.target))
    }

    /// Of the view for shaders to write to.
    pub fn written(&self) -> Address {
        address(Some(&self.written))
    }
}
