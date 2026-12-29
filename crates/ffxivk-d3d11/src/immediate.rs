//! What is bound on D3D11's immediate context, for draws outside of the engine's queue: those of plugins, of Dalamud's
//! windows, and of the game's callbacks.
//!
//! Every setter keeps the object, for the getters and so that it stays alive, and writes its address into the same
//! [`Bound`] that the engine's draws have.

use crate::objects::{
    BlendObject, DepthStateObject, InputLayoutObject, Part, RasterizerObject, SamplerObject,
    address, buffer, find, part,
};
use ffxivk_backend::own::{self, ALL_RESOURCES, ALL_UNORDERED, Own};
use ffxivk_cmd_ir::{
    Address,
    context::{
        Bound, CONSTANT_SLOTS, Constants, Data, RESOURCE_SLOTS, SAMPLER_SLOTS, STREAMS, Stream,
        TARGETS, UNORDERED_SLOTS,
    },
    description::Rasterizer,
    state::Stage,
};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{
            Direct3D::D3D_PRIMITIVE_TOPOLOGY,
            Direct3D11::*,
            Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN},
        },
    },
    core::Interface,
};

const ALL_STREAMS: usize = D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT as usize;
pub const ALL_TARGETS: usize = D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT as usize;
const ALL_VIEWPORTS: usize = D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE as usize;

/// The first constant of a buffer that a stage gets, and how many. A constant has 16 bytes.
pub type ConstantRange = [u32; 2];
/// As many as a shader can read, for a buffer that counts as a whole.
const ALL_CONSTANTS: ConstantRange = [0, D3D11_REQ_CONSTANT_BUFFER_ELEMENT_COUNT];
/// Ranges start and end at a multiple of this.
const CONSTANT_STEP: u32 = 16;

/// The objects of one shader stage.
#[derive(Clone)]
pub struct StageObjects {
    pub shader: Option<ID3D11DeviceChild>,
    pub constants: [Option<ID3D11Buffer>; CONSTANT_SLOTS],
    /// Only for slots that have a buffer.
    pub ranges: [ConstantRange; CONSTANT_SLOTS],
    pub views: [Option<ID3D11ShaderResourceView>; ALL_RESOURCES],
    pub samplers: [Option<ID3D11SamplerState>; SAMPLER_SLOTS],
}

/// A vertex buffer with the stride and the offset.
pub type StreamObject = (Option<ID3D11Buffer>, u32, u32);

#[derive(Clone)]
pub struct Immediate {
    pub stages: [StageObjects; Stage::COUNT],
    pub unordered: [Option<ID3D11UnorderedAccessView>; ALL_UNORDERED],
    pub layout: Option<ID3D11InputLayout>,
    pub streams: [StreamObject; ALL_STREAMS],
    pub indices: (Option<ID3D11Buffer>, DXGI_FORMAT, u32),
    pub targets: [Option<ID3D11RenderTargetView>; ALL_TARGETS],
    pub depth: Option<ID3D11DepthStencilView>,
    pub blend: Option<ID3D11BlendState>,
    pub sample_mask: u32,
    pub depth_state: Option<ID3D11DepthStencilState>,
    pub rasterizer: Option<ID3D11RasterizerState>,
    pub viewports: Vec<D3D11_VIEWPORT>,
    pub scissors: Vec<RECT>,
    /// The same as addresses.
    pub bound: Box<Bound>,
    /// The same as descriptions.
    pub own: Box<Own>,
}

// SAFETY: D3D11's objects can be used from every thread, and ours are. The lock around the context's state lets one
// thread at a time have this.
unsafe impl Send for Immediate {}

/// Copies what a caller gave as a pointer to `count` slots into the slots from `first` on.
///
/// # Safety
/// `from` is null, or there are that many.
unsafe fn set<I: Interface>(
    slots: &mut [Option<I>],
    first: u32,
    count: u32,
    from: *const Option<I>,
    mut changed: impl FnMut(usize, Address),
) {
    for index in 0..count as usize {
        let at = first as usize + index;
        let Some(slot) = slots.get_mut(at) else {
            return;
        };
        let new = if from.is_null() {
            None
        } else {
            // SAFETY: the caller guarantees it.
            unsafe { (*from.add(index)).as_ref() }
        };
        if new.map(Interface::as_raw) != slot.as_ref().map(Interface::as_raw) {
            *slot = new.cloned();
        }
        changed(at, address(slot.as_ref()));
    }
}

/// The parts of resources that views show.
fn parts<'a, I: Interface>(views: &'a [Option<I>]) -> impl Iterator<Item = Part> + 'a {
    views
        .iter()
        .flatten()
        // SAFETY: the reference keeps the view alive.
        .filter_map(|view| unsafe { part(address(Some(view))) })
}

impl Immediate {
    pub fn new(blend: own::BlendState) -> Self {
        Self {
            stages: std::array::from_fn(|_| StageObjects {
                shader: None,
                constants: [const { None }; _],
                ranges: [ALL_CONSTANTS; _],
                views: [const { None }; _],
                samplers: [const { None }; _],
            }),
            unordered: [const { None }; _],
            layout: None,
            streams: [const { (None, 0, 0) }; _],
            indices: (None, DXGI_FORMAT_UNKNOWN, 0),
            targets: [const { None }; _],
            depth: None,
            blend: None,
            sample_mask: u32::MAX,
            depth_state: None,
            rasterizer: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            bound: Box::default(),
            own: Box::new(Own {
                blend,
                blend_factor: [1.0; 4],
                depth: own::DEPTH,
                stencil_reference: 0,
                rasterizer: own::RASTERIZER,
                layout: None,
                samplers: [[None; _]; _],
                index_offset: 0,
                more_views: [[Address(0); _]; _],
                more_unordered: [Address(0); _],
            }),
        }
    }

    pub fn set_shader(&mut self, stage: Stage, shader: Option<ID3D11DeviceChild>) {
        self.bound.stages[stage as usize].shader = address(shader.as_ref());
        self.stages[stage as usize].shader = shader;
    }

    /// # Safety
    /// As for [`set`].
    pub unsafe fn set_constants(
        &mut self,
        stage: Stage,
        first: u32,
        count: u32,
        from: *const Option<ID3D11Buffer>,
    ) {
        // SAFETY: the caller guarantees it.
        unsafe { self.set_constant_ranges(stage, first, count, from, |_| ALL_CONSTANTS) };
    }

    /// The same, with what the stage gets of each of them. Changes nothing if one of the ranges or slots is not allowed.
    ///
    /// # Safety
    /// As for [`set`].
    pub unsafe fn set_constant_ranges(
        &mut self,
        stage: Stage,
        first: u32,
        count: u32,
        from: *const Option<ID3D11Buffer>,
        range: impl Fn(usize) -> ConstantRange,
    ) {
        let is_allowed = |[start, length]: ConstantRange| {
            start.is_multiple_of(CONSTANT_STEP)
                && length.is_multiple_of(CONSTANT_STEP)
                && length <= D3D11_REQ_CONSTANT_BUFFER_ELEMENT_COUNT
        };
        // Without a buffer, nobody has to say something that makes sense.
        let is_empty = |index: usize| {
            // SAFETY: the caller guarantees it.
            from.is_null() || unsafe { (*from.add(index)).is_none() }
        };
        if first as usize + count as usize > CONSTANT_SLOTS
            || !(0..count as usize).all(|index| is_empty(index) || is_allowed(range(index)))
        {
            return;
        }
        let bound = &mut self.bound.stages[stage as usize].constants;
        let objects = &mut self.stages[stage as usize];
        let (slots, ranges) = (&mut objects.constants, &mut objects.ranges);
        // SAFETY: the caller guarantees it, and the slot keeps the buffer alive.
        unsafe {
            set(slots, first, count, from, |slot, object| {
                if object.is_null() {
                    bound[slot] = Constants::default();
                    return;
                }
                let [start, length] = range(slot - first as usize);
                ranges[slot] = [start, length];
                let size = buffer(object).map_or(0, |buffer| buffer.buffer.size);
                let bytes = length * 16;
                bound[slot] = if start == 0 && bytes >= size {
                    Constants {
                        data: data(object),
                        ..Constants::default()
                    }
                } else if length == 0 {
                    Constants::default()
                } else {
                    Constants {
                        data: data(object),
                        size: bytes,
                        // Past the end of any buffer, if it does not fit.
                        offset: start.saturating_mul(16),
                    }
                };
            });
        }
    }

    /// # Safety
    /// As for [`set`].
    pub unsafe fn set_views(
        &mut self,
        stage: Stage,
        first: u32,
        count: u32,
        from: *const Option<ID3D11ShaderResourceView>,
    ) {
        let slots = &mut self.stages[stage as usize].views;
        // SAFETY: the caller guarantees it.
        unsafe { set(slots, first, count, from, |_, _| {}) };
        // D3D11 leaves a slot empty if something still writes to what it would show.
        let written: Vec<_> = if stage == Stage::Compute {
            parts(&self.unordered).collect()
        } else {
            let depth = std::slice::from_ref(&self.depth);
            parts(&self.targets).chain(parts(depth)).collect()
        };
        let changed = first as usize..(first as usize).saturating_add(count as usize);
        self.empty_views(stage, changed, &written);
    }

    /// Empties those slots that show something of `written`, and writes down the rest.
    fn empty_views(&mut self, stage: Stage, slots: std::ops::Range<usize>, written: &[Part]) {
        let views = &mut self.stages[stage as usize].views;
        for slot in slots.start..slots.end.min(views.len()) {
            let object = address(views[slot].as_ref());
            // SAFETY: the reference keeps the view alive.
            let shown = unsafe { part(object) };
            if let Some(shown) = shown
                && written.iter().any(|written| written.overlaps(&shown))
            {
                views[slot] = None;
            }
            let bound = &mut self.bound.stages[stage as usize].views;
            let more = &mut self.own.more_views[stage as usize];
            *match slot.checked_sub(RESOURCE_SLOTS) {
                Some(slot) => &mut more[slot],
                None => &mut bound[slot],
            } = address(views[slot].as_ref());
        }
    }

    /// Empties the slots of all stages that show something of `written`.
    fn empty_all_views(&mut self, written: &[Part]) {
        if written.is_empty() {
            return;
        }
        for stage in Stage::ALL {
            let mut views = self.stages[stage as usize].views.iter();
            if views.any(Option::is_some) {
                self.empty_views(stage, 0..ALL_RESOURCES, written);
            }
        }
    }

    /// # Safety
    /// As for [`set`].
    pub unsafe fn set_samplers(
        &mut self,
        stage: Stage,
        first: u32,
        count: u32,
        from: *const Option<ID3D11SamplerState>,
    ) {
        let samplers = &mut self.own.samplers[stage as usize];
        let slots = &mut self.stages[stage as usize].samplers;
        // SAFETY: the caller guarantees it, and the slot keeps the sampler alive.
        unsafe {
            set(slots, first, count, from, |slot, object| {
                samplers[slot] = find::<SamplerObject>(object).and_then(|sampler| sampler.sampler);
            });
        }
    }

    /// # Safety
    /// As for [`set`].
    pub unsafe fn set_unordered(
        &mut self,
        first: u32,
        count: u32,
        from: *const Option<ID3D11UnorderedAccessView>,
    ) {
        let (bound, more) = (&mut self.bound.unordered, &mut self.own.more_unordered);
        // SAFETY: the caller guarantees it.
        unsafe {
            set(&mut self.unordered, first, count, from, |slot, view| {
                *match slot.checked_sub(UNORDERED_SLOTS) {
                    Some(slot) => &mut more[slot],
                    None => &mut bound[slot],
                } = view;
            });
        }
        let written: Vec<_> = parts(&self.unordered).collect();
        self.empty_all_views(&written);
    }

    pub fn set_layout(&mut self, layout: Option<ID3D11InputLayout>) {
        // SAFETY: the reference keeps it alive.
        self.own.layout = unsafe { find::<InputLayoutObject>(address(layout.as_ref())) }
            .and_then(|layout| layout.layout);
        self.layout = layout;
    }

    /// # Safety
    /// Each pointer is null, or there are `count` of them.
    pub unsafe fn set_streams(
        &mut self,
        first: u32,
        count: u32,
        buffers: *const Option<ID3D11Buffer>,
        strides: *const u32,
        offsets: *const u32,
    ) {
        for index in 0..count as usize {
            let Some(slot) = self.streams.get_mut(first as usize + index) else {
                return;
            };
            // SAFETY: the caller guarantees it.
            unsafe {
                let number = |from: *const u32| {
                    if from.is_null() { 0 } else { *from.add(index) }
                };
                let buffer = if buffers.is_null() {
                    None
                } else {
                    (*buffers.add(index)).clone()
                };
                *slot = (buffer, number(strides), number(offsets));
            }
            if let Some(bound) = self.bound.streams.get_mut(first as usize + index) {
                let (buffer, stride, offset) = slot;
                *bound = Stream {
                    data: data(address(buffer.as_ref())),
                    stride: *stride,
                    offset: *offset,
                };
            }
        }
    }

    pub fn set_indices(&mut self, buffer: Option<ID3D11Buffer>, format: DXGI_FORMAT, offset: u32) {
        self.bound.index_buffer = address(buffer.as_ref());
        self.bound.wide_indices = format == DXGI_FORMAT_R32_UINT;
        self.own.index_offset = offset;
        self.indices = (buffer, format, offset);
    }

    pub const fn set_topology(&mut self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        self.bound.topology = topology.0 as u32;
    }

    /// # Safety
    /// As for [`set`].
    pub unsafe fn set_targets(
        &mut self,
        count: u32,
        from: *const Option<ID3D11RenderTargetView>,
        depth: Option<ID3D11DepthStencilView>,
    ) {
        self.targets = [const { None }; _];
        // SAFETY: the caller guarantees it.
        unsafe { set(&mut self.targets, 0, count, from, |_, _| {}) };
        self.depth = depth;
        self.bound.depth = address(self.depth.as_ref());
        for (bound, target) in self.bound.targets.iter_mut().zip(&self.targets) {
            *bound = address(target.as_ref());
        }
        let last = self.targets.iter().rposition(Option::is_some);
        self.bound.target_count = last.map_or(0, |last| last + 1);

        let depth = std::slice::from_ref(&self.depth);
        let written: Vec<_> = parts(&self.targets).chain(parts(depth)).collect();
        self.empty_all_views(&written);
    }

    pub fn set_blend(
        &mut self,
        state: Option<ID3D11BlendState>,
        default: own::BlendState,
        factor: Option<[f32; 4]>,
        sample_mask: u32,
    ) {
        // SAFETY: the reference keeps it alive.
        let object = unsafe { find::<BlendObject>(address(state.as_ref())) };
        self.own.blend = object.map_or(default, |object| object.state);
        self.own.blend_factor = factor.unwrap_or([1.0; 4]);
        self.sample_mask = sample_mask;
        self.blend = state;
    }

    pub fn set_depth_state(&mut self, state: Option<ID3D11DepthStencilState>, reference: u32) {
        // SAFETY: as above.
        let object = unsafe { find::<DepthStateObject>(address(state.as_ref())) };
        self.own.depth = object.map_or(own::DEPTH, DepthStateObject::words);
        self.own.stencil_reference = reference;
        self.depth_state = state;
    }

    pub fn set_rasterizer(&mut self, state: Option<ID3D11RasterizerState>) {
        // SAFETY: as above.
        let object = unsafe { find::<RasterizerObject>(address(state.as_ref())) };
        self.own.rasterizer = object.map_or(own::RASTERIZER, RasterizerObject::words);
        self.rasterizer = state;
    }

    pub fn set_viewports(&mut self, viewports: &[D3D11_VIEWPORT]) {
        let viewports = &viewports[..viewports.len().min(ALL_VIEWPORTS)];
        self.viewports = viewports.to_vec();
        self.bound.viewports = [[0.0; 6]; TARGETS];
        for (bound, viewport) in self.bound.viewports.iter_mut().zip(viewports) {
            *bound = [
                viewport.TopLeftX,
                viewport.TopLeftY,
                viewport.Width,
                viewport.Height,
                viewport.MinDepth,
                viewport.MaxDepth,
            ];
        }
        self.bound.viewport_count = viewports.len().min(TARGETS);
    }

    pub fn set_scissors(&mut self, scissors: &[RECT]) {
        let scissors = &scissors[..scissors.len().min(ALL_VIEWPORTS)];
        self.scissors = scissors.to_vec();
        let first = scissors.first().copied().unwrap_or_default();
        self.bound.scissor = [first.left, first.top, first.right, first.bottom];
    }

    /// Binds the targets, viewports and scissor rectangle that the engine's queue has set, for code that draws in the middle
    /// of it. The engine binds the rest anew for each of its draws, and nobody can count on that.
    ///
    /// # Safety
    /// The targets are null or objects that are alive.
    pub unsafe fn follow(&mut self, engine: &Bound) {
        // SAFETY: the caller guarantees the objects.
        unsafe {
            let targets = engine.targets.map(|target| object(target));
            let count = engine.target_count.min(TARGETS) as u32;
            self.set_targets(count, targets.as_ptr(), object(engine.depth));
        }
        self.follow_views(engine);
    }

    /// The same for the viewports and the scissor rectangle.
    pub fn follow_views(&mut self, engine: &Bound) {
        let viewports = &engine.viewports[..engine.viewport_count.min(TARGETS)];
        let viewports = viewports.iter().map(|viewport| D3D11_VIEWPORT {
            TopLeftX: viewport[0],
            TopLeftY: viewport[1],
            Width: viewport[2],
            Height: viewport[3],
            MinDepth: viewport[4],
            MaxDepth: viewport[5],
        });
        self.set_viewports(&viewports.collect::<Vec<_>>());
        let [left, top, right, bottom] = engine.scissor;
        self.set_scissors(&[RECT {
            left,
            top,
            right,
            bottom,
        }]);
    }

    /// Why a draw with this state is left out. `None` if nothing is in the way, or if D3D11 would draw nothing either.
    pub fn problem(&self) -> Option<&'static str> {
        if self.bound.target_count > TARGETS {
            return Some("more targets than the engine has");
        }
        if self.streams[STREAMS..]
            .iter()
            .any(|(buffer, ..)| buffer.is_some())
        {
            return Some("more vertex streams than the engine has");
        }
        None
    }

    /// Whether any sample can be drawn. There is only one per pixel.
    pub const fn draws(&self) -> bool {
        self.sample_mask & 1 != 0
    }
}

/// The object at an address, which the result keeps alive.
///
/// # Safety
/// The address is null or that of such an object.
unsafe fn object<I: Interface>(address: Address) -> Option<I> {
    let object = std::ptr::with_exposed_provenance_mut(address.0 as usize);
    // SAFETY: the caller guarantees it.
    unsafe { I::from_raw_borrowed(&object) }.cloned()
}

const fn data(buffer: Address) -> Data {
    if buffer.is_null() {
        Data::Nothing
    } else {
        Data::Buffer(buffer)
    }
}

/// The words of `D3D11_RASTERIZER_DESC`.
impl RasterizerObject {
    fn words(&self) -> Rasterizer {
        let d = &self.description;
        [
            d.FillMode.0 as u32,
            d.CullMode.0 as u32,
            u32::from(d.FrontCounterClockwise.as_bool()),
            d.DepthBias as u32,
            d.DepthBiasClamp.to_bits(),
            d.SlopeScaledDepthBias.to_bits(),
            u32::from(d.DepthClipEnable.as_bool()),
            u32::from(d.ScissorEnable.as_bool()),
            u32::from(d.MultisampleEnable.as_bool()),
            u32::from(d.AntialiasedLineEnable.as_bool()),
        ]
    }
}

impl DepthStateObject {
    fn words(&self) -> ffxivk_cmd_ir::description::DepthStencil {
        let d = &self.description;
        let face = |face: &D3D11_DEPTH_STENCILOP_DESC| {
            [
                face.StencilFailOp.0 as u32,
                face.StencilDepthFailOp.0 as u32,
                face.StencilPassOp.0 as u32,
                face.StencilFunc.0 as u32,
            ]
        };
        let (front, back) = (face(&d.FrontFace), face(&d.BackFace));
        [
            u32::from(d.DepthEnable.as_bool()),
            d.DepthWriteMask.0 as u32,
            d.DepthFunc.0 as u32,
            u32::from(d.StencilEnable.as_bool()),
            u32::from(d.StencilReadMask) | u32::from(d.StencilWriteMask) << 8,
            front[0],
            front[1],
            front[2],
            front[3],
            back[0],
            back[1],
            back[2],
            back[3],
        ]
    }
}
