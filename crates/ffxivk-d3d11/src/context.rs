//! `ID3D11DeviceContext1`, the immediate one and [deferred](crate::deferred) ones.
//!
//! The engine draws through its queue, which does not come here; see [`crate::engine`]. What does come here are its uploads
//! and queries, what it sets to a default state around the queue, and what plugins and callbacks draw.

use crate::{
    deferred::{Command, Deferred, Shared},
    device,
    immediate::Immediate,
    live::{State, Wait, live},
    log,
    objects::{Body, FromRaw, Ours, ResourceViewObject, address, body, buffer, find, query},
};
use ffxivk_backend::builder::Clear;
use ffxivk_cmd_ir::{
    Address,
    context::{CopyPart, Draw, Groups, Renderer},
    shape::{self, Region, Shape},
    state::Stage,
};
use std::{ffi::c_void, sync::atomic::AtomicUsize};
use windows::{
    Win32::{
        Foundation::{E_INVALIDARG, RECT},
        Graphics::{
            Direct3D::D3D_PRIMITIVE_TOPOLOGY,
            Direct3D11::*,
            Dxgi::{
                Common::DXGI_FORMAT, DXGI_ERROR_INVALID_CALL, DXGI_ERROR_NOT_FOUND,
                DXGI_ERROR_WAS_STILL_DRAWING,
            },
        },
    },
    core::{BOOL, GUID, IUnknown, Interface, OutRef, Ref, Result, implement},
};

#[implement(ID3D11DeviceContext1)]
pub struct ContextObject {
    /// `None` for the immediate context.
    deferred: Option<Deferred>,
}

#[implement(ID3D11CommandList)]
pub struct CommandListObject {
    commands: Vec<Command>,
}

impl Ours for CommandListObject {
    fn vtable() -> &'static AtomicUsize {
        static VTABLE: AtomicUsize = AtomicUsize::new(0);
        &VTABLE
    }
}

impl FromRaw for CommandListObject {
    unsafe fn from_raw<'a>(object: *const c_void) -> &'a Self {
        // SAFETY: the caller guarantees the kind of the object.
        unsafe { &*object.cast::<CommandListObject_Impl>() }
    }
}

impl ContextObject {
    pub const fn immediate() -> Self {
        Self { deferred: None }
    }

    pub fn deferred() -> Self {
        let bound = Immediate::new(live().default_blend);
        Self {
            deferred: Some(Deferred::new(bound)),
        }
    }

    fn clear_unordered(&self, view: Ref<ID3D11UnorderedAccessView>, clear: Clear) {
        let kept = keep(view.as_ref());
        self.run(move |state| {
            let view = kept.address();
            state.on("a clear", |building| building.clear_unordered(view, clear));
        });
    }

    /// Changes what is bound.
    fn change<T>(&self, change: impl FnOnce(&mut Immediate) -> T) -> T {
        match &self.deferred {
            None => change(&mut live().state().immediate),
            Some(deferred) => change(deferred.lock().change()),
        }
    }

    fn look<T>(&self, look: impl FnOnce(&Immediate) -> T) -> T {
        match &self.deferred {
            None => look(&live().state().immediate),
            Some(deferred) => look(&deferred.lock().bound),
        }
    }

    /// Does something now, or when the commands run.
    fn run(&self, work: impl Fn(&mut State) + Send + Sync + 'static) {
        match &self.deferred {
            None => work(&mut live().state()),
            Some(deferred) => deferred.lock().push(work),
        }
    }

    fn draw(&self, draw: Draw, first_instance: u32) {
        let Some(deferred) = &self.deferred else {
            live().state().draw(draw, first_instance);
            return;
        };
        let mut recording = deferred.lock();
        let bound = recording.snapshot();
        recording.push(move |state| state.draw_with(&bound.0, draw, first_instance));
    }

    /// `kept` has the group counts, if they are in a buffer.
    fn dispatch(&self, groups: Groups, kept: Kept) {
        let Some(deferred) = &self.deferred else {
            live().state().dispatch(groups);
            return;
        };
        let mut recording = deferred.lock();
        let bound = recording.snapshot();
        recording.push(move |state| {
            // It has to stay until then.
            let _ = &kept;
            state.dispatch_with(&bound.0, groups);
        });
    }
}

/// Something that a caller gave, for later. It is null where that is allowed.
struct Kept(Shared<Option<IUnknown>>);

fn keep<I: Interface + Into<IUnknown>>(object: Option<&I>) -> Kept {
    Kept(Shared(object.map(|object| object.clone().into())))
}

impl Kept {
    fn address(&self) -> Address {
        address(self.0.0.as_ref())
    }
}

macro_rules! children {
    ($($implementation:ident)*) => {$(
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

children! {
    ContextObject_Impl CommandListObject_Impl
}

impl ID3D11CommandList_Impl for CommandListObject_Impl {
    fn GetContextFlags(&self) -> u32 {
        0
    }
}

/// What nobody needed so far.
macro_rules! missing {
    ($(fn $name:ident($($kind:ty),*);)*) => {$(
        fn $name(&self, $(_: $kind),*) {
            log::once(concat!(stringify!($name), " outside of the queue"));
        }
    )*};
}

/// What every shader stage has.
macro_rules! stages {
    ($($stage:ident: $shader:ident $set_shader:ident $get_shader:ident $set_constants:ident $get_constants:ident
        $set_views:ident $get_views:ident $set_samplers:ident $get_samplers:ident;)*) => {$(
        fn $set_shader(&self, shader: Ref<$shader>, _: *const Option<ID3D11ClassInstance>, _: u32) {
            let shader = shader.as_ref().map(|shader| shader.clone().into());
            self.change(|bound| bound.set_shader(Stage::$stage, shader));
        }

        fn $get_shader(&self, to: OutRef<$shader>, _: OutRef<ID3D11ClassInstance>, instances: *mut u32) {
            let shader = self.look(|bound| bound.stages[Stage::$stage as usize].shader.clone());
            // The caller cannot be told about a null pointer.
            _ = to.write(shader.and_then(|shader| shader.cast().ok()));
            // SAFETY: the caller has to give a pointer that is null or valid.
            unsafe { put(instances, 0) };
        }

        fn $set_constants(&self, first: u32, count: u32, from: *const Option<ID3D11Buffer>) {
            // SAFETY: the caller has to give a pointer that is null, or to that many. The same holds for the others.
            unsafe { self.change(|bound| bound.set_constants(Stage::$stage, first, count, from)) };
        }

        fn $get_constants(&self, first: u32, count: u32, to: *mut Option<ID3D11Buffer>) {
            // SAFETY: as above.
            unsafe {
                self.look(|bound| get(&bound.stages[Stage::$stage as usize].constants, first, count, to));
            }
        }

        fn $set_views(&self, first: u32, count: u32, from: *const Option<ID3D11ShaderResourceView>) {
            // SAFETY: as above.
            unsafe { self.change(|bound| bound.set_views(Stage::$stage, first, count, from)) };
        }

        fn $get_views(&self, first: u32, count: u32, to: *mut Option<ID3D11ShaderResourceView>) {
            // SAFETY: as above.
            unsafe {
                self.look(|bound| get(&bound.stages[Stage::$stage as usize].views, first, count, to));
            }
        }

        fn $set_samplers(&self, first: u32, count: u32, from: *const Option<ID3D11SamplerState>) {
            // SAFETY: as above.
            unsafe { self.change(|bound| bound.set_samplers(Stage::$stage, first, count, from)) };
        }

        fn $get_samplers(&self, first: u32, count: u32, to: *mut Option<ID3D11SamplerState>) {
            // SAFETY: as above.
            unsafe {
                self.look(|bound| get(&bound.stages[Stage::$stage as usize].samplers, first, count, to));
            }
        }
    )*};
}

/// What D3D11.1 added to every shader stage: ranges of constant buffers.
macro_rules! ranges {
    ($($stage:ident: $set:ident $get:ident;)*) => {$(
        fn $set(
            &self,
            first: u32,
            count: u32,
            from: *const Option<ID3D11Buffer>,
            starts: *const u32,
            lengths: *const u32,
        ) {
            if starts.is_null() != lengths.is_null() {
                log::once("a range of constants without a start or without a length");
                return;
            }
            // Without buffers, the slots become empty, and there is nothing to have a range of.
            if starts.is_null() || from.is_null() {
                // SAFETY: the caller has to give a pointer that is null, or to that many. The same holds for the others.
                unsafe { self.change(|bound| bound.set_constants(Stage::$stage, first, count, from)) };
                return;
            }
            // SAFETY: as above.
            let range = |index| unsafe { [*starts.add(index), *lengths.add(index)] };
            // SAFETY: as above.
            unsafe {
                self.change(|bound| {
                    bound.set_constant_ranges(Stage::$stage, first, count, from, range)
                });
            }
        }

        fn $get(
            &self,
            first: u32,
            count: u32,
            to: OutRef<ID3D11Buffer>,
            starts: *mut u32,
            lengths: *mut u32,
        ) {
            // SAFETY: it is a pointer with another name, here to the first of several.
            let to: *mut Option<ID3D11Buffer> = unsafe { std::mem::transmute(to) };
            self.look(|bound| {
                let stage = &bound.stages[Stage::$stage as usize];
                for index in 0..count as usize {
                    let slot = first as usize + index;
                    // Nothing is of no size.
                    let is_bound = stage.constants.get(slot).is_some_and(Option::is_some);
                    let [start, length] = if is_bound { stage.ranges[slot] } else { [0; 2] };
                    // SAFETY: the caller has to give pointers that are null, or to that many.
                    unsafe {
                        if !starts.is_null() {
                            starts.add(index).write(start);
                        }
                        if !lengths.is_null() {
                            lengths.add(index).write(length);
                        }
                    }
                }
                // SAFETY: as above.
                unsafe { get(&stage.constants, first, count, to) };
            });
        }
    )*};
}

/// Hands out what is in `count` slots from `first` on. There is nothing in those that do not exist.
///
/// # Safety
/// `to` is null, or there is room for `count`.
unsafe fn get<T: Clone>(slots: &[Option<T>], first: u32, count: u32, to: *mut Option<T>) {
    if to.is_null() {
        return;
    }
    for index in 0..count as usize {
        let object = slots.get(first as usize + index).cloned().flatten();
        // SAFETY: the caller guarantees it.
        unsafe { to.add(index).write(object) };
    }
}

/// # Safety
/// `to` is null or valid.
unsafe fn put<T>(to: *mut T, value: T) {
    if !to.is_null() {
        // SAFETY: the caller guarantees it.
        unsafe { to.write(value) };
    }
}

/// # Safety
/// `from` is null, or there are that many.
unsafe fn list<'a, T>(from: *const T, count: u32) -> &'a [T] {
    if from.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the caller guarantees it.
    unsafe { std::slice::from_raw_parts(from, count as usize) }
}

/// Fills a list as far as there is something for it, or only says how long it would be.
///
/// # Safety
/// `count` is null or valid. `to` is null, or there is room for that many.
unsafe fn get_list<T: Copy + Default>(from: &[T], count: *mut u32, to: *mut T) {
    // SAFETY: the caller guarantees it.
    unsafe {
        let Some(count) = count.as_mut() else { return };
        if !to.is_null() {
            for index in 0..*count as usize {
                to.add(index)
                    .write(from.get(index).copied().unwrap_or_default());
            }
        }
        *count = from.len() as u32;
    }
}

fn region(region: &D3D11_BOX) -> Region {
    [
        region.left,
        region.top,
        region.front,
        region.right,
        region.bottom,
        region.back,
    ]
}

impl ID3D11DeviceContext_Impl for ContextObject_Impl {
    fn Map(
        &self,
        resource: Ref<ID3D11Resource>,
        part: u32,
        how: D3D11_MAP,
        flags: u32,
        to: *mut D3D11_MAPPED_SUBRESOURCE,
    ) -> Result<()> {
        let object = address(resource.as_ref());
        let wait = if flags & D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32 != 0 {
            Wait::Never
        } else {
            Wait::Forever
        };
        // SAFETY: the caller has to give a resource that is alive.
        let mapped = unsafe {
            if let Some(deferred) = &self.deferred {
                let is_new = how == D3D11_MAP_WRITE_DISCARD;
                let buffer = buffer(object)
                    .filter(|buffer| buffer.description.Usage == D3D11_USAGE_DYNAMIC)
                    .filter(|_| is_new || how == D3D11_MAP_WRITE_NO_OVERWRITE);
                let mapped = buffer.and_then(|buffer| {
                    let size = buffer.buffer.size;
                    let data = deferred.lock().map(buffer, is_new)?;
                    Some(D3D11_MAPPED_SUBRESOURCE {
                        pData: data,
                        RowPitch: size,
                        DepthPitch: size,
                    })
                });
                mapped.ok_or_else(|| "a deferred context cannot".into())
            } else if let Some(buffer) = buffer(object) {
                let mut state = live().state();
                live().check()?;
                let is_dynamic = buffer.description.Usage == D3D11_USAGE_DYNAMIC;
                let slice = match how {
                    D3D11_MAP_WRITE_DISCARD if is_dynamic => {
                        state.before_change(object);
                        live().check()?;
                        buffer.buffer.renew(&mut state.turn)
                    }
                    D3D11_MAP_WRITE_NO_OVERWRITE if is_dynamic => {
                        Ok(buffer.buffer.slice(&state.turn))
                    }
                    D3D11_MAP_READ | D3D11_MAP_WRITE | D3D11_MAP_READ_WRITE
                        if buffer.buffer.is_staging =>
                    {
                        let frame = *buffer.buffer.used.get(&state.turn);
                        if !state.wait(frame, wait)? {
                            return Err(DXGI_ERROR_WAS_STILL_DRAWING.into());
                        }
                        Ok(buffer.buffer.slice(&state.turn))
                    }
                    _ => Err("a buffer that the CPU cannot use like this".into()),
                };
                slice.map(|slice| D3D11_MAPPED_SUBRESOURCE {
                    pData: slice.mapped.cast(),
                    RowPitch: buffer.buffer.size,
                    DepthPitch: buffer.buffer.size,
                })
            } else {
                match body(object) {
                    Some((Body::Staging(staging), _))
                        if matches!(
                            how,
                            D3D11_MAP_READ | D3D11_MAP_WRITE | D3D11_MAP_READ_WRITE
                        ) =>
                    {
                        let place = staging.parts.get(part as usize).ok_or(E_INVALIDARG)?;
                        let mut state = live().state();
                        let frame = *staging.used.get(&state.turn);
                        if !state.wait(frame, wait)? {
                            return Err(DXGI_ERROR_WAS_STILL_DRAWING.into());
                        }
                        staging.pack(&mut state.turn);
                        Ok(D3D11_MAPPED_SUBRESOURCE {
                            pData: staging.slice.after(place.offset).mapped.cast(),
                            RowPitch: place.row_pitch,
                            DepthPitch: place.depth_pitch,
                        })
                    }
                    Some((Body::Image(texture), mapped))
                        if mapped.is_dynamic
                            && how == D3D11_MAP_WRITE_DISCARD
                            && part < texture.shape.parts() =>
                    {
                        let [row, rows, slices] = texture.shape.extent(part, None);
                        let mut data = vec![0; row * rows * slices];
                        let pointer = data.as_mut_ptr();
                        let mut mapped = mapped.parts();
                        if mapped.iter().any(|(mapped, _)| *mapped == part) {
                            return Err(E_INVALIDARG.into());
                        }
                        mapped.push((part, data));
                        Ok(D3D11_MAPPED_SUBRESOURCE {
                            pData: pointer.cast(),
                            RowPitch: row as u32,
                            DepthPitch: (row * rows) as u32,
                        })
                    }
                    _ => Err("not one that the CPU can use".into()),
                }
            }
        };
        match mapped {
            Ok(mapped) => {
                if !to.is_null() {
                    // SAFETY: the caller has to give a pointer that is valid.
                    unsafe { to.write(mapped) };
                }
                Ok(())
            }
            Err(error) => {
                log::once(format_args!("Map in the way {}: {error}", how.0));
                Err(E_INVALIDARG.into())
            }
        }
    }

    fn Unmap(&self, resource: Ref<ID3D11Resource>, part: u32) {
        if self.deferred.is_some() {
            return;
        }
        // SAFETY: the caller has to give a resource that is alive.
        let Some((Body::Image(texture), mapped)) = (unsafe { body(address(resource.as_ref())) })
        else {
            return;
        };
        let mut mapped = mapped.parts();
        let Some(at) = mapped.iter().position(|(mapped, _)| *mapped == part) else {
            return;
        };
        let (_, data) = mapped.swap_remove(at);
        drop(mapped);
        let [row, rows, _] = texture.shape.extent(part, None);
        let pitches = [row as u32, (row * rows) as u32];
        live().state().on("an upload", |building| {
            // SAFETY: the data has the size of the part, without padding.
            unsafe { building.update_texture(texture, part, None, data.as_ptr(), pitches) }
        });
    }

    fn UpdateSubresource(
        &self,
        resource: Ref<ID3D11Resource>,
        part: u32,
        to: *const D3D11_BOX,
        data: *const c_void,
        row_pitch: u32,
        depth_pitch: u32,
    ) {
        let object = address(resource.as_ref());
        // SAFETY: the caller has to give a resource that is alive, and data for the region.
        unsafe {
            let region = to.as_ref().map(region);
            if data.is_null() || region.as_ref().is_some_and(shape::is_empty) {
                return;
            }
            let shape = match (buffer(object), body(object)) {
                (Some(buffer), _) => Shape::Buffer {
                    bytes: buffer.buffer.size,
                },
                (None, Some((Body::Image(texture), _))) => texture.shape,
                _ => {
                    log::once("UpdateSubresource of something else");
                    return;
                }
            };
            if !shape.has(part, region) {
                log::once("an upload is left out: it goes past the end");
                return;
            }
            if let Some(buffer) = buffer(object) {
                let buffer = &buffer.buffer;
                let [start, end] = region.map_or([0, buffer.size], |region| [region[0], region[3]]);
                let data = std::slice::from_raw_parts(data.cast(), (end - start) as usize);
                if let Some(deferred) = &self.deferred {
                    let (buffer, data) = (buffer.clone(), data.to_vec());
                    deferred.lock().push(move |state| {
                        state.on("an upload", |building| {
                            building.update_buffer(&buffer, start, &data)
                        });
                    });
                } else {
                    live().state().on("an upload", |building| {
                        building.update_buffer(buffer, start, data)
                    });
                }
            } else if let Some((Body::Image(texture), _)) = body(object) {
                let pitches = [row_pitch, depth_pitch];
                if let Some(deferred) = &self.deferred {
                    let size = texture
                        .shape
                        .data_size(part, region, row_pitch, depth_pitch);
                    let data = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
                    let texture = texture.clone();
                    deferred.lock().push(move |state| {
                        state.on("an upload", |building| {
                            let data = data.as_ptr();
                            building.update_texture(&texture, part, region, data, pitches)
                        });
                    });
                } else {
                    live().state().on("an upload", |building| {
                        building.update_texture(texture, part, region, data.cast(), pitches)
                    });
                }
            }
        }
    }

    fn CopySubresourceRegion(
        &self,
        to: Ref<ID3D11Resource>,
        to_part: u32,
        x: u32,
        y: u32,
        z: u32,
        from: Ref<ID3D11Resource>,
        from_part: u32,
        region: *const D3D11_BOX,
    ) {
        // SAFETY: the caller has to give a pointer that is null or valid.
        let region = unsafe { region.as_ref() };
        if region.is_some_and(|it| shape::is_empty(&self::region(it))) {
            return;
        }
        if z != 0 || region.is_some_and(|region| (region.front, region.back) != (0, 1)) {
            log::once("a copy of slices outside of the queue");
            return;
        }
        let kept = (keep(to.as_ref()), keep(from.as_ref()));
        let copy = CopyPart {
            destination: kept.0.address(),
            destination_part: to_part,
            at: [x as i32, y as i32],
            source: kept.1.address(),
            source_part: from_part,
            region: region.map(|region| {
                [region.left, region.top, region.right, region.bottom].map(|edge| edge as i32)
            }),
        };
        self.run(move |state| {
            // They have to stay until then.
            let _ = &kept;
            state.on("a copy", |building| building.copy_part(copy));
        });
    }

    fn CopyResource(&self, to: Ref<ID3D11Resource>, from: Ref<ID3D11Resource>) {
        let kept = (keep(to.as_ref()), keep(from.as_ref()));
        self.run(move |state| {
            let (to, from) = (kept.0.address(), kept.1.address());
            state.on("a copy", |building| building.copy_all(to, from));
        });
    }

    fn ClearRenderTargetView(&self, view: Ref<ID3D11RenderTargetView>, color: *const f32) {
        // SAFETY: the caller has to give a pointer that is null, or to four numbers.
        let Some(color) = (unsafe { color.cast::<[f32; 4]>().as_ref() }).copied() else {
            return;
        };
        let kept = keep(view.as_ref());
        self.run(move |state| {
            let view = kept.address();
            state.on("a clear", |building| building.clear_color(view, color));
        });
    }

    fn ClearUnorderedAccessViewUint(&self, view: Ref<ID3D11UnorderedAccessView>, bits: *const u32) {
        // SAFETY: as above.
        if let Some(bits) = unsafe { bits.cast::<[u32; 4]>().as_ref() } {
            self.clear_unordered(view, Clear::Bits(*bits));
        }
    }

    fn ClearUnorderedAccessViewFloat(
        &self,
        view: Ref<ID3D11UnorderedAccessView>,
        color: *const f32,
    ) {
        // SAFETY: as above.
        if let Some(color) = unsafe { color.cast::<[f32; 4]>().as_ref() } {
            self.clear_unordered(view, Clear::Floats(*color));
        }
    }

    fn ClearDepthStencilView(
        &self,
        view: Ref<ID3D11DepthStencilView>,
        flags: u32,
        depth: f32,
        stencil: u8,
    ) {
        let kept = keep(view.as_ref());
        let depth = (flags & D3D11_CLEAR_DEPTH.0 != 0).then_some(depth);
        let stencil = (flags & D3D11_CLEAR_STENCIL.0 != 0).then_some(stencil);
        self.run(move |state| {
            let view = kept.address();
            state.on("a clear", |building| {
                building.clear_depth(view, depth, stencil)
            });
        });
    }

    fn GenerateMips(&self, view: Ref<ID3D11ShaderResourceView>) {
        let kept = keep(view.as_ref());
        self.run(move |state| {
            // SAFETY: this is alive until the end.
            let object = unsafe { find::<ResourceViewObject>(kept.address()) };
            if let Some(view) = object.and_then(|object| object.view.as_ref()) {
                state.on("mip levels", |building| building.make_mips(view));
            }
        });
    }

    fn Begin(&self, object: Ref<ID3D11Asynchronous>) {
        let kept = keep(object.as_ref());
        self.run(move |state| {
            // SAFETY: this is alive until the end.
            if let Some(query) = unsafe { query(kept.address()) } {
                state.begin(query);
            }
        });
    }

    fn End(&self, object: Ref<ID3D11Asynchronous>) {
        let kept = keep(object.as_ref());
        self.run(move |state| {
            // SAFETY: this is alive until the end.
            if let Some(query) = unsafe { query(kept.address()) } {
                state.end(query);
            }
        });
    }

    fn GetData(
        &self,
        object: Ref<ID3D11Asynchronous>,
        to: *mut c_void,
        size: u32,
        flags: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        let query = unsafe { query(address(object.as_ref())) }.ok_or(E_INVALIDARG)?;
        let flushes = flags & D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32 == 0;
        // SAFETY: the caller has to give as much memory as it says.
        unsafe { live().state().result(query, to, size as usize, flushes) }
    }

    fn GetType(&self) -> D3D11_DEVICE_CONTEXT_TYPE {
        if self.deferred.is_some() {
            D3D11_DEVICE_CONTEXT_DEFERRED
        } else {
            D3D11_DEVICE_CONTEXT_IMMEDIATE
        }
    }

    fn GetContextFlags(&self) -> u32 {
        0
    }

    fn FinishCommandList(&self, restores: BOOL, to: OutRef<ID3D11CommandList>) -> Result<()> {
        let deferred = self.deferred.as_ref().ok_or(DXGI_ERROR_INVALID_CALL)?;
        let commands = deferred.lock().finish();
        if !restores.as_bool() {
            self.ClearState();
        }
        if to.is_null() {
            return Ok(());
        }
        to.write(Some(CommandListObject { commands }.keep()))
    }

    fn ExecuteCommandList(&self, list: Ref<ID3D11CommandList>, restores: BOOL) {
        let kept = keep(list.as_ref());
        self.run(move |state| {
            // SAFETY: this is alive until the end.
            let list = unsafe { find::<CommandListObject>(kept.address()) };
            for command in list.iter().flat_map(|list| &list.commands) {
                command(state);
            }
        });
        if !restores.as_bool() {
            self.ClearState();
        }
    }

    fn GetResourceMinLOD(&self, _: Ref<ID3D11Resource>) -> f32 {
        0.0
    }

    missing! {
        fn DrawAuto();
        fn DrawIndexedInstancedIndirect(Ref<ID3D11Buffer>, u32);
        fn DrawInstancedIndirect(Ref<ID3D11Buffer>, u32);
        fn CopyStructureCount(Ref<ID3D11Buffer>, u32, Ref<ID3D11UnorderedAccessView>);
        fn SetResourceMinLOD(Ref<ID3D11Resource>, f32);
        fn ResolveSubresource(Ref<ID3D11Resource>, u32, Ref<ID3D11Resource>, u32, DXGI_FORMAT);
    }

    stages! {
        Vertex: ID3D11VertexShader VSSetShader VSGetShader VSSetConstantBuffers VSGetConstantBuffers
            VSSetShaderResources VSGetShaderResources VSSetSamplers VSGetSamplers;
        Hull: ID3D11HullShader HSSetShader HSGetShader HSSetConstantBuffers HSGetConstantBuffers
            HSSetShaderResources HSGetShaderResources HSSetSamplers HSGetSamplers;
        Domain: ID3D11DomainShader DSSetShader DSGetShader DSSetConstantBuffers DSGetConstantBuffers
            DSSetShaderResources DSGetShaderResources DSSetSamplers DSGetSamplers;
        Geometry: ID3D11GeometryShader GSSetShader GSGetShader GSSetConstantBuffers GSGetConstantBuffers
            GSSetShaderResources GSGetShaderResources GSSetSamplers GSGetSamplers;
        Pixel: ID3D11PixelShader PSSetShader PSGetShader PSSetConstantBuffers PSGetConstantBuffers
            PSSetShaderResources PSGetShaderResources PSSetSamplers PSGetSamplers;
        Compute: ID3D11ComputeShader CSSetShader CSGetShader CSSetConstantBuffers CSGetConstantBuffers
            CSSetShaderResources CSGetShaderResources CSSetSamplers CSGetSamplers;
    }

    fn CSSetUnorderedAccessViews(
        &self,
        first: u32,
        count: u32,
        views: *const Option<ID3D11UnorderedAccessView>,
        _: *const u32,
    ) {
        // SAFETY: the caller has to give a pointer to that many.
        unsafe {
            self.change(|bound| bound.set_unordered(first, count, views));
        }
    }

    fn CSGetUnorderedAccessViews(
        &self,
        first: u32,
        count: u32,
        to: *mut Option<ID3D11UnorderedAccessView>,
    ) {
        // SAFETY: as above.
        unsafe { self.look(|bound| get(&bound.unordered, first, count, to)) };
    }

    fn IASetInputLayout(&self, layout: Ref<ID3D11InputLayout>) {
        self.change(|bound| bound.set_layout(layout.as_ref().cloned()));
    }

    fn IAGetInputLayout(&self, to: OutRef<ID3D11InputLayout>) {
        _ = to.write(self.look(|bound| bound.layout.clone()));
    }

    fn IASetVertexBuffers(
        &self,
        first: u32,
        count: u32,
        buffers: *const Option<ID3D11Buffer>,
        strides: *const u32,
        offsets: *const u32,
    ) {
        // SAFETY: the caller has to give pointers to that many.
        unsafe {
            self.change(|bound| bound.set_streams(first, count, buffers, strides, offsets));
        }
    }

    fn IAGetVertexBuffers(
        &self,
        first: u32,
        count: u32,
        buffers: OutRef<ID3D11Buffer>,
        strides: *mut u32,
        offsets: *mut u32,
    ) {
        // SAFETY: it is a pointer with another name, here to the first of several.
        let buffers: *mut Option<ID3D11Buffer> = unsafe { std::mem::transmute(buffers) };
        let streams = self.look(|bound| bound.streams.clone());
        for index in 0..count as usize {
            // There is nothing in slots that do not exist.
            let stream = streams.get(first as usize + index).cloned();
            let (buffer, stride, offset) = stream.unwrap_or_default();
            // SAFETY: the caller has to give pointers that are null, or to that many.
            unsafe {
                if !buffers.is_null() {
                    buffers.add(index).write(buffer);
                }
                if !strides.is_null() {
                    strides.add(index).write(stride);
                }
                if !offsets.is_null() {
                    offsets.add(index).write(offset);
                }
            }
        }
    }

    fn IASetIndexBuffer(&self, buffer: Ref<ID3D11Buffer>, format: DXGI_FORMAT, offset: u32) {
        self.change(|bound| bound.set_indices(buffer.as_ref().cloned(), format, offset));
    }

    fn IAGetIndexBuffer(
        &self,
        to: OutRef<ID3D11Buffer>,
        format: *mut DXGI_FORMAT,
        offset: *mut u32,
    ) {
        let (buffer, its_format, its_offset) = self.look(|bound| bound.indices.clone());
        _ = to.write(buffer);
        // SAFETY: the caller has to give pointers that are null or valid.
        unsafe {
            put(format, its_format);
            put(offset, its_offset);
        }
    }

    fn IASetPrimitiveTopology(&self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        self.change(|bound| bound.set_topology(topology));
    }

    fn IAGetPrimitiveTopology(&self, to: *mut D3D_PRIMITIVE_TOPOLOGY) {
        let topology = self.look(|bound| bound.bound.topology);
        // SAFETY: as above.
        unsafe { put(to, D3D_PRIMITIVE_TOPOLOGY(topology as i32)) };
    }

    // Else the vtable has a function that only jumps to this one, which looks like a hook to some.
    #[inline(always)]
    fn OMSetRenderTargets(
        &self,
        count: u32,
        targets: *const Option<ID3D11RenderTargetView>,
        depth: Ref<ID3D11DepthStencilView>,
    ) {
        // SAFETY: the caller has to give a pointer that is null, or to that many.
        unsafe {
            self.change(|bound| bound.set_targets(count, targets, depth.as_ref().cloned()));
        }
    }

    fn OMSetRenderTargetsAndUnorderedAccessViews(
        &self,
        count: u32,
        targets: *const Option<ID3D11RenderTargetView>,
        depth: Ref<ID3D11DepthStencilView>,
        _: u32,
        unordered_count: u32,
        _: *const Option<ID3D11UnorderedAccessView>,
        _: *const u32,
    ) {
        if unordered_count != 0 && unordered_count != D3D11_KEEP_UNORDERED_ACCESS_VIEWS {
            log::once("views for pixel shaders to write to");
        }
        if count != D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL {
            self.OMSetRenderTargets(count, targets, depth);
        }
    }

    fn OMGetRenderTargets(
        &self,
        count: u32,
        to: *mut Option<ID3D11RenderTargetView>,
        depth: OutRef<ID3D11DepthStencilView>,
    ) {
        // SAFETY: the caller has to give a pointer to that many.
        unsafe { self.look(|bound| get(&bound.targets, 0, count, to)) };
        _ = depth.write(self.look(|bound| bound.depth.clone()));
    }

    fn OMGetRenderTargetsAndUnorderedAccessViews(
        &self,
        count: u32,
        to: *mut Option<ID3D11RenderTargetView>,
        depth: OutRef<ID3D11DepthStencilView>,
        _: u32,
        unordered_count: u32,
        unordered: *mut Option<ID3D11UnorderedAccessView>,
    ) {
        self.OMGetRenderTargets(count, to, depth);
        // SAFETY: as above. Nothing is ever bound there.
        unsafe { get(&[], 0, unordered_count, unordered) };
    }

    fn OMSetBlendState(&self, state: Ref<ID3D11BlendState>, factor: *const f32, mask: u32) {
        // SAFETY: the caller has to give a pointer that is null, or to four numbers.
        let factor = unsafe { factor.cast::<[f32; 4]>().as_ref() }.copied();
        let (state, default) = (state.as_ref().cloned(), live().default_blend);
        self.change(|bound| bound.set_blend(state, default, factor, mask));
    }

    fn OMGetBlendState(&self, to: OutRef<ID3D11BlendState>, factor: *mut f32, mask: *mut u32) {
        let (state, constants, samples) = self.look(|bound| {
            (
                bound.blend.clone(),
                bound.own.blend_factor,
                bound.sample_mask,
            )
        });
        _ = to.write(state);
        // SAFETY: the caller has to give pointers that are null or valid. The factor has four parts.
        unsafe {
            put(factor.cast(), constants);
            put(mask, samples);
        }
    }

    fn OMSetDepthStencilState(&self, state: Ref<ID3D11DepthStencilState>, reference: u32) {
        self.change(|bound| bound.set_depth_state(state.as_ref().cloned(), reference));
    }

    fn OMGetDepthStencilState(&self, to: OutRef<ID3D11DepthStencilState>, reference: *mut u32) {
        let (state, its_reference) =
            self.look(|bound| (bound.depth_state.clone(), bound.own.stencil_reference));
        _ = to.write(state);
        // SAFETY: as above.
        unsafe { put(reference, its_reference) };
    }

    fn SOSetTargets(&self, _: u32, _: *const Option<ID3D11Buffer>, _: *const u32) {}

    fn SOGetTargets(&self, count: u32, to: *mut Option<ID3D11Buffer>) {
        // SAFETY: the caller has to give a pointer to that many.
        unsafe { get(&[], 0, count, to) };
    }

    fn RSSetState(&self, state: Ref<ID3D11RasterizerState>) {
        self.change(|bound| bound.set_rasterizer(state.as_ref().cloned()));
    }

    fn RSGetState(&self, to: OutRef<ID3D11RasterizerState>) {
        _ = to.write(self.look(|bound| bound.rasterizer.clone()));
    }

    fn RSSetViewports(&self, count: u32, from: *const D3D11_VIEWPORT) {
        // SAFETY: the caller has to give a pointer to that many.
        let viewports = unsafe { list(from, count) };
        self.change(|bound| bound.set_viewports(viewports));
    }

    fn RSGetViewports(&self, count: *mut u32, to: *mut D3D11_VIEWPORT) {
        // SAFETY: the caller has to give a count that is valid, and a pointer that is null, or to that many.
        unsafe { self.look(|bound| get_list(&bound.viewports, count, to)) };
    }

    fn RSSetScissorRects(&self, count: u32, from: *const RECT) {
        // SAFETY: the caller has to give a pointer to that many.
        let scissors = unsafe { list(from, count) };
        self.change(|bound| bound.set_scissors(scissors));
    }

    fn RSGetScissorRects(&self, count: *mut u32, to: *mut RECT) {
        // SAFETY: the caller has to give a count that is valid, and a pointer that is null, or to that many.
        unsafe { self.look(|bound| get_list(&bound.scissors, count, to)) };
    }

    fn SetPredication(&self, predicate: Ref<ID3D11Predicate>, _: BOOL) {
        if predicate.as_ref().is_some() {
            log::once("draws that depend on a query");
        }
    }

    fn GetPredication(&self, to: OutRef<ID3D11Predicate>, value: *mut BOOL) {
        _ = to.write(None);
        // SAFETY: the caller has to give a pointer that is null or valid.
        unsafe { put(value, false.into()) };
    }

    fn ClearState(&self) {
        self.change(|bound| *bound = Immediate::new(live().default_blend));
    }

    /// Everything else is submitted with the frame, or when somebody waits for it.
    fn Flush(&self) {
        if self.deferred.is_none() {
            live().state().flush();
        }
    }

    fn Draw(&self, count: u32, first: u32) {
        self.DrawInstanced(count, 1, first, 0);
    }

    fn DrawIndexed(&self, count: u32, first: u32, base_vertex: i32) {
        self.DrawIndexedInstanced(count, 1, first, base_vertex, 0);
    }

    fn DrawInstanced(&self, count: u32, instances: u32, first: u32, first_instance: u32) {
        let draw = Draw {
            indexed: false,
            count,
            instances,
            first,
            base_vertex: 0,
        };
        self.draw(draw, first_instance);
    }

    fn DrawIndexedInstanced(
        &self,
        count: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        first_instance: u32,
    ) {
        let draw = Draw {
            indexed: true,
            count,
            instances,
            first,
            base_vertex,
        };
        self.draw(draw, first_instance);
    }

    fn Dispatch(&self, x: u32, y: u32, z: u32) {
        self.dispatch(Groups::Direct([x, y, z]), keep::<IUnknown>(None));
    }

    fn DispatchIndirect(&self, arguments: Ref<ID3D11Buffer>, offset: u32) {
        let kept = keep(arguments.as_ref());
        let arguments = kept.address();
        self.dispatch(Groups::Indirect { arguments, offset }, kept);
    }
}

impl ID3D11DeviceContext1_Impl for ContextObject_Impl {
    /// The flags only promise something about what is overwritten.
    fn CopySubresourceRegion1(
        &self,
        to: Ref<ID3D11Resource>,
        to_part: u32,
        x: u32,
        y: u32,
        z: u32,
        from: Ref<ID3D11Resource>,
        from_part: u32,
        region: *const D3D11_BOX,
        _: u32,
    ) {
        self.CopySubresourceRegion(to, to_part, x, y, z, from, from_part, region);
    }

    fn UpdateSubresource1(
        &self,
        resource: Ref<ID3D11Resource>,
        part: u32,
        to: *const D3D11_BOX,
        data: *const c_void,
        row_pitch: u32,
        depth_pitch: u32,
        _: u32,
    ) {
        self.UpdateSubresource(resource, part, to, data, row_pitch, depth_pitch);
    }

    /// Nobody may count on the contents after this, so they can stay.
    fn DiscardResource(&self, _: Ref<ID3D11Resource>) {}

    fn DiscardView(&self, _: Ref<ID3D11View>) {}

    fn DiscardView1(&self, _: Ref<ID3D11View>, _: *const RECT, _: u32) {}

    ranges! {
        Vertex: VSSetConstantBuffers1 VSGetConstantBuffers1;
        Hull: HSSetConstantBuffers1 HSGetConstantBuffers1;
        Domain: DSSetConstantBuffers1 DSGetConstantBuffers1;
        Geometry: GSSetConstantBuffers1 GSGetConstantBuffers1;
        Pixel: PSSetConstantBuffers1 PSGetConstantBuffers1;
        Compute: CSSetConstantBuffers1 CSGetConstantBuffers1;
    }

    fn SwapDeviceContextState(
        &self,
        _: Ref<ID3DDeviceContextState>,
        previous: OutRef<ID3DDeviceContextState>,
    ) {
        log::once("SwapDeviceContextState");
        // The caller cannot be told about a null pointer.
        _ = previous.write(None);
    }

    fn ClearView(&self, view: Ref<ID3D11View>, color: *const f32, _: *const RECT, count: u32) {
        let Some(view) = view.as_ref() else { return };
        if count != 0 {
            log::once("a clear of a part of a view");
        } else if let Ok(target) = view.cast::<ID3D11RenderTargetView>() {
            self.ClearRenderTargetView(Some(&target).into(), color);
        } else if let Ok(unordered) = view.cast::<ID3D11UnorderedAccessView>() {
            self.ClearUnorderedAccessViewFloat(Some(&unordered).into(), color);
        } else {
            log::once("a clear of another kind of view");
        }
    }
}
