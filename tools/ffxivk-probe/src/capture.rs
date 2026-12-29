//! Records one whole frame: the command queue, the D3D11 calls that the game makes of it, and the resources they use.
//!
//! The game waits while this happens, for some seconds. Everything goes to one file; see `ffxivk-frame`.

use crate::{
    audit::GetCurrentThreadId,
    memory, methods,
    queue::Snapshot,
    resources::Resources,
    state,
    thunks::{self, Arguments, CAPTURED},
};
use ffxivk_cmd_ir::Address;
use ffxivk_core::{pe, targets};
use ffxivk_frame::{Call, End, Info, Moment, ObjectKind, Record, Stage, Writer, call::Region};
use std::{
    collections::BTreeMap,
    error::Error,
    ffi::c_void,
    fmt::Write as _,
    fs::File,
    io::BufWriter,
    path::Path,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use windows::{
    Win32::Graphics::Direct3D11::{D3D11_MAP, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE},
    core::HRESULT,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Out = Writer<BufWriter<File>>;

const FILE_BUFFER: usize = 1 << 20;

struct Capture {
    writer: Out,
    resources: Resources,
    /// What is mapped right now.
    mapped: Vec<Mapped>,
    calls: u64,
    draws: u64,
    commands: u64,
    /// Methods that are not kept, although they could matter.
    unrecorded: BTreeMap<&'static str, u64>,
    problems: Vec<String>,
    /// The D3D11 objects of the shaders that were set.
    shaders: Vec<(Stage, u64)>,
    started: Instant,
    /// How long the snapshot took.
    preparation: Duration,
}

struct Mapped {
    resource: u64,
    part: u32,
    kind: u32,
    data: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
}

// SAFETY: the D3D11 objects and mapped pointers in it are only used on the thread that runs the queue.
unsafe impl Send for Capture {}

static CAPTURE: Mutex<Option<Capture>> = Mutex::new(None);
/// The JSON report of the last recording.
static REPORT: Mutex<String> = Mutex::new(String::new());
/// The thread that runs the queue while it is recorded, or zero.
static THREAD: AtomicU32 = AtomicU32::new(0);
/// Set while the recorder itself calls D3D11.
static BUSY: AtomicBool = AtomicBool::new(false);
/// Calls that other threads made meanwhile.
static OTHER_THREADS: AtomicU64 = AtomicU64::new(0);
/// The real `Map`.
static MAP: AtomicUsize = AtomicUsize::new(0);

fn buffered_frame(info: &Info) -> Result<u32> {
    let base = std::ptr::with_exposed_provenance(info.module_base as usize);
    // SAFETY: the plugin gives the address of the game's module, which stays.
    let program = unsafe { pe::Snapshot::of_module(base) }?;
    let at = info.module_base + u64::from(targets::BUFFERED_FRAME.find(program.text())?);
    let mut frame = [0; 4];
    if !memory::read(at, &mut frame) {
        return Err("the number of the buffered frame could not be read".into());
    }
    Ok(u32::from_le_bytes(frame))
}

fn capture() -> MutexGuard<'static, Option<Capture>> {
    CAPTURE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Saves the queue and starts to record the calls on the game's context. On failure nothing is intercepted, and
/// [`report`] says why.
///
/// # Safety
/// `d3d_context` is the `ID3D11DeviceContext` that the engine draws with, and this thread is about to run the queue.
pub unsafe fn begin(directory: &Path, info: Info, d3d_context: *mut c_void) -> bool {
    let started = Instant::now();
    let prepare = || -> Result<Capture> {
        let file = File::create_new(directory.join(ffxivk_frame::FILE_NAME))?;
        let mut writer = Writer::new(BufWriter::with_capacity(FILE_BUFFER, file))?;
        writer.write(&Record::Info(info.clone()), &[])?;
        writer.write(&Record::BufferedFrame(buffered_frame(&info)?), &[])?;
        let snapshot = Snapshot::save(
            &mut writer,
            Address(info.device),
            Address(info.immediate_context),
            Address(info.entries),
            info.entry_count,
        )?;
        let commands = snapshot.commands;
        let problems = snapshot
            .problems
            .iter()
            .map(|(what, count)| format!("{count} x could not read {what}"))
            .collect();
        Ok(Capture {
            // SAFETY: the caller guarantees the context.
            resources: unsafe { Resources::new(d3d_context) }?,
            writer,
            mapped: Vec::new(),
            calls: 0,
            draws: 0,
            commands,
            unrecorded: BTreeMap::new(),
            problems,
            shaders: Vec::new(),
            started,
            preparation: started.elapsed(),
        })
    };
    let prepared = match prepare() {
        Ok(prepared) => prepared,
        Err(error) => {
            set_report(failure(&error.to_string()));
            return false;
        }
    };
    *capture() = Some(prepared);
    OTHER_THREADS.store(0, Ordering::Relaxed);
    THREAD.store(GetCurrentThreadId(), Ordering::Release);
    // SAFETY: the caller guarantees the interface, and the game keeps its context.
    let attached = unsafe { thunks::attach(CAPTURED, d3d_context, methods::CONTEXT.len()) };
    if !attached {
        THREAD.store(0, Ordering::Release);
        *capture() = None;
        set_report(failure("the context could not be intercepted"));
        return false;
    }
    // SAFETY: as above. The other thread that uses the context waits for the queue.
    unsafe { state::set_again(d3d_context) };
    true
}

/// Stops recording, saves what the frame wrote, and finishes the file.
pub fn end() {
    let changed = thunks::detach(CAPTURED..CAPTURED + 1);
    THREAD.store(0, Ordering::Release);
    let Some(mut finished) = capture().take() else {
        return;
    };
    if changed != 0 {
        finished
            .problems
            .push("someone else intercepted the context meanwhile".into());
    }
    let report = match finished.finish() {
        Ok(report) => report,
        Err(error) => failure(&error.to_string()),
    };
    set_report(report);
}

pub fn report() -> String {
    REPORT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn set_report(report: String) {
    *REPORT.lock().unwrap_or_else(PoisonError::into_inner) = report;
}

fn failure(error: &str) -> String {
    format!("{{\"failure\": \"{}\"}}", escape(error))
}

fn escape(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '"' | '\\' => format!("\\{character}"),
            character if character.is_control() => " ".into(),
            character => character.into(),
        })
        .collect()
}

/// Records a call and returns the function it goes to.
///
/// # Safety
/// `arguments` are those of a call to method number `method` of the intercepted context.
pub unsafe fn on_call(method: usize, arguments: Arguments, original: usize) -> usize {
    if THREAD.load(Ordering::Acquire) != GetCurrentThreadId() {
        OTHER_THREADS.fetch_add(1, Ordering::Relaxed);
        return original;
    }
    if BUSY.load(Ordering::Relaxed) {
        return original;
    }
    let mut guard = capture();
    let Some(capture) = guard.as_mut() else {
        return original;
    };
    let name = methods::CONTEXT[method];
    BUSY.store(true, Ordering::Relaxed);
    // SAFETY: the caller guarantees the arguments, and the game that what they point to is as D3D11 requires.
    let result = unsafe { capture.call(name, arguments) };
    BUSY.store(false, Ordering::Relaxed);
    if let Err(error) = result {
        capture.problems.push(format!("{name}: {error}"));
    }
    if name == "Map" {
        MAP.store(original, Ordering::Relaxed);
        return map as *const () as usize;
    }
    original
}

type Map = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    u32,
    D3D11_MAP,
    u32,
    *mut D3D11_MAPPED_SUBRESOURCE,
) -> HRESULT;

/// Stands in for `ID3D11DeviceContext::Map`, to learn where the memory is.
unsafe extern "system" fn map(
    context: *mut c_void,
    resource: *mut c_void,
    part: u32,
    kind: D3D11_MAP,
    flags: u32,
    mapped: *mut D3D11_MAPPED_SUBRESOURCE,
) -> HRESULT {
    // SAFETY: `on_call` stored the original just before it sent the call here, and the arguments are the caller's.
    let (result, mapped) = unsafe {
        let original: Map = std::mem::transmute(MAP.load(Ordering::Relaxed));
        let result = original(context, resource, part, kind, flags, mapped);
        (result, mapped.as_ref().filter(|_| result.is_ok()))
    };
    if let (Some(mapped), Some(capture)) = (mapped, capture().as_mut())
        && kind != D3D11_MAP_READ
    {
        capture.mapped.push(Mapped {
            resource: resource as u64,
            part,
            kind: kind.0 as u32,
            data: mapped.pData.cast(),
            row_pitch: mapped.RowPitch,
            depth_pitch: mapped.DepthPitch,
        });
    }
    result
}

/// `count` items from an array argument, or as many zeros when the pointer is null.
///
/// # Safety
/// The argument is null or a pointer to that many items.
unsafe fn array<T: Copy + Default>(arguments: Arguments, index: usize, count: u32) -> Vec<T> {
    // SAFETY: the caller guarantees it.
    unsafe {
        let pointer = arguments.word(index) as *const T;
        (0..count as usize)
            .map(|item| {
                if pointer.is_null() {
                    T::default()
                } else {
                    pointer.add(item).read_unaligned()
                }
            })
            .collect()
    }
}

/// # Safety
/// The argument is null or a pointer to a `T`.
unsafe fn optional<T: Copy>(arguments: Arguments, index: usize) -> Option<T> {
    // SAFETY: the caller guarantees it.
    unsafe {
        let pointer = arguments.word(index) as *const T;
        (!pointer.is_null()).then(|| pointer.read_unaligned())
    }
}

fn stage_of(name: &str) -> Option<(Stage, &str)> {
    let (stage, rest) = name.split_at_checked(2)?;
    let stage = match stage {
        "VS" => Stage::Vertex,
        "HS" => Stage::Hull,
        "DS" => Stage::Domain,
        "GS" => Stage::Geometry,
        "PS" => Stage::Pixel,
        "CS" => Stage::Compute,
        _ => return None,
    };
    rest.starts_with("Set").then_some((stage, rest))
}

impl Capture {
    fn write(&mut self, call: Call) -> Result<()> {
        self.write_with(call, &[])
    }

    fn write_with(&mut self, call: Call, data: &[u8]) -> Result<()> {
        self.calls += 1;
        Ok(self.writer.write(&Record::Call(call), data)?)
    }

    /// Makes sure that the recording knows an object, and returns its address.
    fn object(&mut self, address: u64, kind: ObjectKind) -> Result<u64> {
        // SAFETY: the game passed this pointer to a method that takes this kind of object.
        unsafe { self.resources.object(&mut self.writer, address, kind) }?;
        Ok(address)
    }

    fn objects(&mut self, addresses: Vec<u64>, kind: ObjectKind) -> Result<Vec<u64>> {
        for address in &addresses {
            self.object(*address, kind)?;
        }
        Ok(addresses)
    }

    fn resource(&mut self, address: u64) -> Result<u64> {
        // SAFETY: as above, for the methods that take any resource.
        unsafe { self.resources.resource(&mut self.writer, address) }?;
        Ok(address)
    }

    /// # Safety
    /// As for [`on_call`].
    unsafe fn call(&mut self, name: &'static str, a: Arguments) -> Result<()> {
        // SAFETY: each arm reads the arguments that the method of that name has.
        unsafe {
            if let Some((stage, name)) = stage_of(name) {
                return self.stage_call(stage, name, a);
            }
            let word = |index| a.word(index) as u32;
            let call = match name {
                "ClearState" => Call::ClearState,
                "IASetInputLayout" => Call::SetInputLayout {
                    layout: self.object(a.word(1), ObjectKind::InputLayout)?,
                },
                "IASetVertexBuffers" => {
                    let count = word(2);
                    Call::SetVertexBuffers {
                        first: word(1),
                        buffers: self.objects(array(a, 3, count), ObjectKind::Buffer)?,
                        strides: array(a, 4, count),
                        offsets: array(a, 5, count),
                    }
                }
                "IASetIndexBuffer" => Call::SetIndexBuffer {
                    buffer: self.object(a.word(1), ObjectKind::Buffer)?,
                    format: word(2),
                    offset: word(3),
                },
                "IASetPrimitiveTopology" => Call::SetTopology { topology: word(1) },
                "OMSetRenderTargets" => {
                    let targets =
                        self.objects(array(a, 2, word(1)), ObjectKind::RenderTargetView)?;
                    let depth = self.object(a.word(3), ObjectKind::DepthStencilView)?;
                    for view in targets.iter().chain([&depth]) {
                        self.resources.will_write(*view);
                    }
                    Call::SetRenderTargets { targets, depth }
                }
                "OMSetBlendState" => Call::SetBlendState {
                    state: self.object(a.word(1), ObjectKind::BlendState)?,
                    factor: optional(a, 2).unwrap_or([1.0; 4]),
                    sample_mask: word(3),
                },
                "OMSetDepthStencilState" => Call::SetDepthStencilState {
                    state: self.object(a.word(1), ObjectKind::DepthStencilState)?,
                    reference: word(2),
                },
                "RSSetState" => Call::SetRasterizerState {
                    state: self.object(a.word(1), ObjectKind::RasterizerState)?,
                },
                "RSSetViewports" => Call::SetViewports {
                    viewports: array(a, 2, word(1)),
                },
                "RSSetScissorRects" => Call::SetScissors {
                    scissors: array(a, 2, word(1)),
                },
                "Draw" => Call::Draw {
                    vertices: word(1),
                    first_vertex: word(2),
                },
                "DrawIndexed" => Call::DrawIndexed {
                    indices: word(1),
                    first_index: word(2),
                    base_vertex: word(3) as i32,
                },
                "DrawInstanced" => Call::DrawInstanced {
                    vertices: word(1),
                    instances: word(2),
                    first_vertex: word(3),
                    first_instance: word(4),
                },
                "DrawIndexedInstanced" => Call::DrawIndexedInstanced {
                    indices: word(1),
                    instances: word(2),
                    first_index: word(3),
                    base_vertex: word(4) as i32,
                    first_instance: word(5),
                },
                "Dispatch" => Call::Dispatch {
                    groups: [word(1), word(2), word(3)],
                },
                "DispatchIndirect" => Call::DispatchIndirect {
                    arguments: self.object(a.word(1), ObjectKind::Buffer)?,
                    offset: word(2),
                },
                "ClearRenderTargetView" => {
                    let view = self.object(a.word(1), ObjectKind::RenderTargetView)?;
                    self.resources.will_write(view);
                    Call::ClearRenderTarget {
                        view,
                        color: optional(a, 2).unwrap_or_default(),
                    }
                }
                "ClearDepthStencilView" => {
                    let view = self.object(a.word(1), ObjectKind::DepthStencilView)?;
                    self.resources.will_write(view);
                    Call::ClearDepthStencil {
                        view,
                        flags: word(2),
                        depth: a.float(3),
                        stencil: a.word(4) as u8,
                    }
                }
                "ClearUnorderedAccessViewUint" => {
                    let view = self.object(a.word(1), ObjectKind::UnorderedAccessView)?;
                    self.resources.will_write(view);
                    Call::ClearUnorderedAccessUint {
                        view,
                        values: optional(a, 2).unwrap_or_default(),
                    }
                }
                "ClearUnorderedAccessViewFloat" => {
                    let view = self.object(a.word(1), ObjectKind::UnorderedAccessView)?;
                    self.resources.will_write(view);
                    Call::ClearUnorderedAccessFloat {
                        view,
                        values: optional(a, 2).unwrap_or_default(),
                    }
                }
                "CopyResource" => {
                    let destination = self.resource(a.word(1))?;
                    self.resources.will_write(destination);
                    Call::CopyResource {
                        destination,
                        source: self.resource(a.word(2))?,
                    }
                }
                "CopySubresourceRegion" => {
                    let destination = self.resource(a.word(1))?;
                    self.resources.will_write(destination);
                    Call::CopyRegion {
                        destination,
                        destination_part: word(2),
                        at: [word(3), word(4), word(5)],
                        source: self.resource(a.word(6))?,
                        source_part: word(7),
                        region: optional::<Region>(a, 8),
                    }
                }
                "UpdateSubresource" => return self.update(a),
                "Map" => {
                    // What it held so far has to be saved before it changes. `map` does the rest.
                    self.resource(a.word(1))?;
                    return Ok(());
                }
                "Unmap" => return self.unmap(a.word(1), word(2)),
                "GenerateMips" => {
                    let view = self.object(a.word(1), ObjectKind::ShaderResourceView)?;
                    self.resources.will_write(view);
                    Call::GenerateMips { view }
                }
                // These change nothing that a replay needs. The game always sets a null predicate.
                "QueryInterface" | "AddRef" | "Release" | "Begin" | "End" | "GetData" | "Flush"
                | "SetPredication" => return Ok(()),
                _ if name.contains("Get") => return Ok(()),
                _ => {
                    *self.unrecorded.entry(name).or_default() += 1;
                    return Ok(());
                }
            };
            self.draws += u64::from(name.starts_with("Draw") || name.starts_with("Dispatch"));
            self.write(call)
        }
    }

    /// # Safety
    /// As for [`on_call`]. `name` is without the stage.
    unsafe fn stage_call(&mut self, stage: Stage, name: &'static str, a: Arguments) -> Result<()> {
        // SAFETY: each arm reads the arguments that the method of that name has.
        unsafe {
            let (first, count) = (a.word(1) as u32, a.word(2) as u32);
            let call = match name {
                "SetShader" => {
                    let shader = self.object(a.word(1), ObjectKind::Shader(stage))?;
                    if shader != 0 && !self.shaders.contains(&(stage, shader)) {
                        self.shaders.push((stage, shader));
                    }
                    Call::SetShader { stage, shader }
                }
                "SetConstantBuffers" => Call::SetConstantBuffers {
                    stage,
                    first,
                    buffers: self.objects(array(a, 3, count), ObjectKind::Buffer)?,
                },
                "SetShaderResources" => Call::SetShaderResources {
                    stage,
                    first,
                    views: self.objects(array(a, 3, count), ObjectKind::ShaderResourceView)?,
                },
                "SetSamplers" => Call::SetSamplers {
                    stage,
                    first,
                    samplers: self.objects(array(a, 3, count), ObjectKind::Sampler)?,
                },
                "SetUnorderedAccessViews" => {
                    let views =
                        self.objects(array(a, 3, count), ObjectKind::UnorderedAccessView)?;
                    for view in &views {
                        self.resources.will_write(*view);
                    }
                    let initial_counts = if a.word(4) == 0 { 0 } else { count };
                    Call::SetUnorderedAccessViews {
                        first,
                        views,
                        initial_counts: array(a, 4, initial_counts),
                    }
                }
                _ => {
                    *self.unrecorded.entry(name).or_default() += 1;
                    return Ok(());
                }
            };
            self.write(call)
        }
    }

    /// # Safety
    /// `a` are the arguments of `UpdateSubresource`.
    unsafe fn update(&mut self, a: Arguments) -> Result<()> {
        // SAFETY: the caller guarantees the arguments, and D3D11 reads the same bytes.
        unsafe {
            let resource = self.resource(a.word(1))?;
            self.resources.will_write(resource);
            let part = a.word(2) as u32;
            let region = optional::<Region>(a, 3);
            let (row_pitch, depth_pitch) = (a.word(5) as u32, a.word(6) as u32);
            let size = self
                .resources
                .data_size(resource, part, region, row_pitch, depth_pitch)?;
            let data = std::slice::from_raw_parts(a.word(4) as *const u8, size);
            self.write_with(
                Call::Update {
                    resource,
                    part,
                    region,
                    row_pitch,
                    depth_pitch,
                },
                data,
            )
        }
    }

    fn unmap(&mut self, resource: u64, part: u32) -> Result<()> {
        let Some(index) = self
            .mapped
            .iter()
            .position(|mapped| mapped.resource == resource && mapped.part == part)
        else {
            // It was mapped for reading, or before the queue ran.
            return Ok(());
        };
        let mapped = self.mapped.swap_remove(index);
        self.resources.will_write(resource);
        let size =
            self.resources
                .data_size(resource, part, None, mapped.row_pitch, mapped.depth_pitch)?;
        // SAFETY: the resource is still mapped, because `Unmap` only runs after this returns.
        let data = unsafe { std::slice::from_raw_parts(mapped.data, size) };
        self.write_with(
            Call::Write {
                resource,
                part,
                kind: mapped.kind,
                row_pitch: mapped.row_pitch,
                depth_pitch: mapped.depth_pitch,
            },
            data,
        )
    }

    fn finish(mut self) -> Result<String> {
        // SAFETY: the queue has run, on this thread, and nothing is intercepted any more.
        unsafe {
            for resource in self.resources.written() {
                if let Err(error) = self
                    .resources
                    .save(&mut self.writer, resource, Moment::After)
                {
                    self.problems
                        .push(format!("a resource after the frame: {error}"));
                }
            }
            self.resources.flush(&mut self.writer)?;
        }
        for (name, count) in &self.unrecorded {
            self.problems
                .push(format!("{count} x {name} is not recorded"));
        }
        let others = OTHER_THREADS.load(Ordering::Relaxed);
        if others != 0 {
            self.problems
                .push(format!("{others} calls came from other threads"));
        }
        self.problems.append(&mut self.resources.problems);
        self.writer.write(
            &Record::End(End {
                calls: self.calls,
                problems: self.problems.clone(),
            }),
            &[],
        )?;
        self.writer.finish()?;

        let mut report = String::new();
        // Writing to a `String` cannot fail.
        let _ = write!(
            report,
            "{{\"commands\": {}, \"calls\": {}, \"draws\": {}, \"resources\": {}, \"megabytes\": {}, \
             \"milliseconds\": {}, \"milliseconds_before\": {}, \"problems\": [",
            self.commands,
            self.calls,
            self.draws,
            self.resources.count(),
            self.resources.bytes >> 20,
            self.started.elapsed().as_millis(),
            self.preparation.as_millis(),
        );
        for (index, problem) in self.problems.iter().enumerate() {
            let separator = if index == 0 { "" } else { ", " };
            let _ = write!(report, "{separator}\"{}\"", escape(problem));
        }
        report.push_str("], \"shaders\": [");
        for (index, (stage, shader)) in self.shaders.iter().enumerate() {
            let separator = if index == 0 { "" } else { ", " };
            let _ = write!(
                report,
                "{separator}{{\"stage\": \"{stage:?}\", \"object\": {shader}}}"
            );
        }
        report.push_str("]}");
        Ok(report)
    }
}
