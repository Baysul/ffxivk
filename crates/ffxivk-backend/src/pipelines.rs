//! Pipelines, by everything that is compiled into them.

use crate::{
    Device, Result,
    device::{Linking, lock},
    own::BlendState,
    shader::{Program, VertexInput},
    state,
    workers::When,
};
use ash::vk;
use ffxivk_cmd_ir::{context::TARGETS, description, state::Stage};
use ffxivk_gpu::{
    format,
    pipeline::{self, PIXEL_WORDS, Placed, Triangles},
};
use rustc_hash::FxHashMap;
use std::{
    hash::Hash,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

type Made = std::result::Result<vk::Pipeline, String>;

/// Things that are made once, by whoever needs them first. Others wait for it.
struct Once<K>(Mutex<FxHashMap<K, Arc<OnceLock<Made>>>>);

impl<K> Default for Once<K> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<K: Eq + Hash> Once<K> {
    fn get(&self, key: K, make: impl FnOnce() -> Result<vk::Pipeline>) -> Result<vk::Pipeline> {
        let made = lock(&self.0).entry(key).or_default().clone();
        let made = made.get_or_init(|| make().map_err(|error| error.to_string()));
        made.clone().map_err(Into::into)
    }
}

/// What a pipeline reads of a vertex stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamRead {
    pub stream: u32,
    pub per_instance: bool,
    /// Up to which byte of an element.
    pub bytes: u32,
}

/// All that a graphics pipeline depends on.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub vertex: &'static VertexInput,
    pub hull: Option<&'static Program>,
    pub domain: Option<&'static Program>,
    pub geometry: Option<&'static Program>,
    pub pixel: Option<&'static Program>,
    /// `D3D_PRIMITIVE_TOPOLOGY`
    pub topology: u32,
    pub depth_clip: bool,
    pub mode: vk::PolygonMode,
    pub output: OutputKey,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct OutputKey {
    pub blend: BlendKey,
    pub colors: [vk::Format; TARGETS],
    pub color_count: usize,
    pub depth: vk::Format,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BlendKey {
    /// As the engine packs them, and whether each is only for one target.
    Packed([u32; TARGETS], bool),
    Own(BlendState),
}

/// Inputs are told apart by where they are.
impl PartialEq for VertexInput {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for VertexInput {}

impl Hash for VertexInput {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::from_ref(self).hash(state);
    }
}

/// The shaders before the pixel shader, and what is compiled with them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GeometryKey {
    vertex: &'static Program,
    others: [Option<&'static Program>; 3],
    triangles: Triangles,
}

/// A shader of a pipeline with the first word of its push data.
#[derive(Clone, Copy)]
pub(crate) struct PlacedProgram {
    pub stage: Stage,
    pub program: &'static Program,
    pub first_word: usize,
}

pub struct Pipeline {
    pub(crate) shaders: Vec<PlacedProgram>,
    /// Up to which word of push data its shaders read, from the first of `shaders` on.
    pub(crate) words: usize,
    pub reads: Vec<StreamRead>,
    made: OnceLock<Made>,
    /// The optimized one, if `made` is not.
    better: OnceLock<vk::Pipeline>,
}

impl Pipeline {
    fn new(shaders: Vec<PlacedProgram>, reads: Vec<StreamRead>) -> Self {
        let ends = shaders
            .iter()
            .filter(|placed| !placed.program.code.slots.is_empty())
            .map(|placed| placed.first_word + placed.program.code.slots.len());
        Self {
            words: ends.max().unwrap_or(0),
            shaders,
            reads,
            made: OnceLock::new(),
            better: OnceLock::new(),
        }
    }

    /// Waits for it if it is not ready yet.
    pub(crate) fn handle(&self) -> Result<vk::Pipeline> {
        if let Some(better) = self.better.get() {
            return Ok(*better);
        }
        let made = self.made.get().unwrap_or_else(|| {
            let start = Instant::now();
            let made = self.made.wait();
            WAITS.fetch_add(1, Ordering::Relaxed);
            let waited = start.elapsed().as_nanos() as u64;
            WAITED.fetch_add(waited, Ordering::Relaxed);
            made
        });
        made.clone().map_err(Into::into)
    }
}

/// How often a frame waited for a pipeline, and how many nanoseconds, on all threads together.
static WAITS: AtomicU32 = AtomicU32::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);

/// How often somebody waited for a pipeline since the last time, and for how long.
pub fn take_waits() -> (u32, Duration) {
    let waited = WAITED.swap(0, Ordering::Relaxed);
    (
        WAITS.swap(0, Ordering::Relaxed),
        Duration::from_nanos(waited),
    )
}

#[derive(Default)]
pub(crate) struct Pipelines {
    vertex_inputs: Once<(&'static VertexInput, vk::PrimitiveTopology)>,
    geometries: Once<GeometryKey>,
    pixels: Once<Option<&'static Program>>,
    outputs: Once<(OutputKey, u32)>,
}

/// Puts the shaders before the pixel shader one after the other.
fn place(
    vertex: &'static Program,
    others: [Option<&'static Program>; 3],
) -> impl Iterator<Item = PlacedProgram> {
    let stages = [
        (Stage::Vertex, Some(vertex)),
        (Stage::Hull, others[0]),
        (Stage::Domain, others[1]),
        (Stage::Geometry, others[2]),
    ];
    let mut first_word = 0;
    stages.into_iter().filter_map(move |(stage, program)| {
        let placed = PlacedProgram {
            stage,
            program: program?,
            first_word,
        };
        first_word += placed.program.code.slots.len();
        Some(placed)
    })
}

impl Pipelines {
    /// Makes the library that a shader most likely needs.
    pub fn prepare(&self, device: &Device, stage: Stage, program: &'static Program) {
        // An error comes back to whoever draws with it.
        let _ = match stage {
            Stage::Vertex => self.geometry(
                device,
                GeometryKey {
                    vertex: program,
                    others: [None; 3],
                    triangles: Triangles {
                        patch_control_points: 0,
                        depth_clip: true,
                        mode: vk::PolygonMode::FILL,
                    },
                },
            ),
            Stage::Pixel => self.pixel(device, Some(program)),
            _ => return,
        };
    }

    fn geometry(&self, device: &Device, key: GeometryKey) -> Result<vk::Pipeline> {
        self.geometries.get(key, || {
            let placed: Vec<_> = place(key.vertex, key.others).collect();
            let codes: Vec<_> = placed
                .iter()
                .map(|placed| placed.program.take_spirv(device))
                .collect::<Result<_>>()?;
            let shaders: Vec<_> = placed
                .iter()
                .zip(&codes)
                .map(|(placed, code)| Placed {
                    shader: &placed.program.code,
                    code,
                    first_word: placed.first_word,
                })
                .collect();
            pipeline::geometry(device.gpu, &shaders, device.heaps.strides(), key.triangles)
        })
    }

    fn pixel(&self, device: &Device, program: Option<&'static Program>) -> Result<vk::Pipeline> {
        self.pixels.get(program, || {
            let code = program
                .map(|program| program.take_spirv(device))
                .transpose()?;
            let shader = program
                .zip(code.as_deref())
                .map(|(p, code)| (&p.code, code));
            pipeline::fragment(device.gpu, shader, device.heaps.strides())
        })
    }

    /// `written` has a bit for each target that the pixel shader writes.
    fn output(&self, device: &Device, key: OutputKey, written: u32) -> Result<vk::Pipeline> {
        self.outputs.get((key, written), || {
            let words = match key.blend {
                BlendKey::Packed(targets, independent) => description::blend(&targets, independent),
                BlendKey::Own(state) => *device.blend_description(state)?,
            };
            let blend: Vec<_> = (0..key.color_count)
                .map(|target| {
                    let mut blend = state::blend(&words, target)?;
                    // What the shader does not write stays as it is.
                    if written >> target & 1 == 0 {
                        blend.color_write_mask = vk::ColorComponentFlags::empty();
                    }
                    Ok(blend)
                })
                .collect::<Result<_>>()?;
            let stencil = if key.depth == format::DEPTH_STENCIL {
                key.depth
            } else {
                vk::Format::UNDEFINED
            };
            let colors = &key.colors[..key.color_count];
            pipeline::output(device.gpu, &blend, colors, key.depth, stencil)
        })
    }

    fn make(&self, device: &Device, key: &Key, optimizes: bool) -> Result<vk::Pipeline> {
        let (topology, patch_control_points) =
            state::topology(key.topology).ok_or("an unusual topology")?;
        let has_patches = patch_control_points != 0;
        if key.hull.is_some() != has_patches || key.domain.is_some() != has_patches {
            return Err("patches need both shaders for tessellation, and nothing else does".into());
        }
        let geometry = GeometryKey {
            vertex: key.vertex.program,
            others: [key.hull, key.domain, key.geometry],
            triangles: Triangles {
                patch_control_points,
                depth_clip: key.depth_clip,
                mode: key.mode,
            },
        };
        let outputs = key
            .pixel
            .map_or(&[][..], |program| &program.code.interface.outputs);
        let written = outputs
            .iter()
            .fold(0, |written, output| written | 1 << (output.number & 31));
        let input = self.vertex_inputs.get((key.vertex, topology), || {
            let VertexInput {
                bindings,
                attributes,
                ..
            } = key.vertex;
            pipeline::vertex_input(device.gpu, bindings, attributes, topology)
        })?;
        let libraries = [
            input,
            self.geometry(device, geometry)?,
            self.pixel(device, key.pixel)?,
            self.output(device, key.output, written)?,
        ];
        pipeline::link(device.gpu, &libraries, optimizes)
    }

    /// Starts to make a pipeline.
    pub fn graphics(device: &'static Device, key: Key) -> &'static Pipeline {
        let mut shaders: Vec<_> =
            place(key.vertex.program, [key.hull, key.domain, key.geometry]).collect();
        shaders.extend(key.pixel.map(|program| PlacedProgram {
            stage: Stage::Pixel,
            program,
            first_word: PIXEL_WORDS,
        }));
        let pipeline = Pipeline::new(shaders, key.vertex.reads.clone());
        let pipeline: &'static Pipeline = Box::leak(Box::new(pipeline));
        device.workers.add(When::Now, move |device| {
            let optimizes = device.options.linking == Linking::Optimized;
            let made = device.pipelines.make(device, &key, optimizes);
            let is_made = made.is_ok();
            // Nobody else sets it.
            let _ = pipeline.made.set(made.map_err(|error| error.to_string()));
            if is_made && device.options.linking == Linking::FastFirst {
                device.workers.add(When::Later, move |device| {
                    // Without a better one, it keeps the one that it has.
                    if let Ok(better) = device.pipelines.make(device, &key, true) {
                        let _ = pipeline.better.set(better);
                    }
                });
            }
        });
        pipeline
    }

    pub fn compute(device: &'static Device, program: &'static Program) -> &'static Pipeline {
        let shader = PlacedProgram {
            stage: Stage::Compute,
            program,
            first_word: 0,
        };
        let pipeline: &'static Pipeline =
            Box::leak(Box::new(Pipeline::new(vec![shader], Vec::new())));
        device.workers.add(When::Now, move |device| {
            let made = program.take_spirv(device).and_then(|code| {
                pipeline::compute(device.gpu, &program.code, &code, device.heaps.strides())
            });
            let _ = pipeline.made.set(made.map_err(|error| error.to_string()));
        });
        pipeline
    }
}
