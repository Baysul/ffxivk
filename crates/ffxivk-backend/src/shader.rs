//! D3D11's shaders, and how their inputs fit vertex data.

use crate::{Device, Result, device::lock, pipelines::StreamRead, workers::When};
use ash::vk;
use ffxivk_cmd_ir::{input::InputElement, shape::Block, state::Stage};
use ffxivk_gpu::{format, pipeline};
use ffxivk_shaders::signature::{self, Input, Kind};
use std::sync::{Mutex, OnceLock};

/// What a DXBC container says about itself.
pub(crate) type Checksum = [u8; 16];

/// A shader of the game, which can have been made more than once.
pub struct Shader {
    pub stage: Stage,
    checksum: Checksum,
    /// Dropped for pixel shaders once compiled, since they have no variants and only one library.
    dxbc: Mutex<Option<Vec<u8>>>,
    /// Of a vertex shader.
    inputs: Vec<Input>,
    /// The only one of a shader without inputs.
    program: Compiled,
    variants: Mutex<Vec<Variant>>,
}

/// A vertex shader for vertices with these kinds of numbers.
struct Variant {
    kinds: Box<[Kind]>,
    program: &'static Compiled,
}

/// Whoever needs it first compiles it, and others wait.
type Compiled = OnceLock<std::result::Result<Program, String>>;

/// A shader in the form that Vulkan takes.
pub(crate) struct Program {
    pub code: pipeline::Shader,
    checksum: String,
    owner: &'static Shader,
    kinds: Box<[Kind]>,
    /// Compiled SPIR-V kept until the first pipeline library consumes it.
    spirv: Mutex<Option<Vec<u32>>>,
}

impl Program {
    /// Enough of its checksum to tell it from others.
    pub fn name(&self) -> &str {
        &self.checksum[..8]
    }

    /// Takes the compiled SPIR-V if it is still waiting for its first pipeline, or fetches it again from the compiler/cache.
    pub fn take_spirv(&self, device: &Device) -> Result<Vec<u32>> {
        if let Some(spirv) = lock(&self.spirv).take() {
            return Ok(spirv);
        }
        self.owner.compile_spirv(device, &self.kinds)
    }
}

/// Programs are told apart by where they are.
impl PartialEq for Program {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Program {}

impl std::hash::Hash for Program {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::from_ref(self).hash(state);
    }
}

/// The stage for Vulkan, and the descriptor set of its resources. Stages of one pipeline need different ones.
const fn vulkan_stage(stage: Stage) -> (vk::ShaderStageFlagBits, u32) {
    match stage {
        Stage::Vertex => (vk::ShaderStageFlagBits::VERTEX, 0),
        Stage::Hull => (vk::ShaderStageFlagBits::TESSELLATION_CONTROL, 1),
        Stage::Domain => (vk::ShaderStageFlagBits::TESSELLATION_EVALUATION, 2),
        Stage::Geometry => (vk::ShaderStageFlagBits::GEOMETRY, 3),
        Stage::Pixel => (vk::ShaderStageFlagBits::FRAGMENT, 4),
        Stage::Compute => (vk::ShaderStageFlagBits::COMPUTE, 0),
    }
}

impl Shader {
    fn new(stage: Stage, checksum: Checksum, dxbc: &[u8]) -> Result<Self> {
        let inputs = if stage == Stage::Vertex {
            signature::inputs(dxbc).ok_or("a vertex shader without a list of inputs")?
        } else {
            Vec::new()
        };
        Ok(Self {
            stage,
            checksum,
            dxbc: Mutex::new(Some(dxbc.to_vec())),
            inputs,
            program: OnceLock::new(),
            variants: Mutex::new(Vec::new()),
        })
    }

    /// The program for inputs of these kinds. Compiles it if nobody has, and otherwise waits for whoever does.
    pub(crate) fn program(
        &'static self,
        device: &Device,
        kinds: &[Kind],
    ) -> Result<&'static Program> {
        let program = if kinds.is_empty() {
            &self.program
        } else {
            let mut variants = lock(&self.variants);
            let known = variants.iter().find(|known| *known.kinds == *kinds);
            if let Some(known) = known {
                known.program
            } else {
                let program: &'static Compiled = Box::leak(Box::default());
                variants.push(Variant {
                    kinds: kinds.into(),
                    program,
                });
                program
            }
        };
        let compiled = program.get_or_init(|| {
            self.compile(device, kinds).map_err(|error| {
                let checksum = self.checksum();
                format!("{:?} shader {checksum} with {kinds:?}: {error}", self.stage)
            })
        });
        compiled.as_ref().map_err(|error| error.as_str().into())
    }

    /// Whether its checksum starts with this, which tells it from all others that matter.
    pub fn is(&self, checksum: [u8; 4]) -> bool {
        self.checksum[..4] == checksum
    }

    /// Descriptor slots read by a non-vertex shader.
    pub fn slots(&'static self, device: &Device) -> Result<&'static [pipeline::Slot]> {
        Ok(&self.program(device, &[])?.code.slots)
    }

    /// As in the names of the files that `FFXIVK_SHADERS` saves.
    fn checksum(&self) -> String {
        self.checksum
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn compile_spirv(&self, device: &Device, kinds: &[Kind]) -> Result<Vec<u32>> {
        let dxbc = {
            let mut stored = lock(&self.dxbc);
            if self.stage == Stage::Pixel {
                stored.take()
            } else {
                stored.clone()
            }
        }
        .ok_or("shader bytecode was already freed")?;
        let mut inputs = self.inputs.clone();
        for (input, kind) in inputs.iter_mut().zip(kinds) {
            input.kind = *kind;
        }
        let changed = if inputs == self.inputs {
            None
        } else {
            signature::with_kinds(&dxbc, &inputs)
        };
        let (_, set) = vulkan_stage(self.stage);
        let dxbc = changed.as_deref().unwrap_or(&dxbc);
        device.compiler.compile(dxbc, set)
    }

    fn compile(&'static self, device: &Device, kinds: &[Kind]) -> Result<Program> {
        let (stage, _) = vulkan_stage(self.stage);
        let spirv = self.compile_spirv(device, kinds)?;
        let code = pipeline::Shader::new(stage, &spirv)?;
        if code.interface.picks_viewport {
            return Err("a shader that picks a viewport".into());
        }
        Ok(Program {
            code,
            checksum: self.checksum(),
            owner: self,
            kinds: kinds.into(),
            spirv: Mutex::new(Some(spirv)),
        })
    }

    /// The kinds of the inputs as the game's vertices mostly have them. It is only a guess, to have something ready.
    fn usual_kinds(&self) -> Vec<Kind> {
        let kinds = self.inputs.iter().map(|input| {
            let is_blended = ["BLENDWEIGHT", "BLENDINDICES"].contains(&input.semantic.as_str());
            if is_blended && input.kind == Kind::Signed {
                Kind::Unsigned
            } else {
                input.kind
            }
        });
        kinds.collect()
    }
}

impl Device {
    /// Takes DXBC, as `CreateVertexShader` and the like do, and starts to compile it.
    pub fn create_shader(&'static self, stage: Stage, dxbc: &[u8]) -> Result<&'static Shader> {
        let checksum = *dxbc
            .get(4..)
            .and_then(|rest| rest.first_chunk())
            .ok_or("a shader that is cut short")?;
        let checked = |shader: &'static Shader| {
            let is_same = shader.stage == stage;
            is_same.then_some(shader).ok_or("a shader of another stage")
        };
        if let Some(shader) = lock(&self.shaders).get(&checksum) {
            return Ok(checked(shader)?);
        }
        let shader = Shader::new(stage, checksum, dxbc)?;
        let mut inserted = false;
        let shader = *lock(&self.shaders).entry(checksum).or_insert_with(|| {
            inserted = true;
            Box::leak(Box::new(shader))
        });
        // Another thread can have been faster.
        let shader = checked(shader)?;
        if inserted {
            self.workers.add(When::Soon, move |device| {
                // An error comes back to whoever draws with it.
                if let Ok(program) = shader.program(device, &shader.usual_kinds()) {
                    device.pipelines.prepare(device, shader.stage, program);
                }
            });
        }
        Ok(shader)
    }
}

/// How a vertex shader reads vertex data that is laid out in a certain way.
pub(crate) struct VertexInput {
    pub program: &'static Program,
    pub bindings: Vec<vk::VertexInputBindingDescription>,
    pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub reads: Vec<StreamRead>,
}

/// The numbers in a vertex attribute of a DXGI format.
const fn kind(dxgi: u32) -> Kind {
    match dxgi {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Kind::Unsigned,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Kind::Signed,
        _ => Kind::Float,
    }
}

impl VertexInput {
    /// Joins the elements of an input layout with the inputs of a vertex shader.
    ///
    /// The game's shaders say that all whole numbers are signed, also where the vertex data has unsigned ones. D3D11 allows
    /// that, because the bits are the same, but Vulkan does not. So the shader is compiled for the data.
    pub fn new(
        device: &Device,
        shader: &'static Shader,
        elements: &[InputElement],
    ) -> Result<Self> {
        let element = |input: &Input| {
            elements.iter().find(|element| {
                element.semantic.0.eq_ignore_ascii_case(&input.semantic)
                    && element.semantic.1 == input.index
            })
        };
        let kinds = shader.inputs.iter().map(|input| {
            let kind = element(input).map(|element| kind(element.format));
            kind.filter(|kind| input.kind != Kind::Float && *kind != Kind::Float)
                .unwrap_or(input.kind)
        });
        let kinds: Vec<_> = kinds.collect();
        let program = shader.program(device, &kinds)?;

        let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
        let mut attributes = Vec::new();
        let mut reads: Vec<StreamRead> = Vec::new();
        for location in &program.code.interface.inputs {
            let (input, wanted) = shader
                .inputs
                .iter()
                .zip(&kinds)
                .find(|(input, _)| input.register == location.number)
                .ok_or("an input without a semantic")?;
            let element = element(input)
                .ok_or_else(|| format!("no element for {}{}", input.semantic, input.index))?;
            if *wanted != kind(element.format) {
                return Err(format!(
                    "{wanted:?} numbers for {}{} from vertex format {}",
                    input.semantic, input.index, element.format
                )
                .into());
            }
            let format = format::plain(element.format)
                .ok_or_else(|| format!("vertex format {}", element.format))?;
            attributes.push(vk::VertexInputAttributeDescription {
                location: location.number,
                binding: element.stream,
                format,
                offset: element.offset,
            });
            let block = Block::of(element.format).ok_or("a vertex format without a size")?;
            let end = element.offset + block.bytes;
            if let Some(read) = reads.iter_mut().find(|read| read.stream == element.stream) {
                read.bytes = read.bytes.max(end);
                if read.per_instance != element.per_instance {
                    return Err("a stream that steps in two ways".into());
                }
            } else {
                reads.push(StreamRead {
                    stream: element.stream,
                    per_instance: element.per_instance,
                    bytes: end,
                });
                bindings.push(vk::VertexInputBindingDescription {
                    binding: element.stream,
                    stride: 0,
                    input_rate: if element.per_instance {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    },
                });
            }
        }
        Ok(Self {
            program,
            bindings,
            attributes,
            reads,
        })
    }
}
