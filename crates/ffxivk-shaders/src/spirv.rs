//! What a pipeline needs to know about a SPIR-V module: its descriptors and its numbered inputs and outputs.

use crate::Result;
use ash::vk::{DescriptorType, Format, ImageViewType};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default)]
pub struct Interface {
    pub descriptors: Vec<Descriptor>,
    pub inputs: Vec<Location>,
    pub outputs: Vec<Location>,
    /// Whether the shader picks the viewport that it draws to.
    pub picks_viewport: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Descriptor {
    pub set: u32,
    pub binding: u32,
    pub kind: DescriptorType,
    /// For images that are not multisampled.
    pub image: Option<Image>,
    /// For images and samplers: whether the shader samples with a depth comparison.
    pub compared: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Image {
    pub view: ImageViewType,
    /// One of the three 32-bit, four-component formats: what kind of number a read gives.
    pub format: Format,
}

#[derive(Debug, Clone, Copy)]
pub struct Location {
    pub number: u32,
    pub format: Format,
}

#[derive(Clone, Copy)]
enum Type {
    Void,
    Scalar(Format),
    Image {
        buffer: bool,
        storage: bool,
        image: Option<Image>,
    },
    Sampler,
    Pointer(u32),
    /// A vector or an array of another type.
    Of(u32),
    Struct,
}

const HEADER: usize = 5;
const BLOCK: u32 = 2;
const BUFFER_BLOCK: u32 = 3;
const BUILT_IN: u32 = 11;
const LOCATION: u32 = 30;
const BINDING: u32 = 33;
const DESCRIPTOR_SET: u32 = 34;
/// One of the built-in variables.
const VIEWPORT_INDEX: u32 = 10;
const DIM_BUFFER: u32 = 5;

pub fn reflect(module: &[u32]) -> Result<Interface> {
    let mut types = HashMap::new();
    let mut decorations = HashMap::new();
    // Structures with a member that picks the viewport.
    let mut picking = HashSet::new();
    let mut variables = Vec::new();
    // Where loaded values come from, to find the images and samplers of depth comparisons.
    let mut loads = HashMap::new();
    let mut combined = HashMap::new();
    let mut compared = HashSet::new();
    let mut at = HEADER;
    while at < module.len() {
        let length = (module[at] >> 16) as usize;
        let code = module[at] & 0xFFFF;
        let Some(operands) = (length != 0)
            .then(|| module.get(at + 1..at + length))
            .flatten()
        else {
            return Err("damaged SPIR-V".into());
        };
        match (code, operands) {
            (21, [id, _, signed]) => {
                let format = if *signed == 0 {
                    Format::R32G32B32A32_UINT
                } else {
                    Format::R32G32B32A32_SINT
                };
                types.insert(*id, Type::Scalar(format));
            }
            (22, [id, ..]) => {
                types.insert(*id, Type::Scalar(Format::R32G32B32A32_SFLOAT));
            }
            (19, [id]) => {
                types.insert(*id, Type::Void);
            }
            // The driver would run into it, too, and not every driver survives that.
            (28 | 29, [_, element, ..]) if matches!(types.get(element), Some(Type::Void)) => {
                return Err("SPIR-V with an array of nothing".into());
            }
            (23 | 28 | 29, [id, element, ..]) => {
                types.insert(*id, Type::Of(*element));
            }
            (
                25,
                [
                    id,
                    component,
                    dimension,
                    _,
                    arrayed,
                    multisampled,
                    sampled,
                    ..,
                ],
            ) => {
                let view = match (dimension, arrayed, multisampled) {
                    (0, 0, 0) => Some(ImageViewType::TYPE_1D),
                    (0, 1, 0) => Some(ImageViewType::TYPE_1D_ARRAY),
                    (1, 0, 0) => Some(ImageViewType::TYPE_2D),
                    (1, 1, 0) => Some(ImageViewType::TYPE_2D_ARRAY),
                    (2, 0, 0) => Some(ImageViewType::TYPE_3D),
                    (3, 0, 0) => Some(ImageViewType::CUBE),
                    (3, 1, 0) => Some(ImageViewType::CUBE_ARRAY),
                    _ => None,
                };
                let format = match types.get(component) {
                    Some(Type::Scalar(format)) => Some(*format),
                    _ => None,
                };
                let image = Type::Image {
                    buffer: *dimension == DIM_BUFFER,
                    storage: *sampled == 2,
                    image: view
                        .zip(format)
                        .map(|(view, format)| Image { view, format }),
                };
                types.insert(*id, image);
            }
            (26, [id]) => {
                types.insert(*id, Type::Sampler);
            }
            (30, [id, ..]) => {
                types.insert(*id, Type::Struct);
            }
            (32, [id, _, pointee]) => {
                types.insert(*id, Type::Pointer(*pointee));
            }
            (59, [pointer, id, storage, ..]) => variables.push((*pointer, *id, *storage)),
            (61, [_, id, pointer, ..]) => {
                loads.insert(*id, *pointer);
            }
            (86, [_, id, image, sampler]) => {
                combined.insert(*id, [*image, *sampler]);
            }
            // The four ways to sample with a depth comparison, and gathering with one.
            (89 | 90 | 93 | 94 | 97, [_, _, both, ..]) => {
                compared.extend(
                    combined
                        .get(both)
                        .into_iter()
                        .flatten()
                        .filter_map(|value| loads.get(value).copied()),
                );
            }
            // A group would hide decorations from the next arm. No compiler that we use makes them.
            (73..=75, _) => return Err("grouped decorations".into()),
            (71, [id, decoration, value @ ..]) => {
                decorations.insert(
                    (*id, *decoration),
                    value.first().copied().unwrap_or_default(),
                );
            }
            (72, [id, _, BUILT_IN, VIEWPORT_INDEX, ..]) => {
                picking.insert(*id);
            }
            _ => {}
        }
        at += length;
    }

    let mut interface = Interface::default();
    for (pointer, id, storage) in variables {
        let Some(Type::Pointer(mut target)) = types.get(&pointer).copied() else {
            return Err("a variable is not a pointer".into());
        };
        let mut is_array = false;
        while let Some(Type::Of(element)) = types.get(&target) {
            target = *element;
            is_array = true;
        }
        let kind = types.get(&target).copied();
        let decoration = |name| decorations.get(&(id, name)).copied();
        if let (Some(set), Some(binding)) = (decoration(DESCRIPTOR_SET), decoration(BINDING)) {
            if is_array {
                return Err("an array of descriptors, which needs more than one place".into());
            }
            let block = |name| decorations.contains_key(&(target, name));
            let image = match kind {
                Some(Type::Image { image, .. }) => image,
                _ => None,
            };
            let kind = match (storage, kind) {
                (0, Some(Type::Sampler)) => DescriptorType::SAMPLER,
                (
                    0,
                    Some(Type::Image {
                        buffer, storage, ..
                    }),
                ) => match (buffer, storage) {
                    (true, true) => DescriptorType::STORAGE_TEXEL_BUFFER,
                    (true, false) => DescriptorType::UNIFORM_TEXEL_BUFFER,
                    (false, true) => DescriptorType::STORAGE_IMAGE,
                    (false, false) => DescriptorType::SAMPLED_IMAGE,
                },
                (12, _) => DescriptorType::STORAGE_BUFFER,
                (2, _) if block(BUFFER_BLOCK) => DescriptorType::STORAGE_BUFFER,
                (2, _) if block(BLOCK) => DescriptorType::UNIFORM_BUFFER,
                _ => return Err(format!("descriptor of storage class {storage}").into()),
            };
            interface.descriptors.push(Descriptor {
                set,
                binding,
                kind,
                image,
                compared: compared.contains(&id),
            });
        } else if let (Some(number), Some(Type::Scalar(format))) = (decoration(LOCATION), kind) {
            let location = Location { number, format };
            match storage {
                1 => interface.inputs.push(location),
                3 => interface.outputs.push(location),
                _ => {}
            }
        } else if storage == 3
            && (picking.contains(&target) || decoration(BUILT_IN) == Some(VIEWPORT_INDEX))
        {
            interface.picks_viewport = true;
        }
    }
    for list in [&mut interface.inputs, &mut interface.outputs] {
        list.sort_by_key(|location| location.number);
        list.dedup_by_key(|location| location.number);
    }
    Ok(interface)
}
