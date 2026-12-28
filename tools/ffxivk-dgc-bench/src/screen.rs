//! Keeps shaders away that could hang the GPU when their constants are random numbers.
//!
//! A loop could run for billions of steps. A constant buffer is bound by address without a size here, so an index that
//! comes from a random number could read unmapped memory.

use std::collections::{BTreeSet, HashMap, HashSet};

/// The location and component of a number that one stage passes to the next.
type Passed = (u32, u32);

/// What two shaders have to agree on before they can run together.
#[derive(Debug, Default)]
pub struct Traits {
    /// Inputs that become part of a buffer index, so the stage before has to write small numbers there.
    pub needs: BTreeSet<Passed>,
    /// Outputs that are small numbers.
    pub gives: BTreeSet<Passed>,
}

const HEADER: usize = 5;
const BUILT_IN: u32 = 11;
const LOCATION: u32 = 30;
const INSTANCE_INDEX: u32 = 43;
const BASE_INSTANCE: u32 = 4425;
const INPUT: u32 = 1;
const OUTPUT: u32 = 3;

/// Returns why the shader cannot be used, if it cannot.
pub fn examine(module: &[u32]) -> Result<Traits, &'static str> {
    let mut traits = Traits::default();
    // Values that are small if these inputs are: constants, the instance index and simple arithmetic on those.
    let mut small: HashMap<u32, BTreeSet<Passed>> = HashMap::new();
    let mut constants = HashMap::new();
    let mut instance = HashSet::new();
    let mut locations = HashMap::new();
    // Pointers and variables in the storage classes of buffers.
    let mut buffer_types = HashSet::new();
    let mut buffers = HashSet::new();
    // Variables and pointers to one component of what the stages pass on.
    let mut variables = HashMap::new();
    let mut components = HashMap::new();
    let mut at = HEADER;
    while at < module.len() {
        let length = (module[at] >> 16) as usize;
        let operands = &module[at + 1..at + length.max(1)];
        match (module[at] & 0xFFFF, operands) {
            _ if length == 0 => return Err("damaged"),
            (246, _) => return Err("loop"),
            (89 | 90 | 93 | 94 | 97, _) => return Err("depth comparison"),
            (99 | 227..=242, _) => return Err("writes memory"),
            (67, _) => return Err("pointer arithmetic"),
            (71, [id, BUILT_IN, INSTANCE_INDEX | BASE_INSTANCE]) => {
                instance.insert(*id);
            }
            (71, [id, LOCATION, location]) => {
                locations.insert(*id, *location);
            }
            // Uniform, storage buffer and physical storage buffer.
            (32, [id, 2 | 12 | 5349, _]) => {
                buffer_types.insert(*id);
            }
            (59, [kind, id, ..]) if buffer_types.contains(kind) => {
                buffers.insert(*id);
            }
            (59, [_, id, class @ (INPUT | OUTPUT), ..]) => {
                if let Some(location) = locations.get(id) {
                    variables.insert(*id, (*class, *location));
                }
            }
            (43, [_, id, value, ..]) => {
                constants.insert(*id, *value);
                small.insert(*id, BTreeSet::new());
            }
            (61, [_, id, pointer, ..]) => {
                if instance.contains(pointer) {
                    small.insert(*id, BTreeSet::new());
                } else if let Some((INPUT, passed)) = components.get(pointer) {
                    small.insert(*id, BTreeSet::from([*passed]));
                }
            }
            (62, [pointer, value, ..]) => {
                if let (Some((OUTPUT, passed)), Some(inputs)) =
                    (components.get(pointer), small.get(value))
                    && inputs.is_empty()
                {
                    traits.gives.insert(*passed);
                }
            }
            // A call, whose first operand after the result is the function. The compiler uses them for conversions.
            (57, [_, id, _, values @ ..]) if !values.is_empty() => derive(&mut small, *id, values),
            // Copy, conversions, bitcast, add, subtract, multiply, shifts, or, and.
            (
                83 | 109..=112 | 124 | 128..=130 | 132 | 194 | 196 | 197 | 199,
                [_, id, values @ ..],
            ) => derive(&mut small, *id, values),
            (65 | 66, [kind, id, base, indices @ ..]) => {
                if buffers.contains(base) {
                    for index in indices {
                        let inputs = small.get(index).ok_or("buffer index from data")?;
                        traits.needs.extend(inputs);
                    }
                    if buffer_types.contains(kind) {
                        buffers.insert(*id);
                    }
                } else if let (Some((class, location)), [component]) =
                    (variables.get(base), indices)
                    && let Some(component) = constants.get(component)
                {
                    components.insert(*id, (*class, (*location, *component)));
                }
            }
            _ => {}
        }
        at += length;
    }
    Ok(traits)
}

/// Marks `id` as small when every value it is made from is.
fn derive(small: &mut HashMap<u32, BTreeSet<Passed>>, id: u32, values: &[u32]) {
    let inputs: Option<Vec<_>> = values.iter().map(|value| small.get(value)).collect();
    if let Some(inputs) = inputs {
        let inputs = inputs.into_iter().flatten().copied().collect();
        small.insert(id, inputs);
    }
}
