//! Finds loops that made-up constants could turn into billions of steps, which would hang the GPU.

use ffxivk_shaders::Result;
use std::collections::HashMap;

const HEADER: usize = 5;
const CONSTANT: u32 = 43;
const BITCAST: u32 = 124;
const ADD: u32 = 128;
/// The comparisons of integers.
const COMPARISON_FIRST: u32 = 170;
const COMPARISON_LAST: u32 = 179;
const PHI: u32 = 245;
const LOOP_MERGE: u32 = 246;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
/// How many blocks may come between two points that have to be connected without a decision.
const MOST_BLOCKS: usize = 8;

/// An opcode and its operands.
type Instruction<'a> = (u32, &'a [u32]);

struct Module<'a> {
    /// The instructions that can make up a counter or its comparison, by the number of their result.
    values: HashMap<u32, Instruction<'a>>,
    blocks: HashMap<u32, Vec<Instruction<'a>>>,
}

/// Whether every loop counts an integer in constant steps from one constant to another, and nothing but that decides
/// first whether the loop goes on. This has to be a module from dxbc-spirv: vkd3d-shader keeps counters in variables.
pub fn all_end(module: &[u32]) -> Result<bool> {
    let mut parsed = Module {
        values: HashMap::new(),
        blocks: HashMap::new(),
    };
    let mut block = None;
    let mut at = HEADER;
    while at < module.len() {
        let length = (module[at] >> 16) as usize;
        let operands = (length != 0)
            .then(|| module.get(at + 1..at + length))
            .flatten()
            .ok_or("damaged SPIR-V")?;
        let instruction = (module[at] & 0xFFFF, operands);
        match instruction {
            (LABEL, [label]) => block = Some(*label),
            (
                CONSTANT | BITCAST | ADD | COMPARISON_FIRST..=COMPARISON_LAST | PHI,
                [_, result, ..],
            ) => {
                parsed.values.insert(*result, instruction);
            }
            _ => {}
        }
        if let Some(block) = block {
            parsed.blocks.entry(block).or_default().push(instruction);
        }
        at += length;
    }
    Ok(parsed.blocks.iter().all(|(label, block)| {
        block
            .iter()
            .filter(|(code, _)| *code == LOOP_MERGE)
            .all(|(_, operands)| parsed.ends(*label, operands[0]))
    }))
}

impl Module<'_> {
    /// Whether the loop from block `header` to block `after` ends.
    fn ends(&self, header: u32, after: u32) -> bool {
        let mut block = header;
        for _ in 0..MOST_BLOCKS {
            match self.blocks.get(&block).and_then(|block| block.last()) {
                Some((BRANCH, [next])) => block = *next,
                Some((BRANCH_CONDITIONAL, [condition, targets @ ..])) => {
                    return targets
                        .iter()
                        .take(2)
                        .any(|target| self.leads_to(*target, after))
                        && self.counts(*condition);
                }
                _ => return false,
            }
        }
        false
    }

    fn leads_to(&self, mut block: u32, target: u32) -> bool {
        for _ in 0..MOST_BLOCKS {
            if block == target {
                return true;
            }
            match self.blocks.get(&block).and_then(|block| block.last()) {
                Some((BRANCH, [next])) => block = *next,
                _ => return false,
            }
        }
        false
    }

    /// Whether the condition compares a counter with a constant as integers.
    fn counts(&self, condition: u32) -> bool {
        match self.values.get(&condition) {
            Some((COMPARISON_FIRST..=COMPARISON_LAST, [_, _, a, b])) => {
                (self.is_counter(*a) && self.is_constant(*b))
                    || (self.is_constant(*a) && self.is_counter(*b))
            }
            _ => false,
        }
    }

    fn is_counter(&self, value: u32) -> bool {
        let value = self.without_casts(value);
        let Some((PHI, [_, _, sources @ ..])) = self.values.get(&value) else {
            return false;
        };
        let steps = |source| match self.values.get(&self.without_casts(source)) {
            Some((ADD, [_, _, a, b])) => {
                self.without_casts(*a) == value && self.is_constant(*b)
                    || self.is_constant(*a) && self.without_casts(*b) == value
            }
            _ => false,
        };
        let sources: Vec<_> = sources.iter().step_by(2).copied().collect();
        sources.len() == 2
            && sources.iter().any(|source| steps(*source))
            && sources.iter().any(|source| self.is_constant(*source))
    }

    fn is_constant(&self, value: u32) -> bool {
        matches!(
            self.values.get(&self.without_casts(value)),
            Some((CONSTANT, _))
        )
    }

    fn without_casts(&self, mut value: u32) -> u32 {
        while let Some((BITCAST, [_, _, source])) = self.values.get(&value) {
            value = *source;
        }
        value
    }
}
