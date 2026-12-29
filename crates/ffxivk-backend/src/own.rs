//! Draws that do not come from the engine: plugins and the game's callbacks make them through D3D11's immediate context.
//! What they bind is in [`Bound`] as for the engine, except for the states that the engine packs into a few bits. Those come
//! from D3D11's objects, and are here.

use crate::{Device, Result, device::lock, state};
use ffxivk_cmd_ir::{
    Address,
    context::{Bound, RESOURCE_SLOTS, SAMPLER_SLOTS, UNORDERED_SLOTS},
    description,
    input::InputElement,
    state::Stage,
};

/// How many slots D3D11 has for views that shaders read.
pub const ALL_RESOURCES: usize = 128;
/// And for those that they write to, since D3D11.1.
pub const ALL_UNORDERED: usize = 64;

/// What takes the place of the packed states in [`Bound`], and the slots that the engine does not use.
#[derive(Clone)]
pub struct Own {
    pub blend: BlendState,
    pub blend_factor: [f32; 4],
    pub depth: description::DepthStencil,
    pub stencil_reference: u32,
    pub rasterizer: description::Rasterizer,
    pub layout: Option<&'static Layout>,
    /// `None` for empty slots.
    pub samplers: [[Option<Sampler>; SAMPLER_SLOTS]; Stage::COUNT],
    /// Where the indices start in their buffer, in bytes.
    pub index_offset: u32,
    /// The slots after those in [`Bound`].
    pub more_views: [[Address; ALL_RESOURCES - RESOURCE_SLOTS]; Stage::COUNT],
    pub more_unordered: [Address; ALL_UNORDERED - UNORDERED_SLOTS],
}

/// What D3D11 has when nothing is set.
pub const BLEND: description::Blend = {
    let mut words = [0; 66];
    let mut target = 0;
    while target < 8 {
        // One, zero and add for both, and all channels.
        let plain = [0, 2, 1, 1, 2, 1, 1, 0xF];
        let mut at = 0;
        while at < 8 {
            words[2 + target * 8 + at] = plain[at];
            at += 1;
        }
        target += 1;
    }
    words
};
/// Tests with "less", and writes depth.
pub const DEPTH: description::DepthStencil = [1, 1, 2, 0, 0xFFFF, 1, 1, 1, 8, 1, 1, 1, 8];
/// Solid, culls the back and clips.
pub const RASTERIZER: description::Rasterizer = [3, 3, 0, 0, 0, 0, 1, 0, 0, 0];

/// A blend state, by its number in the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState(u32);

/// A sampler, by the number of its descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sampler(pub(crate) u32);

/// What an `ID3D11InputLayout` is made from. Those with equal elements are the same one.
pub struct Layout {
    pub elements: Vec<InputElement>,
}

/// Things of which each different one is kept once and forever. There are only a few.
pub(crate) struct Kept<T: 'static>(std::sync::Mutex<Vec<&'static T>>);

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Self(std::sync::Mutex::default())
    }
}

impl<T> Kept<T> {
    /// The one that `is_same` accepts, or a new one, with its number.
    fn find(&self, is_same: impl Fn(&T) -> bool, make: impl FnOnce() -> T) -> (usize, &'static T) {
        let mut kept = lock(&self.0);
        if let Some(found) = kept.iter().position(|kept| is_same(kept)) {
            return (found, kept[found]);
        }
        kept.push(Box::leak(Box::new(make())));
        (kept.len() - 1, kept[kept.len() - 1])
    }

    pub(crate) fn get(&self, number: usize) -> Option<&'static T> {
        lock(&self.0).get(number).copied()
    }
}

impl Device {
    pub fn blend_state(&self, description: &description::Blend) -> BlendState {
        let (number, _) = self
            .blend_states
            .find(|kept| kept == description, || *description);
        BlendState(number as u32)
    }

    pub(crate) fn blend_description(
        &self,
        state: BlendState,
    ) -> Result<&'static description::Blend> {
        let found = self.blend_states.get(state.0 as usize);
        found.ok_or_else(|| "a blend state of another device".into())
    }

    /// Elements that say no offset have to have one by now.
    pub fn layout(&self, elements: Vec<InputElement>) -> &'static Layout {
        let is_same = |kept: &Layout| kept.elements == elements;
        // The closure that makes one runs after the last comparison.
        let copy = elements.clone();
        self.layouts.find(is_same, || Layout { elements: copy }).1
    }

    /// Equal descriptions have the same descriptor.
    pub fn create_sampler(&self, words: &description::Sampler) -> Result<Sampler> {
        let words = state::plain_sampler(words);
        let mut samplers = lock(&self.samplers);
        if let Some(number) = samplers.get(&words) {
            return Ok(Sampler(*number));
        }
        let info = state::sampler(&words)?;
        let number = self.heaps.sampler(&info)?;
        samplers.insert(words, number);
        Ok(Sampler(number))
    }
}

/// Where the state of a draw comes from.
#[derive(Clone, Copy)]
pub(crate) enum States<'a> {
    /// All of it is in the engine's form.
    Packed,
    Own(&'a Own),
}

impl States<'_> {
    /// `None` if there is no such slot.
    pub fn resource(self, bound: &Bound, stage: Stage, slot: usize) -> Option<Address> {
        let views = &bound.stages[stage as usize].views;
        views.get(slot).copied().or_else(|| match self {
            Self::Packed => None,
            Self::Own(own) => own.more_views[stage as usize]
                .get(slot - RESOURCE_SLOTS)
                .copied(),
        })
    }

    /// The same for the views that shaders write to.
    pub fn unordered(self, bound: &Bound, slot: usize) -> Option<Address> {
        bound.unordered.get(slot).copied().or_else(|| match self {
            Self::Packed => None,
            Self::Own(own) => own.more_unordered.get(slot - UNORDERED_SLOTS).copied(),
        })
    }

    pub fn rasterizer(self, bound: &Bound) -> description::Rasterizer {
        match self {
            Self::Packed => description::rasterizer(bound.rasterizer),
            Self::Own(own) => own.rasterizer,
        }
    }

    /// With the stencil reference.
    pub fn depth_stencil(self, bound: &Bound) -> (description::DepthStencil, u32) {
        match self {
            Self::Packed => description::depth_stencil(bound.depth_state, bound.stencil_state),
            Self::Own(own) => (own.depth, own.stencil_reference),
        }
    }
}
