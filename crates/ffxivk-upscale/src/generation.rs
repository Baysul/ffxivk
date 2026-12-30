//! Frames in between, from AMD's library: 3.1.6 is the newest version for a GPU without the units for FSR 4's.

use crate::{
    ffx::{self, Context, Coords, Dimensions, Header, Rect, Resource},
    fsr::{Library, Result, check},
};
use ash::vk;
use std::ptr;

pub struct Options {
    /// [`Version::id`](crate::fsr::Version::id)
    pub version: u64,
    /// [`ffx::generation_flags`]
    pub flags: u32,
    /// The largest size that is drawn.
    pub render: Dimensions,
    pub display: Dimensions,
    /// Of the pictures: [`ffx::format`].
    pub format: u32,
}

/// What a frame was drawn with.
pub struct Scene {
    pub depth: Resource,
    pub motion: Resource,
    pub size: Dimensions,
    /// In pixels of that size.
    pub jitter: Coords,
    /// Makes such pixels of the motion vectors.
    pub motion_scale: Coords,
    pub milliseconds: f32,
    /// If depth is the other way around, the planes swap.
    pub near: f32,
    pub far: f32,
    /// Radians.
    pub fov_vertical: f32,
    /// What came before has nothing to do with it.
    pub is_new: bool,
}

/// Has the frames before the current one, so it wants every frame, in order.
pub struct Generator<'a> {
    library: &'a Library,
    context: Context,
    display: Dimensions,
    frame: u64,
    /// Whether the frame before was prepared and made, too.
    has_last: bool,
    is_prepared: bool,
}

// SAFETY: the library does not care which thread calls it, only that no two do at once.
unsafe impl Send for Generator<'_> {}

impl Library {
    /// # Safety
    /// The device outlives the generator, and has the extensions that the library's shaders need.
    pub unsafe fn generator<'a>(
        &'a self,
        device: ffx::DeviceContext,
        options: &Options,
    ) -> Result<Generator<'a>> {
        // Built from the tail up: a descriptor must not change once the one before it points at it.
        let mut api_version = ffx::CreateFrameGenerationVersion {
            header: Header::new(ffx::CREATE_FRAME_GENERATION_VERSION),
            version: ffx::FRAME_GENERATION_VERSION,
        };
        let mut choice = ffx::OverrideVersion {
            header: Header {
                kind: ffx::OVERRIDE_VERSION,
                next: (&raw mut api_version).cast(),
            },
            version_id: options.version,
        };
        let mut backend = ffx::CreateBackendVk {
            header: Header {
                kind: ffx::CREATE_BACKEND_VK,
                next: (&raw mut choice).cast(),
            },
            context: device,
        };
        let mut create = ffx::CreateFrameGeneration {
            header: Header {
                kind: ffx::CREATE_FRAME_GENERATION,
                next: (&raw mut backend).cast(),
            },
            flags: options.flags,
            display_size: options.display,
            max_render_size: options.render,
            format: options.format,
        };
        // SAFETY: the chain lives until the call returns, and the caller guarantees the device.
        let context = unsafe { self.context((&raw mut create).cast()) }?;
        Ok(Generator {
            library: self,
            context,
            display: options.display,
            frame: 0,
            has_last: false,
            is_prepared: false,
        })
    }
}

impl Generator<'_> {
    fn area(&self) -> Rect {
        Rect {
            left: 0,
            top: 0,
            width: self.display.width as i32,
            height: self.display.height as i32,
        }
    }

    /// The next frame starts again, because the one before was left out.
    pub const fn forget(&mut self) {
        self.has_last = false;
        self.is_prepared = false;
    }

    /// Records what has to be done with the depth and the motion of a frame. `without_ui` is the picture that
    /// [`Self::generate`] reads later: the finished one without the UI, which must not move with what is behind it.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering, and runs before that of [`Self::generate`]. The images are alive
    /// until the GPU is done, in the states that they are given with, and nothing else uses them at the same time.
    pub unsafe fn prepare(
        &mut self,
        command_buffer: vk::CommandBuffer,
        scene: &Scene,
        without_ui: Resource,
    ) -> Result<()> {
        /// The versions that this is for want to know where the camera is and do not use it. They only warn if all is zero.
        const POSITION: [f32; 3] = [0.0; 3];
        const UP: [f32; 3] = [0.0, 1.0, 0.0];
        const RIGHT: [f32; 3] = [1.0, 0.0, 0.0];
        const FORWARD: [f32; 3] = [0.0, 0.0, -1.0];
        // If the last frame was left out, this one starts again.
        self.has_last &= !std::mem::replace(&mut self.is_prepared, true) && !scene.is_new;
        self.frame += 1;
        let configure = ffx::ConfigureFrameGeneration {
            header: Header::new(ffx::CONFIGURE_FRAME_GENERATION),
            swap_chain: ptr::null_mut(),
            present_callback: ptr::null(),
            present_argument: ptr::null_mut(),
            generation_callback: ptr::null(),
            generation_argument: ptr::null_mut(),
            is_on: true,
            is_async: false,
            without_ui,
            flags: ffx::generation_flags::NO_SWAP_CHAIN,
            only_generated: false,
            area: self.area(),
            frame: self.frame,
        };
        let prepare = ffx::DispatchFrameGenerationPrepare {
            header: Header::new(ffx::DISPATCH_FRAME_GENERATION_PREPARE),
            frame: self.frame,
            flags: ffx::generation_flags::NO_SWAP_CHAIN,
            command_buffer,
            render_size: scene.size,
            jitter: scene.jitter,
            motion_vector_scale: scene.motion_scale,
            frame_time_delta: scene.milliseconds,
            reset: !self.has_last,
            camera_near: scene.near,
            camera_far: scene.far,
            camera_fov_vertical: scene.fov_vertical,
            view_space_to_meters: 1.0,
            depth: scene.depth,
            motion_vectors: scene.motion,
            camera_position: POSITION,
            camera_up: UP,
            camera_right: RIGHT,
            camera_forward: FORWARD,
        };
        // SAFETY: the caller guarantees it.
        unsafe {
            let code = (self.library.configure)(&mut self.context, (&raw const configure).cast());
            check("the settings for a frame in between", code)?;
            let code = (self.library.dispatch)(&mut self.context, (&raw const prepare).cast());
            check("the preparation of a frame in between", code)
        }
    }

    /// Records what makes the frame between the last finished one and this one, from which [`Self::prepare`] was the last. Returns
    /// whether there was a last one: otherwise there is nothing in between.
    ///
    /// # Safety
    /// As for [`Self::prepare`], also for its picture without the UI.
    pub unsafe fn generate(
        &mut self,
        command_buffer: vk::CommandBuffer,
        finished: Resource,
        between: Resource,
    ) -> Result<bool> {
        if !self.is_prepared {
            return Err("nothing is prepared for a frame in between".into());
        }
        let generate = ffx::DispatchFrameGeneration {
            header: Header::new(ffx::DISPATCH_FRAME_GENERATION),
            command_buffer,
            color: finished,
            outputs: [between, Resource::NONE, Resource::NONE, Resource::NONE],
            count: 1,
            reset: !self.has_last,
            transfer: 0,
            luminance: [0.0, 1.0],
            area: self.area(),
            frame: self.frame,
        };
        // SAFETY: the caller guarantees it.
        let code =
            unsafe { (self.library.dispatch)(&mut self.context, (&raw const generate).cast()) };
        check("a frame in between", code)?;
        self.is_prepared = false;
        Ok(std::mem::replace(&mut self.has_last, true))
    }
}

impl Drop for Generator<'_> {
    /// The GPU has to be done with everything that was recorded.
    fn drop(&mut self) {
        // SAFETY: nobody else has the context.
        unsafe { (self.library.destroy)(&mut self.context, ptr::null()) };
    }
}
