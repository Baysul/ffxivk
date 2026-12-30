//! Frames in between, from AMD's library.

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

/// Where the camera is and where it looks, in the game's world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    pub near: f32,
    pub far: f32,
    /// Radians.
    pub fov_vertical: f32,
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
    pub camera: Camera,
    /// What came before has nothing to do with it.
    pub is_new: bool,
}

pub struct Pictures {
    /// As it is shown.
    pub finished: Resource,
    /// The same without the UI, which must not move with what is behind it.
    pub without_ui: Resource,
    /// For the frame before `finished`.
    pub between: Resource,
}

/// Has the frames before the current one, so it wants every frame, in order.
pub struct Generator<'a> {
    library: &'a Library,
    context: Context,
    display: Dimensions,
    frame: u64,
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
        })
    }
}

impl Generator<'_> {
    /// Records what makes the frame between the last one and this one. It binds descriptors and pipelines of its own.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering. The images are alive until the GPU is done, in the states that
    /// they are given with, and nothing else uses them at the same time.
    pub unsafe fn record(
        &mut self,
        command_buffer: vk::CommandBuffer,
        scene: &Scene,
        pictures: &Pictures,
    ) -> Result<()> {
        self.frame += 1;
        let flags = ffx::generation_flags::NO_SWAP_CHAIN;
        let area = Rect {
            left: 0,
            top: 0,
            width: self.display.width as i32,
            height: self.display.height as i32,
        };
        let configure = ffx::ConfigureFrameGeneration {
            header: Header::new(ffx::CONFIGURE_FRAME_GENERATION),
            swap_chain: ptr::null_mut(),
            present_callback: ptr::null(),
            present_argument: ptr::null_mut(),
            generation_callback: ptr::null(),
            generation_argument: ptr::null_mut(),
            is_on: true,
            is_async: false,
            without_ui: pictures.without_ui,
            flags,
            only_generated: false,
            area,
            frame: self.frame,
        };
        let prepare = ffx::DispatchFrameGenerationPrepare {
            header: Header::new(ffx::DISPATCH_FRAME_GENERATION_PREPARE),
            frame: self.frame,
            flags,
            command_buffer,
            render_size: scene.size,
            jitter: scene.jitter,
            motion_vector_scale: scene.motion_scale,
            frame_time_delta: scene.milliseconds,
            reset: scene.is_new,
            camera_near: scene.camera.near,
            camera_far: scene.camera.far,
            camera_fov_vertical: scene.camera.fov_vertical,
            view_space_to_meters: 1.0,
            depth: scene.depth,
            motion_vectors: scene.motion,
            camera_position: scene.camera.position,
            camera_up: scene.camera.up,
            camera_right: scene.camera.right,
            camera_forward: scene.camera.forward,
        };
        let generate = ffx::DispatchFrameGeneration {
            header: Header::new(ffx::DISPATCH_FRAME_GENERATION),
            command_buffer,
            color: pictures.finished,
            outputs: [
                pictures.between,
                Resource::NONE,
                Resource::NONE,
                Resource::NONE,
            ],
            count: 1,
            reset: scene.is_new,
            transfer: 0,
            luminance: [0.0, 1.0],
            area,
            frame: self.frame,
        };
        // SAFETY: the caller guarantees it.
        unsafe {
            let code = (self.library.configure)(&mut self.context, (&raw const configure).cast());
            check("the settings for a frame in between", code)?;
            let code = (self.library.dispatch)(&mut self.context, (&raw const prepare).cast());
            check("the preparation of a frame in between", code)?;
            let code = (self.library.dispatch)(&mut self.context, (&raw const generate).cast());
            check("a frame in between", code)
        }
    }
}

impl Drop for Generator<'_> {
    /// The GPU has to be done with everything that was recorded.
    fn drop(&mut self) {
        // SAFETY: nobody else has the context.
        unsafe { (self.library.destroy)(&mut self.context, ptr::null()) };
    }
}
