//! Frames in between from Apex Neural Rendering, a replacement for NVIDIA's library for them (NGX) that also runs on other GPUs.
//! It has no licence, so the user has to get it. This is for its version B20.
//!
//! Two faults of it decide how to use it. It gives nothing back when it is released, so whoever has a [`Generator`] keeps it for as
//! long as the process runs. And once it was used, the process ends with an error when its libraries are cleaned up.

use crate::{
    compute::{self, Image, Shader, Used},
    fsr::Result,
    ngx::{Parameters, SUCCESS, Status},
};
use ash::{Device, vk};
use libloading::{Library as Dll, os::windows};
use std::{
    ffi::{OsStr, c_void},
    ptr,
};

/// The number of frame generation among NVIDIA's features, and the version of the interface.
const FRAME_GENERATION: u32 = 11;
const VERSION: u32 = 0x15;
/// Of the pictures.
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// What the library wants depth and motion to be in.
pub const DEPTH: vk::Format = vk::Format::R32_SFLOAT;
pub const MOTION: vk::Format = vk::Format::R16G16_SFLOAT;

type Init = unsafe extern "system" fn(
    u64,
    *const u16,
    vk::Instance,
    vk::PhysicalDevice,
    vk::Device,
    vk::PFN_vkGetInstanceProcAddr,
    vk::PFN_vkGetDeviceProcAddr,
    u32,
    *const c_void,
) -> Status;
type Populate = unsafe extern "system" fn(*const Parameters) -> Status;
type Create = unsafe extern "system" fn(
    vk::Device,
    vk::CommandBuffer,
    u32,
    *const Parameters,
    *mut *mut c_void,
) -> Status;
type Evaluate = unsafe extern "system" fn(
    vk::CommandBuffer,
    *const c_void,
    *const Parameters,
    *const c_void,
) -> Status;

/// What the library is told about Vulkan.
#[derive(Clone, Copy)]
pub struct Vulkan<'a> {
    pub device: &'a Device,
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

pub struct Library {
    create: Create,
    evaluate: Evaluate,
    device: Device,
    inputs: Shader,
    dll: Dll,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Sizes {
    whole: [i32; 2],
    depth: [i32; 2],
    motion: [i32; 2],
    motion_scale: [f32; 2],
}
const _: () = assert!(size_of::<Sizes>() == 32);

/// The depth and the motion of a frame, as the game has them.
pub struct Scene {
    pub depth: Image,
    pub motion: Image,
    /// The parts of both that are drawn to, from their corner.
    pub depth_size: [u32; 2],
    pub motion_size: [u32; 2],
    /// Makes pixels of the finished picture of the motion.
    pub motion_scale: [f32; 2],
}

/// `NVSDK_NGX_Resource_VK`, for an image.
#[repr(C)]
struct Resource {
    view: vk::ImageView,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    format: vk::Format,
    width: u32,
    height: u32,
    /// 0 for an image.
    kind: i32,
    is_writable: bool,
}

/// Everything that a frame in between is made from, and where it goes. All have the size of the finished picture. The library can
/// remember its images, so these are always the same ones.
#[derive(Clone, Copy)]
pub struct Pictures {
    pub finished: Image,
    pub without_ui: Image,
    /// From [`Library::convert`].
    pub depth: Image,
    pub motion: Image,
    pub between: Image,
    /// The library also gives back the finished picture. Nobody needs that, but it wants a place for it.
    pub unused: Image,
}

/// Something that the library reads or writes.
struct Place {
    name: &'static str,
    resource: Resource,
    /// What the library believes the layout of the image to be.
    layout: vk::ImageLayout,
}

/// For one size. It has the frames before the current one, so it wants every frame, in order.
pub struct Generator {
    handle: *mut c_void,
    parameters: Box<Parameters>,
    places: [Place; 6],
    size: [u32; 2],
    frame: u32,
    has_last: bool,
}

// SAFETY: the library does not care which thread calls it, only that no two do at once.
unsafe impl Send for Generator {}
// SAFETY: as above, and only the functions are shared.
unsafe impl Send for Library {}

fn check(what: &str, status: Status) -> Result<()> {
    if status == SUCCESS {
        Ok(())
    } else {
        Err(format!("{what} of Apex returned {status:#x}").into())
    }
}

impl Library {
    /// # Safety
    /// This is Apex's `nvngx_dlssg.dll`, with its other files next to it. The device outlives it, and has what it needs: 16-bit
    /// floats, storage buffers with 16 bits, and control over the size of subgroups.
    pub unsafe fn load(path: &OsStr, folder: &[u16], vulkan: Vulkan<'_>) -> Result<Self> {
        let folder: Vec<u16> = folder.iter().copied().chain([0]).collect();
        let code = include_bytes!(concat!(env!("OUT_DIR"), "/flat_inputs.comp.spv"));
        // SAFETY: the caller guarantees the library, whose functions have these types, and the device. The shader reads two images
        // and writes to two.
        unsafe {
            let inputs = Shader::new(vulkan.device, code, [2, 2], size_of::<Sizes>() as u32)?;
            // Whatever it needs is next to it.
            let dll =
                windows::Library::load_with_flags(path, windows::LOAD_WITH_ALTERED_SEARCH_PATH)?;
            let dll = Dll::from(dll);
            let init: Init = *dll.get(b"NVSDK_NGX_VULKAN_Init_Ext2\0")?;
            let create = *dll.get(b"NVSDK_NGX_VULKAN_CreateFeature1\0")?;
            let evaluate = *dll.get(b"NVSDK_NGX_VULKAN_EvaluateFeature\0")?;
            let status = init(
                1,
                folder.as_ptr(),
                vulkan.instance,
                vulkan.physical,
                vulkan.device.handle(),
                vulkan.get_instance_proc_addr,
                vulkan.get_device_proc_addr,
                VERSION,
                ptr::null(),
            );
            check("the start", status)?;
            Ok(Self {
                create,
                evaluate,
                device: vulkan.device.clone(),
                inputs,
                dll,
            })
        }
    }

    /// Records what the generator needs before its first frame. This can take a second.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering, and runs before the first frame. The pictures have this size and
    /// stay alive until the process ends.
    pub unsafe fn generator(
        &self,
        commands: vk::CommandBuffer,
        size: [u32; 2],
        pictures: &Pictures,
    ) -> Result<Generator> {
        // Views stay as long as the generator, which is until the process ends.
        // SAFETY: the caller guarantees the pictures.
        let places = unsafe { self.places(size, pictures) }?;
        let parameters = Box::new(Parameters::new(|_| {}));
        // SAFETY: the library fills in what it can do, and the caller guarantees the rest.
        unsafe {
            let populate: Populate = *self
                .dll
                .get(b"NVSDK_NGX_VULKAN_PopulateParameters_Impl\0")?;
            check("what it can do", populate(&raw const *parameters))?;
            let [width, height] = size;
            for (name, value) in [
                ("CreationNodeMask", 1),
                ("VisibilityNodeMask", 1),
                ("Width", width),
                ("Height", height),
                ("DLSSG.Width", width),
                ("DLSSG.Height", height),
                ("DLSSG.BackbufferFormat", FORMAT.as_raw() as u32),
                ("DLSSG.InternalWidth", width),
                ("DLSSG.InternalHeight", height),
                ("DLSSG.DynamicResolution", 0),
            ] {
                parameters.put(name, value);
            }
            let mut handle = ptr::null_mut();
            let status = (self.create)(
                self.device.handle(),
                commands,
                FRAME_GENERATION,
                &raw const *parameters,
                &raw mut handle,
            );
            check("the creation", status)?;
            if handle.is_null() {
                return Err("Apex made nothing".into());
            }
            Ok(Generator {
                handle,
                parameters,
                places,
                size,
                frame: 0,
                has_last: false,
            })
        }
    }

    /// # Safety
    /// As for [`Self::generator`].
    unsafe fn places(&self, [width, height]: [u32; 2], pictures: &Pictures) -> Result<[Place; 6]> {
        use vk::ImageLayout as Layout;
        let place = |name, image: Image, layout| -> Result<Place> {
            // SAFETY: the caller guarantees the images.
            let view = unsafe { compute::view(&self.device, image) }?;
            let resource = Resource {
                view,
                image: image.image,
                range: compute::range(image.aspect),
                format: image.format,
                width,
                height,
                kind: 0,
                is_writable: layout == Layout::GENERAL,
            };
            Ok(Place {
                name,
                resource,
                layout,
            })
        };
        let read = Layout::SHADER_READ_ONLY_OPTIMAL;
        let copied = Layout::TRANSFER_DST_OPTIMAL;
        Ok([
            place("DLSSG.Backbuffer", pictures.finished, read)?,
            place("DLSSG.HUDLess", pictures.without_ui, copied)?,
            place("DLSSG.Depth", pictures.depth, copied)?,
            place("DLSSG.MVecs", pictures.motion, copied)?,
            place(
                "DLSSG.OutputInterpolated",
                pictures.between,
                Layout::GENERAL,
            )?,
            place("DLSSG.OutputReal", pictures.unused, Layout::GENERAL)?,
        ])
    }

    /// Records what makes the depth and the motion that [`Generator::generate`] wants, at the size of the finished picture.
    ///
    /// # Safety
    /// As for [`Shader::record`]. The results have the formats [`DEPTH`] and [`MOTION`].
    pub unsafe fn convert(
        &self,
        commands: vk::CommandBuffer,
        scene: &Scene,
        [depth, motion]: [Image; 2],
        size: [u32; 2],
    ) -> Result<Used> {
        let whole = |size: [u32; 2]| size.map(|length| length as i32);
        let sizes = Sizes {
            whole: whole(size),
            depth: whole(scene.depth_size),
            motion: whole(scene.motion_size),
            motion_scale: scene.motion_scale,
        };
        let images = [scene.depth, scene.motion, depth, motion];
        // SAFETY: the caller guarantees it.
        unsafe {
            self.inputs
                .record(commands, &images, compute::bytes(&sizes), size)
        }
    }
}

impl Generator {
    /// The next frame starts again, because the one before was left out.
    pub const fn forget(&mut self) {
        self.has_last = false;
    }

    /// Records what makes the frame between the last finished one and this one. Returns whether there was a last one: otherwise
    /// there is nothing in between.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering. The pictures are in the layout `GENERAL`, and nothing else uses them
    /// at the same time.
    pub unsafe fn generate(
        &mut self,
        library: &Library,
        commands: vk::CommandBuffer,
        fov_vertical: f32,
        near: f32,
        is_new: bool,
    ) -> Result<bool> {
        /// There is no farthest distance.
        const FAR: f32 = 10_000.0;
        for place in &self.places {
            let resource = ptr::from_ref(&place.resource).expose_provenance();
            self.parameters.put(place.name, resource);
        }
        let [width, height] = self.size;
        let has_last = self.has_last && !is_new;
        self.frame = self.frame.wrapping_add(1);
        for (name, value) in [
            ("DLSSG.MultiFrameCount", 1),
            ("DLSSG.MultiFrameIndex", 1),
            ("DLSSG.Reset", u32::from(!has_last)),
            ("DLSSG.DepthInverted", 1),
            ("DLSSG.CameraMotionIncluded", 1),
            ("DLSSG.ColorBuffersHDR", 0),
            ("DLSSG.MvecJittered", 0),
            ("DLSSG.MvecDilated", 0),
            ("DLSSG.OrthoProjection", 0),
            ("DLSSG.BackbufferFrameID", self.frame),
            ("DLSSG.NotRenderingGameFrames", 0),
        ] {
            self.parameters.put(name, value);
        }
        for (name, value) in [
            ("DLSSG.MvecScaleX", 1.0),
            ("DLSSG.MvecScaleY", 1.0),
            ("DLSSG.JitterOffsetX", 0.0),
            ("DLSSG.JitterOffsetY", 0.0),
            ("DLSSG.CameraNear", near),
            ("DLSSG.CameraFar", FAR),
            ("DLSSG.CameraFOV", fov_vertical),
            ("DLSSG.CameraAspectRatio", width as f32 / height as f32),
        ] {
            self.parameters.put(name, value);
        }
        let device = &library.device;
        // SAFETY: the caller guarantees it, the images are in the layouts that the library wants, and the resources stay where they
        // are until it returns.
        let status = unsafe {
            self.turn(device, commands, false);
            let status = (library.evaluate)(
                commands,
                self.handle,
                &raw const *self.parameters,
                ptr::null(),
            );
            // Also after a failure: everybody else counts on the layout.
            self.turn(device, commands, true);
            status
        };
        self.has_last = status == SUCCESS;
        check("a frame in between", status)?;
        Ok(has_last)
    }

    /// Changes the layouts to those of the library, or back.
    ///
    /// # Safety
    /// As for [`Self::generate`].
    unsafe fn turn(&self, device: &Device, commands: vk::CommandBuffer, is_back: bool) {
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        let write = vk::AccessFlags2::MEMORY_WRITE;
        let barriers = self.places.each_ref().map(|place| {
            let general = vk::ImageLayout::GENERAL;
            let [from, to] = if is_back {
                [place.layout, general]
            } else {
                [general, place.layout]
            };
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(stage)
                .src_access_mask(write)
                .dst_stage_mask(stage)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | write)
                .old_layout(from)
                .new_layout(to)
                .image(place.resource.image)
                .subresource_range(place.resource.range)
        });
        let info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        // SAFETY: the caller guarantees it.
        unsafe { device.cmd_pipeline_barrier2(commands, &info) };
    }
}
