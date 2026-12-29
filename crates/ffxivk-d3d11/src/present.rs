//! Shows finished frames in the game's window.
//!
//! The swap chain that the game has is the one of the system's DXGI, which is DXVK's. It takes care of the window and of
//! full screen, and asks the device for something that shows images; see [`crate::interfaces`].

use crate::{
    device,
    interfaces::{IDXGIVkSurfaceFactory, IDXGIVkSwapChain, IDXGIVkSwapChain_Impl},
    live::live,
    log,
    objects::{Body, address, body},
    pictures::Pictures,
    times::Part,
};
use ash::{khr, vk};
use ffxivk_backend::Result;
use ffxivk_gpu::gpu::{LAYOUT, QUEUE_FAMILY};
use std::{
    ffi::c_void,
    sync::{Mutex, MutexGuard, PoisonError, atomic::Ordering},
    time::Instant,
};
use windows::{
    Win32::{
        Foundation::{E_INVALIDARG, E_POINTER, HANDLE, RECT, S_OK},
        Graphics::{
            Direct3D11::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{GUID, HRESULT, Interface, implement},
};

#[implement(IDXGIVkSwapChain)]
pub struct Presenter {
    adapter: IDXGIAdapter,
    window: Mutex<Window>,
}

/// The game's back buffer, and the images of the window that it is copied to.
struct Window {
    description: DXGI_SWAP_CHAIN_DESC1,
    back_buffer: ID3D11Texture2D,
    factory: IDXGIVkSurfaceFactory,
    /// Null after the system took it away, as it can when a screen is switched off.
    surface: vk::SurfaceKHR,
    surfaces: khr::surface::Instance,
    swap_chains: khr::swapchain::Device,
    chain: Option<Chain>,
    /// Waiting for the GPU failed, so nobody knows for how long it uses the images that were there. They stay for good, and
    /// so does what belongs to them.
    is_stuck: bool,
    /// Signalled when an image can be drawn to. One for each frame that can be under way, and one more.
    acquired: Vec<vk::Semaphore>,
    presents: usize,
    pictures: Pictures,
}

// SAFETY: DXVK's factory only holds the window's handle and counts its references atomically. The lock lets one thread at a
// time have the rest.
unsafe impl Send for Window {}

struct Chain {
    chain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    transform: vk::SurfaceTransformFlagBitsKHR,
    /// What the game asked for, which is not always possible.
    waits_for_screen: bool,
    images: Vec<vk::Image>,
    /// Signalled when the image is ready to be shown. One for each.
    drawn: Vec<vk::Semaphore>,
}

/// A window without any area still has a back buffer.
fn at_least_one(mut description: DXGI_SWAP_CHAIN_DESC1) -> DXGI_SWAP_CHAIN_DESC1 {
    description.Width = description.Width.max(1);
    description.Height = description.Height.max(1);
    description
}

fn back_buffer(description: &DXGI_SWAP_CHAIN_DESC1) -> Result<ID3D11Texture2D> {
    let device = device::device().ok_or("no device")?;
    let bind = D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0;
    let texture = D3D11_TEXTURE2D_DESC {
        Width: description.Width,
        Height: description.Height,
        MipLevels: 1,
        ArraySize: 1,
        Format: description.Format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: bind as u32,
        ..D3D11_TEXTURE2D_DESC::default()
    };
    let mut made = None;
    // SAFETY: the pointers lead to variables here.
    unsafe { device.CreateTexture2D(&texture, None, Some(&mut made)) }?;
    let made = made.ok_or("no back buffer")?;
    // SAFETY: it is alive.
    let is_ours = unsafe { matches!(body(address(Some(&made))), Some((Body::Image(_), _))) };
    is_ours
        .then_some(made)
        .ok_or_else(|| "a back buffer of this size or format".into())
}

/// # Safety
/// The factory is that of a window that exists.
unsafe fn new_surface(factory: &IDXGIVkSurfaceFactory) -> Result<vk::SurfaceKHR> {
    let gpu = live().device.gpu;
    let mut surface = vk::SurfaceKHR::null();
    // SAFETY: the caller guarantees the factory, and the handles belong together.
    let made =
        unsafe { factory.CreateSurface(gpu.instance().handle(), gpu.physical(), &mut surface) };
    vk::Result::from_raw(made).result()?;
    Ok(surface)
}

impl Presenter {
    /// # Safety
    /// `surfaces` is an `IDXGIVkSurfaceFactory`.
    pub unsafe fn new(
        adapter: IDXGIAdapter,
        surfaces: *mut c_void,
        description: DXGI_SWAP_CHAIN_DESC1,
    ) -> Result<Self> {
        let description = at_least_one(description);
        log::write(format_args!(
            "a swap chain of {}x{} in the format {}",
            description.Width, description.Height, description.Format.0
        ));
        let gpu = live().device.gpu;
        // SAFETY: the caller guarantees it.
        let factory = unsafe { IDXGIVkSurfaceFactory::from_raw_borrowed(&surfaces) };
        let factory = factory.ok_or("no factory for surfaces")?.clone();
        let mut window = Window {
            back_buffer: back_buffer(&description)?,
            description,
            // SAFETY: as above.
            surface: unsafe { new_surface(&factory) }?,
            factory,
            surfaces: khr::surface::Instance::load(gpu.entry(), gpu.instance()),
            swap_chains: khr::swapchain::Device::load(gpu.instance(), gpu.device()),
            chain: None,
            is_stuck: false,
            acquired: Vec::new(),
            presents: 0,
            pictures: Pictures::new(),
        };
        // If one fails, the window frees the others.
        for _ in 0..=ffxivk_backend::device::FRAMES {
            window.acquired.push(semaphore()?);
        }
        Ok(Self {
            adapter,
            window: Mutex::new(window),
        })
    }

    fn window(&self) -> MutexGuard<'_, Window> {
        self.window.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn semaphore() -> Result<vk::Semaphore> {
    let device = live().device.gpu.device();
    // SAFETY: the info is complete.
    Ok(unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?)
}

#[derive(Debug)]
struct IncompatibleFormat;

impl std::fmt::Display for IncompatibleFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the window has no compatible format")
    }
}

impl std::error::Error for IncompatibleFormat {}

const fn is_srgb_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
            | vk::Format::R8G8B8_SRGB
            | vk::Format::B8G8R8_SRGB
    )
}

impl Window {
    /// Waits for the GPU, and frees the images.
    fn drop_chain(&mut self) {
        let Some(chain) = self.chain.take() else {
            return;
        };
        let gpu = live().device.gpu;
        // SAFETY: nobody else uses the queue in the meantime.
        let waited = unsafe { gpu.device().queue_wait_idle(*gpu.queue()) };
        if let Err(error) = waited {
            live().lose(&error);
            // A lost device does nothing any more.
            self.is_stuck |= error != vk::Result::ERROR_DEVICE_LOST;
        }
        if !self.is_stuck {
            // SAFETY: nothing is under way.
            unsafe { self.destroy(chain) };
        }
    }

    /// # Safety
    /// The GPU does not use it.
    unsafe fn destroy(&self, chain: Chain) {
        // SAFETY: the caller guarantees it.
        unsafe {
            self.swap_chains.destroy_swapchain(chain.chain, None);
            for semaphore in chain.drawn {
                live()
                    .device
                    .gpu
                    .device()
                    .destroy_semaphore(semaphore, None);
            }
        }
    }

    /// The next images get a new surface.
    fn drop_surface(&mut self) {
        self.drop_chain();
        if !self.is_stuck {
            // SAFETY: nothing is left of it.
            unsafe { self.surfaces.destroy_surface(self.surface, None) };
        }
        self.surface = vk::SurfaceKHR::null();
    }

    /// The size that images should have. Some windows take the size of their images.
    fn extent(&self, limits: &vk::SurfaceCapabilitiesKHR) -> vk::Extent2D {
        if limits.current_extent.width != u32::MAX {
            return limits.current_extent;
        }
        let (least, most) = (limits.min_image_extent, limits.max_image_extent);
        let DXGI_SWAP_CHAIN_DESC1 { Width, Height, .. } = self.description;
        vk::Extent2D {
            width: Width.min(most.width).max(least.width),
            height: Height.min(most.height).max(least.height),
        }
    }

    /// Whether other images would fit the window better. Some drivers say that images do not fit even if nothing would.
    fn has_changed(&self) -> bool {
        let physical = live().device.gpu.physical();
        // SAFETY: the surface is alive.
        let limits = unsafe {
            self.surfaces
                .get_physical_device_surface_capabilities(physical, self.surface)
        };
        self.chain
            .as_ref()
            .zip(limits.ok())
            .is_none_or(|(chain, limits)| {
                chain.extent != self.extent(&limits) || chain.transform != limits.current_transform
            })
    }

    /// Makes images for the window as it is now. There are none while it has no size.
    fn make_chain(&mut self, waits_for_screen: bool) -> Result<()> {
        self.drop_chain();
        if self.is_stuck {
            return Err("the window's old images are still there".into());
        }
        live().check()?;
        if self.surface == vk::SurfaceKHR::null() {
            // SAFETY: DXGI gave the factory for the window of this swap chain.
            self.surface = unsafe { new_surface(&self.factory) }?;
        }
        let made = self.new_chain(waits_for_screen);
        if let Err(error) = &made
            && error.downcast_ref() == Some(&vk::Result::ERROR_SURFACE_LOST_KHR)
        {
            self.drop_surface();
        }
        self.chain = made?;
        Ok(())
    }

    fn new_chain(&self, waits_for_screen: bool) -> Result<Option<Chain>> {
        let gpu = live().device.gpu;
        // SAFETY: the surface and the device are alive.
        unsafe {
            let (physical, surface) = (gpu.physical(), self.surface);
            let can = self.surfaces.get_physical_device_surface_support(
                physical,
                QUEUE_FAMILY,
                surface,
            )?;
            if !can {
                return Err("the queue cannot show images in this window".into());
            }
            let limits = self
                .surfaces
                .get_physical_device_surface_capabilities(physical, surface)?;
            let extent = self.extent(&limits);
            if extent.width == 0 || extent.height == 0 {
                return Ok(None);
            }
            let usage = vk::ImageUsageFlags::TRANSFER_DST;
            if !limits.supported_usage_flags.contains(usage) {
                return Err("nothing can be copied to this window".into());
            }
            // The game's picture has no holes, whatever its alpha says.
            use vk::CompositeAlphaFlagBitsKHR as Alpha;
            let alpha = [Alpha::OPAQUE, Alpha::INHERIT]
                .into_iter()
                .find(|alpha| limits.supported_composite_alpha.contains(alpha.bitmask()))
                .ok_or("the window is always transparent")?;
            let formats = self
                .surfaces
                .get_physical_device_surface_formats(physical, surface)?;
            let is_srgb = matches!(
                self.description.Format,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            );
            let wanted = match self.description.Format {
                DXGI_FORMAT_R10G10B10A2_UNORM => [
                    vk::Format::A2B10G10R10_UNORM_PACK32,
                    vk::Format::A2R10G10B10_UNORM_PACK32,
                ],
                // The copy to the window makes light of these, so it has to go back, too.
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                    [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB]
                }
                _ => [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM],
            };
            let format = wanted
                .iter()
                .find_map(|wanted| {
                    formats.iter().find(|format| {
                        format.format == *wanted
                            && format.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                    })
                })
                .or_else(|| {
                    // `COLOR_ATTACHMENT_BLEND` is never supported on integer formats in Vulkan, so requiring both guarantees
                    // a non-integer blit destination.
                    let features = vk::FormatFeatureFlags2::BLIT_DST
                        | vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND;
                    formats.iter().find(|format| {
                        format.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                            && is_srgb_format(format.format) == is_srgb
                            && gpu.supports(format.format, features)
                    })
                })
                .ok_or(IncompatibleFormat)?;
            let modes = self
                .surfaces
                .get_physical_device_surface_present_modes(physical, surface)?;
            let mode = if waits_for_screen {
                vk::PresentModeKHR::FIFO
            } else {
                [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                    .into_iter()
                    .find(|mode| modes.contains(mode))
                    .unwrap_or(vk::PresentModeKHR::FIFO)
            };
            let most = if limits.max_image_count == 0 {
                u32::MAX
            } else {
                limits.max_image_count
            };
            // With the least that works, every frame can have to wait until the screen is done with an image.
            let images = limits.min_image_count.saturating_add(1).max(3).min(most);
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(images)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(usage)
                .pre_transform(limits.current_transform)
                .composite_alpha(alpha)
                .present_mode(mode)
                .clipped(true);
            let mut made = Chain {
                chain: self.swap_chains.create_swapchain(&info, None)?,
                extent,
                transform: limits.current_transform,
                waits_for_screen,
                images: Vec::new(),
                drawn: Vec::new(),
            };
            if let Err(error) = self.fill(&mut made) {
                self.destroy(made);
                return Err(error);
            }
            log::write(format_args!(
                "{} images of {}x{}, {:?}, {mode:?}",
                made.images.len(),
                extent.width,
                extent.height,
                format.format
            ));
            Ok(Some(made))
        }
    }

    /// Gets the images of a new swap chain.
    fn fill(&self, chain: &mut Chain) -> Result<()> {
        // SAFETY: the swap chain is alive.
        chain.images = unsafe { self.swap_chains.get_swapchain_images(chain.chain) }?;
        for _ in &chain.images {
            chain.drawn.push(semaphore()?);
        }
        Ok(())
    }

    /// The number of the next image, the semaphore that says when it can be used, and whether it still fits the window.
    /// `None` if that has no size.
    fn acquire(&mut self, waits_for_screen: bool) -> Result<Option<(usize, vk::Semaphore, bool)>> {
        let fits = |chain: &Chain| chain.waits_for_screen == waits_for_screen;
        if !self.chain.as_ref().is_some_and(fits) {
            self.make_chain(waits_for_screen)?;
        }
        self.presents += 1;
        let acquired = self.acquired[self.presents % self.acquired.len()];
        // A window can change its size again and again, but not that quickly.
        const TRIES: usize = 3;
        for _ in 0..TRIES {
            let Some(chain) = &self.chain else {
                return Ok(None);
            };
            // SAFETY: the GPU is done with the present that had this semaphore, because fewer frames can be under way.
            let next = unsafe {
                self.swap_chains.acquire_next_image(
                    chain.chain,
                    u64::MAX,
                    acquired,
                    vk::Fence::null(),
                )
            };
            match next {
                Ok((index, is_loose)) => return Ok(Some((index as usize, acquired, !is_loose))),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.make_chain(waits_for_screen)?,
                Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                    self.drop_surface();
                    self.make_chain(waits_for_screen)?;
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(None)
    }

    fn present(&mut self, waits_for_screen: bool) -> Result<()> {
        self.pictures.frame(&self.back_buffer);
        // SAFETY: the back buffer is alive.
        let texture = unsafe { body(address(Some(&self.back_buffer))) };
        let Some((Body::Image(texture), _)) = texture else {
            return Err("the back buffer is not ours".into());
        };
        // The GPU works on the frame while this waits for an image. A frame that nobody can see is still drawn, because later
        // ones use what it leaves behind.
        // SAFETY: this adds no commands.
        unsafe { live().state().submit(|_| Ok(()), &[], &[]) }?;
        let start = Instant::now();
        let next = match self.acquire(waits_for_screen) {
            Ok(next) => next,
            Err(error) if live().is_loss(&*error) || live().problem().is_some() => {
                return Err(error);
            }
            Err(error) if error.is::<IncompatibleFormat>() => {
                live().state().end_frame()?;
                return Err(error);
            }
            Err(error) => {
                log::once(format_args!("a frame is not shown: {error}"));
                None
            }
        };
        let mut state = live().state();
        state.submitter.times.add(Part::Image, start);
        let gpu = live().device.gpu;
        let Some(((index, acquired, fits), chain)) = next.zip(self.chain.as_ref()) else {
            return state.end_frame();
        };
        let from = vk::Extent2D {
            width: self.description.Width,
            height: self.description.Height,
        };
        let record = |commands| {
            // SAFETY: both images are alive, and nobody else uses the one of the window until it is shown.
            unsafe {
                blit(
                    commands,
                    (texture.image(), from),
                    (chain.images[index], chain.extent),
                )
            };
            Ok(())
        };
        let drawn = chain.drawn[index];
        let waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(acquired)
            .stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(drawn)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        // SAFETY: the commands are valid, and the semaphores are used once.
        let shown = unsafe {
            state.submit(record, &waits, &signals)?;
            let (chains, indices, waits) = ([chain.chain], [index as u32], [drawn]);
            let info = vk::PresentInfoKHR::default()
                .wait_semaphores(&waits)
                .swapchains(&chains)
                .image_indices(&indices);
            self.swap_chains.queue_present(*gpu.queue(), &info)
        };
        match shown {
            Ok(false) if fits => {}
            // The next frame gets new images.
            Ok(_) => {
                if self.has_changed() {
                    self.drop_chain();
                }
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.drop_chain(),
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => self.drop_surface(),
            Err(error @ vk::Result::ERROR_DEVICE_LOST) => return Err(error.into()),
            Err(error) => {
                log::once(format_args!("a frame is not shown: {error}"));
                self.drop_chain();
            }
        }
        state.next_frame()
    }
}

/// Copies the back buffer to an image of the window, whose size can differ for a moment.
///
/// # Safety
/// The command buffer is recording, outside of rendering, and both images are alive.
unsafe fn blit(
    commands: vk::CommandBuffer,
    from: (vk::Image, vk::Extent2D),
    to: (vk::Image, vk::Extent2D),
) {
    let gpu = live().device.gpu;
    let layers = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    let transition = |old, new, stage, access| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(stage)
            .dst_access_mask(access)
            .old_layout(old)
            .new_layout(new)
            .image(to.0)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
    };
    const TARGET: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    let corners = |extent: vk::Extent2D| {
        let end = vk::Offset3D {
            x: extent.width as i32,
            y: extent.height as i32,
            z: 1,
        };
        [vk::Offset3D::default(), end]
    };
    let region = [vk::ImageBlit2::default()
        .src_subresource(layers)
        .src_offsets(corners(from.1))
        .dst_subresource(layers)
        .dst_offsets(corners(to.1))];
    let filter = if from.1 == to.1 {
        vk::Filter::NEAREST
    } else {
        vk::Filter::LINEAR
    };
    // SAFETY: the caller guarantees the command buffer and the images. The stage of the first transition is the one that
    // waits for the image.
    unsafe {
        gpu.full_barrier(commands);
        let first = [transition(
            vk::ImageLayout::UNDEFINED,
            TARGET,
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        )];
        let info = vk::DependencyInfo::default().image_memory_barriers(&first);
        gpu.device().cmd_pipeline_barrier2(commands, &info);
        let info = vk::BlitImageInfo2::default()
            .src_image(from.0)
            .src_image_layout(LAYOUT)
            .dst_image(to.0)
            .dst_image_layout(TARGET)
            .regions(&region)
            .filter(filter);
        gpu.device().cmd_blit_image2(commands, &info);
        let last = [transition(
            TARGET,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
        )];
        let info = vk::DependencyInfo::default().image_memory_barriers(&last);
        gpu.device().cmd_pipeline_barrier2(commands, &info);
        // The next frame draws to the back buffer again.
        gpu.full_barrier(commands);
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        self.drop_surface();
        if self.is_stuck {
            return;
        }
        let gpu = live().device.gpu;
        for semaphore in self.acquired.drain(..) {
            // SAFETY: nothing uses it any more, because dropping the images waited for the GPU.
            unsafe { gpu.device().destroy_semaphore(semaphore, None) };
        }
    }
}

impl IDXGIVkSwapChain_Impl for Presenter_Impl {
    unsafe fn GetDesc(&self, to: *mut DXGI_SWAP_CHAIN_DESC1) -> HRESULT {
        if to.is_null() {
            return E_POINTER;
        }
        // SAFETY: DXGI gives a valid pointer.
        unsafe { to.write(self.window().description) };
        S_OK
    }

    unsafe fn GetAdapter(&self, kind: *const GUID, to: *mut *mut c_void) -> HRESULT {
        // SAFETY: DXGI gives valid pointers.
        unsafe { self.adapter.query(kind, to) }
    }

    unsafe fn GetDevice(&self, kind: *const GUID, to: *mut *mut c_void) -> HRESULT {
        // SAFETY: as above.
        device::device().map_or(E_POINTER, |device| unsafe { device.query(kind, to) })
    }

    unsafe fn GetImage(&self, _: u32, kind: *const GUID, to: *mut *mut c_void) -> HRESULT {
        // SAFETY: as above.
        unsafe { self.window().back_buffer.query(kind, to) }
    }

    unsafe fn GetImageIndex(&self) -> u32 {
        0
    }

    unsafe fn GetFrameLatency(&self) -> u32 {
        live().latency.load(Ordering::Relaxed) as u32
    }

    unsafe fn GetFrameLatencyEvent(&self) -> HANDLE {
        HANDLE::default()
    }

    unsafe fn ChangeProperties(
        &self,
        description: *const DXGI_SWAP_CHAIN_DESC1,
        _: *const u32,
        _: *const *mut c_void,
    ) -> HRESULT {
        // SAFETY: as above.
        let Some(description) = (unsafe { description.as_ref() }).copied() else {
            return E_POINTER;
        };
        let description = at_least_one(description);
        let mut window = self.window();
        if let Some(problem) = live().problem() {
            return problem;
        }
        match back_buffer(&description) {
            Ok(back_buffer) => {
                window.back_buffer = back_buffer;
                window.description = description;
                window.drop_chain();
                live().problem().unwrap_or(S_OK)
            }
            Err(error) => {
                log::write(format_args!("no back buffer: {error}"));
                live().problem().unwrap_or(E_INVALIDARG)
            }
        }
    }

    unsafe fn SetPresentRegion(&self, _: *const RECT) -> HRESULT {
        S_OK
    }

    unsafe fn SetGammaControl(&self, count: u32, _: *const DXGI_RGB) -> HRESULT {
        if count != 0 {
            log::once("a gamma curve, which is not used");
        }
        S_OK
    }

    unsafe fn SetFrameLatency(&self, frames: u32) -> HRESULT {
        log::once(format_args!("at most {frames} frames of latency"));
        live()
            .latency
            .store(frames.max(1) as usize, Ordering::Relaxed);
        S_OK
    }

    unsafe fn Present(
        &self,
        interval: u32,
        flags: u32,
        _: *const DXGI_PRESENT_PARAMETERS,
    ) -> HRESULT {
        if let Some(problem) = live().problem() {
            return problem;
        }
        if flags & DXGI_PRESENT_TEST.0 != 0 {
            return S_OK;
        }
        if let Err(error) = self.window().present(interval != 0) {
            log::once(format_args!("a frame is not shown: {error}"));
            if live().is_loss(&*error) {
                return live().problem().unwrap_or(DXGI_ERROR_DEVICE_REMOVED);
            }
            if error.is::<IncompatibleFormat>() {
                return DXGI_ERROR_UNSUPPORTED;
            }
        }
        live().problem().unwrap_or(S_OK)
    }

    unsafe fn CheckColorSpaceSupport(&self, space: DXGI_COLOR_SPACE_TYPE) -> u32 {
        if space == DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 {
            DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32
        } else {
            0
        }
    }

    unsafe fn SetColorSpace(&self, _: DXGI_COLOR_SPACE_TYPE) -> HRESULT {
        S_OK
    }

    unsafe fn SetHDRMetaData(&self, _: *const c_void) -> HRESULT {
        S_OK
    }
}
