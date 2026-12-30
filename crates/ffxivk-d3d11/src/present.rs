//! Shows finished frames in the game's window.
//!
//! The swap chain that the game has is the one of the system's DXGI, which is DXVK's. It takes care of the window and of
//! full screen, and asks the device for something that shows images; see [`crate::interfaces`].

use crate::{
    between::{self, Between},
    device,
    display::{AHEAD, BRIEF, Display, Frame, Image, PATIENCE, Place, SEMAPHORES, Shown},
    interfaces::{IDXGIVkSurfaceFactory, IDXGIVkSwapChain, IDXGIVkSwapChain_Impl},
    live::{BackBuffer, State, live},
    log,
    objects::{Body, address, body},
    overlay::{self, Canvas, Facts, Overlay, numbers},
    pacing::Pacer,
    pictures::Pictures,
    reshade,
    screen::{self, Clock},
    times::Part,
};
use ash::{khr, vk};
use ffxivk_backend::Result;
use ffxivk_gpu::{
    gpu::{LAYOUT, QUEUE_FAMILY},
    triangles::Onto,
};
use std::{
    collections::VecDeque,
    ffi::c_void,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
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

/// Whether there is a window that is the game's. Plugins can have more, which come later.
static HAS_MAIN: AtomicBool = AtomicBool::new(false);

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
    pictures: Pictures,
    is_main: bool,
    /// When the game began with the last frame.
    last: Option<Instant>,
    /// Only there once somebody wanted to see it, in the game's window.
    overlay: Option<Overlay>,
}

/// What images have to be made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Wants {
    /// The game wants its frames in time with the screen, which is not always possible.
    waits_for_screen: bool,
    /// There can be another frame in between.
    is_doubled: bool,
    /// Something is drawn over the finished frame. Without it, frames are only copied.
    has_overlay: bool,
}

impl Wants {
    /// Whether images that were made for others are good for these, too. New ones only for the end of an overlay would be a
    /// break for nothing.
    fn suits(self, made: Self) -> bool {
        let has_overlay = self.has_overlay || made.has_overlay;
        Self {
            has_overlay,
            ..self
        } == made
    }
}

// SAFETY: DXVK's factory only holds the window's handle and counts its references atomically. The lock lets one thread at a
// time have the rest.
unsafe impl Send for Window {}

struct Chain {
    /// None until everything is there. The thread has to end before the rest.
    display: Option<Display>,
    chain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    transform: vk::SurfaceTransformFlagBitsKHR,
    wants: Wants,
    /// We decide when frames are shown, and not the screen.
    is_paced: bool,
    images: Vec<vk::Image>,
    format: vk::Format,
    /// For the overlay. Empty if nobody wants one, or if the window's images do not allow it.
    views: Vec<vk::ImageView>,
    /// Signalled when the image is ready to be shown. One for each.
    drawn: Vec<vk::Semaphore>,
    /// Signalled when an image can be drawn to.
    acquired: Vec<vk::Semaphore>,
    /// How many images a frame can need: one, or another one for the frame in between.
    per_frame: usize,
    /// Images that nobody drew to yet.
    ready: VecDeque<Image>,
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
        let window = Window {
            back_buffer: back_buffer(&description)?,
            description,
            // SAFETY: as above.
            surface: unsafe { new_surface(&factory) }?,
            factory,
            surfaces: khr::surface::Instance::load(gpu.entry(), gpu.instance()),
            swap_chains: khr::swapchain::Device::load(gpu.instance(), gpu.device()),
            chain: None,
            is_stuck: false,
            pictures: Pictures::new(),
            is_main: !HAS_MAIN.swap(true, Ordering::Relaxed),
            last: None,
            overlay: None,
        };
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

impl Chain {
    /// Waits until as many images as this are ready, or until the window keeps the others for too long.
    fn wait(&mut self, count: usize) -> std::result::Result<(), vk::Result> {
        while self.ready.len() < count {
            let patience = if self.ready.is_empty() {
                PATIENCE
            } else {
                BRIEF
            };
            let Some(display) = &self.display else { break };
            let Some(image) = display.image(patience)? else {
                break;
            };
            self.ready.push_back(image);
        }
        Ok(())
    }
}

impl Window {
    /// Waits until the last frame was given to the window and the GPU is done, and frees the images.
    fn drop_chain(&mut self) {
        let Some(mut chain) = self.chain.take() else {
            return;
        };
        let display = chain.display.take();
        let ready = chain.ready.drain(..).map(|image| image.acquired);
        let unused = ready.chain(display.into_iter().flat_map(Display::end));
        let unused = unused.map(|semaphore| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        });
        let unused: Vec<_> = unused.collect();
        let nothing = [vk::SubmitInfo2::default().wait_semaphore_infos(&unused)];
        let gpu = live().device.gpu;
        // SAFETY: nobody else uses the queue in the meantime. The semaphores are those of images that the window gave, so they
        // are signalled or will be, and nothing else waits for them.
        let waited = unsafe {
            let queue = gpu.queue();
            let submitted = gpu
                .device()
                .queue_submit2(*queue, &nothing, vk::Fence::null());
            submitted.and_then(|()| gpu.device().queue_wait_idle(*queue))
        };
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
    /// Neither the GPU nor a thread uses it.
    unsafe fn destroy(&self, chain: Chain) {
        // SAFETY: the caller guarantees it.
        unsafe {
            for view in chain.views {
                live().device.gpu.device().destroy_image_view(view, None);
            }
            self.swap_chains.destroy_swapchain(chain.chain, None);
            for semaphore in chain.drawn.into_iter().chain(chain.acquired) {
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
    fn make_chain(&mut self, wants: Wants) -> Result<()> {
        self.drop_chain();
        if self.is_stuck {
            return Err("the window's old images are still there".into());
        }
        live().check()?;
        if self.surface == vk::SurfaceKHR::null() {
            // SAFETY: DXGI gave the factory for the window of this swap chain.
            self.surface = unsafe { new_surface(&self.factory) }?;
        }
        let made = self.new_chain(wants);
        if let Err(error) = &made
            && error.downcast_ref() == Some(&vk::Result::ERROR_SURFACE_LOST_KHR)
        {
            self.drop_surface();
        }
        self.chain = made?;
        Ok(())
    }

    fn new_chain(&self, wants: Wants) -> Result<Option<Chain>> {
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
            let mut usage = vk::ImageUsageFlags::TRANSFER_DST;
            if !limits.supported_usage_flags.contains(usage) {
                return Err("nothing can be copied to this window".into());
            }
            if wants.has_overlay {
                let drawn = vk::ImageUsageFlags::COLOR_ATTACHMENT;
                if limits.supported_usage_flags.contains(drawn) {
                    usage |= drawn;
                } else {
                    log::once("nothing can be drawn to this window, so there is no overlay");
                }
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
            let mode = if wants.waits_for_screen {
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
            // The screen decides already if frames wait for it.
            let is_paced = self.is_main && mode != vk::PresentModeKHR::FIFO;
            let mut state = live().state();
            let per_frame = match &mut state.between {
                Some(between) if self.is_main => {
                    if !is_paced {
                        log::once(
                            "the game waits for the screen, so there are no frames in between",
                        );
                    }
                    between.has_window = is_paced;
                    1 + usize::from(is_paced)
                }
                _ => 1,
            };
            let timeline = state.submitter.timeline();
            drop(state);
            // With the least that works, every frame can have to wait until the screen is done with an image. One that is held
            // back has another one, and so has the one after it.
            let held = if is_paced { AHEAD * per_frame } else { 0 };
            let images = limits.min_image_count.saturating_add(1).max(3) + held as u32;
            let images = images.min(most);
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
            let clock = if self.is_main {
                screen::forget();
                Clock::new()
            } else {
                None
            };
            let clock = clock.filter(|clock| clock.can(surface));
            let timed = clock.and_then(|clock| {
                let info = info.flags(Clock::FLAGS);
                let chain = self.swap_chains.create_swapchain(&info, None).ok()?;
                Some((chain, clock.watch(chain)))
            });
            let (chain, watch) = match timed {
                Some(timed) => timed,
                None => (self.swap_chains.create_swapchain(&info, None)?, None),
            };
            let mut made = Chain {
                display: None,
                chain,
                extent,
                transform: limits.current_transform,
                wants,
                is_paced,
                images: Vec::new(),
                format: format.format,
                views: Vec::new(),
                drawn: Vec::new(),
                acquired: Vec::new(),
                per_frame,
                ready: VecDeque::new(),
            };
            let is_drawn_to = usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let filled = self.fill(&mut made, is_drawn_to).and_then(|()| {
                Ok(Display::start(Shown {
                    swap_chains: self.swap_chains.clone(),
                    chain,
                    acquired: made.acquired.iter().copied().collect(),
                    timeline,
                    pacer: is_paced.then(Pacer::new),
                    watch,
                    per_frame,
                    ahead: 0,
                    waiting: VecDeque::new(),
                    fits: true,
                    is_main: self.is_main,
                })?)
            });
            match filled {
                Ok(display) => made.display = Some(display),
                Err(error) => {
                    self.destroy(made);
                    return Err(error);
                }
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
    fn fill(&self, chain: &mut Chain, is_drawn_to: bool) -> Result<()> {
        // SAFETY: the swap chain is alive.
        chain.images = unsafe { self.swap_chains.get_swapchain_images(chain.chain) }?;
        for _ in &chain.images {
            chain.drawn.push(semaphore()?);
        }
        for _ in 0..SEMAPHORES * chain.per_frame {
            chain.acquired.push(semaphore()?);
        }
        for image in chain.images.iter().filter(|_| is_drawn_to) {
            let info = vk::ImageViewCreateInfo::default()
                .image(*image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(chain.format)
                .subresource_range(WHOLE);
            // SAFETY: the image is one of a swap chain that allows this, in this format.
            let view = unsafe {
                let device = live().device.gpu.device();
                device.create_image_view(&info, None)
            };
            chain.views.push(view?);
        }
        Ok(())
    }

    /// The next images, as many as there are now, but not more than this. All of them are of the same swap chain.
    fn images(&mut self, count: usize, wants: Wants) -> Result<Vec<Image>> {
        let suits = |chain: &Chain| wants.suits(chain.wants);
        if !self.chain.as_ref().is_some_and(suits) {
            self.make_chain(wants)?;
        }
        // A window can change its size again and again, but not that quickly.
        const TRIES: usize = 3;
        for _ in 0..TRIES {
            // Otherwise, the window has no size.
            let Some(chain) = &mut self.chain else {
                return Ok(Vec::new());
            };
            // A new one can have less for each frame.
            let count = count.min(chain.per_frame);
            match chain.wait(count) {
                Ok(()) => {
                    let count = count.min(chain.ready.len());
                    if count == 0 {
                        log::once("a window keeps all its images, so frames are not shown");
                    }
                    return Ok(chain.ready.drain(..count).collect());
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.make_chain(wants)?,
                Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                    self.drop_surface();
                    self.make_chain(wants)?;
                }
                // The next frame gets new images.
                Err(error) => {
                    self.drop_chain();
                    return Err(error.into());
                }
            }
        }
        Ok(Vec::new())
    }

    /// When the game began with this frame, and for the one in between, half of the way to there from the last one. The second
    /// is `None` if there is nothing sensible in between.
    fn beginnings(&mut self, state: &mut State) -> (Option<Instant>, Option<Instant>) {
        if !self.is_main {
            return (None, None);
        }
        let begun = state.beginnings.take();
        let last = std::mem::replace(&mut self.last, begun);
        let between = begun.zip(last).and_then(|(begun, last)| {
            let took = begun - last;
            (took <= between::LONGEST).then(|| last + took / 2)
        });
        (begun, between)
    }

    fn present(&mut self, waits_for_screen: bool) -> Result<()> {
        self.pictures.frame(&self.back_buffer);
        // SAFETY: the back buffer is alive.
        let texture = unsafe { body(address(Some(&self.back_buffer))) };
        let Some((Body::Image(texture), _)) = texture else {
            return Err("the back buffer is not ours".into());
        };
        let mut state = live().state();
        let (begun, begun_between) = self.beginnings(&mut state);
        let between = if self.is_main {
            let size = [self.description.Width, self.description.Height];
            state.window = state.is_looking().then(|| BackBuffer {
                object: self.back_buffer.clone(),
                size,
            });
            state.make_between(texture)
        } else {
            None
        };
        // The GPU works on the frame while this waits for an image. A frame that nobody can see is still drawn, because later
        // ones use what it leaves behind.
        // SAFETY: this adds no commands.
        unsafe { state.submit(|_| Ok(()), &[], &[]) }?;
        let wants = Wants {
            waits_for_screen,
            is_doubled: self.is_main && state.between.is_some(),
            has_overlay: self.is_main && overlay::is_visible(),
        };
        drop(state);
        if self.is_main {
            numbers::turn(wants.has_overlay);
        }
        // What the images are made from, in order, and when the game began with it.
        let between = between.filter(|_| begun_between.is_some());
        let mut sources: Vec<_> = between
            .iter()
            .map(|between| (between.image(), begun_between))
            .chain([(texture.image(), begun)])
            .collect();
        let start = Instant::now();
        let images = match self.images(sources.len(), wants) {
            Ok(images) => images,
            Err(error) if live().is_loss(&*error) || live().problem().is_some() => {
                return Err(error);
            }
            Err(error) if error.is::<IncompatibleFormat>() => {
                live().state().end_frame()?;
                return Err(error);
            }
            Err(error) => {
                log::once(format_args!("a frame is not shown: {error}"));
                Vec::new()
            }
        };
        let mut state = live().state();
        state.submitter.times.add(Part::Image, start);
        let Some(chain) = self.chain.as_ref().filter(|_| !images.is_empty()) else {
            return state.end_frame();
        };
        // If there is only one image, it is for the frame itself.
        sources.drain(..sources.len() - images.len());
        let start = Instant::now();
        let overlay = if wants.has_overlay && !chain.views.is_empty() {
            let canvas = Canvas {
                extent: chain.extent,
                format: chain.format,
                is_srgb: is_srgb_format(chain.format),
            };
            let facts = Facts {
                has_generation: state.between.is_some() || state.parked.is_some(),
                wants_generation: Between::is_wanted().0,
                has_reshade: reshade::is_there(),
                wants_reshade: reshade::is_wanted(),
                waits_for_screen: !chain.is_paced,
            };
            let overlay = self.overlay.get_or_insert_with(Overlay::new);
            let drawing = overlay.paint(&mut state, canvas, facts, images.len() > 1);
            drawing.map(|drawing| (&*overlay, drawing))
        } else {
            None
        };
        state.submitter.times.add(Part::Build, start);
        let from = vk::Extent2D {
            width: self.description.Width,
            height: self.description.Height,
        };
        let record = |commands| {
            for ((source, _), image) in sources.iter().zip(&images) {
                let to = chain.images[image.index];
                // SAFETY: both images are alive, and nobody else uses the one of the window until it is shown. The drawing is
                // for this frame, and the view for this image.
                unsafe {
                    blit(commands, (*source, from), (to, chain.extent));
                    let mut now = COPIED;
                    if let Some((overlay, drawing)) = &overlay {
                        transition(commands, to, now, DRAWN);
                        now = DRAWN;
                        let onto = Onto {
                            view: chain.views[image.index],
                            layout: DRAWN.0,
                            extent: chain.extent,
                        };
                        overlay.record(commands, onto, drawing);
                    }
                    transition(commands, to, now, SHOWN);
                }
            }
            // The next frame draws to the back buffer again.
            // SAFETY: the command buffer is recording.
            unsafe { live().device.gpu.full_barrier(commands) };
            Ok(())
        };
        let waits: Vec<_> = images
            .iter()
            .map(|image| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(image.acquired)
                    .stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            })
            .collect();
        let signals: Vec<_> = images
            .iter()
            .map(|image| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(chain.drawn[image.index])
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        // SAFETY: the commands are valid, and the semaphores are used once.
        unsafe { state.submit(record, &waits, &signals) }?;
        if let Some(display) = &chain.display {
            let places = [Place::Between, Place::After];
            for (index, ((_, begun), image)) in sources.iter().zip(&images).enumerate() {
                display.show(Frame {
                    index: image.index,
                    drawn: chain.drawn[image.index],
                    number: state.submitted(),
                    begun: *begun,
                    place: if images.len() == 1 {
                        Place::Alone
                    } else {
                        places[index]
                    },
                });
            }
        }
        // The next frame gets new images.
        if images.iter().any(|image| !image.fits) && self.has_changed() {
            self.drop_chain();
        }
        state.next_frame()
    }
}

/// All of an image.
const WHOLE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// What an image of the window is used for: its layout, who uses it, and how.
type Stand = (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2);

/// Nobody needs what was there. The stage is the one that waits for the image.
const NEW: Stand = (
    vk::ImageLayout::UNDEFINED,
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::NONE,
);
const COPIED: Stand = (
    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);
const DRAWN: Stand = (
    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw(),
    ),
);
const SHOWN: Stand = (
    vk::ImageLayout::PRESENT_SRC_KHR,
    vk::PipelineStageFlags2::NONE,
    vk::AccessFlags2::NONE,
);

/// Lets an image of the window be used for something else.
///
/// # Safety
/// The command buffer is recording, outside of rendering, and the image is alive and used like that now.
unsafe fn transition(commands: vk::CommandBuffer, image: vk::Image, from: Stand, to: Stand) {
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(from.1)
        .src_access_mask(from.2)
        .dst_stage_mask(to.1)
        .dst_access_mask(to.2)
        .old_layout(from.0)
        .new_layout(to.0)
        .image(image)
        .subresource_range(WHOLE)];
    let info = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    let device = live().device.gpu.device();
    // SAFETY: the caller guarantees it.
    unsafe { device.cmd_pipeline_barrier2(commands, &info) };
}

/// Copies the back buffer to an image of the window, whose size can differ for a moment. The image is [`COPIED`] then.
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
    // SAFETY: the caller guarantees the command buffer and the images.
    unsafe {
        gpu.full_barrier(commands);
        transition(commands, to.0, NEW, COPIED);
        let info = vk::BlitImageInfo2::default()
            .src_image(from.0)
            .src_image_layout(LAYOUT)
            .dst_image(to.0)
            .dst_image_layout(COPIED.0)
            .regions(&region)
            .filter(filter);
        gpu.device().cmd_blit_image2(commands, &info);
    }
}

/// The back buffer of the game's window goes away. Neither the window nor the state is locked.
fn forget_window() {
    reshade::forget_window();
    let mut state = live().state();
    let old = (state.window.take(), std::mem::take(&mut state.scene));
    drop(state);
    drop(old);
}

impl Drop for Window {
    fn drop(&mut self) {
        if self.is_main {
            // ReShade only borrows the swap chain that this belongs to.
            forget_window();
        }
        self.drop_surface();
        if self.is_main {
            HAS_MAIN.store(false, Ordering::Relaxed);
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
        if self.window().is_main {
            forget_window();
        }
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
        // Both ask the swap chain for something of ours, so the window must not be locked.
        let is_main = self.window().is_main;
        if is_main {
            // SAFETY: neither is the state.
            unsafe {
                overlay::listen();
                if reshade::is_there() {
                    reshade::present();
                }
            }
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
