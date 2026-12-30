//! FSR upscaling from AMD's library.

use crate::ffx::{self, Context, Dimensions, Header, Message};
use libloading::Library as Dll;
use std::{
    error::Error,
    ffi::{CStr, OsStr, c_char},
    ptr,
};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub struct Library {
    create: ffx::CreateContext,
    pub(crate) destroy: ffx::DestroyContext,
    pub(crate) configure: ffx::Configure,
    query: ffx::Query,
    pub(crate) dispatch: ffx::Dispatch,
    _dll: Dll,
}

/// One of the versions of FSR that a library has.
#[derive(Debug, Clone)]
pub struct Version {
    pub id: u64,
    pub name: String,
}

pub(crate) fn check(what: &str, code: u32) -> Result<()> {
    if code == ffx::OK {
        Ok(())
    } else {
        Err(format!("{what} returned {code}").into())
    }
}

impl Library {
    /// # Safety
    /// This is `amd_fidelityfx_upscaler_vk.dll` or `amd_fidelityfx_framegeneration_vk.dll` of AMD's SDK 2.
    pub unsafe fn load(path: &OsStr) -> Result<Self> {
        // SAFETY: the caller guarantees the library, whose exports have the types in `ffx`.
        unsafe {
            let dll = Dll::new(path)?;
            Ok(Self {
                create: *dll.get(b"ffxCreateContext\0")?,
                destroy: *dll.get(b"ffxDestroyContext\0")?,
                configure: *dll.get(b"ffxConfigure\0")?,
                query: *dll.get(b"ffxQuery\0")?,
                dispatch: *dll.get(b"ffxDispatch\0")?,
                _dll: dll,
            })
        }
    }

    /// The versions that the library offers for this device, the newest first. `create_kind` says of what:
    /// [`ffx::CREATE_UPSCALE`] or [`ffx::CREATE_FRAME_GENERATION`].
    ///
    /// # Safety
    /// The device is alive.
    pub unsafe fn versions(
        &self,
        device: &ffx::DeviceContext,
        create_kind: u64,
    ) -> Result<Vec<Version>> {
        let mut count = 0;
        let mut query = ffx::QueryVersions {
            header: Header::new(ffx::QUERY_VERSIONS),
            create_kind,
            device: ptr::from_ref(device).cast(),
            count: &mut count,
            ids: ptr::null_mut(),
            names: ptr::null_mut(),
        };
        // SAFETY: the first call asks for the count, and the second gets arrays of that length. The names are the
        // library's own strings.
        unsafe {
            let ask = |query: &mut ffx::QueryVersions| {
                let code = (self.query)(ptr::null_mut(), ptr::from_mut(query).cast());
                check("the query for versions", code)
            };
            ask(&mut query)?;
            if *query.count == 0 {
                return Ok(Vec::new());
            }
            let mut ids = vec![0; *query.count as usize];
            let mut names = vec![ptr::null::<c_char>(); ids.len()];
            query.ids = ids.as_mut_ptr();
            query.names = names.as_mut_ptr();
            ask(&mut query)?;
            let name = |name: *const c_char| {
                (!name.is_null()).then(|| CStr::from_ptr(name).to_string_lossy().into_owned())
            };
            let versions = ids.into_iter().zip(names).map(|(id, text)| Version {
                id,
                name: name(text).unwrap_or_default(),
            });
            Ok(versions.collect())
        }
    }

    /// # Safety
    /// The device is alive for as long as the result is, and it has what the library needs:
    /// `VK_KHR_compute_shader_derivatives`, and `VK_KHR_cooperative_matrix` if the GPU has it.
    pub unsafe fn upscaler<'a>(
        &'a self,
        device: ffx::DeviceContext,
        options: &Options,
    ) -> Result<Upscaler<'a>> {
        // Built from the tail up: a descriptor must not change once the one before it points at it.
        let mut api_version = ffx::CreateUpscaleVersion {
            header: Header::new(ffx::CREATE_UPSCALE_VERSION),
            version: ffx::UPSCALER_VERSION,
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
        let mut create = ffx::CreateUpscale {
            header: Header {
                kind: ffx::CREATE_UPSCALE,
                next: (&raw mut backend).cast(),
            },
            flags: options.flags,
            max_render_size: options.render,
            max_upscale_size: options.display,
            message: options.message,
        };
        // SAFETY: the chain lives until the call returns, and the caller guarantees the device.
        let context = unsafe { self.context((&raw mut create).cast()) }?;
        Ok(Upscaler {
            library: self,
            context,
        })
    }

    /// # Safety
    /// The chain of descriptors is valid, and so is the device in it.
    pub(crate) unsafe fn context(&self, create: *mut Header) -> Result<Context> {
        let mut context: Context = ptr::null_mut();
        // SAFETY: the caller guarantees it.
        let code = unsafe { (self.create)(&mut context, create, ptr::null()) };
        check("the creation of an effect", code)?;
        Ok(context)
    }
}

pub struct Options {
    /// [`Version::id`]
    pub version: u64,
    /// [`ffx::create_flags`]
    pub flags: u32,
    /// The largest size that is drawn.
    pub render: Dimensions,
    pub display: Dimensions,
    pub message: Option<Message>,
}

/// Has the frames before the current one, so it wants every frame, in order.
pub struct Upscaler<'a> {
    library: &'a Library,
    context: Context,
}

// SAFETY: the library does not care which thread calls it, only that no two do at once.
unsafe impl Send for Upscaler<'_> {}

impl Upscaler<'_> {
    /// After how many frames the jitter repeats.
    pub fn jitter_phases(&mut self, render_width: u32, display_width: u32) -> Result<i32> {
        let mut count = 0;
        let mut query = ffx::QueryJitterPhaseCount {
            header: Header::new(ffx::QUERY_JITTER_PHASE_COUNT),
            render_width,
            display_width,
            count: &mut count,
        };
        // SAFETY: the query points at a number that is alive.
        let code = unsafe { (self.library.query)(&mut self.context, (&raw mut query).cast()) };
        check("the query for jitter", code)?;
        Ok(count)
    }

    /// What it has to have, and what it uses if it is there. Both are bits of [`ffx::inputs`].
    pub fn inputs(&mut self) -> Result<(u64, u64)> {
        let mut query = ffx::QueryResourceRequirements {
            header: Header::new(ffx::QUERY_RESOURCE_REQUIREMENTS),
            required: 0,
            optional: 0,
        };
        // SAFETY: the library only writes to the query.
        let code = unsafe { (self.library.query)(&mut self.context, (&raw mut query).cast()) };
        check("the query for inputs", code)?;
        Ok((query.required, query.optional))
    }

    /// Records the work for one frame. It binds descriptors and pipelines of its own.
    ///
    /// # Safety
    /// The command buffer is recording, outside of rendering. The images are alive until the GPU is done, in the states
    /// that they are given with, and nothing else uses them at the same time.
    pub unsafe fn record(&mut self, frame: &ffx::DispatchUpscale) -> Result<()> {
        // SAFETY: the caller guarantees it.
        let code =
            unsafe { (self.library.dispatch)(&mut self.context, ptr::from_ref(frame).cast()) };
        check("upscaling", code)
    }
}

impl Drop for Upscaler<'_> {
    /// The GPU has to be done with everything that was recorded.
    fn drop(&mut self) {
        // SAFETY: nobody else has the context.
        unsafe { (self.library.destroy)(&mut self.context, ptr::null()) };
    }
}
