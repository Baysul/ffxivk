//! Describes the D3D11 objects of a recorded frame, and saves what its buffers and textures hold.

use ffxivk_frame::{
    Contents, Moment, Object, ObjectKind, Part, Record, Writer,
    call::Region,
    format::{self, Shape},
};
use std::{collections::HashMap, error::Error, ffi::c_void, io::Write};
use windows::{
    Win32::Graphics::Direct3D11::*,
    core::{IUnknown, Interface},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Once this many bytes wait to be read back, they are, so that the copies do not fill the memory.
const MOST_WAITING: u64 = 512 << 20;

pub struct Resources {
    context: ID3D11DeviceContext,
    device: ID3D11Device,
    /// Every object described so far, with the resource that a view shows.
    known: HashMap<u64, u64>,
    resources: HashMap<u64, Resource>,
    /// References to all of them, so that no address is used twice in a recording.
    _held: Vec<IUnknown>,
    waiting: Vec<Waiting>,
    waiting_bytes: u64,
    /// Contents saved so far.
    pub bytes: u64,
    pub problems: Vec<String>,
}

struct Resource {
    resource: ID3D11Resource,
    shape: Shape,
    /// Whether the queue may have changed it.
    written: bool,
}

/// A copy that the GPU is making for the CPU to read.
struct Waiting {
    resource: u64,
    moment: Moment,
    copy: ID3D11Resource,
    shape: Shape,
}

/// The bytes of a structure that D3D11 filled in.
fn bytes_of<T: Copy>(description: &T) -> Vec<u8> {
    // SAFETY: the structure started out as zeros, including any padding, and is only read.
    unsafe { std::slice::from_raw_parts((&raw const *description).cast(), size_of::<T>()) }.to_vec()
}

/// Calls a `GetDesc` and returns what it fills in, as bytes.
macro_rules! description {
    ($object:expr, $interface:ty) => {{
        let object = $object.cast::<$interface>()?;
        let mut description = std::mem::zeroed();
        object.GetDesc(&mut description);
        bytes_of(&description)
    }};
}

impl Resources {
    /// # Safety
    /// `context` is an `ID3D11DeviceContext`.
    pub unsafe fn new(context: *mut c_void) -> Result<Self> {
        // SAFETY: the caller guarantees the interface; cloning takes a reference.
        unsafe {
            let context = ID3D11DeviceContext::from_raw_borrowed(&context)
                .ok_or("there is no context")?
                .clone();
            Ok(Self {
                device: context.GetDevice()?,
                context,
                known: HashMap::new(),
                resources: HashMap::new(),
                _held: Vec::new(),
                waiting: Vec::new(),
                waiting_bytes: 0,
                bytes: 0,
                problems: Vec::new(),
            })
        }
    }

    pub fn count(&self) -> usize {
        self.resources.len()
    }

    /// Marks a resource, or the one that a view shows, as changed by the frame.
    pub fn will_write(&mut self, address: u64) {
        let resource = match self.known.get(&address) {
            Some(0) | None => address,
            Some(resource) => *resource,
        };
        if let Some(resource) = self.resources.get_mut(&resource) {
            resource.written = true;
        }
    }

    pub fn written(&self) -> Vec<u64> {
        let mut written: Vec<_> = self
            .resources
            .iter()
            .filter(|(_, resource)| resource.written)
            .map(|(address, _)| *address)
            .collect();
        written.sort_unstable();
        written
    }

    /// Bytes that belong to a write with these pitches.
    pub fn data_size(
        &self,
        resource: u64,
        part: u32,
        region: Option<Region>,
        row_pitch: u32,
        depth_pitch: u32,
    ) -> Result<usize> {
        let resource = self.resources.get(&resource).ok_or("unknown resource")?;
        Ok(resource
            .shape
            .data_size(part, region, row_pitch, depth_pitch))
    }

    /// Describes an object the first time it appears, and saves the contents of the resource it shows. Null is fine.
    ///
    /// # Safety
    /// `address` is null or an object of this kind.
    pub unsafe fn object(
        &mut self,
        writer: &mut Writer<impl Write>,
        address: u64,
        kind: ObjectKind,
    ) -> Result<()> {
        if address == 0 || self.known.contains_key(&address) {
            return Ok(());
        }
        // SAFETY: the caller guarantees the interface.
        unsafe {
            if kind == ObjectKind::Buffer {
                return self.resource(writer, address);
            }
            let pointer = address as *mut c_void;
            let object = IUnknown::from_raw_borrowed(&pointer).ok_or("null")?.clone();
            let mut resource = 0;
            let description = match kind {
                ObjectKind::ShaderResourceView
                | ObjectKind::RenderTargetView
                | ObjectKind::DepthStencilView
                | ObjectKind::UnorderedAccessView => {
                    let shown = object.cast::<ID3D11View>()?.GetResource()?;
                    resource = shown.as_raw() as u64;
                    self.resource(writer, resource)?;
                    match kind {
                        ObjectKind::ShaderResourceView => {
                            description!(object, ID3D11ShaderResourceView)
                        }
                        ObjectKind::RenderTargetView => {
                            description!(object, ID3D11RenderTargetView)
                        }
                        ObjectKind::DepthStencilView => {
                            description!(object, ID3D11DepthStencilView)
                        }
                        _ => description!(object, ID3D11UnorderedAccessView),
                    }
                }
                ObjectKind::Sampler => description!(object, ID3D11SamplerState),
                ObjectKind::BlendState => description!(object, ID3D11BlendState),
                ObjectKind::DepthStencilState => description!(object, ID3D11DepthStencilState),
                ObjectKind::RasterizerState => description!(object, ID3D11RasterizerState),
                _ => Vec::new(),
            };
            writer.write(
                &Record::Object(Object {
                    address,
                    kind,
                    resource,
                    description,
                }),
                &[],
            )?;
            self.known.insert(address, resource);
            self._held.push(object);
            Ok(())
        }
    }

    /// Describes a resource the first time it appears, and saves its contents. Null is fine.
    ///
    /// # Safety
    /// `address` is null or an `ID3D11Resource`.
    pub unsafe fn resource(&mut self, writer: &mut Writer<impl Write>, address: u64) -> Result<()> {
        if address == 0 || self.known.contains_key(&address) {
            return Ok(());
        }
        // SAFETY: the caller guarantees the interface, and its type says what else it is.
        unsafe {
            let pointer = address as *mut c_void;
            let resource = ID3D11Resource::from_raw_borrowed(&pointer)
                .ok_or("null")?
                .clone();
            let (kind, description) = match resource.GetType() {
                D3D11_RESOURCE_DIMENSION_BUFFER => {
                    (ObjectKind::Buffer, description!(resource, ID3D11Buffer))
                }
                D3D11_RESOURCE_DIMENSION_TEXTURE1D => (
                    ObjectKind::Texture1D,
                    description!(resource, ID3D11Texture1D),
                ),
                D3D11_RESOURCE_DIMENSION_TEXTURE2D => (
                    ObjectKind::Texture2D,
                    description!(resource, ID3D11Texture2D),
                ),
                D3D11_RESOURCE_DIMENSION_TEXTURE3D => (
                    ObjectKind::Texture3D,
                    description!(resource, ID3D11Texture3D),
                ),
                other => return Err(format!("resource dimension {}", other.0).into()),
            };
            let shape = format::shape(kind, &description);
            writer.write(
                &Record::Object(Object {
                    address,
                    kind,
                    resource: 0,
                    description,
                }),
                &[],
            )?;
            self.known.insert(address, 0);
            self._held.push(resource.cast()?);
            self.resources.insert(
                address,
                Resource {
                    resource,
                    shape: shape.ok_or("a resource with an unusual format")?,
                    written: false,
                },
            );
            self.save(writer, address, Moment::Before)
        }
    }

    /// Has the GPU copy what a resource holds now, to be written to the file by [`Self::flush`] or a later call.
    ///
    /// # Safety
    /// Nothing else uses the context meanwhile.
    pub unsafe fn save(
        &mut self,
        writer: &mut Writer<impl Write>,
        address: u64,
        moment: Moment,
    ) -> Result<()> {
        let Some(Resource {
            resource, shape, ..
        }) = self.resources.get(&address)
        else {
            return Err("unknown resource".into());
        };
        // SAFETY: the copy has the same dimensions and format as the resource.
        let copy = unsafe {
            let staging = D3D11_USAGE_STAGING;
            let read = D3D11_CPU_ACCESS_READ.0 as u32;
            let copy: ID3D11Resource = match resource.GetType() {
                D3D11_RESOURCE_DIMENSION_BUFFER => {
                    let mut d = D3D11_BUFFER_DESC::default();
                    resource.cast::<ID3D11Buffer>()?.GetDesc(&mut d);
                    let d = D3D11_BUFFER_DESC {
                        ByteWidth: d.ByteWidth,
                        Usage: staging,
                        CPUAccessFlags: read,
                        ..Default::default()
                    };
                    let mut copy = None;
                    self.device.CreateBuffer(&d, None, Some(&mut copy))?;
                    copy.ok_or("no buffer")?.cast()?
                }
                D3D11_RESOURCE_DIMENSION_TEXTURE1D => {
                    let mut d = D3D11_TEXTURE1D_DESC::default();
                    resource.cast::<ID3D11Texture1D>()?.GetDesc(&mut d);
                    (d.Usage, d.CPUAccessFlags) = (staging, read);
                    (d.BindFlags, d.MiscFlags) = (0, 0);
                    let mut copy = None;
                    self.device.CreateTexture1D(&d, None, Some(&mut copy))?;
                    copy.ok_or("no texture")?.cast()?
                }
                D3D11_RESOURCE_DIMENSION_TEXTURE2D => {
                    let mut d = D3D11_TEXTURE2D_DESC::default();
                    resource.cast::<ID3D11Texture2D>()?.GetDesc(&mut d);
                    (d.Usage, d.CPUAccessFlags) = (staging, read);
                    (d.BindFlags, d.MiscFlags) = (0, 0);
                    let mut copy = None;
                    self.device.CreateTexture2D(&d, None, Some(&mut copy))?;
                    copy.ok_or("no texture")?.cast()?
                }
                _ => {
                    let mut d = D3D11_TEXTURE3D_DESC::default();
                    resource.cast::<ID3D11Texture3D>()?.GetDesc(&mut d);
                    (d.Usage, d.CPUAccessFlags) = (staging, read);
                    (d.BindFlags, d.MiscFlags) = (0, 0);
                    let mut copy = None;
                    self.device.CreateTexture3D(&d, None, Some(&mut copy))?;
                    copy.ok_or("no texture")?.cast()?
                }
            };
            self.context.CopyResource(&copy, resource);
            copy
        };
        let bytes = shape.bytes();
        self.waiting.push(Waiting {
            resource: address,
            moment,
            copy,
            shape: *shape,
        });
        self.waiting_bytes += bytes;
        self.bytes += bytes;
        if self.waiting_bytes > MOST_WAITING {
            // SAFETY: as the caller promises.
            unsafe { self.flush(writer) }?;
        }
        Ok(())
    }

    /// Waits for the copies made so far and writes them to the file.
    ///
    /// # Safety
    /// As for [`Self::save`].
    pub unsafe fn flush(&mut self, writer: &mut Writer<impl Write>) -> Result<()> {
        self.waiting_bytes = 0;
        for waiting in std::mem::take(&mut self.waiting) {
            let mut mapped = Vec::new();
            for part in 0..waiting.shape.parts() {
                let mut at = D3D11_MAPPED_SUBRESOURCE::default();
                // SAFETY: the copy is a staging resource with this many parts.
                let result = unsafe {
                    self.context
                        .Map(&waiting.copy, part, D3D11_MAP_READ, 0, Some(&mut at))
                };
                if let Err(error) = result {
                    self.problems.push(format!("reading a resource: {error}"));
                    break;
                }
                let size = waiting
                    .shape
                    .data_size(part, None, at.RowPitch, at.DepthPitch);
                mapped.push((at, size));
            }
            let mut result = Ok(());
            if mapped.len() == waiting.shape.parts() as usize {
                let contents = Contents {
                    resource: waiting.resource,
                    moment: waiting.moment,
                    parts: mapped
                        .iter()
                        .map(|(at, size)| Part {
                            row_pitch: at.RowPitch,
                            depth_pitch: at.DepthPitch,
                            size: *size as u64,
                        })
                        .collect(),
                };
                let length = mapped.iter().map(|(_, size)| *size as u64).sum();
                result = writer.begin(&Record::Contents(contents), length);
                for (at, size) in &mapped {
                    // SAFETY: the part is mapped, and has at least this many bytes with these pitches.
                    let data = unsafe { std::slice::from_raw_parts(at.pData.cast(), *size) };
                    result = result.and_then(|()| writer.data(data));
                }
            }
            for part in 0..mapped.len() as u32 {
                // SAFETY: it was mapped above.
                unsafe { self.context.Unmap(&waiting.copy, part) };
            }
            result?;
        }
        Ok(())
    }
}
