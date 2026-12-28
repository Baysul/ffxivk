//! Builds pipelines and reads what the driver says about them.

use ash::{Device, Entry, Instance, TaggedStructure as _, khr, vk};
use ffxivk_shaders::{
    Result,
    spirv::{Interface, reflect},
};
use std::{
    collections::BTreeMap,
    ffi::CStr,
    time::{Duration, Instant},
};

const STATISTICS: &CStr = c"VK_KHR_pipeline_executable_properties";

pub struct Gpu {
    _entry: Entry,
    pub instance: Instance,
    pub physical: vk::PhysicalDevice,
    pub device: Device,
    statistics: khr::pipeline_executable_properties::Device,
    pub name: String,
}

/// Shaders are optimised for this depth format, and for this format for every render target that takes floats.
pub const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
pub const COLOR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Driver statistics by executable (`Vertex Shader` and so on) and by name.
pub type Statistics = BTreeMap<(String, String), f64>;

/// A vertex and a pixel shader, ready to become a pipeline any number of times.
pub struct Pair<'a> {
    gpu: &'a Gpu,
    modules: [vk::ShaderModule; 2],
    /// Of the vertex and the pixel shader, like the sets.
    pub interfaces: [Interface; 2],
    pub set_layouts: [vk::DescriptorSetLayout; 2],
    pub layout: vk::PipelineLayout,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        // SAFETY: plain Vulkan setup; every handle is used only while its parent is alive.
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_4);
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let physical = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find(|physical| {
                    instance
                        .get_physical_device_properties(*physical)
                        .device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .ok_or("no discrete GPU")?;
            let name = instance
                .get_physical_device_properties(physical)
                .device_name_as_c_str()?
                .to_string_lossy()
                .into_owned();

            let mut executables =
                vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
            // The SPIR-V of our shaders uses it.
            let mut floats = vk::PhysicalDeviceShaderFloatControls2Features::default()
                .shader_float_controls2(true);
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push(&mut executables)
                .push(&mut v11)
                .push(&mut v12)
                .push(&mut v13);
            instance.get_physical_device_features2(physical, &mut features);
            // D3D11 needs it, and it changes the generated code.
            features.features.robust_buffer_access = vk::TRUE;

            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(0)
                .queue_priorities(&[1.0])];
            let extensions = [STATISTICS.as_ptr()];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions)
                .push(&mut floats)
                // `push` panics when the structure has a chain of its own.
                .extend(&mut features);
            let device = instance.create_device(physical, &info, None)?;
            let statistics = khr::pipeline_executable_properties::Device::load(&instance, &device);
            Ok(Self {
                _entry: entry,
                instance,
                physical,
                device,
                statistics,
                name,
            })
        }
    }

    /// `spirv` is the vertex shader with its resources in set 0, and the pixel shader with its in set 1.
    pub fn pair(&self, spirv: [&[u32]; 2]) -> Result<Pair<'_>> {
        let interfaces = [reflect(spirv[0])?, reflect(spirv[1])?];
        let mut pair = Pair {
            gpu: self,
            modules: Default::default(),
            interfaces,
            set_layouts: Default::default(),
            layout: vk::PipelineLayout::null(),
        };
        // SAFETY: the create infos point to locals that outlive the calls, and `Pair` destroys what was created, also
        // when a later call fails.
        unsafe {
            for (stage, code) in spirv.into_iter().enumerate() {
                let bindings: Vec<_> = pair.interfaces[stage]
                    .descriptors
                    .iter()
                    .map(|descriptor| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(descriptor.binding)
                            .descriptor_type(descriptor.kind)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::ALL)
                    })
                    .collect();
                if pair.interfaces[stage]
                    .descriptors
                    .iter()
                    .any(|descriptor| descriptor.set != stage as u32)
                {
                    return Err("a descriptor is in the wrong set".into());
                }
                pair.set_layouts[stage] = self.device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )?;
                pair.modules[stage] = self.device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(code),
                    None,
                )?;
            }
            pair.layout = self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&pair.set_layouts),
                None,
            )?;
        }
        Ok(pair)
    }

    /// # Safety
    /// The pipeline is alive.
    unsafe fn executables(
        &self,
        pipeline: vk::Pipeline,
    ) -> Result<Vec<vk::PipelineExecutablePropertiesKHR<'static>>> {
        let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        // SAFETY: the caller guarantees it, and the slice is as long as the driver says.
        unsafe {
            let count = self
                .statistics
                .get_pipeline_executable_properties_len(&info)?;
            let mut executables = vec![vk::PipelineExecutablePropertiesKHR::default(); count];
            self.statistics
                .get_pipeline_executable_properties(&info, &mut executables)?;
            Ok(executables)
        }
    }

    fn read_listings(&self, pipeline: vk::Pipeline) -> Result<Vec<Listing>> {
        let mut found = Vec::new();
        // SAFETY: the pipeline is alive and was created for capturing internal representations. Each listing is
        // read twice: first for its size, then into a buffer of that size.
        unsafe {
            let executables = self.executables(pipeline)?;
            for (index, executable) in executables.iter().enumerate() {
                let info = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline)
                    .executable_index(index as u32);
                let count = self
                    .statistics
                    .get_pipeline_executable_internal_representations_len(&info)?;
                let mut listings =
                    vec![vk::PipelineExecutableInternalRepresentationKHR::default(); count];
                self.statistics
                    .get_pipeline_executable_internal_representations(&info, &mut listings)?;
                let mut texts: Vec<Vec<u8>> = listings
                    .iter()
                    .map(|listing| vec![0; listing.data_size])
                    .collect();
                for (listing, text) in listings.iter_mut().zip(&mut texts) {
                    listing.p_data = text.as_mut_ptr().cast();
                }
                self.statistics
                    .get_pipeline_executable_internal_representations(&info, &mut listings)?;
                for (listing, text) in listings.iter().zip(texts) {
                    found.push(Listing {
                        stage: executable.name_as_c_str()?.to_string_lossy().into_owned(),
                        name: listing.name_as_c_str()?.to_string_lossy().into_owned(),
                        text: String::from_utf8_lossy(&text)
                            .trim_end_matches('\0')
                            .to_owned(),
                    });
                }
            }
        }
        Ok(found)
    }

    fn read_statistics(&self, pipeline: vk::Pipeline) -> Result<Statistics> {
        let mut found = Statistics::new();
        // SAFETY: the pipeline is alive and was created for capturing statistics, and `format` says which value is set.
        unsafe {
            let executables = self.executables(pipeline)?;
            for (index, executable) in executables.iter().enumerate() {
                let stage = executable.name_as_c_str()?.to_string_lossy().into_owned();
                let info = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline)
                    .executable_index(index as u32);
                let count = self
                    .statistics
                    .get_pipeline_executable_statistics_len(&info)?;
                let mut values = vec![vk::PipelineExecutableStatisticKHR::default(); count];
                self.statistics
                    .get_pipeline_executable_statistics(&info, &mut values)?;
                for value in &values {
                    use vk::PipelineExecutableStatisticFormatKHR as Kind;
                    let number = match value.format {
                        Kind::UINT64 => value.value.u64 as f64,
                        Kind::INT64 => value.value.i64 as f64,
                        Kind::FLOAT64 => value.value.f64,
                        _ => continue,
                    };
                    let name = value.name_as_c_str()?.to_string_lossy().into_owned();
                    found.insert((stage.clone(), name), number);
                }
            }
        }
        Ok(found)
    }
}

/// A listing that the driver gives of one stage: its intermediate code or the machine code.
pub struct Listing {
    /// `Vertex Shader` and so on.
    pub stage: String,
    pub name: String,
    pub text: String,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: every `Pair` borrows the `Gpu`, so nothing made from the device is left.
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Pair<'_> {
    pub fn device(&self) -> &Device {
        &self.gpu.device
    }

    /// Creates the pipeline and returns how long the driver took.
    pub fn time(&self) -> Result<Duration> {
        let start = Instant::now();
        let pipeline = self.create(vk::PipelineCreateFlags::empty())?;
        let time = start.elapsed();
        // SAFETY: the pipeline was just created and never used.
        unsafe { self.gpu.device.destroy_pipeline(pipeline, None) };
        Ok(time)
    }

    pub fn statistics(&self) -> Result<Statistics> {
        let pipeline = self.create(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)?;
        let statistics = self.gpu.read_statistics(pipeline);
        // SAFETY: the pipeline was just created and never used.
        unsafe { self.gpu.device.destroy_pipeline(pipeline, None) };
        statistics
    }

    /// Everything the driver shows of the code it generated.
    pub fn listings(&self) -> Result<Vec<Listing>> {
        let pipeline =
            self.create(vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR)?;
        let listings = self.gpu.read_listings(pipeline);
        // SAFETY: the pipeline was just created and never used.
        unsafe { self.gpu.device.destroy_pipeline(pipeline, None) };
        listings
    }

    pub fn create(&self, flags: vk::PipelineCreateFlags) -> Result<vk::Pipeline> {
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlagBits::VERTEX)
                .module(self.modules[0])
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlagBits::FRAGMENT)
                .module(self.modules[1])
                .name(c"main"),
        ];
        let buffers = [vk::VertexInputBindingDescription::default().stride(256)];
        let attributes: Vec<_> = self.interfaces[0]
            .inputs
            .iter()
            .zip(0..)
            .map(|(input, index)| {
                vk::VertexInputAttributeDescription::default()
                    .location(input.number)
                    .format(input.format)
                    .offset(index * 16)
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&buffers)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlagBits::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

        let outputs = &self.interfaces[1].outputs;
        let targets = outputs.last().map_or(0, |last| last.number as usize + 1);
        let mut formats = vec![vk::Format::UNDEFINED; targets];
        for output in outputs {
            formats[output.number as usize] = match output.format {
                vk::Format::R32G32B32A32_SFLOAT => COLOR,
                integer => integer,
            };
        }
        let writes = vec![
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            targets
        ];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&writes);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(DEPTH);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push(&mut rendering);
        // SAFETY: everything the info points to is a local or belongs to `self`.
        let created = unsafe {
            self.gpu
                .device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        Ok(created.map_err(|(_, error)| error)?[0])
    }
}

impl Drop for Pair<'_> {
    fn drop(&mut self) {
        // SAFETY: the pipelines are gone, and destroying a null handle does nothing.
        unsafe {
            let device = &self.gpu.device;
            device.destroy_pipeline_layout(self.layout, None);
            for module in self.modules {
                device.destroy_shader_module(module, None);
            }
            for layout in self.set_layouts {
                device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}
