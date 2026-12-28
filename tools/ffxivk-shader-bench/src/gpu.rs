//! Builds pipelines and reads the driver's statistics about them. Nothing is drawn.

use ash::{Device, Entry, Instance, khr, vk};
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
    instance: Instance,
    device: Device,
    statistics: khr::pipeline_executable_properties::Device,
    pub name: String,
}

/// Driver statistics by executable (`Vertex Shader` and so on) and by name.
pub type Statistics = BTreeMap<(String, String), f64>;

/// A vertex and a pixel shader, ready to become a pipeline any number of times.
pub struct Pair<'a> {
    gpu: &'a Gpu,
    modules: [vk::ShaderModule; 2],
    interfaces: [Interface; 2],
    set_layouts: [vk::DescriptorSetLayout; 2],
    layout: vk::PipelineLayout,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        // SAFETY: plain Vulkan setup; every handle is used only while its parent is alive.
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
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
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut executables)
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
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
                .push_next(&mut features);
            let device = instance.create_device(physical, &info, None)?;
            let statistics = khr::pipeline_executable_properties::Device::new(&instance, &device);
            Ok(Self {
                _entry: entry,
                instance,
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

    fn read_statistics(&self, pipeline: vk::Pipeline) -> Result<Statistics> {
        let mut found = Statistics::new();
        // SAFETY: the pipeline is alive and was created for capturing statistics, and `format` says which value is set.
        unsafe {
            let executables = self.statistics.get_pipeline_executable_properties(
                &vk::PipelineInfoKHR::default().pipeline(pipeline),
            )?;
            for (index, executable) in executables.iter().enumerate() {
                let stage = executable.name_as_c_str()?.to_string_lossy().into_owned();
                let values = self.statistics.get_pipeline_executable_statistics(
                    &vk::PipelineExecutableInfoKHR::default()
                        .pipeline(pipeline)
                        .executable_index(index as u32),
                )?;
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

    fn create(&self, flags: vk::PipelineCreateFlags) -> Result<vk::Pipeline> {
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.modules[0])
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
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
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

        let outputs = &self.interfaces[1].outputs;
        let targets = outputs.last().map_or(0, |last| last.number as usize + 1);
        let mut formats = vec![vk::Format::UNDEFINED; targets];
        for output in outputs {
            formats[output.number as usize] = match output.format {
                vk::Format::R32G32B32A32_SFLOAT => vk::Format::R16G16B16A16_SFLOAT,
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
            .depth_attachment_format(vk::Format::D32_SFLOAT);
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
            .push_next(&mut rendering);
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
