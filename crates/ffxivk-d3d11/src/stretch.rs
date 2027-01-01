//! Copies of pictures at another size, without any upscaler.

use crate::{
    live::{State, live},
    upscale::{Frame, dimensions, resource},
};
use ash::vk;
use ffxivk_backend::{Result, resource::Texture};
use ffxivk_gpu::gpu::LAYOUT;
use ffxivk_upscale::{compute::Image, ffx};

/// For shaders of ours, which see one part of it.
pub fn image(texture: &Texture) -> Image {
    let depth = vk::ImageAspectFlags::DEPTH;
    let is_depth = texture.aspects().contains(depth);
    Image {
        image: texture.image(),
        format: texture.format(),
        aspect: if is_depth {
            depth
        } else {
            vk::ImageAspectFlags::COLOR
        },
    }
}

/// Only makes a frame as large as the output, without any upscaler.
pub fn stretch_frame(state: &mut State, frame: &Frame, size: [u32; 2]) -> Result<()> {
    let (color, output) = (&frame.color, &frame.output);
    let least = [(color, frame.size), (output, size)];
    for (texture, least) in least {
        resource(texture, ffx::usage::READ_ONLY, dimensions(least))?;
    }
    use vk::FormatFeatureFlags2 as Can;
    let gpu = live().device.gpu;
    if !gpu.supports(
        color.format(),
        Can::BLIT_SRC | Can::SAMPLED_IMAGE_FILTER_LINEAR,
    ) || !gpu.supports(output.format(), Can::BLIT_DST)
    {
        return Err("the GPU cannot make this picture larger".into());
    }
    // SAFETY: both have at least these sizes, and the state sees to it that nothing else uses them.
    unsafe {
        state.insert([color, output], |commands| {
            let images = [color.image(), output.image()];
            stretch(commands, images, [frame.size, size], vk::Filter::LINEAR);
            Ok(())
        })
    }
}

/// Copies a part of one picture to a part of another one, from their corners, also if it has another size there or if the channels
/// are in another order.
///
/// # Safety
/// The command buffer is recording, outside of rendering. The images have at least these sizes, and nothing else uses them.
pub unsafe fn stretch(
    commands: vk::CommandBuffer,
    [from, to]: [vk::Image; 2],
    sizes: [[u32; 2]; 2],
    filter: vk::Filter,
) {
    let layers = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    let [source, destination] = sizes.map(|[width, height]| {
        let end = vk::Offset3D {
            x: width as i32,
            y: height as i32,
            z: 1,
        };
        [vk::Offset3D::default(), end]
    });
    let region = [vk::ImageBlit2::default()
        .src_subresource(layers)
        .src_offsets(source)
        .dst_subresource(layers)
        .dst_offsets(destination)];
    let info = vk::BlitImageInfo2::default()
        .src_image(from)
        .src_image_layout(LAYOUT)
        .dst_image(to)
        .dst_image_layout(LAYOUT)
        .regions(&region)
        .filter(filter);
    let gpu = live().device.gpu;
    // SAFETY: the caller guarantees it.
    unsafe { gpu.device().cmd_blit_image2(commands, &info) };
}
