//! Vulkan extensions that `ash` 0.38 does not have yet: only the parts this project calls.
//!
//! Layouts are asserted against `vulkan_core.h` 1.4.370. Drop these modules when `ash` has them.

pub mod descriptor_heap;
pub mod generated_commands;

use ash::vk;

/// Fails the build when a structure is not laid out as in the C header.
macro_rules! layout {
    ($type:ty, size $size:literal, { $($field:ident @ $offset:literal),* $(,)? }) => {
        const _: () = {
            assert!(size_of::<$type>() == $size);
            $(assert!(core::mem::offset_of!($type, $field) == $offset);)*
        };
    };
}
pub(crate) use layout;

/// Looks up a device function that must exist because its extension is enabled.
///
/// # Safety
/// `T` is the function pointer type of `name`.
pub(crate) unsafe fn load<T>(
    instance: &ash::Instance,
    device: vk::Device,
    name: &core::ffi::CStr,
) -> T {
    const { assert!(size_of::<T>() == size_of::<vk::PFN_vkVoidFunction>()) };
    // SAFETY: both handles are alive, and the caller names the type of a function that exists.
    unsafe {
        let function = (instance.fp_v1_0().get_device_proc_addr)(device, name.as_ptr());
        assert!(function.is_some(), "{name:?} is missing");
        core::mem::transmute_copy(&function)
    }
}
