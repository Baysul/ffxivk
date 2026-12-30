//! Compiles the backend's own shaders. The game's are compiled at run time.

use std::{env, path::Path, process::Command};

const SHADERS: [&str; 7] = [
    "depth_copy.vert",
    "depth_copy.frag",
    "group_counts.comp",
    "to_linear.comp",
    "from_linear.comp",
    "triangles.vert",
    "triangles.frag",
];

fn main() {
    let out = env::var("OUT_DIR").expect("cargo sets it");
    for name in SHADERS {
        let source = format!("shaders/{name}");
        println!("cargo::rerun-if-changed={source}");
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.4", "-o"])
            .arg(Path::new(&out).join(format!("{name}.spv")))
            .arg(&source)
            .status()
            .expect("glslc is missing; it is part of shaderc");
        assert!(status.success(), "{source} does not compile");
    }
}
