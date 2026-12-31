//! Compiles our own shader for what Apex reads.

use std::{env, path::Path, process::Command};

const SHADERS: [&str; 1] = ["flat_inputs.comp"];

fn main() {
    let out = env::var("OUT_DIR").expect("cargo sets it");
    for name in SHADERS {
        let source = format!("shaders/{name}");
        println!("cargo::rerun-if-changed={source}");
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.4", "-O", "-o"])
            .arg(Path::new(&out).join(format!("{name}.spv")))
            .arg(&source)
            .status()
            .expect("glslc is missing; it is part of shaderc");
        assert!(status.success(), "{source} does not compile");
    }
}
