//! Compiles the shaders of our own, and packs our antialiasing as `src/technique.rs` reads it.

use std::{env, fs, path::Path, process::Command};

const SHADERS: [&str; 1] = ["shaders/flat_inputs.comp"];
const TECHNIQUE: &str = "techniques/ffxivk";

fn compile(source: &str, to: &Path) {
    println!("cargo::rerun-if-changed={source}");
    let status = Command::new("glslc")
        .args(["--target-env=vulkan1.4", "-O", "-o"])
        .arg(to)
        .arg(source)
        .status()
        .expect("glslc is missing; it is part of shaderc");
    assert!(status.success(), "{source} does not compile");
}

/// The same as `tools/publish-technique.sh` does.
fn pack(out: &Path) {
    println!("cargo::rerun-if-changed={TECHNIQUE}");
    let text = fs::read_to_string(format!("{TECHNIQUE}/technique.txt")).expect("it is there");
    let mut names = Vec::new();
    for line in text.lines() {
        let name = line.strip_prefix("pass ");
        let name = name.and_then(|pass| pass.split_whitespace().next());
        names.extend(name.filter(|name| !names.contains(name)));
    }
    let mut head = text.clone();
    if !head.ends_with('\n') {
        head.push('\n');
    }
    let mut codes = Vec::new();
    for name in names {
        let to = out.join(format!("{name}.spv"));
        compile(&format!("{TECHNIQUE}/{name}.comp"), &to);
        let code = fs::read(to).expect("it was just made");
        head += &format!("shader {name} {}\n", code.len());
        codes.extend(code);
    }
    head += "data\n";
    fs::write(out.join("ffxivk.aa"), [head.as_bytes(), &codes].concat()).expect("cargo made it");
}

fn main() {
    let out = env::var("OUT_DIR").expect("cargo sets it");
    let out = Path::new(&out);
    for source in SHADERS {
        let name = Path::new(source).file_name().expect("it is a file");
        compile(source, &out.join(name).with_extension("comp.spv"));
    }
    pack(out);
}
