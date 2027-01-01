#!/bin/bash
# Builds ffxivk as the launcher takes it: target/package/ffxivk. Needs Git, Rust, MinGW-w64 and shaderc.
#
#   tools/package.sh [<name of the release>]
#
# With a name, the package says that FSR, frame generation, ReShade and the other extras were tested with this build. The launcher only
# offers them then. So try what the workflow "Release" builds before there is a tag for it.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
name=${1-}
if [[ $# -gt 1 || ! $name =~ ^[A-Za-z0-9._-]*$ ]]; then
    sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0" >&2
    exit 2
fi

DXBC_SPIRV=d82d9eaa6cab5c7277a6839f328e1b4d2f146894
windows=x86_64-pc-windows-gnu
# This one runs in the launcher, so it must not need the C library of the system that built it.
linux=x86_64-unknown-linux-musl
target=$(realpath -m "${CARGO_TARGET_DIR:-target}")
export CARGO_TARGET_DIR=$target
# Without the time, the same source gives the same files. So a release can be compared with the build that was tested.
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS="-C link-arg=-Wl,--no-insert-timestamp"

# The shader compiler, always from the same source.
source=$target/dxbc-spirv
build_compiler() {
    if [[ ! -d $source/.git ]]; then
        git init -q "$source"
        git -C "$source" remote add origin https://github.com/doitsujin/dxbc-spirv
    fi
    if ! git -C "$source" cat-file -e $DXBC_SPIRV 2> /dev/null; then
        git -C "$source" fetch -q --depth 1 origin $DXBC_SPIRV
    fi
    git -C "$source" checkout -q --force $DXBC_SPIRV
    git -C "$source" submodule update -q --init --depth 1 submodules/spirv_headers
    git -C "$source" apply "$PWD"/crates/ffxivk-shaders/shim/*.patch
    cp crates/ffxivk-shaders/shim/dxbc_spirv.cpp "$source/shim.cpp"

    local objects=$target/dxbc-spirv-objects
    rm -rf "$objects"
    mkdir -p "$objects" "$target/$windows/release"
    cd "$source"
    local files=(shim.cpp {dxbc,ir,ir/passes,spirv,util}/*.cpp)
    printf '%s\n' "${files[@]}" | xargs -P "$(nproc)" -I {} bash -c '
        x86_64-w64-mingw32-g++ -std=c++17 -O3 -DNDEBUG -DDXBC_SPV_ENABLE_SM5 -DDXBC_SPV_ENABLE_SPIRV \
            -I. -Isubmodules/spirv_headers/include -c "$1" -o "$2/${1//\//-}.o"' compile {} "$objects"
    # In the same order every time.
    local names=("${files[@]//\//-}")
    cd "$objects"
    x86_64-w64-mingw32-g++ -shared -static -s -Wl,--no-insert-timestamp \
        "${names[@]/%/.o}" -o "$target/$windows/release/ffxivk_dxbc.dll"
}
# If this fails, `wait` does, too.
(build_compiler) &
compiler=$!

cargo build --release --locked --target $windows -p ffxivk-d3d11
cargo build --release --locked --target $linux -p ffxivk-core --bin ffxivk-sigcheck
wait $compiler

package=$target/package/ffxivk
rm -rf "$package"
mkdir -p "$package/licenses"
install -m 644 "$target/$windows/release/"{d3d11,ffxivk_dxbc}.dll LICENSE "$package/"
install -m 755 "$target/$linux/release/ffxivk-sigcheck" "$package/"
install -m 644 "$source/LICENSE" "$package/licenses/dxbc-spirv.txt"
install -m 644 crates/ffxivk-d3d11/fonts/OFL.txt "$package/licenses/JetBrainsMono-OFL.txt"
if [[ $name ]]; then
    printf '{"name":"%s","fsr":true,"upscalers":true,"techniques":true,"generation":true,"apex":true,"antilag":true,"reshade":true,"d3d11":"%s"}\n' \
        "$name" "$(sha256sum < "$package/d3d11.dll" | cut -d' ' -f1)" > "$package/version.json"
fi
(cd "$package" && sha256sum -- *.dll ffxivk-sigcheck)
echo "$package"
