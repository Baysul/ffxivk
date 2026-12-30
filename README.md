<img src="assets/icon.svg" width="64" height="64" alt="">

# ffxivk

ffxivk draws Final Fantasy XIV on Linux. It takes the place of DXVK, which normally does that job, and is made for this one game. The goal is a faster game that looks the same.

It is still in development, so expect bugs.

**This is not from Square Enix.** Their terms of use forbid third-party tools, and your account can be suspended for using one. Use ffxivk at your own risk.

## What you need

- Final Fantasy XIV, installed and running through Proton
- An AMD graphics card with up-to-date drivers. So far, it has only been tested on a Radeon RX 6700 XT.

## Build

There are no downloads yet, so you have to build ffxivk yourself. You need Git, [Rust](https://rustup.rs), MinGW-w64 and shaderc. On Arch Linux, the last two are the packages `mingw-w64-gcc` and `shaderc`.

**1. Get the code and build the renderer.**

```sh
git clone https://github.com/Baysul/ffxivk
cd ffxivk
cargo build --release --target x86_64-pc-windows-gnu -p ffxivk-d3d11
```

**2. Build the shader compiler.** The last command takes a minute or two and shows nothing while it works.

```sh
git clone https://github.com/doitsujin/dxbc-spirv target/dxbc-spirv
cd target/dxbc-spirv
git checkout d82d9ea
git submodule update --init
git apply ../../crates/ffxivk-shaders/shim/*.patch
x86_64-w64-mingw32-g++ -std=c++17 -O3 -DNDEBUG -shared -static -s \
    -DDXBC_SPV_ENABLE_SM5 -DDXBC_SPV_ENABLE_SPIRV \
    -I. -Isubmodules/spirv_headers/include \
    ../../crates/ffxivk-shaders/shim/dxbc_spirv.cpp \
    {dxbc,ir,ir/passes,spirv,util}/*.cpp \
    -o ../x86_64-pc-windows-gnu/release/ffxivk_dxbc.dll
```

You now have `d3d11.dll` and `ffxivk_dxbc.dll` in `target/x86_64-pc-windows-gnu/release`.

## Install

Get the [ffxivk launcher](https://github.com/Baysul/ffxivklauncher). In its folder, run this with the path to your ffxivk folder:

```sh
scripts/stage-renderer.sh /path/to/ffxivk/target/x86_64-pc-windows-gnu/release
```

The launcher uses ffxivk the next time you start the game.

## In the game

Press Ctrl+F10 to show the frame rate and to switch FSR 4, frame generation and ReShade on or off while you play.

## If something goes wrong

If ffxivk doesn't recognize your version of the game, for example after an update, DXVK draws the game as usual.

To switch ffxivk off yourself, start the game with `FFXIVK=dxvk`.

## License

[GPL-3.0-or-later](LICENSE)

---

Created in [T3 Code](https://t3.codes).
