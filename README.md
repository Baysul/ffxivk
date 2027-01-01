<img src="assets/icon.svg" width="64" height="64" alt="">

# ffxivk

ffxivk draws Final Fantasy XIV on Linux. It takes the place of DXVK, which normally does that job, and is made for this one game. The goal is a faster game that looks the same.

It is still in development, so expect bugs.

**This is not from Square Enix.** Their terms of use forbid third-party tools, and your account can be suspended for using one. Use ffxivk at your own risk.

## What you need

- Final Fantasy XIV, installed and running through Proton
- An AMD graphics card with up-to-date drivers. So far, it has only been tested on a Radeon RX 6700 XT.

## Install

1. Get the [ffxivk launcher](https://github.com/Baysul/ffxivklauncher).
2. Download ffxivk from the [latest release](https://github.com/Baysul/ffxivk/releases/latest) and unpack it.
3. In the launcher's folder, run this with the path to the folder you unpacked:

```sh
scripts/stage-renderer.sh /path/to/ffxivk-v0.1.0
```

The launcher uses ffxivk the next time you start the game. Do the same to update it.

## Extras

Turn these on in the launcher's settings before you start the game. Some need files that can't be included here. Put them next to `ffxiv_dx11.exe`, in the `game` folder.

| Extra | Files it needs |
|---|---|
| FSR 4 and FSR 3.1 | `amd_fidelityfx_upscaler_vk.dll` from AMD |
| Temporal AA, ffxivk's own anti-aliasing | The same file, because the launcher only turns on upscaling if it is there |
| Frame generation | The same file, and `amd_fidelityfx_framegeneration_vk.dll` from AMD, or the folder `Apex Neural Rendering FG` from [Apex](https://github.com/apex-compute/ANR) |
| ReShade | `ReShade64.dll` with add-on support, your presets and effects, and Microsoft's `d3dcompiler_47.dll` |
| AMD Anti-Lag 2 | None, but your graphics driver has to support it |

For FSR, Temporal AA and frame generation, also choose **NVIDIA DLSS** in the game's graphics settings, even with an AMD card.

## In the game

Press Ctrl+F11 to show the frame rate. There you can also choose between FSR 4, FSR 3.1 and Temporal AA, and switch frame generation and ReShade on or off while you play.

## If something goes wrong

If ffxivk doesn't recognize your version of the game, for example after an update, DXVK draws the game as usual.

To switch ffxivk off yourself, start the game with `FFXIVK=dxvk`.

## Build

You need Git, [Rust](https://rustup.rs), MinGW-w64 and shaderc. On Arch Linux, the last two are the packages `mingw-w64-gcc` and `shaderc`. On Ubuntu 26.04, they are `g++-mingw-w64-x86-64` and `glslc`.

```sh
git clone https://github.com/Baysul/ffxivk
cd ffxivk
tools/package.sh my-build
```

Then install the folder `target/package/ffxivk` as above.

## License

[GPL-3.0-or-later](LICENSE)

---

Created in [T3 Code](https://t3.codes).
