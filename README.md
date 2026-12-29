<img src="assets/icon.svg" width="64" height="64" alt="">

# ffxivk

ffxivk draws Final Fantasy XIV on Linux. It takes the place of DXVK, which normally does that job, and is made for this one game. The goal is a faster game that looks the same.

It is still in development, so expect bugs.

**This is not from Square Enix.** Their terms of use forbid third-party tools, and your account can be suspended for using one. Use ffxivk at your own risk.

## What you need

- Final Fantasy XIV, installed and running through Proton
- An AMD graphics card with up-to-date drivers. So far, it has only been tested on a Radeon RX 6700 XT.

## Install

There are no downloads yet, so you have to build it yourself. You need [Rust](https://rustup.rs), MinGW-w64 and shaderc.

```sh
cargo build --release --target x86_64-pc-windows-gnu -p ffxivk-d3d11
```

This makes `d3d11.dll` in `target/x86_64-pc-windows-gnu/release`. You also need `ffxivk_dxbc.dll`, which is built separately from [dxbc-spirv](https://github.com/doitsujin/dxbc-spirv) and the files in [`crates/ffxivk-shaders/shim`](crates/ffxivk-shaders/shim).

Put both files in one folder and give that folder to the [ffxivk launcher](https://github.com/Baysul/ffxivklauncher). It does the rest.

## If something goes wrong

If ffxivk doesn't recognize your version of the game, for example after an update, DXVK draws the game as usual.

To switch ffxivk off yourself, start the game with `FFXIVK=dxvk`.

## License

GPL-3.0-or-later

---

Created in [T3 Code](https://t3.codes).
