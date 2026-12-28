//! Resolves every hook target against an installed `ffxiv_dx11.exe`. Run it after each game patch.

use ffxivk_core::{pe::Text, targets};
use std::{env, error::Error, fs, process::ExitCode};

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: ffxivk-sigcheck <ffxiv_dx11.exe>")?;
    let data = fs::read(path)?;
    let text = Text::from_file(&data)?;
    let mut failed = 0;
    for signature in targets::ALL {
        match signature.find(text) {
            Ok(rva) => println!(
                "ok    {:<40} {:#x}",
                signature.name,
                text.image_base + u64::from(rva)
            ),
            Err(error) => {
                failed += 1;
                println!("FAIL  {:<40} {error}", signature.name);
            }
        }
    }
    println!(
        "{} of {} resolved",
        targets::ALL.len() - failed,
        targets::ALL.len()
    );
    Ok(if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
