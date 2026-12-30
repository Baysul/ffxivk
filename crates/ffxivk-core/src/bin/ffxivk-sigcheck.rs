//! Resolves every hook target against an installed `ffxiv_dx11.exe`. Run it after each game patch.

use ffxivk_core::{pe::Text, signature::ScanError, targets};
use std::{env, error::Error, fs, process::ExitCode};

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: ffxivk-sigcheck <ffxiv_dx11.exe>")?;
    let data = fs::read(path)?;
    let text = Text::from_file(&data)?;
    let signatures = targets::ALL
        .iter()
        .chain(targets::dlss::ALL)
        .chain(targets::settings::DATA)
        .chain(targets::patches::DATA);
    let targets = signatures.map(|signature| {
        let address = signature.find(text);
        let address = address.map(|rva| text.image_base + u64::from(rva));
        (signature.name, address)
    });
    let fields = targets::FIELDS
        .iter()
        .map(|field| (field.name, field.find(text).map(u64::from)));
    let functions = targets::patches::FUNCTIONS
        .iter()
        .chain(targets::settings::FUNCTIONS)
        .map(|(signature, check)| {
            let address = signature.find(text).and_then(|rva| {
                let code = text.from(rva).ok_or(ScanError::NotFound)?;
                let address = text.image_base + u64::from(rva);
                let is_known = check.matches(code);
                is_known.then_some(address).ok_or(ScanError::OtherCode(rva))
            });
            (signature.name, address)
        });
    let (mut all, mut failed) = (0, 0);
    for (name, found) in targets.chain(fields).chain(functions) {
        all += 1;
        match found {
            Ok(found) => println!("ok    {name:<44} {found:#x}"),
            Err(error) => {
                failed += 1;
                println!("FAIL  {name:<44} {error}");
            }
        }
    }
    println!("{} of {all} resolved", all - failed);
    Ok(if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
