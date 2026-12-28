//! The game functions `ffxivk` needs. Signatures come from FFXIVClientStructs (MIT).

use crate::signature::{CALL, Resolve, Signature};

pub const DEVICE_INSTANCE: Signature = Signature {
    name: "Device::Instance (static pointer)",
    pattern: "48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 80 7B 08 00",
    resolve: Resolve::Relative {
        offset: 3,
        length: 7,
    },
};
pub const CREATE_TEXTURE_2D: Signature = Signature {
    name: "Device::CreateTexture2D",
    pattern: "E8 ?? ?? ?? ?? 48 89 07 48 8D 7F 20",
    resolve: CALL,
};
pub const CREATE_CONSTANT_BUFFER: Signature = Signature {
    name: "Device::CreateConstantBuffer",
    pattern: "E8 ?? ?? ?? ?? 48 89 47 ?? B0",
    resolve: CALL,
};
pub const PUSH_BACK_COMMAND: Signature = Signature {
    name: "Context::PushBackCommand",
    pattern: "E8 ?? ?? ?? ?? 8B 6E 6C",
    resolve: CALL,
};
pub const PROCESS_COMMANDS: Signature = Signature {
    name: "ImmediateContext::ProcessCommands",
    pattern: "E8 ?? ?? ?? ?? 48 8B 4B 30 FF 15",
    resolve: CALL,
};
pub const PREPROCESS_COMMANDS: Signature = Signature {
    name: "ImmediateContext::PreprocessCommands",
    pattern: "E8 ?? ?? ?? ?? 48 8B 7B 18 45 33 FF",
    resolve: CALL,
};
pub const EXECUTE_COMMANDS: Signature = Signature {
    name: "ImmediateContext::ExecuteCommands",
    pattern: "E8 ?? ?? ?? ?? E9 ?? ?? ?? ?? 0F B6 83 ?? ?? ?? ?? 3C 01 73 70",
    resolve: CALL,
};
pub const PRESENT: Signature = Signature {
    name: "SwapChain::Present",
    pattern: "E8 ?? ?? ?? ?? C6 46 79 00 EB 40",
    resolve: CALL,
};

pub const ALL: &[Signature] = &[
    DEVICE_INSTANCE,
    CREATE_TEXTURE_2D,
    CREATE_CONSTANT_BUFFER,
    PUSH_BACK_COMMAND,
    PROCESS_COMMANDS,
    PREPROCESS_COMMANDS,
    EXECUTE_COMMANDS,
    PRESENT,
];
