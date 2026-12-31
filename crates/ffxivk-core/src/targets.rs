//! The game functions `ffxivk` needs. Signatures come from FFXIVClientStructs (MIT).

use crate::signature::{CALL, Check, Field, Resolve, Signature};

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

/// Which of its three D3D11 objects each dynamic buffer uses for the frame that the render thread draws.
pub const BUFFERED_FRAME: Signature = Signature {
    name: "Buffered frame (static number)",
    // Where the immediate context runs `CopyResource`.
    pattern: "8B 15 ?? ?? ?? ?? 4C 8B 40 68 4C 8B 09 48 8B 94 D0 88 00 00 00",
    resolve: Resolve::Relative {
        offset: 2,
        length: 6,
    },
};

/// Where a buffer that shaders use has its D3D11 objects. The Evercold benchmark has them 8 bytes later than the game.
pub const SHADER_BUFFERS: Field = Field {
    name: "ShaderBuffer: D3D11 buffers (offset)",
    // `mov rdx, [rdx + rax * 8 + offset]` and `call [r9 + 0x150]`, which is `DispatchIndirect`.
    pattern: "48 8B 54 C2 ?? 41 FF 91 50 01 00 00",
    offset: 4,
};

pub const FIELDS: &[Field] = &[SHADER_BUFFERS, dlss::UPSCALER];

pub const ALL: &[Signature] = &[
    DEVICE_INSTANCE,
    BUFFERED_FRAME,
    CREATE_TEXTURE_2D,
    CREATE_CONSTANT_BUFFER,
    PUSH_BACK_COMMAND,
    PROCESS_COMMANDS,
    PREPROCESS_COMMANDS,
    EXECUTE_COMMANDS,
    PRESENT,
];

/// The parts of NVIDIA's library for DLSS (NGX) that the game calls, and what decides whether it does. All of them are
/// found at the place that calls them, because the functions themselves look alike.
pub mod dlss {
    use super::{Field, Resolve, Signature};

    const fn call(name: &'static str, pattern: &'static str, offset: usize) -> Signature {
        Signature {
            name,
            pattern,
            resolve: Resolve::Relative {
                offset,
                length: offset + 4,
            },
        }
    }

    pub const INIT: Signature = call(
        "NGX: Init",
        // The first argument is the game's number at NVIDIA.
        "B9 FB E2 03 06 4C 8B 80 ?? ?? ?? ?? E8 ?? ?? ?? ??",
        13,
    );
    pub const PARAMETERS: Signature = call(
        "NGX: GetCapabilityParameters",
        "48 8B CE E8 ?? ?? ?? ?? 25 00 00 F0 FF 3D 00 00 D0 BA 0F 84",
        4,
    );
    pub const DESTROY_PARAMETERS: Signature = call(
        "NGX: DestroyParameters",
        "48 8B 8B 58 01 00 00 E8 ?? ?? ?? ?? 33 C9 E8 ?? ?? ?? ??",
        8,
    );
    pub const SHUTDOWN: Signature = call(
        "NGX: Shutdown1",
        "48 8B 8B 58 01 00 00 E8 ?? ?? ?? ?? 33 C9 E8 ?? ?? ?? ??",
        15,
    );
    pub const CREATE: Signature = call(
        "NGX: CreateFeature",
        "BA 01 00 00 00 48 8B CE E8 ?? ?? ?? ?? 4D 8B 46 20",
        9,
    );
    pub const RELEASE: Signature = call(
        "NGX: ReleaseFeature",
        "48 8B 89 60 01 00 00 48 85 C9 74 0C E8 ?? ?? ?? ?? 0F B6 83",
        13,
    );
    pub const EVALUATE: Signature = call(
        "NGX: EvaluateFeature",
        "45 33 C9 4C 8B C3 48 8B D6 48 8B CD 48 8B 5C 24 50 48 8B 6C 24 58 48 8B 74 24 60 0F 28 74 24 30 \
         0F 28 7C 24 20 48 83 C4 40 5F E9 ?? ?? ?? ??",
        43,
    );

    /// `cmp [rdi + vendor], NVIDIA` and `jne`: whether the device is asked for DLSS at all.
    pub const VENDOR: Signature = Signature {
        name: "Device: is it NVIDIA's",
        pattern: "81 BF C0 09 00 00 DE 10 00 00 0F 85 ?? ?? ?? ??",
        resolve: Resolve::Start,
    };
    /// Where the displacement of its jump is, and where the next instruction is.
    pub const VENDOR_JUMP: u32 = 12;
    pub const VENDOR_NEXT: u32 = 16;
    /// `or [rdi + flags], DLSS`, where the same code goes if the device has it.
    pub const AVAILABLE: Signature = Signature {
        name: "Device: has DLSS",
        pattern: "81 8F 84 00 00 00 00 10 00 00",
        resolve: Resolve::Start,
    };

    /// What decides how high the scene is drawn. This and the next one are not in [`ALL`]: without them, there are no presets, and
    /// everything else works.
    pub const SIZES: Signature = Signature {
        name: "RenderTargetManager::Instance (static pointer)",
        // Where the settings for DLSS put the least height into it.
        pattern: "4C 8B 3D ?? ?? ?? ?? 85 C9 74 ?? 83 F9 01 75 ?? 41 8B 46 04",
        resolve: Resolve::Relative {
            offset: 3,
            length: 7,
        },
    };
    /// `movzx eax, [rbx + applied]`, and a comparison with the height that is wanted. If they differ and the first is not 0, the
    /// game asks for all sizes again. The benchmark has it 16 bytes later than the game.
    pub const APPLIED_HEIGHT: Signature = Signature {
        name: "RenderTargetManager: applied height (offset)",
        pattern: "0F B7 83 ?? ?? 00 00 66 85 C0 74 ?? 66 3B 83 ?? ?? 00 00 75",
        resolve: Resolve::Start,
    };
    /// Where the offsets of both are in that, as four bytes. The height that is wanted comes right after the one that was applied, and
    /// then the most and the least.
    pub const APPLIED_HEIGHT_OFFSET: u32 = 3;
    pub const HEIGHT_OFFSET: u32 = 15;
    /// Where they can be.
    pub const HEIGHTS: std::ops::Range<usize> = 0x680..0x800;

    /// Which upscaler the graphics settings have. DLSS is number 2. The benchmark has it 4 bytes later than the game.
    pub const UPSCALER: Field = Field {
        name: "GraphicsConfig: upscaler (offset)",
        // Where the camera decides whether it jitters.
        pattern: "44 0F B6 40 ?? 41 80 F8 02 74 ?? 83 78 2C 02",
        offset: 4,
    };
    /// By how much the camera scales its jitter. `rax` is the graphics settings: `movss xmm2, [rax + multiplier]`, and at
    /// [`AMPLITUDE_DOUBLED`] `addss xmm2, xmm2` and `movaps xmm1, xmm2`.
    pub const AMPLITUDE: Signature = Signature {
        name: "Camera: amplitude of the jitter",
        pattern: "F3 0F 10 50 ?? F3 0F 5C 15 ?? ?? ?? ?? F3 0F 5E C8 0F 57 C0 F3 0F 59 48 ?? F3 48 0F 2A C6 F3 0F 59 C9 \
                  F3 0F 59 D1 F3 0F 58 15 ?? ?? ?? ?? F3 0F 58 D2 0F 28 CA",
        resolve: Resolve::Start,
    };
    pub const AMPLITUDE_DOUBLED: u32 = 46;
    pub const AMPLITUDE_LENGTH: usize = 7;

    pub const ALL: &[Signature] = &[
        INIT,
        PARAMETERS,
        DESTROY_PARAMETERS,
        SHUTDOWN,
        CREATE,
        RELEASE,
        EVALUATE,
        VENDOR,
        AVAILABLE,
        AMPLITUDE,
    ];
}

/// The game's own settings, for our switch for FSR.
pub mod settings {
    use super::{Check, Resolve, Signature};
    use std::ffi::CStr;

    pub const FRAMEWORK: Signature = Signature {
        name: "Framework::Instance (static pointer)",
        pattern: "48 8B 1D ?? ?? ?? ?? 8B 7C 24",
        resolve: Resolve::Relative {
            offset: 3,
            length: 7,
        },
    };
    /// Its code has the offsets of an entry's value, its bounds and its owner, so the check is one for them, too.
    pub const SET_VALUE: (Signature, Check) = (
        Signature {
            name: "ConfigEntry::SetValueUInt",
            pattern: "48 83 EC ?? 44 8B 51 ?? 44 8B CA 44 8B 59",
            resolve: Resolve::Start,
        },
        Check {
            hash: 0xF6AB_45E1_D8D3_3D4B,
            length: 0xB5,
            displacements: &[0x31, 0xAA],
        },
    );
    /// The setting for the upscaler. Its number changes with patches, but its name does not.
    pub const UPSCALER: &CStr = c"GraphicsRezoUpscaleType";

    pub const DATA: &[Signature] = &[FRAMEWORK];
    pub const FUNCTIONS: &[(Signature, Check)] = &[SET_VALUE];
}

/// Functions of the engine that `ffxivk-engine-opt` replaces, and what they use. The code of each has to be exactly what we
/// know.
pub mod patches {
    use super::{Check, Resolve, Signature};

    type Function = (Signature, Check);

    const fn function(name: &'static str, pattern: &'static str, check: Check) -> Function {
        let resolve = Resolve::Start;
        let signature = Signature {
            name,
            pattern,
            resolve,
        };
        (signature, check)
    }

    pub const ACCESS_BONE_MODEL_SPACE: Function = function(
        "hkaPose::accessBoneModelSpace",
        "48 8B C4 89 50 10 53 57 48 81 EC B8 00 00 00 48 89 68 18 48 8B D9 48 89 70 E8 48 8B 01 4C 63 CA 45 85 C0",
        // Without the part for `PROPAGATE`.
        Check {
            hash: 0xF13C_EE56_8CE1_C4C3,
            length: 0x8A,
            displacements: &[0x35, 0x60, 0x86],
        },
    );
    pub const LINK: Function = function(
        "Notifier::Link",
        "40 53 48 83 EC 20 48 8B D9 48 8D 0D ?? ?? ?? ?? FF 15 ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 33 C9 48 85 C0 \
         74 11 48 89 58 08",
        Check {
            hash: 0xEF9F_4D5D_2B0A_D963,
            length: 0x57,
            displacements: &[0x0C, 0x12, 0x19, 0x2B, 0x40, 0x47, 0x53],
        },
    );
    pub const UNLINK: Function = (
        Signature {
            name: "Notifier::Unlink",
            pattern: "E8 ?? ?? ?? ?? 45 33 F6 48 8D 5E",
            resolve: super::CALL,
        },
        Check {
            hash: 0x3837_2D95_B02A_9709,
            length: 0x75,
            displacements: &[0x0C, 0x12, 0x33, 0x3C, 0x45, 0x65, 0x71],
        },
    );
    pub const GATHER_DEVICE: Function = function(
        "Device::GatherCommands",
        "4C 89 4C 24 20 4C 89 44 24 18 89 54 24 10 48 89 4C 24 08 48 83 EC 48 48 8B 44 24 50",
        Check {
            hash: 0x5B2E_5589_D0DA_3A76,
            length: 0x132,
            displacements: &[0x9A],
        },
    );
    pub const GATHER_CONTEXT: Function = function(
        "Context::GatherCommands",
        "48 89 54 24 10 55 41 54 41 56 48 83 EC 30 41 8B C0 4D 8B F1 48 FF C0 C7 02 00 00 00 00",
        Check {
            hash: 0x6207_2C66_83CB_2306,
            length: 0x21B,
            displacements: &[0x7D, 0x9F, 0x148, 0x15D, 0x1F1],
        },
    );
    pub const UPLOAD_BONES: Function = function(
        "Model::UploadBoneMatrices",
        "48 89 5C 24 20 55 56 41 54 41 55 41 57 48 8D AC 24 20 FF FF FF 48 81 EC E0 01 00 00 48 8B 05 ?? ?? ?? ?? \
         48 33 C4 48 89 45 30 0F B6 81 CC 00 00 00",
        Check {
            hash: 0x1A3B_9CDE_0F2D_657D,
            length: 0x620,
            displacements: &[
                0x1F, 0x60, 0x9A, 0x13B, 0x1D8, 0x21E, 0x227, 0x22E, 0x23A, 0x245, 0x27B, 0x2F4,
                0x357, 0x363, 0x5B8, 0x601,
            ],
        },
    );
    pub const EXECUTE_JOBS: Function = function(
        "TaskManager::ExecuteJobList",
        "45 85 C9 0F 84 ?? ?? ?? ?? 4C 8B DC 49 89 73 20 57 48 81 EC 00 01 00 00",
        Check {
            hash: 0xED14_B56C_63CB_6C1E,
            length: 0x1EB,
            displacements: &[
                0x1B, 0x5F, 0x6F, 0x7F, 0x86, 0x8C, 0x92, 0x99, 0xA4, 0xCC, 0x127, 0x132, 0x138,
                0x141, 0x151, 0x160, 0x1A9, 0x1B6, 0x1D6,
            ],
        },
    );
    pub const FUNCTIONS: &[Function] = &[
        ACCESS_BONE_MODEL_SPACE,
        LINK,
        UNLINK,
        GATHER_DEVICE,
        GATHER_CONTEXT,
        UPLOAD_BONES,
        EXECUTE_JOBS,
    ];

    /// The virtual functions of the task that uploads bones.
    pub const UPLOAD_BONES_TABLE: Signature = Signature {
        name: "Model part task (virtual functions)",
        pattern: "48 8D 05 ?? ?? ?? ?? 48 89 03 0F 57 C0 40 88 BB D8 00 00 00",
        resolve: Resolve::Relative {
            offset: 3,
            length: 7,
        },
    };
    pub const ALLOCATORS: Signature = Signature {
        name: "AllocatorManager::Instance (static pointer)",
        pattern: "74 12 48 8B 05 ?? ?? ?? ?? 48 8B 48 38",
        resolve: Resolve::Relative {
            offset: 5,
            length: 9,
        },
    };
    pub const ALLOCATOR_TABLE: Signature = Signature {
        name: "AllocatorHybrid (virtual functions)",
        pattern: "48 8D 05 ?? ?? ?? ?? 48 89 03 48 8D 4B 68 48 8D 05 ?? ?? ?? ?? 48 89 43 08 33 C0 48 89 43 10",
        resolve: Resolve::Relative {
            offset: 3,
            length: 7,
        },
    };
    pub const DATA: &[Signature] = &[UPLOAD_BONES_TABLE, ALLOCATORS, ALLOCATOR_TABLE];
}
