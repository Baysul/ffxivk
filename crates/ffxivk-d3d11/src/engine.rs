//! Takes the place of the engine's `ExecuteCommands`, for the one call that runs the main list of a frame.
//!
//! The rest of `ProcessCommands` stays as it is: it uploads, measures time and takes screenshots, all through our D3D11
//! objects. The engine's own version of the function stays usable, too, for the commands that we leave to it.

use crate::{
    live::{self, MEMORY},
    log,
};
use ffxivk_cmd_ir::{
    Address, CommandEntry, Memory as _,
    object::{ShaderBuffer, SwapChain},
};
use ffxivk_core::{
    program::{CALL, Program, Result, Searched},
    targets::{
        BUFFERED_FRAME, DEVICE_INSTANCE, EXECUTE_COMMANDS, PROCESS_COMMANDS, SHADER_BUFFERS,
    },
};
use std::{ffi::c_void, sync::OnceLock};
use windows::{Win32::Graphics::Dxgi::IDXGISwapChain, core::Interface};

/// `ImmediateContext::ExecuteCommands`: the context, the number of the list, a counter of commands, the list and its
/// length.
pub type ExecuteCommands =
    unsafe extern "system" fn(*mut c_void, u32, *mut u32, *const CommandEntry, u32);

/// What we found of the engine.
pub struct Engine {
    pub program: Program,
    pub execute_commands: ExecuteCommands,
    /// Where the engine keeps the address of its device.
    pub device: *const u64,
    /// Which of its three D3D11 objects each dynamic buffer uses now.
    pub buffered_frame: *const u32,
    pub shader_buffer: ShaderBuffer,
    /// The displacement of the call that is redirected.
    call: u32,
}

// SAFETY: the addresses are those of the game's code and data, which stay where they are.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

pub static ENGINE: OnceLock<Engine> = OnceLock::new();

/// `ProcessCommands` is shorter than this.
const LONGEST: usize = 0x400;

impl Engine {
    /// Fails if anything about the engine is not as expected. Nothing is changed yet.
    pub fn find(program: &Searched) -> Result<Self> {
        let process = program.find(&PROCESS_COMMANDS)?;
        let execute = program.find(&EXECUTE_COMMANDS)?;
        let code = program.read(process, LONGEST);
        let code = code.ok_or("ProcessCommands is cut short")?;
        let mut calls = (process + 1..).zip(&code).filter(|&(displacement, &byte)| {
            byte == CALL && program.target(displacement).is_ok_and(|to| to == execute)
        });
        let (Some((call, _)), None) = (calls.next(), calls.next()) else {
            return Err("ProcessCommands does not call ExecuteCommands once".into());
        };
        // SAFETY: this is the function, see `EXECUTE_COMMANDS`.
        let execute_commands =
            unsafe { std::mem::transmute::<*mut u8, ExecuteCommands>(program.at(execute)) };
        Ok(Self {
            program: **program,
            execute_commands,
            device: program.at(program.find(&DEVICE_INSTANCE)?),
            buffered_frame: program.at(program.find(&BUFFERED_FRAME)?),
            shader_buffer: ShaderBuffer {
                buffers: program.offset(&SHADER_BUFFERS)? as usize,
            },
            call,
        })
    }

    /// The swap chain of the game's window, once the engine has one.
    ///
    /// # Safety
    /// The engine is drawing or showing a frame, on this thread.
    pub unsafe fn swap_chain(&self) -> ffxivk_backend::Result<IDXGISwapChain> {
        // SAFETY: the engine keeps its device and its swap chain for as long as it draws.
        unsafe {
            let place = Address(self.device.read()).offset(ffxivk_cmd_ir::device::SWAP_CHAIN);
            let swap_chain: Option<Address> = MEMORY.value(place);
            let place = swap_chain.ok_or("no swap chain")?.offset(SwapChain::DXGI);
            let raw: Option<Address> = MEMORY.value(place);
            let raw = raw.ok_or("no swap chain")?.0 as *mut c_void;
            let swap_chain = IDXGISwapChain::from_raw_borrowed(&raw).ok_or("no swap chain")?;
            Ok(swap_chain.clone())
        }
    }

    /// Leads the call to us.
    ///
    /// # Safety
    /// The engine's render thread does not run yet.
    pub unsafe fn redirect(&self) -> Result<()> {
        // SAFETY: ours takes the same arguments, and nothing runs the call now.
        unsafe {
            self.program
                .call_function(self.call, live::execute_commands as *const ())
        }?;
        log::write("the engine's queue is ours");
        Ok(())
    }
}
