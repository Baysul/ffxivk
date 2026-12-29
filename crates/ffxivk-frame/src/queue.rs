//! The recorded commands in the order in which the engine runs them.

use crate::recording::Recording;
pub use ffxivk_cmd_ir::{Missing, queue::Command};

/// Sub lists are put in place of the commands that run them. Commands that the engine drops are left out.
pub fn commands(recording: &Recording) -> Result<Vec<Command>, Missing> {
    let mut commands = Vec::new();
    recording.queue().run(recording, &mut |command| {
        commands.push(command);
        Ok::<_, Missing>(())
    })?;
    Ok(commands)
}
