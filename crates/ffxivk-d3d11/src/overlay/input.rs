//! Sees what the mouse and the keyboard do before the game does, and keeps what is meant for the panel.
//!
//! This is a hook for the messages of the thread that has the game's window. It runs before the window hears of a message, so
//! also before Dalamud. While the panel is closed, it only looks for the key that opens it.

use super::{
    numbers,
    panel::{self, Button, LEFT},
    upscaling,
};
use crate::{choices::Key, exit, log, techniques};
use std::sync::atomic::{AtomicIsize, Ordering};
use windows::{
    Win32::{
        Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
        System::SystemServices::{MK_LBUTTON, MK_MBUTTON, MK_RBUTTON, MK_XBUTTON1, MK_XBUTTON2},
        UI::{
            Input::KeyboardAndMouse::{GetKeyState, VIRTUAL_KEY, VK_CONTROL, VK_MENU, VK_SHIFT},
            WindowsAndMessaging::*,
        },
    },
    core::Result,
};

/// The game's window.
static WINDOW: AtomicIsize = AtomicIsize::new(0);

/// Starts to listen to the game's window. It stays the same until the game ends.
pub fn listen(window: HWND) {
    if window.is_invalid()
        || WINDOW.swap(window.0.expose_provenance() as isize, Ordering::Relaxed) != 0
    {
        return;
    }
    // SAFETY: the window is alive, and the function has these arguments.
    let hooked = unsafe {
        let thread = GetWindowThreadProcessId(window, None);
        if thread == 0 {
            return log::write("the overlay hears nothing: the window has no thread");
        }
        numbers::follow(thread);
        SetWindowsHookExW(WH_GETMESSAGE, Some(look), None, thread)
    };
    match hooked {
        Ok(_) => {
            exit::watch();
            log::write("the overlay listens for its key");
        }
        Err(error) => log::write(format_args!("the overlay hears nothing: {error}")),
    }
}

/// Has the game's main thread come by here soon, even if nobody touches anything.
pub fn wake() {
    let window = WINDOW.load(Ordering::Relaxed);
    if window != 0 {
        let window = HWND(std::ptr::with_exposed_provenance_mut(window as usize));
        // SAFETY: this only leaves a message that means nothing. If the window is gone, there is an error and no harm.
        let posted = unsafe { PostMessageW(Some(window), WM_NULL, WPARAM(0), LPARAM(0)) };
        if let Err(error) = posted {
            log::once(format_args!("the game's window cannot be woken: {error}"));
        }
    }
}

/// # Safety
/// The system calls this, with a message.
unsafe extern "system" fn look(code: i32, removed: WPARAM, message: LPARAM) -> LRESULT {
    // SAFETY: the system gives a message that it is about to hand out, and we can change it. Nobody has a reference to it while
    // others can use it, too.
    unsafe {
        let place = message.0 as *mut MSG;
        if code == HC_ACTION as i32 && removed.0 as u32 & PM_REMOVE.0 != 0 && !place.is_null() {
            let message = place.read();
            if message.hwnd.0.addr() as isize == WINDOW.load(Ordering::Relaxed) && is_ours(&message)
            {
                (&raw mut (*place).message).write(WM_NULL);
            }
            techniques::look();
            if panel::is_open() {
                // The game's own window can change it, too.
                upscaling::look();
            }
        }
        CallNextHookEx(None, code, removed, message)
    }
}

/// Where a message about the mouse says that it is, as a part of the inside of the window.
///
/// # Safety
/// The window is alive.
unsafe fn place(window: HWND, position: LPARAM) -> Result<[f32; 2]> {
    let mut inside = RECT::default();
    // SAFETY: the caller guarantees the window.
    unsafe { GetClientRect(window, &mut inside) }?;
    let position = position.0 as u32;
    let [x, y] = [position, position >> 16].map(|part| f32::from(part as u16 as i16));
    Ok([
        x / inside.right.max(1) as f32,
        y / inside.bottom.max(1) as f32,
    ])
}

/// The buttons that a message says are held, in our order.
fn held(flags: usize) -> Button {
    let all = [MK_LBUTTON, MK_RBUTTON, MK_MBUTTON, MK_XBUTTON1, MK_XBUTTON2];
    let held = all.iter().enumerate();
    held.filter(|(_, flag)| flags as u32 & flag.0 != 0)
        .fold(0, |held, (bit, _)| held | 1 << bit)
}

fn is_pointer_hidden() -> bool {
    let mut facts = CURSORINFO {
        cbSize: size_of::<CURSORINFO>() as u32,
        ..CURSORINFO::default()
    };
    // SAFETY: the pointer leads to a variable here.
    let asked = unsafe { GetCursorInfo(&mut facts) };
    asked.is_ok() && facts.flags.0 & CURSOR_SHOWING.0 == 0
}

/// Whether the game must not hear of this.
///
/// # Safety
/// The message is one for a window that is alive.
unsafe fn is_ours(message: &MSG) -> bool {
    let kind = message.message;
    if matches!(kind, WM_KEYDOWN | WM_SYSKEYDOWN) {
        const REPEATED: isize = 1 << 30;
        // SAFETY: this only asks.
        let is_held = |key: VIRTUAL_KEY| unsafe { GetKeyState(i32::from(key.0)) } < 0;
        let key = Key {
            code: message.wParam.0 as u16,
            control: is_held(VK_CONTROL),
            alt: is_held(VK_MENU),
            shift: is_held(VK_SHIFT),
        };
        return panel::key_pressed(key, message.lParam.0 & REPEATED != 0);
    }
    if matches!(kind, WM_KEYUP | WM_SYSKEYUP) {
        return panel::key_released(message.wParam.0 as u16);
    }
    if !(WM_MOUSEFIRST..=WM_MOUSELAST).contains(&kind) || !panel::follows_mouse() {
        return false;
    }
    if matches!(kind, WM_MOUSEWHEEL | WM_MOUSEHWHEEL) {
        return panel::turned_wheel(held(message.wParam.0));
    }
    // SAFETY: the caller guarantees the window.
    let Ok(place) = (unsafe { place(message.hwnd, message.lParam) }) else {
        return false;
    };
    let flags = message.wParam.0;
    let now = held(flags);
    // Which of the two additional buttons it is.
    let other: Button = if flags >> 16 == 1 { 1 << 3 } else { 1 << 4 };
    const RIGHT: Button = 1 << 1;
    const MIDDLE: Button = 1 << 2;
    match kind {
        WM_MOUSEMOVE => panel::moved(place, now, is_pointer_hidden),
        WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => panel::pressed(place, LEFT, now),
        WM_RBUTTONDOWN | WM_RBUTTONDBLCLK => panel::pressed(place, RIGHT, now),
        WM_MBUTTONDOWN | WM_MBUTTONDBLCLK => panel::pressed(place, MIDDLE, now),
        WM_XBUTTONDOWN | WM_XBUTTONDBLCLK => panel::pressed(place, other, now),
        WM_LBUTTONUP => panel::released(place, LEFT),
        WM_RBUTTONUP => panel::released(place, RIGHT),
        WM_MBUTTONUP => panel::released(place, MIDDLE),
        WM_XBUTTONUP => panel::released(place, other),
        _ => false,
    }
}
