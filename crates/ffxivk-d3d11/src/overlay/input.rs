//! Sees what the mouse and the keyboard do before the game does, and keeps what is meant for the panel.
//!
//! This is a hook for the messages of the thread that has the game's window. It runs before the window hears of a message, so
//! also before Dalamud. While the panel is closed, it only looks for the key that opens it.

use super::{
    numbers,
    panel::{self, Button, LEFT},
};
use crate::{choices::Key, log};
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
        numbers::follow(thread);
        SetWindowsHookExW(WH_GETMESSAGE, Some(look), None, thread)
    };
    match hooked {
        Ok(_) => log::write("the overlay listens for its key"),
        Err(error) => log::write(format_args!("the overlay hears nothing: {error}")),
    }
}

/// # Safety
/// The system calls this, with a message.
unsafe extern "system" fn look(code: i32, removed: WPARAM, message: LPARAM) -> LRESULT {
    // SAFETY: the system gives a message that it is about to hand out, and we can change it.
    unsafe {
        if code == HC_ACTION as i32
            && removed.0 as u32 & PM_REMOVE.0 != 0
            && let Some(message) = (message.0 as *mut MSG).as_mut()
            && message.hwnd.0.addr() as isize == WINDOW.load(Ordering::Relaxed)
            && is_ours(message)
        {
            message.message = WM_NULL;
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
        return panel::turned_wheel();
    }
    // SAFETY: the caller guarantees the window.
    let Ok(place) = (unsafe { place(message.hwnd, message.lParam) }) else {
        return false;
    };
    let flags = message.wParam.0;
    // Which of the two additional buttons it is.
    let other: Button = if flags >> 16 == 1 { 1 << 3 } else { 1 << 4 };
    const RIGHT: Button = 1 << 1;
    const MIDDLE: Button = 1 << 2;
    match kind {
        WM_MOUSEMOVE => panel::moved(place, held(flags), is_pointer_hidden),
        WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => panel::pressed(place, LEFT),
        WM_RBUTTONDOWN | WM_RBUTTONDBLCLK => panel::pressed(place, RIGHT),
        WM_MBUTTONDOWN | WM_MBUTTONDBLCLK => panel::pressed(place, MIDDLE),
        WM_XBUTTONDOWN | WM_XBUTTONDBLCLK => panel::pressed(place, other),
        WM_LBUTTONUP => panel::released(place, LEFT),
        WM_RBUTTONUP => panel::released(place, RIGHT),
        WM_MBUTTONUP => panel::released(place, MIDDLE),
        WM_XBUTTONUP => panel::released(place, other),
        _ => false,
    }
}
