//! Desktop notifications for finished jobs, when the window is out of sight.
//!
//! On Windows this is a tray balloon/toast through `Shell_NotifyIconW`. Each notification runs
//! on its own small thread with a message-only window, shows the balloon and removes the tray
//! icon again after a few seconds. Other platforms do nothing for now.

/// Shows a desktop notification with `title` and `body`. Never blocks the caller.
pub fn show(title: &str, body: &str) {
    let (title, body) = (title.to_string(), body.to_string());
    #[cfg(windows)]
    std::thread::spawn(move || unsafe {
        let _ = show_windows(&title, &body);
    });
    #[cfg(not(windows))]
    {
        let _ = (title, body);
    }
}

#[cfg(windows)]
fn to_wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Copies `text` into a fixed NUL-terminated buffer, truncating to fit.
#[cfg(any(windows, test))]
fn copy_wide(dst: &mut [u16], text: &str) {
    let capacity = dst.len().saturating_sub(1);
    let mut n = 0;
    for (slot, ch) in dst.iter_mut().zip(text.encode_utf16().take(capacity)) {
        *slot = ch;
        n += 1;
    }
    if n < dst.len() {
        dst[n] = 0;
    }
}

#[cfg(windows)]
unsafe fn show_windows(title: &str, body: &str) -> Result<(), ()> {
    use std::mem::size_of;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Shell::{
        ExtractIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO, NIIF_RESPECT_QUIET_TIME, NIM_ADD, NIM_DELETE,
        NIM_MODIFY, NOTIFYICONDATAW, Shell_NotifyIconW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyWindow, DispatchMessageW, HWND_MESSAGE, IDI_APPLICATION,
        LoadIconW, MSG, PM_REMOVE, PeekMessageW, RegisterClassExW, TranslateMessage, UnregisterClassW, WM_APP,
        WNDCLASSEXW,
    };

    static NEXT: AtomicU32 = AtomicU32::new(1);

    let hinstance = GetModuleHandleW(ptr::null());
    let class_name = to_wide(&format!("ArtmancerNotify{}", NEXT.fetch_add(1, Ordering::Relaxed)));

    let mut class: WNDCLASSEXW = std::mem::zeroed();
    class.cbSize = size_of::<WNDCLASSEXW>() as u32;
    class.lpfnWndProc = Some(DefWindowProcW);
    class.hInstance = hinstance;
    class.lpszClassName = class_name.as_ptr();
    if RegisterClassExW(&class) == 0 {
        return Err(());
    }

    let hwnd = CreateWindowExW(
        0,
        class_name.as_ptr(),
        class_name.as_ptr(),
        0,
        0,
        0,
        0,
        0,
        HWND_MESSAGE,
        ptr::null_mut(),
        hinstance,
        ptr::null(),
    );
    if hwnd.is_null() {
        UnregisterClassW(class_name.as_ptr(), hinstance);
        return Err(());
    }

    // The app's own icon, from the icon resource linked into the executable. Fall back to a
    // stock icon when the program has none (for example a test binary).
    let extracted = std::env::current_exe().ok().and_then(|p| {
        let path = to_wide(&p.to_string_lossy());
        let h = ExtractIconW(ptr::null_mut(), path.as_ptr(), 0);
        (!h.is_null()).then_some(h)
    });
    let (icon, icon_owned) = match extracted {
        Some(h) => (h, true),
        None => {
            let h = LoadIconW(ptr::null_mut(), IDI_APPLICATION);
            if h.is_null() {
                DestroyWindow(hwnd);
                UnregisterClassW(class_name.as_ptr(), hinstance);
                return Err(());
            }
            (h, false)
        }
    };
    let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
    nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
    nid.hWnd = hwnd;
    nid.uID = 1;
    nid.uFlags = NIF_ICON | NIF_TIP | NIF_MESSAGE;
    nid.uCallbackMessage = WM_APP + 1;
    nid.hIcon = icon;
    copy_wide(&mut nid.szTip, "Artmancer");
    if Shell_NotifyIconW(NIM_ADD, &nid) == 0 {
        DestroyWindow(hwnd);
        UnregisterClassW(class_name.as_ptr(), hinstance);
        if icon_owned {
            DestroyIcon(icon);
        }
        return Err(());
    }

    nid.uFlags = NIF_INFO;
    nid.dwInfoFlags = NIIF_INFO | NIIF_RESPECT_QUIET_TIME;
    copy_wide(&mut nid.szInfoTitle, title);
    copy_wide(&mut nid.szInfo, body);
    let shown = Shell_NotifyIconW(NIM_MODIFY, &nid) != 0;

    // Keep the icon and its message window alive while the balloon is up.
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        let mut msg: MSG = std::mem::zeroed();
        while PeekMessageW(&mut msg, hwnd, 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let mut gone: NOTIFYICONDATAW = std::mem::zeroed();
    gone.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
    gone.hWnd = hwnd;
    gone.uID = 1;
    Shell_NotifyIconW(NIM_DELETE, &gone);
    DestroyWindow(hwnd);
    UnregisterClassW(class_name.as_ptr(), hinstance);
    if icon_owned {
        DestroyIcon(icon);
    }
    if shown { Ok(()) } else { Err(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_text_is_copied_and_truncated() {
        let mut buf = [1u16; 8];
        copy_wide(&mut buf, "hello");
        assert_eq!(&buf[..5], "hello".encode_utf16().collect::<Vec<_>>().as_slice());
        assert_eq!(buf[5], 0);
        let mut small = [1u16; 4];
        copy_wide(&mut small, "longer");
        assert_eq!(small[3], 0);
        assert_eq!(&small[..3], "lon".encode_utf16().collect::<Vec<_>>().as_slice());
    }
}
