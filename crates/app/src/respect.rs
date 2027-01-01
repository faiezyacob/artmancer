//! Making room on the graphics card for other apps, such as a game.
//!
//! When one of the apps the user listed is open, the models keep more graphics memory free
//! and fewer of their blocks on the card. Windows itself takes no notice of other apps, so
//! the app looks at the list of running processes now and then and tells `krea2::stack`.

use std::sync::{Arc, Mutex};

use crate::store;

/// What the worker and the settings share: whether other apps are respected, and which.
#[derive(Clone, Default)]
pub struct Watch {
    inner: Arc<Mutex<Inner>>,
}

#[derive(Default)]
struct Inner {
    on: bool,
    apps: Vec<String>,
    /// The listed app that was last found running.
    active: Option<String>,
}

impl Watch {
    /// Sets whether other apps are respected, and which ones, and looks at once.
    pub fn set(&self, on: bool, apps: Vec<String>) {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.on = on;
            inner.apps = apps;
        }
        self.sync();
    }

    /// Looks at which apps are running and tells the models how much graphics memory to leave
    /// free. Returns the respected app that is open now, if any. Called before and during jobs.
    pub fn sync(&self) -> Option<String> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let active = if inner.on { first_running(&inner.apps, &running_exes()) } else { None };
        krea2::stack::set_respect(active.is_some());
        if active != inner.active {
            match &active {
                Some(app) => store::log(&format!("{app} is open: making room on the graphics card for it")),
                None => store::log("the graphics card is fully available again"),
            }
            inner.active = active.clone();
        }
        active
    }

    /// Looks again in the background every quarter second, so an app opened during a long step,
    /// a load or the prompt writer is noticed without waiting for the next job or step.
    pub fn watch_in_background(&self) {
        let watch = self.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            watch.sync();
        });
    }

    /// The respected app that is open now, without changing anything. For the settings page.
    pub fn current(&self) -> Option<String> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.on { first_running(&inner.apps, &running_exes()) } else { None }
    }
}

/// The name of the program a list entry means: its file name, ending in `.exe`, in lower case.
pub fn normalised(entry: &str) -> Option<String> {
    let entry = entry.trim().trim_matches('"').trim();
    let name = entry.rsplit(['\\', '/']).next()?.trim();
    if name.is_empty() {
        return None;
    }
    let name = name.to_ascii_lowercase();
    Some(if name.ends_with(".exe") { name } else { format!("{name}.exe") })
}

/// Whether a running program `exe` (such as `dota2.exe`) is the app a list entry names.
pub fn matches(entry: &str, exe: &str) -> bool {
    normalised(entry).is_some_and(|name| name.eq_ignore_ascii_case(exe.trim()))
}

/// The first listed app that is running, as the process calls it, if any.
pub fn first_running(apps: &[String], running: &[String]) -> Option<String> {
    apps.iter().find_map(|entry| running.iter().find(|exe| matches(entry, exe)).cloned())
}

/// Adds an app to the list, as its program name, unless it is already there or empty.
pub fn add(apps: &mut Vec<String>, entry: &str) -> bool {
    let Some(name) = normalised(entry) else { return false };
    if apps.iter().any(|a| normalised(a).as_deref() == Some(name.as_str())) {
        return false;
    }
    apps.push(name);
    true
}

/// The program names of every process running now, as Windows writes them.
#[cfg(windows)]
fn running_exes() -> Vec<String> {
    processes().into_iter().map(|(_, name)| name).collect()
}

/// The apps that have a window open now: their program name and the title of the window.
/// One line an app, with the first window found for it.
#[cfg(windows)]
pub fn open_windows() -> Vec<(String, String)> {
    use std::ffi::c_void;
    type Hwnd = *mut c_void;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumWindows(callback: unsafe extern "system" fn(Hwnd, isize) -> i32, lparam: isize) -> i32;
        fn IsWindowVisible(hwnd: Hwnd) -> i32;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn GetWindowTextW(hwnd: Hwnd, text: *mut u16, most: i32) -> i32;
        fn GetWindowThreadProcessId(hwnd: Hwnd, process: *mut u32) -> u32;
    }

    struct Open {
        exes: std::collections::HashMap<u32, String>,
        found: Vec<(String, String)>,
    }

    unsafe extern "system" fn visit(hwnd: Hwnd, lparam: isize) -> i32 {
        let open = &mut *(lparam as *mut Open);
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return 1;
        }
        let mut text = vec![0u16; len as usize + 1];
        let written = GetWindowTextW(hwnd, text.as_mut_ptr(), text.len() as i32);
        if written <= 0 {
            return 1;
        }
        let title = String::from_utf16_lossy(&text[..written as usize]);
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut pid);
        if let Some(exe) = open.exes.get(&pid) {
            if !exe.eq_ignore_ascii_case("artmancer.exe") {
                open.found.push((exe.clone(), title));
            }
        }
        1
    }

    let mut open = Open { exes: processes().into_iter().collect(), found: Vec::new() };
    unsafe { EnumWindows(visit, &mut open as *mut Open as isize) };
    let mut seen = std::collections::HashSet::new();
    open.found.retain(|(exe, _)| seen.insert(exe.to_ascii_lowercase()));
    open.found.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
    open.found
}

/// Every process running now: its number and its program name.
#[cfg(windows)]
fn processes() -> Vec<(u32, String)> {
    use std::ffi::c_void;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const MAX_PATH: usize = 260;

    /// `PROCESSENTRY32W` from Windows' Tool Help API.
    #[repr(C)]
    struct Entry {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; MAX_PATH],
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> *mut c_void;
        fn Process32FirstW(snapshot: *mut c_void, entry: *mut Entry) -> i32;
        fn Process32NextW(snapshot: *mut c_void, entry: *mut Entry) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    let mut found = Vec::new();
    let mut entry = Entry {
        dw_size: std::mem::size_of::<Entry>() as u32,
        cnt_usage: 0,
        th32_process_id: 0,
        th32_default_heap_id: 0,
        th32_module_id: 0,
        cnt_threads: 0,
        th32_parent_process_id: 0,
        pc_pri_class_base: 0,
        dw_flags: 0,
        sz_exe_file: [0; MAX_PATH],
    };
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot.is_null() || snapshot as isize == -1 {
            return found;
        }
        let mut more = Process32FirstW(snapshot, &mut entry);
        while more != 0 {
            let len = entry.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(MAX_PATH);
            if len > 0 {
                found.push((entry.th32_process_id, String::from_utf16_lossy(&entry.sz_exe_file[..len])));
            }
            more = Process32NextW(snapshot, &mut entry);
        }
        CloseHandle(snapshot);
    }
    found
}

#[cfg(not(windows))]
fn running_exes() -> Vec<String> {
    Vec::new()
}

#[cfg(not(windows))]
pub fn open_windows() -> Vec<(String, String)> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_matches_its_program_in_any_common_spelling() {
        for entry in ["dota2.exe", "Dota2.EXE", "  dota2 ", "\"dota2.exe\"", r"C:\Games\Dota 2\game\bin\win64\dota2.exe"] {
            assert!(matches(entry, "dota2.exe"), "{entry}");
        }
        assert!(!matches("dota2.exe", "dota2launcher.exe"));
        assert!(!matches("", "dota2.exe"));
    }

    #[test]
    fn the_first_listed_app_that_is_open_answers() {
        let apps = vec!["firefox.exe".to_string(), "dota2.exe".to_string()];
        let running = vec!["explorer.exe".to_string(), "Dota2.exe".to_string(), "firefox.exe".to_string()];
        assert_eq!(first_running(&apps, &running).as_deref(), Some("firefox.exe"));
        assert_eq!(first_running(&apps[1..], &running).as_deref(), Some("Dota2.exe"));
        assert_eq!(first_running(&apps, &["explorer.exe".to_string()]), None);
    }

    #[test]
    fn adding_puts_the_program_name_in_once() {
        let mut apps = Vec::new();
        assert!(add(&mut apps, "Dota 2\\dota2.exe"));
        assert!(!add(&mut apps, "dota2"));
        assert!(!add(&mut apps, "   "));
        assert_eq!(apps, vec!["dota2.exe".to_string()]);
    }

    #[cfg(windows)]
    #[test]
    fn sees_the_programs_that_are_running() {
        let exes = running_exes();
        assert!(exes.iter().filter(|e| e.to_ascii_lowercase().ends_with(".exe")).count() > 5, "{}", exes.len());
        for (exe, title) in open_windows() {
            assert!(exe.to_ascii_lowercase().ends_with(".exe"), "{exe}");
            assert!(!title.is_empty());
        }
    }
}
