use flowasr_core::domain::{CapsuleState, StreamingMode};
use std::collections::VecDeque;

/// Reserved System Tray context menu item IDs.
pub const ID_MENU_STATUS: usize = 1000;
pub const ID_MENU_SETTINGS: usize = 1001;
pub const ID_MENU_AUTOSTART: usize = 1002;
pub const ID_MENU_QUIT: usize = 1003;
pub const ID_MENU_MODE_REALTIME: usize = 1004;
pub const ID_MENU_MODE_QWEN3_CHUNK: usize = 1005;
pub const ID_MENU_MODE_QWEN3_CHUNK_1_7B: usize = 1006;
pub const ID_MENU_TOGGLE_REVISION: usize = 1007;

/// Window class name of the hidden System Tray owner window (used to detect/activate an existing
/// FlowASR instance on second-instance launch).
pub const TRAY_WINDOW_CLASS: &str = "FlowASRTrayWindowClass";
/// Registered window message name sent by a second launch to open the existing instance's Settings.
pub const SHOW_SETTINGS_MESSAGE_NAME: &str = "FlowASRShowSettingsMessage";

/// Platform-independent representation of a System Tray context menu entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrayMenuItem {
    Action {
        id: usize,
        label: String,
        enabled: bool,
        checked: bool,
    },
    Separator,
}

/// Builds the canonical System Tray context menu items, keeping the Auto-Start checkmark
/// synchronized with the current Windows `Run` registry state.
pub fn tray_menu_items(status_label: &str, auto_start_checked: bool) -> Vec<TrayMenuItem> {
    tray_menu_items_with_mode(
        status_label,
        auto_start_checked,
        StreamingMode::RealtimeZipformer,
    )
}

/// Builds the System Tray context menu items with instant live switching between
/// Realtime Streaming (`Streaming Zipformer`) and Chunk Streaming (`Qwen3-ASR 0.6B` / `1.7B`).
pub fn tray_menu_items_with_mode(
    status_label: &str,
    auto_start_checked: bool,
    streaming_mode: StreamingMode,
) -> Vec<TrayMenuItem> {
    tray_menu_items_full(status_label, auto_start_checked, streaming_mode, true)
}

/// Builds the full System Tray context menu including all 3 streaming modes and the independent
/// Stage-3 post-speech Revision (`Qwen3-1.7B`) toggle.
pub fn tray_menu_items_full(
    status_label: &str,
    auto_start_checked: bool,
    streaming_mode: StreamingMode,
    revision_enabled: bool,
) -> Vec<TrayMenuItem> {
    vec![
        TrayMenuItem::Action {
            id: ID_MENU_STATUS,
            label: status_label.to_string(),
            enabled: false,
            checked: false,
        },
        TrayMenuItem::Separator,
        TrayMenuItem::Action {
            id: ID_MENU_MODE_REALTIME,
            label: StreamingMode::RealtimeZipformer.display_label().to_string(),
            enabled: true,
            checked: streaming_mode == StreamingMode::RealtimeZipformer,
        },
        TrayMenuItem::Action {
            id: ID_MENU_MODE_QWEN3_CHUNK,
            label: StreamingMode::Qwen3Chunk.display_label().to_string(),
            enabled: true,
            checked: streaming_mode == StreamingMode::Qwen3Chunk,
        },
        TrayMenuItem::Action {
            id: ID_MENU_MODE_QWEN3_CHUNK_1_7B,
            label: StreamingMode::Qwen3Chunk1_7B.display_label().to_string(),
            enabled: true,
            checked: streaming_mode == StreamingMode::Qwen3Chunk1_7B,
        },
        TrayMenuItem::Separator,
        TrayMenuItem::Action {
            id: ID_MENU_TOGGLE_REVISION,
            label: "Post-Speech Revision (Qwen3-1.7B)".to_string(),
            enabled: true,
            checked: revision_enabled,
        },
        TrayMenuItem::Separator,
        TrayMenuItem::Action {
            id: ID_MENU_SETTINGS,
            label: "Settings...".to_string(),
            enabled: true,
            checked: false,
        },
        TrayMenuItem::Action {
            id: ID_MENU_AUTOSTART,
            label: "Auto-Start on Login".to_string(),
            enabled: true,
            checked: auto_start_checked,
        },
        TrayMenuItem::Separator,
        TrayMenuItem::Action {
            id: ID_MENU_QUIT,
            label: "Quit FlowASR".to_string(),
            enabled: true,
            checked: false,
        },
    ]
}

/// Formats the System Tray tooltip text for a given `CapsuleState`.
pub fn tray_tooltip_for_capsule(state: &CapsuleState) -> String {
    match state {
        CapsuleState::Hidden => "FlowASR — Idle".to_string(),
        CapsuleState::Listening { .. } => "FlowASR — Listening".to_string(),
        CapsuleState::Revising => "FlowASR — Revising".to_string(),
    }
}

/// Formats the System Tray tooltip text including the currently active `StreamingMode`.
pub fn tray_tooltip_for_capsule_and_mode(state: &CapsuleState, mode: StreamingMode) -> String {
    let base = tray_tooltip_for_capsule(state);
    let tag = match mode {
        StreamingMode::RealtimeZipformer => "Zipformer",
        StreamingMode::Qwen3Chunk => "Qwen3-ASR 0.6B Chunk",
        StreamingMode::Qwen3Chunk1_7B => "Qwen3-ASR 1.7B Chunk",
    };
    format!("{base} [{tag}]")
}

/// Bounded FIFO notification queue ensuring back-to-back tray notifications are never dropped.
#[derive(Debug, Default, Clone)]
pub struct TrayNotificationQueue {
    items: VecDeque<(String, String)>,
}

impl TrayNotificationQueue {
    const MAX_QUEUED: usize = 32;

    pub fn new() -> Self {
        Self {
            items: VecDeque::new(),
        }
    }

    pub fn push(&mut self, title: impl Into<String>, body: impl Into<String>) {
        if self.items.len() >= Self::MAX_QUEUED {
            self.items.pop_front();
        }
        self.items.push_back((title.into(), body.into()));
    }

    pub fn pop_front(&mut self) -> Option<(String, String)> {
        self.items.pop_front()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

#[cfg(windows)]
pub mod win32_tray {
    use super::{
        tray_menu_items_full, tray_tooltip_for_capsule_and_mode, TrayMenuItem,
        TrayNotificationQueue, ID_MENU_AUTOSTART, ID_MENU_MODE_QWEN3_CHUNK,
        ID_MENU_MODE_QWEN3_CHUNK_1_7B, ID_MENU_MODE_REALTIME, ID_MENU_QUIT, ID_MENU_SETTINGS,
        ID_MENU_TOGGLE_REVISION, SHOW_SETTINGS_MESSAGE_NAME, TRAY_WINDOW_CLASS,
    };
    use crate::capsule::win32_capsule::StatusCapsule;
    use crate::settings_window::win32_settings::SettingsWindow;
    use crate::win32_util::to_wide_null;
    use flowasr_core::domain::{CapsuleState, HostEvent, StreamingMode, TriggerHotkey};
    use flowasr_core::traits::HostError;
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::{Arc, Mutex};
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HWND, LPARAM, LRESULT, POINT,
        WPARAM,
    };
    use windows_sys::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject, HBITMAP};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::CreateMutexW;
    use windows_sys::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_INFO, NIM_ADD,
        NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AllowSetForegroundWindow, AppendMenuW, CreateIconIndirect, CreatePopupMenu,
        CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu, DestroyWindow,
        DispatchMessageW, FindWindowW, GetCursorPos, GetMessageW, GetWindowLongPtrW, LoadIconW,
        PostMessageW, PostQuitMessage, RegisterClassW, RegisterWindowMessageW,
        SetForegroundWindow, SetMenuDefaultItem, SetWindowLongPtrW, TrackPopupMenu,
        TranslateMessage, ASFW_ANY, CREATESTRUCTW, GWLP_USERDATA, HICON, ICONINFO,
        IDI_APPLICATION, MF_CHECKED, MF_GRAYED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG,
        TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RIGHTBUTTON, WM_APP, WM_COMMAND, WM_CONTEXTMENU,
        WM_CREATE, WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WNDCLASSW,
        WS_EX_TOOLWINDOW, WS_POPUP,
    };

    const TRAY_ICON_UID: u32 = 1;
    const SINGLE_INSTANCE_MUTEX_NAME: &str = "Local\\FlowASR_SingleInstance_Mutex";

    const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
    const WM_TRAY_UPDATE_CAPSULE: u32 = WM_APP + 2;
    const WM_TRAY_NOTIFY: u32 = WM_APP + 3;
    const WM_TRAY_SHUTDOWN: u32 = WM_APP + 4;
    const WM_TRAY_OPEN_SETTINGS: u32 = WM_APP + 5;
    const WM_TRAY_SYNC_AUTOSTART: u32 = WM_APP + 6;
    const WM_TRAY_SYNC_HOTKEY: u32 = WM_APP + 7;
    const WM_TRAY_SYNC_STREAMING_MODE: u32 = WM_APP + 8;

    /// Guard ensuring only one `FlowASR.exe` tray instance runs per user session.
    /// Launching a second instance (for example, clicking a pinned taskbar icon) forwards
    /// a `ShowSettings` message to the running instance instead of creating a duplicate tray icon.
    pub struct SingleInstanceGuard {
        handle: HANDLE,
    }

    pub enum InstanceAcquisition {
        Primary(SingleInstanceGuard),
        AlreadyRunning,
    }

    impl SingleInstanceGuard {
        pub fn acquire() -> Result<InstanceAcquisition, HostError> {
            let name = to_wide_null(SINGLE_INSTANCE_MUTEX_NAME);
            unsafe {
                let handle = CreateMutexW(null_mut(), 0, name.as_ptr());
                if handle.is_null() {
                    let err = GetLastError();
                    return Err(HostError::System(format!(
                        "CreateMutexW for single instance failed with Win32 error {err}"
                    )));
                }
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    CloseHandle(handle);
                    return Ok(InstanceAcquisition::AlreadyRunning);
                }
                Ok(InstanceAcquisition::Primary(Self { handle }))
            }
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }

    /// Signals an already-running FlowASR instance to open and focus its Settings window.
    pub fn notify_existing_instance_to_open_settings() -> bool {
        let class_name = to_wide_null(TRAY_WINDOW_CLASS);
        let msg_name = to_wide_null(SHOW_SETTINGS_MESSAGE_NAME);
        unsafe {
            let hwnd = FindWindowW(class_name.as_ptr(), null_mut());
            if hwnd.is_null() {
                return false;
            }
            let msg = RegisterWindowMessageW(msg_name.as_ptr());
            if msg == 0 {
                return false;
            }
            // Grant foreground activation rights so the primary instance can bring Settings forward.
            let _ = AllowSetForegroundWindow(ASFW_ANY);
            PostMessageW(hwnd, msg, 0, 0) != 0
        }
    }

    struct TraySharedData {
        tooltip: String,
        capsule_state: CapsuleState,
        current_hotkey: TriggerHotkey,
        auto_start_checked: bool,
        streaming_mode: StreamingMode,
        revision_enabled: bool,
        pending_notifications: TrayNotificationQueue,
    }

    /// Thread-safe handle allowing `Win32DesktopHost` to drive the System Tray, Settings window,
    /// and bottom status capsule cleanly on the Win32 UI thread.
    #[derive(Clone)]
    pub struct TrayMessenger {
        hwnd_raw: usize,
        destroyed: Arc<AtomicBool>,
        shared: Arc<Mutex<TraySharedData>>,
    }

    impl TrayMessenger {
        pub fn update_capsule(&self, state: &CapsuleState) {
            if let Ok(mut guard) = self.shared.lock() {
                let mode = guard.streaming_mode;
                guard.tooltip = tray_tooltip_for_capsule_and_mode(state, mode);
                guard.capsule_state = state.clone();
            }
            self.post(WM_TRAY_UPDATE_CAPSULE);
        }

        pub fn sync_streaming_mode(&self, mode: StreamingMode) {
            if let Ok(mut guard) = self.shared.lock() {
                guard.streaming_mode = mode;
                guard.tooltip = tray_tooltip_for_capsule_and_mode(&guard.capsule_state, mode);
            }
            self.post(WM_TRAY_SYNC_STREAMING_MODE);
        }

        pub fn sync_revision_enabled(&self, enabled: bool) {
            if let Ok(mut guard) = self.shared.lock() {
                guard.revision_enabled = enabled;
            }
        }

        pub fn open_settings(&self, hotkey: &TriggerHotkey, auto_start: bool) {
            if let Ok(mut guard) = self.shared.lock() {
                guard.current_hotkey = hotkey.clone();
                guard.auto_start_checked = auto_start;
            }
            self.post(WM_TRAY_OPEN_SETTINGS);
        }

        pub fn sync_auto_start(&self, enabled: bool) {
            if let Ok(mut guard) = self.shared.lock() {
                guard.auto_start_checked = enabled;
            }
            self.post(WM_TRAY_SYNC_AUTOSTART);
        }

        pub fn sync_hotkey(&self, hotkey: &TriggerHotkey) {
            if let Ok(mut guard) = self.shared.lock() {
                guard.current_hotkey = hotkey.clone();
            }
            self.post(WM_TRAY_SYNC_HOTKEY);
        }

        pub fn is_auto_start_checked(&self) -> bool {
            self.shared
                .lock()
                .map(|g| g.auto_start_checked)
                .unwrap_or(false)
        }

        pub fn notify(&self, title: &str, body: &str) {
            if let Ok(mut guard) = self.shared.lock() {
                guard.pending_notifications.push(title, body);
            }
            self.post(WM_TRAY_NOTIFY);
        }

        pub fn request_shutdown(&self) {
            self.post(WM_TRAY_SHUTDOWN);
        }

        fn post(&self, msg: u32) {
            if !self.destroyed.load(Ordering::Acquire) {
                unsafe {
                    PostMessageW(self.hwnd_raw as HWND, msg, 0, 0);
                }
            }
        }
    }

    struct WindowUserState {
        event_tx: Sender<HostEvent>,
        destroyed: Arc<AtomicBool>,
        shared: Arc<Mutex<TraySharedData>>,
        icon: HICON,
        owns_icon: bool,
        taskbar_created_msg: u32,
        show_settings_msg: u32,
        icon_added: bool,
        capsule: Option<StatusCapsule>,
        settings: SettingsWindow,
    }

    /// Native Win32 resident System Tray owner window (`WS_POPUP | WS_EX_TOOLWINDOW`, hidden,
    /// zero taskbar button while idle). Owns the Settings window (created lazily) and the bottom
    /// status capsule on the UI thread.
    pub struct SystemTray {
        hwnd: HWND,
    }

    impl SystemTray {
        pub fn create(
            event_tx: Sender<HostEvent>,
            initial_hotkey: TriggerHotkey,
            initial_auto_start: bool,
            capture_target: Arc<AtomicUsize>,
        ) -> Result<(Self, TrayMessenger), HostError> {
            let class_name = to_wide_null(TRAY_WINDOW_CLASS);
            let window_title = to_wide_null("FlowASR");
            let taskbar_msg_name = to_wide_null("TaskbarCreated");
            let show_settings_msg_name = to_wide_null(SHOW_SETTINGS_MESSAGE_NAME);

            let shared = Arc::new(Mutex::new(TraySharedData {
                tooltip: tray_tooltip_for_capsule_and_mode(
                    &CapsuleState::Hidden,
                    StreamingMode::RealtimeZipformer,
                ),
                capsule_state: CapsuleState::Hidden,
                current_hotkey: initial_hotkey,
                auto_start_checked: initial_auto_start,
                streaming_mode: StreamingMode::RealtimeZipformer,
                revision_enabled: true,
                pending_notifications: TrayNotificationQueue::new(),
            }));
            let destroyed = Arc::new(AtomicBool::new(false));
            let capsule = StatusCapsule::create()?;
            let settings = SettingsWindow::new(event_tx.clone(), capture_target);

            unsafe {
                let hinstance = GetModuleHandleW(null_mut());
                let taskbar_created_msg = RegisterWindowMessageW(taskbar_msg_name.as_ptr());
                let show_settings_msg = RegisterWindowMessageW(show_settings_msg_name.as_ptr());

                let wc = WNDCLASSW {
                    lpfnWndProc: Some(tray_wnd_proc),
                    hInstance: hinstance,
                    lpszClassName: class_name.as_ptr(),
                    ..std::mem::zeroed()
                };
                // RegisterClassW may return 0 with ERROR_CLASS_ALREADY_EXISTS on repeated init;
                // CreateWindowExW below validates actual success.
                RegisterClassW(&wc);

                let (icon, owns_icon) = create_programmatic_tray_icon()
                    .map(|h| (h, true))
                    .unwrap_or_else(|| (LoadIconW(null_mut(), IDI_APPLICATION), false));

                let state = Box::new(WindowUserState {
                    event_tx,
                    destroyed: Arc::clone(&destroyed),
                    shared: Arc::clone(&shared),
                    icon,
                    owns_icon,
                    taskbar_created_msg,
                    show_settings_msg,
                    icon_added: false,
                    capsule: Some(capsule),
                    settings,
                });
                let state_ptr = Box::into_raw(state);

                let hwnd = CreateWindowExW(
                    WS_EX_TOOLWINDOW,
                    class_name.as_ptr(),
                    window_title.as_ptr(),
                    WS_POPUP,
                    0,
                    0,
                    0,
                    0,
                    null_mut(),
                    null_mut(),
                    hinstance,
                    state_ptr as *const c_void,
                );

                if hwnd.is_null() {
                    let err = GetLastError();
                    // Reclaim boxed state if WM_CREATE never took ownership.
                    let state_box = Box::from_raw(state_ptr);
                    if state_box.owns_icon && !state_box.icon.is_null() {
                        DestroyIcon(state_box.icon);
                    }
                    return Err(HostError::System(format!(
                        "CreateWindowExW for System Tray failed with Win32 error {err}"
                    )));
                }

                let messenger = TrayMessenger {
                    hwnd_raw: hwnd as usize,
                    destroyed,
                    shared,
                };
                Ok((Self { hwnd }, messenger))
            }
        }

        /// Runs the Win32 UI message loop until `Quit` or shutdown destroys the tray window.
        pub fn run_message_loop(self) {
            unsafe {
                let mut msg: MSG = std::mem::zeroed();
                while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }

        pub fn hwnd(&self) -> HWND {
            self.hwnd
        }
    }

    unsafe extern "system" fn tray_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_CREATE {
            let cs = &*(lparam as *const CREATESTRUCTW);
            let state_ptr = cs.lpCreateParams as *mut WindowUserState;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
            if let Some(state) = state_ptr.as_mut() {
                add_tray_icon(hwnd, state);
            }
            return 0;
        }

        let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut WindowUserState;
        if state_ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        let state = &mut *state_ptr;

        if state.taskbar_created_msg != 0 && msg == state.taskbar_created_msg {
            add_tray_icon(hwnd, state);
            return 0;
        }
        if state.show_settings_msg != 0 && msg == state.show_settings_msg {
            let _ = state.event_tx.send(HostEvent::TrayOpenSettingsRequested);
            return 0;
        }

        match msg {
            WM_TRAY_CALLBACK => {
                let mouse_msg = (lparam & 0xFFFF) as u32;
                if mouse_msg == WM_LBUTTONUP || mouse_msg == WM_LBUTTONDBLCLK {
                    let _ = state.event_tx.send(HostEvent::TrayOpenSettingsRequested);
                } else if mouse_msg == WM_RBUTTONUP || mouse_msg == WM_CONTEXTMENU {
                    show_context_menu(hwnd, state);
                }
                0
            }
            WM_COMMAND => {
                let cmd_id = wparam & 0xFFFF;
                match cmd_id {
                    ID_MENU_MODE_REALTIME => {
                        let _ = state.event_tx.send(HostEvent::TraySelectStreamingMode(
                            StreamingMode::RealtimeZipformer,
                        ));
                    }
                    ID_MENU_MODE_QWEN3_CHUNK => {
                        let _ = state.event_tx.send(HostEvent::TraySelectStreamingMode(
                            StreamingMode::Qwen3Chunk,
                        ));
                    }
                    ID_MENU_MODE_QWEN3_CHUNK_1_7B => {
                        let _ = state.event_tx.send(HostEvent::TraySelectStreamingMode(
                            StreamingMode::Qwen3Chunk1_7B,
                        ));
                    }
                    ID_MENU_TOGGLE_REVISION => {
                        let _ = state.event_tx.send(HostEvent::TrayToggleRevisionRequested);
                    }
                    ID_MENU_SETTINGS => {
                        let _ = state.event_tx.send(HostEvent::TrayOpenSettingsRequested);
                    }
                    ID_MENU_AUTOSTART => {
                        let _ = state
                            .event_tx
                            .send(HostEvent::TrayToggleAutoStartRequested);
                    }
                    ID_MENU_QUIT => {
                        let _ = state.event_tx.send(HostEvent::TrayQuitRequested);
                        DestroyWindow(hwnd);
                    }
                    _ => {}
                }
                0
            }
            WM_TRAY_UPDATE_CAPSULE => {
                update_tray_tooltip(hwnd, state);
                let next_capsule = state
                    .shared
                    .lock()
                    .ok()
                    .map(|g| g.capsule_state.clone())
                    .unwrap_or(CapsuleState::Hidden);
                if let Some(capsule) = state.capsule.as_mut() {
                    capsule.update(next_capsule);
                }
                0
            }
            WM_TRAY_OPEN_SETTINGS => {
                let (hotkey, auto_start) = state
                    .shared
                    .lock()
                    .map(|g| (g.current_hotkey.clone(), g.auto_start_checked))
                    .unwrap_or_else(|_| (TriggerHotkey::default(), false));
                let _ = state.settings.open(&hotkey, auto_start);
                0
            }
            WM_TRAY_SYNC_AUTOSTART => {
                let enabled = state
                    .shared
                    .lock()
                    .map(|g| g.auto_start_checked)
                    .unwrap_or(false);
                state.settings.sync_auto_start(enabled);
                0
            }
            WM_TRAY_SYNC_HOTKEY => {
                if let Ok(guard) = state.shared.lock() {
                    state.settings.sync_hotkey(&guard.current_hotkey);
                }
                0
            }
            WM_TRAY_SYNC_STREAMING_MODE => {
                update_tray_tooltip(hwnd, state);
                0
            }
            WM_TRAY_NOTIFY => {
                show_tray_notification(hwnd, state);
                0
            }
            WM_TRAY_SHUTDOWN => {
                DestroyWindow(hwnd);
                0
            }
            WM_DESTROY => {
                state.destroyed.store(true, Ordering::Release);
                let _ = state.event_tx.send(HostEvent::TrayQuitRequested);
                state.settings.close();
                state.capsule = None;
                remove_tray_icon(hwnd, state);
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                let boxed = Box::from_raw(state_ptr);
                if boxed.owns_icon && !boxed.icon.is_null() {
                    DestroyIcon(boxed.icon);
                }
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe fn add_tray_icon(hwnd: HWND, state: &mut WindowUserState) {
        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_UID,
            uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage: WM_TRAY_CALLBACK,
            hIcon: state.icon,
            ..std::mem::zeroed()
        };
        if let Ok(guard) = state.shared.lock() {
            write_wide_fixed(&guard.tooltip, &mut nid.szTip);
        }
        if Shell_NotifyIconW(NIM_ADD, &nid) != 0 {
            state.icon_added = true;
        }
    }

    unsafe fn update_tray_tooltip(hwnd: HWND, state: &WindowUserState) {
        if !state.icon_added {
            return;
        }
        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_UID,
            uFlags: NIF_TIP,
            ..std::mem::zeroed()
        };
        if let Ok(guard) = state.shared.lock() {
            write_wide_fixed(&guard.tooltip, &mut nid.szTip);
        }
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }

    unsafe fn show_tray_notification(hwnd: HWND, state: &WindowUserState) {
        if !state.icon_added {
            return;
        }
        loop {
            let next = state
                .shared
                .lock()
                .ok()
                .and_then(|mut g| g.pending_notifications.pop_front());
            let Some((title, body)) = next else {
                break;
            };

            let mut nid = NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: TRAY_ICON_UID,
                uFlags: NIF_INFO,
                dwInfoFlags: NIIF_INFO,
                ..std::mem::zeroed()
            };
            write_wide_fixed(&title, &mut nid.szInfoTitle);
            write_wide_fixed(&body, &mut nid.szInfo);
            Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
    }

    unsafe fn remove_tray_icon(hwnd: HWND, state: &mut WindowUserState) {
        if !state.icon_added {
            return;
        }
        let nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_UID,
            ..std::mem::zeroed()
        };
        Shell_NotifyIconW(NIM_DELETE, &nid);
        state.icon_added = false;
    }

    unsafe fn show_context_menu(hwnd: HWND, state: &WindowUserState) {
        let menu = CreatePopupMenu();
        if menu.is_null() {
            return;
        }

        let (status_label, auto_start_checked, streaming_mode, revision_enabled) = state
            .shared
            .lock()
            .map(|g| {
                (
                    g.tooltip.clone(),
                    g.auto_start_checked,
                    g.streaming_mode,
                    g.revision_enabled,
                )
            })
            .unwrap_or_else(|_| {
                (
                    "FlowASR".to_string(),
                    false,
                    StreamingMode::RealtimeZipformer,
                    true,
                )
            });

        for item in tray_menu_items_full(
            &status_label,
            auto_start_checked,
            streaming_mode,
            revision_enabled,
        ) {
            match item {
                TrayMenuItem::Separator => {
                    AppendMenuW(menu, MF_SEPARATOR, 0, null_mut());
                }
                TrayMenuItem::Action {
                    id,
                    label,
                    enabled,
                    checked,
                } => {
                    let wide = to_wide_null(&label);
                    let mut flags = MF_STRING;
                    if !enabled {
                        flags |= MF_GRAYED;
                    }
                    if checked {
                        flags |= MF_CHECKED;
                    } else if matches!(
                        id,
                        ID_MENU_AUTOSTART
                            | ID_MENU_MODE_REALTIME
                            | ID_MENU_MODE_QWEN3_CHUNK
                            | ID_MENU_MODE_QWEN3_CHUNK_1_7B
                            | ID_MENU_TOGGLE_REVISION
                    ) {
                        flags |= MF_UNCHECKED;
                    }
                    AppendMenuW(menu, flags, id, wide.as_ptr());
                }
            }
        }
        SetMenuDefaultItem(menu, ID_MENU_SETTINGS as u32, 0);

        let mut pt = POINT { x: 0, y: 0 };
        GetCursorPos(&mut pt);
        SetForegroundWindow(hwnd);
        TrackPopupMenu(
            menu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON,
            pt.x,
            pt.y,
            0,
            hwnd,
            null_mut(),
        );
        PostMessageW(hwnd, WM_NULL, 0, 0);
        DestroyMenu(menu);
    }

    /// Generates a crisp 16x16 programmatic FlowASR tray icon (zero external `.ico` file needed).
    pub(crate) unsafe fn create_programmatic_tray_icon() -> Option<HICON> {
        const SIZE: i32 = 16;
        let mut color_pixels = vec![0u32; (SIZE * SIZE) as usize];
        let mut mask_bits = vec![0u8; ((SIZE * SIZE) / 8) as usize];

        for y in 0..SIZE {
            for x in 0..SIZE {
                let dx = (x as f32) - 7.5;
                let dy = (y as f32) - 7.5;
                let dist = (dx * dx + dy * dy).sqrt();
                let idx = (y * SIZE + x) as usize;
                if dist <= 6.8 {
                    // Teal/cyan disc with bright white inner mic dot (BGRA 32-bit).
                    let is_inner = dx.abs() <= 1.8 && (-3.2..=2.2).contains(&dy);
                    color_pixels[idx] = if is_inner {
                        0xFFFF_FFFF
                    } else {
                        0xFF0E_A5A4
                    };
                } else {
                    color_pixels[idx] = 0x0000_0000;
                    let byte_idx = (y * 2 + (x / 8)) as usize;
                    let bit = 7 - (x % 8);
                    mask_bits[byte_idx] |= 1 << bit;
                }
            }
        }

        let hbm_color: HBITMAP = CreateBitmap(
            SIZE,
            SIZE,
            1,
            32,
            color_pixels.as_ptr() as *const c_void,
        );
        if hbm_color.is_null() {
            return None;
        }
        let hbm_mask: HBITMAP =
            CreateBitmap(SIZE, SIZE, 1, 1, mask_bits.as_ptr() as *const c_void);
        if hbm_mask.is_null() {
            DeleteObject(hbm_color);
            return None;
        }

        let icon_info = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: hbm_mask,
            hbmColor: hbm_color,
        };
        let hicon = CreateIconIndirect(&icon_info);
        DeleteObject(hbm_color);
        DeleteObject(hbm_mask);

        if hicon.is_null() {
            None
        } else {
            Some(hicon)
        }
    }

    fn write_wide_fixed<const N: usize>(text: &str, dest: &mut [u16; N]) {
        dest.fill(0);
        for (slot, unit) in dest
            .iter_mut()
            .take(N.saturating_sub(1))
            .zip(text.encode_utf16())
        {
            *slot = unit;
        }
    }
}
