use flowasr_core::domain::{TriggerHotkey, TriggerKey, VK_ESCAPE_CODE};

/// Control ID for the interactive Trigger Hotkey capture button (Control 1 of 2).
pub const ID_CTRL_HOTKEY_BUTTON: usize = 2001;
/// Control ID for the Windows login Auto-Start toggle checkbox (Control 2 of 2).
pub const ID_CTRL_AUTOSTART_CHECKBOX: usize = 2002;

/// Result of inspecting a keystroke while the Settings window is capturing a new Trigger Hotkey.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureOutcome {
    /// A valid single-key Trigger Hotkey was captured.
    Captured(TriggerHotkey),
    /// User pressed `Esc` to abort rebinding and keep the existing Trigger Hotkey.
    Cancelled,
    /// Non-keyboard / mouse / invalid virtual-key code ignored during capture.
    Ignored,
}

/// Resolves a Win32 virtual-key code (from either `WH_KEYBOARD_LL` or `WM_KEYDOWN`/`WM_SYSKEYDOWN`)
/// into a single-key `CaptureOutcome`, properly distinguishing left/right Alt, Ctrl, and Shift.
pub fn resolve_captured_trigger_key(
    vk_code: u16,
    extended: bool,
    scan_code: u8,
) -> CaptureOutcome {
    // Ignore invalid/zero and mouse virtual-key codes (VK_LBUTTON..=VK_XBUTTON2).
    if vk_code == 0 || (0x01..=0x06).contains(&vk_code) || vk_code > 0xFE {
        return CaptureOutcome::Ignored;
    }
    if vk_code == VK_ESCAPE_CODE {
        return CaptureOutcome::Cancelled;
    }

    let key = match vk_code {
        // Generic Alt (VK_MENU) -> distinguish Right Alt (extended bit set) vs Left Alt.
        0x12 => {
            if extended {
                TriggerKey::RightAlt
            } else {
                TriggerKey::LeftAlt
            }
        }
        // Generic Ctrl (VK_CONTROL) -> distinguish Right Ctrl (extended bit set) vs Left Ctrl.
        0x11 => {
            if extended {
                TriggerKey::RightCtrl
            } else {
                TriggerKey::LeftCtrl
            }
        }
        // Generic Shift (VK_SHIFT) -> distinguish Right Shift (scancode 0x36) vs Left Shift.
        0x10 => {
            if scan_code == 0x36 {
                TriggerKey::RightShift
            } else {
                TriggerKey::LeftShift
            }
        }
        other => match TriggerKey::from_vk_code(other) {
            Some(k) => k,
            None => return CaptureOutcome::Ignored,
        },
    };

    CaptureOutcome::Captured(TriggerHotkey::single(key))
}

/// Formats the button caption for the Trigger Hotkey capture control.
pub fn hotkey_button_label(hotkey: &TriggerHotkey, capturing: bool) -> String {
    if capturing {
        "Press any key... (Esc to cancel)".to_string()
    } else {
        hotkey.to_string()
    }
}

#[cfg(windows)]
pub mod win32_settings {
    use super::{
        hotkey_button_label, resolve_captured_trigger_key, CaptureOutcome,
        ID_CTRL_AUTOSTART_CHECKBOX, ID_CTRL_HOTKEY_BUTTON,
    };
    use crate::tray::win32_tray::create_programmatic_tray_icon;
    use flowasr_core::domain::{HostEvent, TriggerHotkey};
    use flowasr_core::traits::HostError;
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::Arc;
    use windows_sys::Win32::Foundation::{
        FreeLibrary, GetLastError, COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM,
    };
    use windows_sys::Win32::Graphics::Gdi::{
        BeginPaint, CreateFontW, CreateSolidBrush, DeleteObject, DrawTextW, EndPaint, FillRect,
        SelectObject, SetBkColor, SetBkMode, SetTextColor, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
        DEFAULT_CHARSET, DEFAULT_PITCH, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE, FF_SWISS, FW_NORMAL,
        FW_SEMIBOLD, HBRUSH, HDC, HFONT, OUT_DEFAULT_PRECIS, PAINTSTRUCT, TRANSPARENT,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleW, GetProcAddress, LoadLibraryW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyWindow,
        GetClientRect, GetWindowLongPtrW, LoadCursorW, RegisterClassW, SendMessageW,
        SetForegroundWindow, SetWindowLongPtrW, SetWindowTextW, ShowWindow, SystemParametersInfoW,
        BM_GETCHECK, BM_SETCHECK, BN_CLICKED, BS_AUTOCHECKBOX, BS_PUSHBUTTON, CREATESTRUCTW,
        CS_HREDRAW, CS_VREDRAW, GWLP_USERDATA, HICON, HMENU, ICON_BIG, ICON_SMALL, IDC_ARROW,
        SPI_GETWORKAREA, SW_RESTORE, SW_SHOW, WA_INACTIVE, WM_ACTIVATE, WM_APP, WM_CLOSE,
        WM_COMMAND, WM_CREATE, WM_CTLCOLORBTN, WM_CTLCOLORSTATIC, WM_DESTROY, WM_ERASEBKGND,
        WM_KEYDOWN, WM_PAINT, WM_SETFONT, WM_SETICON, WM_SYSKEYDOWN, WNDCLASSW, WS_CAPTION,
        WS_CHILD, WS_CLIPCHILDREN, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP,
        WS_VISIBLE,
    };

    /// Private message posted by `WH_KEYBOARD_LL` (or tests) when a physical key is captured
    /// for Trigger Hotkey assignment. `wparam` carries the Win32 virtual-key code.
    pub const WM_SETTINGS_CAPTURED_VK: u32 = WM_APP + 20;
    const WM_SETTINGS_SYNC_AUTOSTART: u32 = WM_APP + 21;
    const WM_SETTINGS_SYNC_HOTKEY: u32 = WM_APP + 22;

    const CLIENT_W: i32 = 380;
    const CLIENT_H: i32 = 224;

    const COLOR_BG: COLORREF = rgb(248, 249, 251);
    const COLOR_DIVIDER: COLORREF = rgb(226, 232, 240);
    const COLOR_TEXT_PRIMARY: COLORREF = rgb(15, 23, 42);
    const COLOR_TEXT_MUTED: COLORREF = rgb(100, 116, 139);

    const BST_UNCHECKED_VAL: usize = 0;
    const BST_CHECKED_VAL: usize = 1;

    const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
    }

    struct SettingsWindowState {
        active_hwnd: Arc<AtomicUsize>,
        capture_target: Arc<AtomicUsize>,
        event_tx: Sender<HostEvent>,
        current_hotkey: TriggerHotkey,
        auto_start: bool,
        capturing: bool,
        hotkey_btn: HWND,
        autostart_chk: HWND,
        font_heading: HFONT,
        font_body: HFONT,
        font_button: HFONT,
        bg_brush: HBRUSH,
        divider_brush: HBRUSH,
        window_icon: HICON,
    }

    /// Lazily created native Win32 Settings window exposing strictly two controls:
    /// (1) interactive single-key Trigger Hotkey capture, and (2) Windows login Auto-Start toggle.
    /// Closing the window destroys the HWND and releases all GDI resources while leaving FlowASR
    /// running in the System Tray.
    pub struct SettingsWindow {
        active_hwnd: Arc<AtomicUsize>,
        event_tx: Sender<HostEvent>,
        capture_target: Arc<AtomicUsize>,
    }

    impl SettingsWindow {
        pub fn new(event_tx: Sender<HostEvent>, capture_target: Arc<AtomicUsize>) -> Self {
            Self {
                active_hwnd: Arc::new(AtomicUsize::new(0)),
                event_tx,
                capture_target,
            }
        }

        pub fn is_open(&self) -> bool {
            self.active_hwnd.load(Ordering::Acquire) != 0
        }

        pub fn hwnd(&self) -> Option<HWND> {
            let raw = self.active_hwnd.load(Ordering::Acquire);
            if raw == 0 {
                None
            } else {
                Some(raw as HWND)
            }
        }

        /// Lazily creates and shows the Settings window, or focuses and refreshes it if already open.
        pub fn open(
            &mut self,
            current_hotkey: &TriggerHotkey,
            auto_start: bool,
        ) -> Result<(), HostError> {
            if let Some(existing) = self.hwnd() {
                self.sync_hotkey(current_hotkey);
                self.sync_auto_start(auto_start);
                unsafe {
                    ShowWindow(existing, SW_RESTORE);
                    SetForegroundWindow(existing);
                }
                return Ok(());
            }

            let class_name = to_wide_null("FlowASRSettingsWindowClass");
            let window_title = to_wide_null("FlowASR Settings");

            unsafe {
                let hinstance = GetModuleHandleW(null_mut());
                let bg_brush = CreateSolidBrush(COLOR_BG);
                let divider_brush = CreateSolidBrush(COLOR_DIVIDER);

                let wc = WNDCLASSW {
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfnWndProc: Some(settings_wnd_proc),
                    hInstance: hinstance,
                    hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                    hbrBackground: null_mut(),
                    lpszClassName: class_name.as_ptr(),
                    ..std::mem::zeroed()
                };
                RegisterClassW(&wc);

                let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;
                let mut frame = RECT {
                    left: 0,
                    top: 0,
                    right: CLIENT_W,
                    bottom: CLIENT_H,
                };
                AdjustWindowRectEx(&mut frame, style, 0, 0);
                let win_w = frame.right - frame.left;
                let win_h = frame.bottom - frame.top;

                let (pos_x, pos_y) = centered_work_area_position(win_w, win_h);

                let window_icon = create_programmatic_tray_icon().unwrap_or(null_mut());
                let state = Box::new(SettingsWindowState {
                    active_hwnd: Arc::clone(&self.active_hwnd),
                    capture_target: Arc::clone(&self.capture_target),
                    event_tx: self.event_tx.clone(),
                    current_hotkey: current_hotkey.clone(),
                    auto_start,
                    capturing: false,
                    hotkey_btn: null_mut(),
                    autostart_chk: null_mut(),
                    font_heading: create_segoe_font(-14, FW_SEMIBOLD as i32),
                    font_body: create_segoe_font(-13, FW_NORMAL as i32),
                    font_button: create_segoe_font(-14, FW_SEMIBOLD as i32),
                    bg_brush,
                    divider_brush,
                    window_icon,
                });
                let state_ptr = Box::into_raw(state);

                let hwnd = CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    window_title.as_ptr(),
                    style,
                    pos_x,
                    pos_y,
                    win_w,
                    win_h,
                    null_mut(),
                    null_mut(),
                    hinstance,
                    state_ptr as *const c_void,
                );

                if hwnd.is_null() {
                    let err = GetLastError();
                    let boxed = Box::from_raw(state_ptr);
                    cleanup_gdi_resources(&boxed);
                    return Err(HostError::System(format!(
                        "CreateWindowExW for SettingsWindow failed with Win32 error {err}"
                    )));
                }

                if !window_icon.is_null() {
                    SendMessageW(hwnd, WM_SETICON, ICON_SMALL as WPARAM, window_icon as LPARAM);
                    SendMessageW(hwnd, WM_SETICON, ICON_BIG as WPARAM, window_icon as LPARAM);
                }
                self.active_hwnd.store(hwnd as usize, Ordering::Release);
                try_enable_win11_rounded_corners(hwnd);
                ShowWindow(hwnd, SW_SHOW);
                SetForegroundWindow(hwnd);
                Ok(())
            }
        }

        /// Synchronizes the Auto-Start checkbox if the Settings window is currently open.
        pub fn sync_auto_start(&self, enabled: bool) {
            if let Some(hwnd) = self.hwnd() {
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_SETTINGS_SYNC_AUTOSTART,
                        usize::from(enabled),
                        0,
                    );
                }
            }
        }

        /// Synchronizes the displayed Trigger Hotkey if the Settings window is currently open.
        pub fn sync_hotkey(&self, hotkey: &TriggerHotkey) {
            if let Some(hwnd) = self.hwnd() {
                let boxed = Box::into_raw(Box::new(hotkey.clone()));
                unsafe {
                    let handled = SendMessageW(hwnd, WM_SETTINGS_SYNC_HOTKEY, 0, boxed as LPARAM);
                    if handled == 0 {
                        // Window already closed before processing; reclaim allocation.
                        drop(Box::from_raw(boxed));
                    }
                }
            }
        }

        /// Destroys the Settings window if currently open.
        pub fn close(&mut self) {
            if let Some(hwnd) = self.hwnd() {
                unsafe {
                    DestroyWindow(hwnd);
                }
            }
        }
    }

    impl Drop for SettingsWindow {
        fn drop(&mut self) {
            self.close();
        }
    }

    unsafe extern "system" fn settings_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_CREATE {
            let cs = &*(lparam as *const CREATESTRUCTW);
            let state_ptr = cs.lpCreateParams as *mut SettingsWindowState;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
            if let Some(state) = state_ptr.as_mut() {
                create_two_controls(hwnd, state, cs.hInstance);
            }
            return 0;
        }

        let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut SettingsWindowState;
        if state_ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        let state = &mut *state_ptr;

        match msg {
            WM_COMMAND => {
                let ctrl_id = wparam & 0xFFFF;
                let notify_code = ((wparam >> 16) & 0xFFFF) as u32;
                if notify_code == BN_CLICKED {
                    if ctrl_id == ID_CTRL_HOTKEY_BUTTON {
                        toggle_hotkey_capture(hwnd, state);
                        return 0;
                    }
                    if ctrl_id == ID_CTRL_AUTOSTART_CHECKBOX {
                        if state.capturing {
                            cancel_hotkey_capture(hwnd, state);
                        }
                        let checked =
                            SendMessageW(state.autostart_chk, BM_GETCHECK, 0, 0) as usize
                                == BST_CHECKED_VAL;
                        state.auto_start = checked;
                        let _ = state
                            .event_tx
                            .send(HostEvent::SettingsAutoStartChanged(checked));
                        return 0;
                    }
                }
                0
            }
            WM_SETTINGS_CAPTURED_VK => {
                if state.capturing {
                    let vk = (wparam & 0xFFFF) as u16;
                    apply_captured_key(hwnd, state, vk, false, 0);
                }
                0
            }
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                let vk = (wparam & 0xFFFF) as u16;
                if state.capturing {
                    let extended = ((lparam as usize) & (1 << 24)) != 0;
                    let scan_code = (((lparam as usize) >> 16) & 0xFF) as u8;
                    apply_captured_key(hwnd, state, vk, extended, scan_code);
                    return 0;
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_ACTIVATE => {
                let active_state = (wparam & 0xFFFF) as u32;
                if active_state == WA_INACTIVE && state.capturing {
                    cancel_hotkey_capture(hwnd, state);
                }
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_SETTINGS_SYNC_AUTOSTART => {
                let enabled = wparam != 0;
                state.auto_start = enabled;
                if !state.autostart_chk.is_null() {
                    let check_val = if enabled {
                        BST_CHECKED_VAL
                    } else {
                        BST_UNCHECKED_VAL
                    };
                    SendMessageW(state.autostart_chk, BM_SETCHECK, check_val, 0);
                }
                1
            }
            WM_SETTINGS_SYNC_HOTKEY => {
                let ptr = lparam as *mut TriggerHotkey;
                if !ptr.is_null() {
                    let updated = *Box::from_raw(ptr);
                    state.current_hotkey = updated;
                    if !state.capturing {
                        refresh_hotkey_button_text(state);
                    }
                }
                1
            }
            WM_ERASEBKGND => 1,
            WM_PAINT => {
                paint_settings_surface(hwnd, state);
                0
            }
            WM_CTLCOLORSTATIC | WM_CTLCOLORBTN => {
                let hdc = wparam as HDC;
                SetBkMode(hdc, TRANSPARENT as i32);
                SetBkColor(hdc, COLOR_BG);
                SetTextColor(hdc, COLOR_TEXT_PRIMARY);
                state.bg_brush as LRESULT
            }
            WM_CLOSE => {
                // Destroy the window cleanly (releasing all UI resources) and hide back to System Tray.
                DestroyWindow(hwnd);
                0
            }
            WM_DESTROY => {
                if state.capturing {
                    cancel_hotkey_capture(hwnd, state);
                }
                let _ = state.capture_target.compare_exchange(
                    hwnd as usize,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                state.active_hwnd.store(0, Ordering::Release);
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                let boxed = Box::from_raw(state_ptr);
                cleanup_gdi_resources(&boxed);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe fn create_two_controls(
        hwnd: HWND,
        state: &mut SettingsWindowState,
        hinstance: *mut c_void,
    ) {
        let button_class = to_wide_null("BUTTON");

        // Control 1 of 2: Interactive single-key Trigger Hotkey capture button.
        let hotkey_label = to_wide_null(&hotkey_button_label(&state.current_hotkey, false));
        let hotkey_btn = CreateWindowExW(
            0,
            button_class.as_ptr(),
            hotkey_label.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | (BS_PUSHBUTTON as u32),
            24,
            72,
            CLIENT_W - 48,
            36,
            hwnd,
            ID_CTRL_HOTKEY_BUTTON as HMENU,
            hinstance,
            null_mut(),
        );
        if !hotkey_btn.is_null() && !state.font_button.is_null() {
            SendMessageW(hotkey_btn, WM_SETFONT, state.font_button as WPARAM, 1);
        }
        state.hotkey_btn = hotkey_btn;

        // Control 2 of 2: Current-user Windows login Auto-Start toggle checkbox.
        let autostart_label = to_wide_null("Launch FlowASR automatically on Windows login");
        let autostart_chk = CreateWindowExW(
            0,
            button_class.as_ptr(),
            autostart_label.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | (BS_AUTOCHECKBOX as u32),
            24,
            168,
            CLIENT_W - 48,
            26,
            hwnd,
            ID_CTRL_AUTOSTART_CHECKBOX as HMENU,
            hinstance,
            null_mut(),
        );
        if !autostart_chk.is_null() {
            if !state.font_body.is_null() {
                SendMessageW(autostart_chk, WM_SETFONT, state.font_body as WPARAM, 1);
            }
            let check_val = if state.auto_start {
                BST_CHECKED_VAL
            } else {
                BST_UNCHECKED_VAL
            };
            SendMessageW(autostart_chk, BM_SETCHECK, check_val, 0);
        }
        state.autostart_chk = autostart_chk;
    }

    unsafe fn toggle_hotkey_capture(hwnd: HWND, state: &mut SettingsWindowState) {
        if state.capturing {
            cancel_hotkey_capture(hwnd, state);
        } else {
            state.capturing = true;
            state.capture_target.store(hwnd as usize, Ordering::Release);
            refresh_hotkey_button_text(state);
        }
    }

    unsafe fn cancel_hotkey_capture(hwnd: HWND, state: &mut SettingsWindowState) {
        state.capturing = false;
        let _ = state.capture_target.compare_exchange(
            hwnd as usize,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        refresh_hotkey_button_text(state);
    }

    unsafe fn apply_captured_key(
        hwnd: HWND,
        state: &mut SettingsWindowState,
        vk_code: u16,
        extended: bool,
        scan_code: u8,
    ) {
        match resolve_captured_trigger_key(vk_code, extended, scan_code) {
            CaptureOutcome::Captured(new_hotkey) => {
                state.capturing = false;
                let _ = state.capture_target.compare_exchange(
                    hwnd as usize,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                state.current_hotkey = new_hotkey.clone();
                refresh_hotkey_button_text(state);
                let _ = state
                    .event_tx
                    .send(HostEvent::SettingsTriggerHotkeyChanged(new_hotkey));
            }
            CaptureOutcome::Cancelled => {
                cancel_hotkey_capture(hwnd, state);
            }
            CaptureOutcome::Ignored => {
                // Stay in capture mode until a valid keyboard key or Esc is pressed.
                state.capture_target.store(hwnd as usize, Ordering::Release);
            }
        }
    }

    unsafe fn refresh_hotkey_button_text(state: &SettingsWindowState) {
        if !state.hotkey_btn.is_null() {
            let text = to_wide_null(&hotkey_button_label(&state.current_hotkey, state.capturing));
            SetWindowTextW(state.hotkey_btn, text.as_ptr());
        }
    }

    unsafe fn paint_settings_surface(hwnd: HWND, state: &SettingsWindowState) {
        let mut ps: PAINTSTRUCT = std::mem::zeroed();
        let hdc = BeginPaint(hwnd, &mut ps);
        if hdc.is_null() {
            return;
        }

        let mut client: RECT = std::mem::zeroed();
        GetClientRect(hwnd, &mut client);
        FillRect(hdc, &client, state.bg_brush);

        SetBkMode(hdc, TRANSPARENT as i32);

        // Section 1 heading & description (Trigger Hotkey).
        draw_label(
            hdc,
            state.font_heading,
            COLOR_TEXT_PRIMARY,
            24,
            22,
            CLIENT_W - 48,
            22,
            "Trigger Hotkey",
        );
        draw_label(
            hdc,
            state.font_body,
            COLOR_TEXT_MUTED,
            24,
            45,
            CLIENT_W - 48,
            20,
            "Click below and press any single key to start/stop dictation",
        );

        // Clean hairline divider between the two controls.
        let divider = RECT {
            left: 24,
            top: 126,
            right: CLIENT_W - 24,
            bottom: 127,
        };
        FillRect(hdc, &divider, state.divider_brush);

        // Section 2 heading (Auto-Start).
        draw_label(
            hdc,
            state.font_heading,
            COLOR_TEXT_PRIMARY,
            24,
            142,
            CLIENT_W - 48,
            22,
            "Auto-Start",
        );

        EndPaint(hwnd, &ps);
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_label(
        hdc: HDC,
        font: HFONT,
        color: COLORREF,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        text: &str,
    ) {
        let old_font = if !font.is_null() {
            SelectObject(hdc, font)
        } else {
            null_mut()
        };
        SetTextColor(hdc, color);
        let mut rect = RECT {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        };
        let wide: Vec<u16> = text.encode_utf16().collect();
        DrawTextW(
            hdc,
            wide.as_ptr(),
            wide.len() as i32,
            &mut rect,
            DT_LEFT | DT_SINGLELINE | DT_NOPREFIX,
        );
        if !old_font.is_null() {
            SelectObject(hdc, old_font);
        }
    }

    unsafe fn cleanup_gdi_resources(state: &SettingsWindowState) {
        if !state.font_heading.is_null() {
            DeleteObject(state.font_heading);
        }
        if !state.font_body.is_null() {
            DeleteObject(state.font_body);
        }
        if !state.font_button.is_null() {
            DeleteObject(state.font_button);
        }
        if !state.bg_brush.is_null() {
            DeleteObject(state.bg_brush);
        }
        if !state.divider_brush.is_null() {
            DeleteObject(state.divider_brush);
        }
        if !state.window_icon.is_null() {
            DestroyIcon(state.window_icon);
        }
    }

    unsafe fn centered_work_area_position(width: i32, height: i32) -> (i32, i32) {
        let mut wa: RECT = std::mem::zeroed();
        if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut wa as *mut RECT).cast(), 0) != 0 {
            let x = wa.left + ((wa.right - wa.left) - width) / 2;
            let y = wa.top + ((wa.bottom - wa.top) - height) / 2;
            (x, y)
        } else {
            (200, 200)
        }
    }

    unsafe fn create_segoe_font(height: i32, weight: i32) -> HFONT {
        let face = to_wide_null("Segoe UI");
        CreateFontW(
            height,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET as u32,
            OUT_DEFAULT_PRECIS as u32,
            CLIP_DEFAULT_PRECIS as u32,
            CLEARTYPE_QUALITY as u32,
            (DEFAULT_PITCH | FF_SWISS) as u32,
            face.as_ptr(),
        )
    }

    /// Best-effort Windows 11 DWM rounded corner preference via system `dwmapi.dll`.
    unsafe fn try_enable_win11_rounded_corners(hwnd: HWND) {
        type DwmSetWindowAttributeFn =
            unsafe extern "system" fn(HWND, u32, *const c_void, u32) -> i32;
        const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
        const DWMWCP_ROUND: u32 = 2;

        let dll_name = to_wide_null("dwmapi.dll");
        let hmod = LoadLibraryW(dll_name.as_ptr());
        if hmod.is_null() {
            return;
        }
        if let Some(proc) = GetProcAddress(hmod, c"DwmSetWindowAttribute".as_ptr().cast()) {
            let func: DwmSetWindowAttributeFn = std::mem::transmute(proc);
            let pref = DWMWCP_ROUND;
            let _ = func(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&pref as *const u32).cast(),
                std::mem::size_of::<u32>() as u32,
            );
        }
        FreeLibrary(hmod);
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }
}
