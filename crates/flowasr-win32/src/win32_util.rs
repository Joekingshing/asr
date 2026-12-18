use crate::capsule::WorkArea;
use flowasr_core::traits::HostError;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject, GetDC, ReleaseDC,
    SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET,
    DEFAULT_PITCH, DIB_RGB_COLORS, FF_SWISS, HBITMAP, HDC, HFONT, HGDIOBJ, OUT_DEFAULT_PRECIS,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, PeekMessageW, PostThreadMessageW, SystemParametersInfoW,
    TranslateMessage, MSG, PM_NOREMOVE, SPI_GETWORKAREA, WM_QUIT,
};

/// Encodes a Rust UTF-8 string into a null-terminated UTF-16 buffer for Win32 `*W` APIs.
pub(crate) fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Creates a Segoe UI GDI font with the given pixel height, weight, and rendering quality.
pub(crate) unsafe fn create_segoe_ui_font(height: i32, weight: i32, quality: u32) -> HFONT {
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
        quality,
        (DEFAULT_PITCH | FF_SWISS) as u32,
        face.as_ptr(),
    )
}

/// Queries the primary monitor desktop work area (excluding the taskbar).
pub(crate) unsafe fn current_work_area() -> WorkArea {
    let mut rect: RECT = std::mem::zeroed();
    if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut rect as *mut RECT).cast(), 0) != 0 {
        WorkArea {
            left: rect.left,
            top: rect.top,
            right: rect.right,
            bottom: rect.bottom,
        }
    } else {
        WorkArea {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1032,
        }
    }
}

/// RAII wrapper owning a screen DC, compatible memory DC, and selected top-down 32-bit BGRA DIB.
pub(crate) struct TopDownDib {
    pub screen_dc: HDC,
    pub mem_dc: HDC,
    dib: HBITMAP,
    old_bmp: HGDIOBJ,
    bits_ptr: *mut u8,
    byte_len: usize,
}

impl TopDownDib {
    pub(crate) unsafe fn create(width: i32, height: i32) -> Option<Self> {
        let screen_dc = GetDC(null_mut());
        if screen_dc.is_null() {
            return None;
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            ReleaseDC(null_mut(), screen_dc);
            return None;
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };

        let mut bits_ptr: *mut c_void = null_mut();
        let dib = CreateDIBSection(
            mem_dc,
            &bmi,
            DIB_RGB_COLORS,
            &mut bits_ptr,
            null_mut(),
            0,
        );
        if dib.is_null() || bits_ptr.is_null() {
            DeleteDC(mem_dc);
            ReleaseDC(null_mut(), screen_dc);
            return None;
        }

        let old_bmp = SelectObject(mem_dc, dib);
        let byte_len = (width * height * 4) as usize;
        Some(Self {
            screen_dc,
            mem_dc,
            dib,
            old_bmp,
            bits_ptr: bits_ptr as *mut u8,
            byte_len,
        })
    }

    pub(crate) unsafe fn pixels_mut(&mut self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.bits_ptr, self.byte_len)
    }

    pub(crate) unsafe fn pixels(&self) -> &[u8] {
        std::slice::from_raw_parts(self.bits_ptr, self.byte_len)
    }
}

impl Drop for TopDownDib {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.mem_dc, self.old_bmp);
            DeleteObject(self.dib);
            DeleteDC(self.mem_dc);
            ReleaseDC(null_mut(), self.screen_dc);
        }
    }
}

/// Manages a dedicated Win32 message-pump thread for global low-level hooks (`WH_KEYBOARD_LL`,
/// `WH_MOUSE_LL`, `SetWinEventHook`). Posting `WM_QUIT` and joining on `Drop` guarantees clean
/// hook teardown before exit.
pub(crate) struct Win32HookThread {
    thread_id: u32,
    join_handle: Option<JoinHandle<()>>,
}

impl Win32HookThread {
    /// Spawns a named thread, initializes its Win32 message queue, runs `install()` to register
    /// hooks and obtain a cleanup guard `G`, pumps Win32 messages until `WM_QUIT`, and drops `G`
    /// on the hook thread before exiting.
    pub(crate) fn spawn<G, F>(thread_name: &str, install: F) -> Result<Self, HostError>
    where
        F: FnOnce() -> Result<G, HostError> + Send + 'static,
    {
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<u32, HostError>>(1);
        let name = thread_name.to_string();

        let join_handle = thread::Builder::new()
            .name(name.clone())
            .spawn(move || unsafe {
                // Force creation of the thread message queue before reporting readiness.
                let mut init_msg: MSG = std::mem::zeroed();
                PeekMessageW(&mut init_msg, null_mut(), 0, 0, PM_NOREMOVE);

                let thread_id = GetCurrentThreadId();
                let guard = match install() {
                    Ok(g) => g,
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };

                let _ = ready_tx.send(Ok(thread_id));

                let mut msg: MSG = std::mem::zeroed();
                while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                drop(guard);
            })
            .map_err(|e| {
                HostError::HookRegistration(format!("failed to spawn hook thread '{name}': {e}"))
            })?;

        let thread_id = ready_rx.recv().map_err(|_| {
            HostError::HookRegistration(format!("hook thread '{name}' exited prematurely"))
        })??;

        Ok(Self {
            thread_id,
            join_handle: Some(join_handle),
        })
    }
}

impl Drop for Win32HookThread {
    fn drop(&mut self) {
        unsafe {
            PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0);
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}
