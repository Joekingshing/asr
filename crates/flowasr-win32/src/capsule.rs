use flowasr_core::domain::CapsuleState;

/// Compact logical pill dimensions for the bottom status capsule.
pub const CAPSULE_WIDTH: i32 = 176;
pub const CAPSULE_HEIGHT: i32 = 34;
/// Vertical gap (in pixels) between the bottom of the capsule and the top of the taskbar work area.
pub const CAPSULE_BOTTOM_MARGIN: i32 = 14;

/// Desktop monitor work area excluding the Windows taskbar (`SPI_GETWORKAREA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkArea {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl WorkArea {
    pub const fn width(self) -> i32 {
        self.right - self.left
    }

    pub const fn height(self) -> i32 {
        self.bottom - self.top
    }
}

/// Computes the top-left screen coordinates `(x, y)` placing the capsule horizontally centered
/// just above the Windows taskbar inside `work_area`.
pub fn compute_capsule_position(
    work_area: WorkArea,
    width: i32,
    height: i32,
    bottom_margin: i32,
) -> (i32, i32) {
    let x = work_area.left + (work_area.width() - width) / 2;
    let y = (work_area.bottom - height - bottom_margin).max(work_area.top);
    (x, y)
}

/// Returns the concise status label displayed inside the capsule, or `None` when hidden.
pub fn capsule_status_label(state: &CapsuleState) -> Option<&'static str> {
    match state {
        CapsuleState::Hidden => None,
        CapsuleState::Listening { .. } => Some("Listening"),
        CapsuleState::Revising => Some("Revising"),
        CapsuleState::Error { .. } => Some("Audio Error"),
    }
}

/// Computes symmetric vertical voice-meter bar heights for a normalized microphone amplitude
/// in `[0.0, 1.0]`.
pub fn compute_level_bar_heights(
    audio_level: f32,
    bar_count: usize,
    min_h: f32,
    max_h: f32,
    phase: f32,
) -> Vec<f32> {
    if bar_count == 0 {
        return Vec::new();
    }
    let level = if audio_level.is_finite() {
        audio_level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let center = (bar_count as f32 - 1.0) * 0.5;
    let span = (max_h - min_h).max(0.0);

    (0..bar_count)
        .map(|i| {
            let dist = if center > 0.0 {
                ((i as f32) - center).abs() / center
            } else {
                0.0
            };
            // Smooth symmetric envelope: center bar peaks highest, outer bars taper gently.
            let envelope = 1.0 - 0.52 * dist * dist;
            let wave = 0.90 + 0.10 * (phase * 3.0 + (i as f32) * 1.1).sin();
            (min_h + span * level * envelope * wave).clamp(min_h, max_h)
        })
        .collect()
}

/// Renders the translucent rounded-pill background, luminous border, status dot, and live
/// amplitude meter into a top-down 32-bit premultiplied BGRA buffer (`width * height * 4` bytes)
/// ready for `UpdateLayeredWindow(ULW_ALPHA)`.
pub fn render_capsule_argb(
    state: &CapsuleState,
    width: u32,
    height: u32,
    anim_phase: f32,
) -> Vec<u8> {
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    if matches!(state, CapsuleState::Hidden) || width == 0 || height == 0 {
        return pixels;
    }

    let w = width as f32;
    let h = height as f32;
    let radius = h * 0.5 - 0.5;
    let half_w = w * 0.5;
    let half_h = h * 0.5;
    let inner_half_w = (half_w - radius - 0.5).max(0.0);

    // 1. Rounded stadium pill background + crisp 1px rim border.
    for y in 0..height {
        let py = y as f32 + 0.5 - half_h;
        for x in 0..width {
            let px = x as f32 + 0.5 - half_w;
            let qx = (px.abs() - inner_half_w).max(0.0);
            let dist = (qx * qx + py * py).sqrt() - radius;

            // Smooth 1px anti-aliased edge coverage.
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }

            // Subtle dark slate frosted pill interior (RGB 20, 23, 30 @ 89% alpha).
            let bg_a = 0.89 * cov;
            let mut r = 20.0 * bg_a;
            let mut g = 23.0 * bg_a;
            let mut b = 30.0 * bg_a;
            let mut a = bg_a;

            // Subtle luminous 1px inner border.
            let border_band = (1.0 - (dist + 0.8).abs()).clamp(0.0, 1.0) * cov;
            if border_band > 0.0 {
                let ba = 0.18 * border_band;
                r = 255.0 * ba + r * (1.0 - ba);
                g = 255.0 * ba + g * (1.0 - ba);
                b = 255.0 * ba + b * (1.0 - ba);
                a = ba + a * (1.0 - ba);
            }

            let idx = ((y * width + x) * 4) as usize;
            store_premul_bgra(&mut pixels[idx..idx + 4], r, g, b, a);
        }
    }

    // 2. Status indicator dot on the left (x = 18, centered vertically).
    let (dot_r, dot_g, dot_b, glow_strength) = match state {
        CapsuleState::Listening { audio_level } => {
            let lvl = if audio_level.is_finite() {
                audio_level.clamp(0.0, 1.0)
            } else {
                0.0
            };
            (45.0, 212.0, 191.0, 0.30 + 0.35 * lvl) // vibrant teal #2DD4BF
        }
        CapsuleState::Revising => {
            let pulse = 0.5 + 0.5 * (anim_phase * 5.0).sin();
            (251.0, 191.0, 36.0, 0.25 + 0.40 * pulse) // warm amber #FBBF24
        }
        CapsuleState::Error { .. } => (248.0, 113.0, 113.0, 0.35), // coral red #F87171
        CapsuleState::Hidden => (0.0, 0.0, 0.0, 0.0),
    };
    draw_glow_dot(
        &mut pixels,
        width,
        height,
        18.0,
        half_h,
        4.2,
        8.5,
        (dot_r, dot_g, dot_b),
        glow_strength,
    );

    // 3. Right-side live amplitude bars or Revising pulse bars.
    let bar_count = 5usize;
    let bar_w = 3.0f32;
    let bar_gap = 3.0f32;
    let total_bars_w = (bar_count as f32) * bar_w + ((bar_count - 1) as f32) * bar_gap;
    let bars_start_x = w - 16.0 - total_bars_w;

    match state {
        CapsuleState::Listening { audio_level } => {
            let heights = compute_level_bar_heights(*audio_level, bar_count, 4.0, 18.0, anim_phase);
            for (i, bar_h) in heights.into_iter().enumerate() {
                let cx = bars_start_x + (i as f32) * (bar_w + bar_gap) + bar_w * 0.5;
                draw_rounded_bar(
                    &mut pixels,
                    width,
                    height,
                    cx,
                    half_h,
                    bar_w,
                    bar_h,
                    (45.0, 212.0, 191.0),
                    0.95,
                );
            }
        }
        CapsuleState::Revising => {
            for i in 0..bar_count {
                let wave = 0.5 + 0.5 * (anim_phase * 6.0 - (i as f32) * 0.85).sin();
                let bar_h = 4.0 + 9.0 * wave;
                let alpha = 0.45 + 0.50 * wave;
                let cx = bars_start_x + (i as f32) * (bar_w + bar_gap) + bar_w * 0.5;
                draw_rounded_bar(
                    &mut pixels,
                    width,
                    height,
                    cx,
                    half_h,
                    bar_w,
                    bar_h,
                    (251.0, 191.0, 36.0),
                    alpha,
                );
            }
        }
        CapsuleState::Error { .. } | CapsuleState::Hidden => {}
    }

    pixels
}

/// Composites a grayscale text coverage mask (e.g. from antialiased GDI text rendered white-on-black)
/// onto a premultiplied BGRA surface using Porter-Duff Source-Over, preserving exact premultiplied alpha.
pub fn composite_text_coverage(
    dst_premul_bgra: &mut [u8],
    mask_bgra: &[u8],
    text_rgb: (u8, u8, u8),
) {
    let (tr, tg, tb) = (text_rgb.0 as f32, text_rgb.1 as f32, text_rgb.2 as f32);
    for (dst, src) in dst_premul_bgra
        .chunks_exact_mut(4)
        .zip(mask_bgra.chunks_exact(4))
    {
        // Grayscale antialiased glyph rendered in white on black -> R == G == B == coverage.
        let cov_u8 = src[2].max(src[1]).max(src[0]);
        if cov_u8 == 0 {
            continue;
        }
        let sa = (cov_u8 as f32) / 255.0;
        let inv = 1.0 - sa;

        let db = dst[0] as f32;
        let dg = dst[1] as f32;
        let dr = dst[2] as f32;
        let da = (dst[3] as f32) / 255.0;

        let out_b = tb * sa + db * inv;
        let out_g = tg * sa + dg * inv;
        let out_r = tr * sa + dr * inv;
        let out_a = sa + da * inv;

        store_premul_bgra(dst, out_r, out_g, out_b, out_a);
    }
}

fn store_premul_bgra(slot: &mut [u8], premul_r: f32, premul_g: f32, premul_b: f32, alpha: f32) {
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
    let r = (premul_r.round().clamp(0.0, 255.0) as u8).min(a);
    let g = (premul_g.round().clamp(0.0, 255.0) as u8).min(a);
    let b = (premul_b.round().clamp(0.0, 255.0) as u8).min(a);
    slot[0] = b;
    slot[1] = g;
    slot[2] = r;
    slot[3] = a;
}

fn blend_over_pixel(slot: &mut [u8], src_rgb: (f32, f32, f32), src_alpha: f32) {
    let sa = src_alpha.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    let inv = 1.0 - sa;
    let db = slot[0] as f32;
    let dg = slot[1] as f32;
    let dr = slot[2] as f32;
    let da = (slot[3] as f32) / 255.0;

    let out_r = src_rgb.0 * sa + dr * inv;
    let out_g = src_rgb.1 * sa + dg * inv;
    let out_b = src_rgb.2 * sa + db * inv;
    let out_a = sa + da * inv;
    store_premul_bgra(slot, out_r, out_g, out_b, out_a);
}

#[allow(clippy::too_many_arguments)]
fn draw_glow_dot(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    cx: f32,
    cy: f32,
    radius: f32,
    glow_radius: f32,
    rgb: (f32, f32, f32),
    glow_strength: f32,
) {
    let min_x = ((cx - glow_radius - 1.0).floor().max(0.0)) as u32;
    let max_x = ((cx + glow_radius + 1.0).ceil().min(width as f32)) as u32;
    let min_y = ((cy - glow_radius - 1.0).floor().max(0.0)) as u32;
    let max_y = ((cy + glow_radius + 1.0).ceil().min(height as f32)) as u32;

    for y in min_y..max_y {
        let dy = (y as f32 + 0.5) - cy;
        for x in min_x..max_x {
            let dx = (x as f32 + 0.5) - cx;
            let dist = (dx * dx + dy * dy).sqrt();
            let idx = ((y * width + x) * 4) as usize;

            if dist < glow_radius {
                let t = (1.0 - dist / glow_radius).clamp(0.0, 1.0);
                let halo_a = t * t * glow_strength;
                blend_over_pixel(&mut pixels[idx..idx + 4], rgb, halo_a);
            }

            let dot_cov = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if dot_cov > 0.0 {
                blend_over_pixel(&mut pixels[idx..idx + 4], rgb, dot_cov);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rounded_bar(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    cx: f32,
    cy: f32,
    bar_w: f32,
    bar_h: f32,
    rgb: (f32, f32, f32),
    alpha: f32,
) {
    let r = bar_w * 0.5;
    let half_inner_h = (bar_h * 0.5 - r).max(0.0);

    let min_x = ((cx - r - 1.5).floor().max(0.0)) as u32;
    let max_x = ((cx + r + 1.5).ceil().min(width as f32)) as u32;
    let min_y = ((cy - bar_h * 0.5 - 1.5).floor().max(0.0)) as u32;
    let max_y = ((cy + bar_h * 0.5 + 1.5).ceil().min(height as f32)) as u32;

    for y in min_y..max_y {
        let py = (y as f32 + 0.5) - cy;
        let qy = (py.abs() - half_inner_h).max(0.0);
        for x in min_x..max_x {
            let px = (x as f32 + 0.5) - cx;
            let dist = (px * px + qy * qy).sqrt() - r;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                let idx = ((y * width + x) * 4) as usize;
                blend_over_pixel(&mut pixels[idx..idx + 4], rgb, cov * alpha);
            }
        }
    }
}

#[cfg(windows)]
pub mod win32_capsule {
    use super::{
        capsule_status_label, composite_text_coverage, compute_capsule_position,
        render_capsule_argb, WorkArea, CAPSULE_BOTTOM_MARGIN, CAPSULE_HEIGHT, CAPSULE_WIDTH,
    };
    use flowasr_core::domain::CapsuleState;
    use flowasr_core::traits::HostError;
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{
        GetLastError, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
    };
    use windows_sys::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject, DrawTextW,
        GetDC, ReleaseDC, SelectObject, SetBkMode, SetTextColor, AC_SRC_ALPHA, AC_SRC_OVER,
        ANTIALIASED_QUALITY, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, CLIP_DEFAULT_PRECIS,
        DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE,
        DT_VCENTER, FF_SWISS, FW_SEMIBOLD, HFONT, OUT_DEFAULT_PRECIS, TRANSPARENT,
    };
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, GetWindowLongPtrW, KillTimer,
        RegisterClassW, SetTimer, SetWindowLongPtrW, SetWindowPos, ShowWindow,
        SystemParametersInfoW, UpdateLayeredWindow, GWLP_USERDATA, HTTRANSPARENT, HWND_TOPMOST,
        MA_NOACTIVATE, SPI_GETWORKAREA, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW,
        SW_HIDE, ULW_ALPHA, WM_MOUSEACTIVATE, WM_NCHITTEST, WM_TIMER, WNDCLASSW,
        WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
        WS_POPUP,
    };

    const REVISING_TIMER_ID: usize = 1;
    const REVISING_TIMER_MS: u32 = 60;

    struct CapsuleWindowState {
        current_state: CapsuleState,
        anim_phase: f32,
        font: HFONT,
    }

    /// Click-through, non-focus-stealing, translucent bottom status capsule owned by the UI thread.
    pub struct StatusCapsule {
        hwnd: HWND,
        state: Box<CapsuleWindowState>,
    }

    impl StatusCapsule {
        pub fn create() -> Result<Self, HostError> {
            let class_name = to_wide_null("FlowASRCapsuleWindowClass");
            let title = to_wide_null("FlowASR Status");

            unsafe {
                let hinstance = GetModuleHandleW(null_mut());
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(capsule_wnd_proc),
                    hInstance: hinstance,
                    lpszClassName: class_name.as_ptr(),
                    ..std::mem::zeroed()
                };
                RegisterClassW(&wc);

                let ex_style = WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_NOACTIVATE
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW;

                let hwnd = CreateWindowExW(
                    ex_style,
                    class_name.as_ptr(),
                    title.as_ptr(),
                    WS_POPUP,
                    0,
                    0,
                    CAPSULE_WIDTH,
                    CAPSULE_HEIGHT,
                    null_mut(),
                    null_mut(),
                    hinstance,
                    null_mut(),
                );
                if hwnd.is_null() {
                    let err = GetLastError();
                    return Err(HostError::System(format!(
                        "CreateWindowExW for StatusCapsule failed with Win32 error {err}"
                    )));
                }

                let font = create_segoe_ui_font(-13);
                let mut state = Box::new(CapsuleWindowState {
                    current_state: CapsuleState::Hidden,
                    anim_phase: 0.0,
                    font,
                });
                SetWindowLongPtrW(
                    hwnd,
                    GWLP_USERDATA,
                    (&mut *state as *mut CapsuleWindowState) as isize,
                );

                Ok(Self { hwnd, state })
            }
        }

        pub fn hwnd(&self) -> HWND {
            self.hwnd
        }

        /// Updates the translucent pill graphic and visibility for `state` without stealing focus.
        pub fn update(&mut self, state: CapsuleState) {
            self.state.current_state = state.clone();
            if matches!(state, CapsuleState::Listening { .. }) {
                self.state.anim_phase += 0.35;
            }

            unsafe {
                match &state {
                    CapsuleState::Hidden => {
                        KillTimer(self.hwnd, REVISING_TIMER_ID);
                        ShowWindow(self.hwnd, SW_HIDE);
                    }
                    CapsuleState::Revising => {
                        render_and_present(self.hwnd, &self.state);
                        SetTimer(self.hwnd, REVISING_TIMER_ID, REVISING_TIMER_MS, None);
                    }
                    CapsuleState::Listening { .. } | CapsuleState::Error { .. } => {
                        KillTimer(self.hwnd, REVISING_TIMER_ID);
                        render_and_present(self.hwnd, &self.state);
                    }
                }
            }
        }
    }

    impl Drop for StatusCapsule {
        fn drop(&mut self) {
            unsafe {
                if !self.hwnd.is_null() {
                    KillTimer(self.hwnd, REVISING_TIMER_ID);
                    SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                    DestroyWindow(self.hwnd);
                }
                if !self.state.font.is_null() {
                    DeleteObject(self.state.font);
                    self.state.font = null_mut();
                }
            }
        }
    }

    unsafe extern "system" fn capsule_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_MOUSEACTIVATE => MA_NOACTIVATE as LRESULT,
            WM_NCHITTEST => HTTRANSPARENT as LRESULT,
            WM_TIMER => {
                if wparam == REVISING_TIMER_ID {
                    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut CapsuleWindowState;
                    if let Some(state) = ptr.as_mut() {
                        if matches!(state.current_state, CapsuleState::Revising) {
                            state.anim_phase += 0.16;
                            render_and_present(hwnd, state);
                        }
                    }
                }
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    unsafe fn current_work_area() -> WorkArea {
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

    unsafe fn render_and_present(hwnd: HWND, state: &CapsuleWindowState) {
        let width = CAPSULE_WIDTH;
        let height = CAPSULE_HEIGHT;
        let mut bgra = render_capsule_argb(
            &state.current_state,
            width as u32,
            height as u32,
            state.anim_phase,
        );

        if let Some(label) = capsule_status_label(&state.current_state) {
            if let Some(mask) = render_text_mask_bgra(label, width, height, state.font) {
                composite_text_coverage(&mut bgra, &mask, (244, 246, 250));
            }
        }

        let screen_dc = GetDC(null_mut());
        if screen_dc.is_null() {
            return;
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            ReleaseDC(null_mut(), screen_dc);
            return;
        }

        let bmi = top_down_bmi32(width, height);
        let mut bits_ptr: *mut c_void = null_mut();
        let dib = CreateDIBSection(
            mem_dc,
            &bmi,
            DIB_RGB_COLORS,
            &mut bits_ptr,
            null_mut(),
            0,
        );

        if !dib.is_null() && !bits_ptr.is_null() {
            std::ptr::copy_nonoverlapping(bgra.as_ptr(), bits_ptr as *mut u8, bgra.len());
            let old_bmp = SelectObject(mem_dc, dib);

            let work_area = current_work_area();
            let (x, y) =
                compute_capsule_position(work_area, width, height, CAPSULE_BOTTOM_MARGIN);
            let dst_pt = POINT { x, y };
            let src_pt = POINT { x: 0, y: 0 };
            let size = SIZE {
                cx: width,
                cy: height,
            };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };

            UpdateLayeredWindow(
                hwnd,
                screen_dc,
                &dst_pt,
                &size,
                mem_dc,
                &src_pt,
                0,
                &blend,
                ULW_ALPHA,
            );

            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                x,
                y,
                width,
                height,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );

            SelectObject(mem_dc, old_bmp);
            DeleteObject(dib);
        }

        DeleteDC(mem_dc);
        ReleaseDC(null_mut(), screen_dc);
    }

    /// Renders grayscale-antialiased white Segoe UI text on a black 32-bit DIB to extract clean
    /// glyph coverage alpha without GDI alpha-zeroing artifacts.
    unsafe fn render_text_mask_bgra(
        label: &str,
        width: i32,
        height: i32,
        font: HFONT,
    ) -> Option<Vec<u8>> {
        let screen_dc = GetDC(null_mut());
        if screen_dc.is_null() {
            return None;
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            ReleaseDC(null_mut(), screen_dc);
            return None;
        }

        let bmi = top_down_bmi32(width, height);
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

        let byte_len = (width * height * 4) as usize;
        std::ptr::write_bytes(bits_ptr as *mut u8, 0, byte_len);

        let old_bmp = SelectObject(mem_dc, dib);
        let old_font = if !font.is_null() {
            SelectObject(mem_dc, font)
        } else {
            null_mut()
        };

        SetBkMode(mem_dc, TRANSPARENT as i32);
        SetTextColor(mem_dc, 0x00FF_FFFF); // pure white on black

        let mut text_rect = RECT {
            left: 30,
            top: 0,
            right: width - 48,
            bottom: height,
        };
        let label_wide: Vec<u16> = label.encode_utf16().collect();
        DrawTextW(
            mem_dc,
            label_wide.as_ptr(),
            label_wide.len() as i32,
            &mut text_rect,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
        );

        let slice = std::slice::from_raw_parts(bits_ptr as *const u8, byte_len);
        let out = slice.to_vec();

        if !old_font.is_null() {
            SelectObject(mem_dc, old_font);
        }
        SelectObject(mem_dc, old_bmp);
        DeleteObject(dib);
        DeleteDC(mem_dc);
        ReleaseDC(null_mut(), screen_dc);
        Some(out)
    }

    fn top_down_bmi32(width: i32, height: i32) -> BITMAPINFO {
        BITMAPINFO {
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
            bmiColors: [unsafe { std::mem::zeroed() }],
        }
    }

    unsafe fn create_segoe_ui_font(height: i32) -> HFONT {
        let face = to_wide_null("Segoe UI");
        CreateFontW(
            height,
            0,
            0,
            0,
            FW_SEMIBOLD as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET as u32,
            OUT_DEFAULT_PRECIS as u32,
            CLIP_DEFAULT_PRECIS as u32,
            ANTIALIASED_QUALITY as u32,
            (DEFAULT_PITCH | FF_SWISS) as u32,
            face.as_ptr(),
        )
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }
}
