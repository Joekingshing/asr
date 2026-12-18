use flowasr_core::domain::{
    CapsuleState, HostEvent, SafetyGuardEvent, FLOWASR_INJECT_MAGIC, VK_BACK_CODE, VK_RETURN_CODE,
    VK_SHIFT_CODE,
};
use flowasr_core::traits::HostError;
use flowasr_win32::injector::{
    plan_backspace_batches, plan_text_batches, KeyEventKind, PacedInjector,
};
use flowasr_win32::safety_guard::{
    is_safety_guard_mouse_message, SafetyGuardState, WM_LBUTTONDOWN_MSG, WM_MBUTTONDOWN_MSG,
    WM_MOUSEHWHEEL_MSG, WM_MOUSEMOVE_MSG, WM_MOUSEWHEEL_MSG, WM_RBUTTONDOWN_MSG,
    WM_XBUTTONDOWN_MSG,
};
use flowasr_win32::tray::tray_tooltip_for_capsule;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn injector_splits_non_bmp_emoji_into_single_atomic_utf16_surrogate_batch_with_magic() {
    let batches = plan_text_batches("你🚀", false);
    assert_eq!(batches.len(), 2, "one SendInput batch per Rust char");

    // '你' = U+4F60 (BMP -> 1 UTF-16 code unit -> 2 events)
    assert_eq!(batches[0].events.len(), 2);
    assert_eq!(
        batches[0].events[0].kind,
        KeyEventKind::UnicodeDown(0x4F60)
    );
    assert_eq!(batches[0].events[1].kind, KeyEventKind::UnicodeUp(0x4F60));
    assert!(batches[0]
        .events
        .iter()
        .all(|e| e.extra_info == FLOWASR_INJECT_MAGIC));

    // '🚀' = U+1F680 (non-BMP -> UTF-16 surrogates 0xD83D, 0xDE80 -> 4 events in ONE batch)
    assert_eq!(batches[1].events.len(), 4);
    assert_eq!(
        batches[1].events[0].kind,
        KeyEventKind::UnicodeDown(0xD83D)
    );
    assert_eq!(batches[1].events[1].kind, KeyEventKind::UnicodeUp(0xD83D));
    assert_eq!(
        batches[1].events[2].kind,
        KeyEventKind::UnicodeDown(0xDE80)
    );
    assert_eq!(batches[1].events[3].kind, KeyEventKind::UnicodeUp(0xDE80));
    assert!(batches[1]
        .events
        .iter()
        .all(|e| e.extra_info == FLOWASR_INJECT_MAGIC));
}

#[test]
fn injector_never_emits_bare_enter_in_default_or_shift_enter_modes() {
    // Default mode: \r\n and \n become single spaces, zero VK_RETURN anywhere.
    let inline = plan_text_batches("A\r\nB\nC", false);
    assert_eq!(inline.len(), 5);
    for batch in &inline {
        for ev in &batch.events {
            assert_ne!(ev.kind, KeyEventKind::VirtualKeyDown(VK_RETURN_CODE));
            assert_ne!(ev.kind, KeyEventKind::VirtualKeyUp(VK_RETURN_CODE));
        }
    }
    assert_eq!(
        inline[1].events[0].kind,
        KeyEventKind::UnicodeDown(' ' as u16)
    );
    assert_eq!(
        inline[3].events[0].kind,
        KeyEventKind::UnicodeDown(' ' as u16)
    );

    // Shift+Enter mode: \r\n and \n become atomic [Shift down, Return down, Return up, Shift up].
    let multiline = plan_text_batches("A\r\nB", true);
    assert_eq!(multiline.len(), 3);
    assert_eq!(
        multiline[1]
            .events
            .iter()
            .map(|e| e.kind)
            .collect::<Vec<_>>(),
        vec![
            KeyEventKind::VirtualKeyDown(VK_SHIFT_CODE),
            KeyEventKind::VirtualKeyDown(VK_RETURN_CODE),
            KeyEventKind::VirtualKeyUp(VK_RETURN_CODE),
            KeyEventKind::VirtualKeyUp(VK_SHIFT_CODE),
        ]
    );
    assert!(multiline[1]
        .events
        .iter()
        .all(|e| e.extra_info == FLOWASR_INJECT_MAGIC));
}

#[test]
fn injector_backspaces_and_safety_guard_cancellation_stop_immediately() {
    let bs = plan_backspace_batches(2);
    assert_eq!(bs.len(), 2);
    for batch in &bs {
        assert_eq!(
            batch.events.iter().map(|e| e.kind).collect::<Vec<_>>(),
            vec![
                KeyEventKind::VirtualKeyDown(VK_BACK_CODE),
                KeyEventKind::VirtualKeyUp(VK_BACK_CODE),
            ]
        );
        assert!(batch
            .events
            .iter()
            .all(|e| e.extra_info == FLOWASR_INJECT_MAGIC));
    }

    // Mid-stream cancellation via AtomicBool aborts immediately before remaining batches.
    let cancel = AtomicBool::new(false);
    let mut emitted = 0usize;
    let res = PacedInjector::dispatch_batches(
        &plan_text_batches("abcd", false),
        Duration::ZERO,
        &cancel,
        |_batch| {
            emitted += 1;
            if emitted == 2 {
                cancel.store(true, Ordering::Release);
            }
            Ok(())
        },
    );
    assert!(matches!(
        res,
        Err(HostError::AbortedBySafetyGuard { completed: 2 })
    ));
    assert_eq!(emitted, 2);
}

#[test]
fn tray_tooltip_reflects_dictation_session_capsule_state() {
    assert!(tray_tooltip_for_capsule(&CapsuleState::Hidden).contains("FlowASR"));
    assert!(tray_tooltip_for_capsule(&CapsuleState::Listening { audio_level: 0.5 })
        .contains("Listening"));
    assert!(tray_tooltip_for_capsule(&CapsuleState::Revising).contains("Revising"));
}

#[test]
fn audio_converter_downmixes_and_resamples_48k_stereo_and_44k1_i16_to_16k_mono_accurately() {
    use flowasr_win32::audio::{AudioInputFormat, Pcm16kConverter, SampleEncoding};
    use std::f32::consts::PI;

    // 1. 16 kHz mono f32 passthrough is exact.
    let mut pass = Pcm16kConverter::new(AudioInputFormat {
        sample_rate_hz: 16_000,
        channels: 1,
        encoding: SampleEncoding::Float32,
    })
    .expect("16k converter");
    let src_16k = [0.25f32, -0.5, 0.75, 0.0];
    let bytes_16k: Vec<u8> = src_16k.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut out_16k = Vec::new();
    pass.push_interleaved_bytes(&bytes_16k, &mut out_16k);
    assert_eq!(out_16k, src_16k);

    // 2. 48 kHz stereo f32 (400 Hz sine) fed in uneven chunks -> 16 kHz mono 400 Hz sine.
    let mut conv48 = Pcm16kConverter::new(AudioInputFormat {
        sample_rate_hz: 48_000,
        channels: 2,
        encoding: SampleEncoding::Float32,
    })
    .expect("48k stereo converter");
    let total_48k_frames = 9600; // 200 ms
    let mut stereo_bytes = Vec::with_capacity(total_48k_frames * 8);
    for i in 0..total_48k_frames {
        let s = (2.0 * PI * 400.0 * i as f32 / 48_000.0).sin();
        stereo_bytes.extend_from_slice(&s.to_le_bytes());
        stereo_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let mut resampled_48 = Vec::new();
    // Feed irregular packet sizes (like WASAPI shared-mode packets) to test stateful boundary continuity.
    let mut offset = 0usize;
    for chunk_frames in [480usize, 317, 512, 1024, 9600] {
        let byte_len = (chunk_frames * 8).min(stereo_bytes.len() - offset);
        if byte_len == 0 {
            break;
        }
        conv48.push_interleaved_bytes(&stereo_bytes[offset..offset + byte_len], &mut resampled_48);
        offset += byte_len;
    }
    // Expected ~3200 samples (minus small filter lookahead tail).
    assert!(
        resampled_48.len() >= 3160 && resampled_48.len() <= 3210,
        "unexpected 48k->16k length: {}",
        resampled_48.len()
    );
    // Measure correlation against ideal 16 kHz 400 Hz sine in steady state (skip initial 40 samples).
    let mut dot = 0.0f64;
    let mut e_out = 0.0f64;
    let mut e_ref = 0.0f64;
    for (idx, &y) in resampled_48.iter().enumerate().skip(40).take(2800) {
        let r = (2.0 * PI * 400.0 * idx as f32 / 16_000.0).sin();
        dot += f64::from(y) * f64::from(r);
        e_out += f64::from(y) * f64::from(y);
        e_ref += f64::from(r) * f64::from(r);
    }
    let corr = dot / (e_out.sqrt() * e_ref.sqrt());
    assert!(
        corr > 0.99,
        "48k->16k resampled sine correlation too low: {corr:.5}"
    );

    // 3. Anti-aliasing: 12 kHz tone in 48 kHz stream (above 8 kHz Nyquist) must be attenuated.
    let mut conv_aa = Pcm16kConverter::new(AudioInputFormat {
        sample_rate_hz: 48_000,
        channels: 1,
        encoding: SampleEncoding::Float32,
    })
    .expect("aa converter");
    let mut hf_bytes = Vec::with_capacity(4800 * 4);
    for i in 0..4800 {
        let s = (2.0 * PI * 12_000.0 * i as f32 / 48_000.0).sin();
        hf_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let mut hf_out = Vec::new();
    conv_aa.push_interleaved_bytes(&hf_bytes, &mut hf_out);
    let steady = &hf_out[40..hf_out.len() - 40];
    let hf_rms = (steady.iter().map(|&v| v * v).sum::<f32>() / steady.len() as f32).sqrt();
    assert!(
        hf_rms < 0.05,
        "12 kHz ultrasonic component should be anti-alias filtered, got RMS {hf_rms:.4}"
    );

    // 4. 44.1 kHz mono Int16 (500 Hz sine) -> 16 kHz mono f32.
    let mut conv44 = Pcm16kConverter::new(AudioInputFormat {
        sample_rate_hz: 44_100,
        channels: 1,
        encoding: SampleEncoding::Int16,
    })
    .expect("44.1k i16 converter");
    let total_44k_frames = 8820; // 200 ms
    let mut i16_bytes = Vec::with_capacity(total_44k_frames * 2);
    for i in 0..total_44k_frames {
        let s = ((2.0 * PI * 500.0 * i as f32 / 44_100.0).sin() * 32767.0) as i16;
        i16_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let mut resampled_44 = Vec::new();
    conv44.push_interleaved_bytes(&i16_bytes, &mut resampled_44);
    assert!(
        resampled_44.len() >= 3160 && resampled_44.len() <= 3210,
        "unexpected 44.1k->16k length: {}",
        resampled_44.len()
    );
    let mut dot44 = 0.0f64;
    let mut e_out44 = 0.0f64;
    let mut e_ref44 = 0.0f64;
    for (idx, &y) in resampled_44.iter().enumerate().skip(40).take(2800) {
        let r = (2.0 * PI * 500.0 * idx as f32 / 16_000.0).sin();
        dot44 += f64::from(y) * f64::from(r);
        e_out44 += f64::from(y) * f64::from(y);
        e_ref44 += f64::from(r) * f64::from(r);
    }
    let corr44 = dot44 / (e_out44.sqrt() * e_ref44.sqrt());
    assert!(
        corr44 > 0.99,
        "44.1k->16k i16 resampled sine correlation too low: {corr44:.5}"
    );

    // 5. Silent packet injection emits zeros.
    let mut silent_out = Vec::new();
    pass.push_silence_frames(160, &mut silent_out);
    assert_eq!(silent_out.len(), 160);
    assert!(silent_out.iter().all(|&v| v == 0.0));
}

#[test]
fn autostart_formats_properly_quoted_executable_command() {
    use flowasr_win32::autostart::{
        format_run_command, DEFAULT_VALUE_NAME, RUN_REGISTRY_SUBKEY,
    };
    use std::path::Path;

    assert_eq!(
        RUN_REGISTRY_SUBKEY,
        r"Software\Microsoft\Windows\CurrentVersion\Run"
    );
    assert_eq!(DEFAULT_VALUE_NAME, "FlowASR");

    assert_eq!(
        format_run_command(Path::new(r"C:\Program Files\FlowASR\FlowASR.exe")),
        r#""C:\Program Files\FlowASR\FlowASR.exe""#
    );
    assert_eq!(
        format_run_command(Path::new(r"\\?\C:\Users\example\FlowASR.exe")),
        r#""C:\Users\example\FlowASR.exe""#
    );
    assert_eq!(
        format_run_command(Path::new(r"D:\Tools\FlowASR.exe")),
        r#""D:\Tools\FlowASR.exe""#
    );
}

#[cfg(windows)]
#[test]
fn win32_autostart_registry_roundtrips_under_isolated_test_value_without_admin() {
    use flowasr_win32::autostart::win32_autostart::AutoStartRegistry;
    use std::path::Path;

    let value_name = format!("FlowASR_Test_AutoStart_{}", std::process::id());
    let reg = AutoStartRegistry::with_value_name(value_name);

    struct CleanupGuard<'a>(&'a AutoStartRegistry);
    impl Drop for CleanupGuard<'_> {
        fn drop(&mut self) {
            let _ = self.0.disable();
        }
    }
    let _guard = CleanupGuard(&reg);

    // Ensure clean starting state.
    reg.disable().expect("idempotent disable before test");
    assert!(!reg.is_enabled().expect("initially disabled"));
    assert_eq!(reg.read_command().expect("read absent"), None);

    // Enable auto-start with a path containing spaces (requires zero Administrator privileges).
    let exe_path = Path::new(r"C:\Program Files\FlowASR\FlowASR.exe");
    reg.set_enabled(true, exe_path).expect("enable auto-start");
    assert!(reg.is_enabled().expect("enabled after write"));
    assert_eq!(
        reg.read_command().expect("read written command").as_deref(),
        Some(r#""C:\Program Files\FlowASR\FlowASR.exe""#)
    );

    // Disable auto-start removes the registry value cleanly and is idempotent.
    reg.set_enabled(false, exe_path).expect("disable auto-start");
    assert!(!reg.is_enabled().expect("disabled after delete"));
    assert_eq!(reg.read_command().expect("read after delete"), None);
    reg.disable().expect("second disable must be idempotent");
}

#[test]
fn capsule_positions_centered_above_taskbar_work_area() {
    use flowasr_win32::capsule::{
        compute_capsule_position, WorkArea, CAPSULE_BOTTOM_MARGIN, CAPSULE_HEIGHT, CAPSULE_WIDTH,
    };

    // Standard 1920x1080 display with 48px Windows 11 bottom taskbar -> work area bottom = 1032.
    let work_area = WorkArea {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1032,
    };
    let (x, y) = compute_capsule_position(
        work_area,
        CAPSULE_WIDTH,
        CAPSULE_HEIGHT,
        CAPSULE_BOTTOM_MARGIN,
    );
    assert_eq!(x, (1920 - CAPSULE_WIDTH) / 2);
    assert_eq!(y, 1032 - CAPSULE_HEIGHT - CAPSULE_BOTTOM_MARGIN);

    // Secondary monitor with non-zero left/top origin.
    let secondary = WorkArea {
        left: 1920,
        top: 100,
        right: 3840,
        bottom: 1132,
    };
    let (sx, sy) = compute_capsule_position(
        secondary,
        CAPSULE_WIDTH,
        CAPSULE_HEIGHT,
        CAPSULE_BOTTOM_MARGIN,
    );
    assert_eq!(sx, 1920 + (1920 - CAPSULE_WIDTH) / 2);
    assert_eq!(sy, 1132 - CAPSULE_HEIGHT - CAPSULE_BOTTOM_MARGIN);
}

#[test]
fn capsule_renders_premultiplied_rounded_pill_with_distinct_listening_and_revising_visuals() {
    use flowasr_win32::capsule::{
        capsule_status_label, compute_level_bar_heights, render_capsule_argb, CAPSULE_HEIGHT,
        CAPSULE_WIDTH,
    };

    assert_eq!(capsule_status_label(&CapsuleState::Hidden), None);
    assert_eq!(
        capsule_status_label(&CapsuleState::Listening { audio_level: 0.5 }),
        Some("Listening")
    );
    assert_eq!(
        capsule_status_label(&CapsuleState::Revising),
        Some("Revising")
    );

    // Amplitude bar heights grow monotonically with higher voice level.
    let quiet_bars = compute_level_bar_heights(0.0, 5, 4.0, 18.0, 0.0);
    let loud_bars = compute_level_bar_heights(0.9, 5, 4.0, 18.0, 0.0);
    assert_eq!(quiet_bars.len(), 5);
    assert!(loud_bars[2] > quiet_bars[2] + 6.0);

    let w = CAPSULE_WIDTH as u32;
    let h = CAPSULE_HEIGHT as u32;
    let listening_quiet =
        render_capsule_argb(&CapsuleState::Listening { audio_level: 0.05 }, w, h, 0.0);
    let listening_loud =
        render_capsule_argb(&CapsuleState::Listening { audio_level: 0.95 }, w, h, 0.0);
    let revising = render_capsule_argb(&CapsuleState::Revising, w, h, 0.5);

    assert_eq!(listening_quiet.len(), (w * h * 4) as usize);

    // Verify premultiplied-alpha invariant (B, G, R <= A) on every pixel for UpdateLayeredWindow.
    for buf in [&listening_quiet, &listening_loud, &revising] {
        for px in buf.chunks_exact(4) {
            let (b, g, r, a) = (px[0], px[1], px[2], px[3]);
            assert!(
                b <= a && g <= a && r <= a,
                "premultiplied alpha invariant violated: BGRA=({b},{g},{r},{a})"
            );
        }
        // Corner pixel (0, 0) outside rounded pill must be fully transparent.
        assert_eq!(buf[3], 0, "top-left corner outside rounded pill must be transparent");
        // Center pixel inside pill must be translucent/opaque.
        let center_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
        assert!(
            buf[center_idx + 3] > 180,
            "pill interior must be visible (alpha={})",
            buf[center_idx + 3]
        );
    }

    // Loud voice level visibly updates the meter bars vs quiet voice level, and Revising differs visually.
    assert_ne!(listening_quiet, listening_loud);
    assert_ne!(listening_loud, revising);
}

#[cfg(windows)]
#[test]
fn win32_status_capsule_shows_click_through_noactivate_above_taskbar_and_hides_cleanly() {
    use flowasr_win32::capsule::win32_capsule::StatusCapsule;
    use flowasr_win32::capsule::CAPSULE_WIDTH;
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowLongPtrW, GetWindowRect, IsWindow, IsWindowVisible,
        SystemParametersInfoW, GWL_EXSTYLE, SPI_GETWORKAREA, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
    };

    let mut capsule = StatusCapsule::create().expect("create Win32 StatusCapsule");
    let hwnd = capsule.hwnd();

    unsafe {
        assert_ne!(IsWindow(hwnd), 0);
        assert_eq!(IsWindowVisible(hwnd), 0, "capsule starts hidden while idle");

        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
        let required = WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_NOACTIVATE
            | WS_EX_TOPMOST
            | WS_EX_TOOLWINDOW;
        assert_eq!(
            ex_style & required,
            required,
            "capsule must have LAYERED|TRANSPARENT|NOACTIVATE|TOPMOST|TOOLWINDOW styles"
        );

        let foreground_before = GetForegroundWindow();

        // Transition to Listening -> visible, centered above taskbar, never steals focus.
        capsule.update(CapsuleState::Listening { audio_level: 0.75 });
        assert_ne!(IsWindowVisible(hwnd), 0, "capsule must be visible during Listening");
        assert_eq!(
            GetForegroundWindow(),
            foreground_before,
            "showing capsule must never steal focus"
        );

        let mut work_area: RECT = std::mem::zeroed();
        SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            (&mut work_area as *mut RECT).cast(),
            0,
        );
        let mut rect: RECT = std::mem::zeroed();
        GetWindowRect(hwnd, &mut rect);
        let expected_x = work_area.left + ((work_area.right - work_area.left) - CAPSULE_WIDTH) / 2;
        assert!(
            (rect.left - expected_x).abs() <= 2,
            "capsule left {} should be centered near {}",
            rect.left,
            expected_x
        );
        assert!(
            rect.bottom <= work_area.bottom && rect.bottom >= work_area.bottom - 40,
            "capsule bottom {} should sit just above taskbar work_area.bottom {}",
            rect.bottom,
            work_area.bottom
        );

        // Transition to Revising -> still visible, still never steals focus.
        capsule.update(CapsuleState::Revising);
        assert_ne!(IsWindowVisible(hwnd), 0, "capsule must stay visible during Revising");
        assert_eq!(GetForegroundWindow(), foreground_before);

        // Transition to Hidden -> hidden cleanly.
        capsule.update(CapsuleState::Hidden);
        assert_eq!(IsWindowVisible(hwnd), 0, "capsule must hide cleanly when Hidden");

        // Dropping capsule destroys the HWND and frees Win32 resources.
        drop(capsule);
        assert_eq!(IsWindow(hwnd), 0, "dropping capsule must destroy HWND");
    }
}

#[test]
fn settings_window_key_capture_resolves_single_keys_modifiers_and_esc_cancel() {
    use flowasr_core::domain::{TriggerHotkey, TriggerKey, VK_ESCAPE_CODE};
    use flowasr_win32::settings_window::{
        hotkey_button_label, resolve_captured_trigger_key, CaptureOutcome,
    };

    // Direct specific VKs (from WH_KEYBOARD_LL).
    assert_eq!(
        resolve_captured_trigger_key(TriggerKey::RightAlt.vk_code(), true, 0x38),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::RightAlt))
    );
    assert_eq!(
        resolve_captured_trigger_key(TriggerKey::CapsLock.vk_code(), false, 0x3A),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::CapsLock))
    );
    assert_eq!(
        resolve_captured_trigger_key(TriggerKey::F8.vk_code(), false, 0x42),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::F8))
    );
    assert_eq!(
        resolve_captured_trigger_key(TriggerKey::Pause.vk_code(), false, 0x45),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::Pause))
    );

    // Generic modifier VKs (from WM_KEYDOWN/WM_SYSKEYDOWN) disambiguated by extended/scancode.
    assert_eq!(
        resolve_captured_trigger_key(0x12, true, 0x38),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::RightAlt))
    );
    assert_eq!(
        resolve_captured_trigger_key(0x12, false, 0x38),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::LeftAlt))
    );
    assert_eq!(
        resolve_captured_trigger_key(0x11, true, 0x1D),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::RightCtrl))
    );
    assert_eq!(
        resolve_captured_trigger_key(0x11, false, 0x1D),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::LeftCtrl))
    );
    assert_eq!(
        resolve_captured_trigger_key(0x10, false, 0x36),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::RightShift))
    );
    assert_eq!(
        resolve_captured_trigger_key(0x10, false, 0x2A),
        CaptureOutcome::Captured(TriggerHotkey::single(TriggerKey::LeftShift))
    );

    // Escape cancels capture; mouse buttons and 0 are ignored.
    assert_eq!(
        resolve_captured_trigger_key(VK_ESCAPE_CODE, false, 0x01),
        CaptureOutcome::Cancelled
    );
    assert_eq!(
        resolve_captured_trigger_key(0x00, false, 0x00),
        CaptureOutcome::Ignored
    );
    assert_eq!(
        resolve_captured_trigger_key(0x01, false, 0x00),
        CaptureOutcome::Ignored
    );
    assert_eq!(
        resolve_captured_trigger_key(0x02, false, 0x00),
        CaptureOutcome::Ignored
    );

    assert_eq!(
        hotkey_button_label(&TriggerHotkey::right_alt(), false),
        "Right Alt"
    );
    assert!(hotkey_button_label(&TriggerHotkey::right_alt(), true).contains("Press"));
}

#[cfg(windows)]
#[test]
fn win32_settings_window_exposes_strictly_two_controls_captures_hotkey_syncs_autostart_and_destroys_on_close()
{
    use flowasr_core::domain::{HostEvent, TriggerHotkey, TriggerKey};
    use flowasr_win32::settings_window::win32_settings::{
        SettingsWindow, WM_SETTINGS_CAPTURED_VK,
    };
    use flowasr_win32::settings_window::{ID_CTRL_AUTOSTART_CHECKBOX, ID_CTRL_HOTKEY_BUTTON};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::sync::Arc;
    use windows_sys::Win32::Foundation::{HWND, LPARAM};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumChildWindows, GetDlgCtrlID, GetDlgItem, GetWindowTextW, IsWindow, IsWindowVisible,
        SendMessageW, BM_GETCHECK, BM_SETCHECK, BN_CLICKED, WM_CLOSE, WM_COMMAND,
    };

    let (event_tx, event_rx) = mpsc::channel::<HostEvent>();
    let capture_target = Arc::new(AtomicUsize::new(0));
    let mut settings = SettingsWindow::new(event_tx, Arc::clone(&capture_target));

    assert!(!settings.is_open(), "Settings window must be created lazily");

    settings
        .open(&TriggerHotkey::right_alt(), false)
        .expect("lazily create Settings window");
    let hwnd = settings.hwnd().expect("open Settings window must have HWND");

    unsafe {
        assert_ne!(IsWindow(hwnd), 0);
        assert_ne!(IsWindowVisible(hwnd), 0);

        // Verify strictly two interactive controls exist inside the Settings window.
        unsafe extern "system" fn collect_child_ids(child: HWND, lparam: LPARAM) -> i32 {
            let ids = &mut *(lparam as *mut Vec<i32>);
            ids.push(GetDlgCtrlID(child));
            1
        }
        let mut child_ids: Vec<i32> = Vec::new();
        EnumChildWindows(
            hwnd,
            Some(collect_child_ids),
            (&mut child_ids as *mut Vec<i32>) as LPARAM,
        );
        child_ids.sort_unstable();
        assert_eq!(
            child_ids,
            vec![
                ID_CTRL_HOTKEY_BUTTON as i32,
                ID_CTRL_AUTOSTART_CHECKBOX as i32
            ],
            "Settings window must expose strictly two controls (Trigger Hotkey + Auto-Start)"
        );

        let hotkey_btn = GetDlgItem(hwnd, ID_CTRL_HOTKEY_BUTTON as i32);
        let autostart_chk = GetDlgItem(hwnd, ID_CTRL_AUTOSTART_CHECKBOX as i32);
        assert!(!hotkey_btn.is_null());
        assert!(!autostart_chk.is_null());

        let read_text = |h: HWND| -> String {
            let mut buf = [0u16; 128];
            let len = GetWindowTextW(h, buf.as_mut_ptr(), buf.len() as i32) as usize;
            String::from_utf16_lossy(&buf[..len])
        };

        assert_eq!(read_text(hotkey_btn), "Right Alt");
        assert_eq!(SendMessageW(autostart_chk, BM_GETCHECK, 0, 0), 0);

        // 1. Click Trigger Hotkey capture button -> enters capture mode and arms capture_target.
        let click_hotkey = ((BN_CLICKED as usize) << 16) | ID_CTRL_HOTKEY_BUTTON;
        SendMessageW(hwnd, WM_COMMAND, click_hotkey, hotkey_btn as LPARAM);
        assert_eq!(capture_target.load(Ordering::Acquire), hwnd as usize);
        assert!(read_text(hotkey_btn).contains("Press"));

        // Deliver captured CapsLock VK -> exits capture mode, updates UI, emits event.
        SendMessageW(
            hwnd,
            WM_SETTINGS_CAPTURED_VK,
            TriggerKey::CapsLock.vk_code() as usize,
            0,
        );
        assert_eq!(capture_target.load(Ordering::Acquire), 0);
        assert_eq!(read_text(hotkey_btn), "CapsLock");
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(HostEvent::SettingsTriggerHotkeyChanged(
                TriggerHotkey::single(TriggerKey::CapsLock)
            ))
        );

        // 2. Toggle Auto-Start checkbox ON -> emits SettingsAutoStartChanged(true).
        SendMessageW(autostart_chk, BM_SETCHECK, 1, 0);
        let click_autostart = ((BN_CLICKED as usize) << 16) | ID_CTRL_AUTOSTART_CHECKBOX;
        SendMessageW(hwnd, WM_COMMAND, click_autostart, autostart_chk as LPARAM);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(HostEvent::SettingsAutoStartChanged(true))
        );

        // External sync (e.g., toggled OFF from System Tray) updates checkbox immediately.
        settings.sync_auto_start(false);
        assert_eq!(SendMessageW(autostart_chk, BM_GETCHECK, 0, 0), 0);

        // 3. Closing with X (WM_CLOSE) destroys HWND, clears open state, and NEVER emits Quit.
        SendMessageW(hwnd, WM_CLOSE, 0, 0);
        assert_eq!(IsWindow(hwnd), 0, "WM_CLOSE must destroy the Settings HWND");
        assert!(!settings.is_open());
        assert_eq!(
            event_rx.try_recv().ok(),
            None,
            "closing Settings must hide back to tray without quitting FlowASR"
        );
    }
}

#[test]
fn tray_menu_model_includes_settings_synchronized_autostart_and_quit() {
    use flowasr_win32::tray::{
        tray_menu_items, TrayMenuItem, ID_MENU_AUTOSTART, ID_MENU_QUIT, ID_MENU_SETTINGS,
        ID_MENU_STATUS,
    };

    let off = tray_menu_items("FlowASR — Idle", false);
    assert!(off.contains(&TrayMenuItem::Action {
        id: ID_MENU_STATUS,
        label: "FlowASR — Idle".to_string(),
        enabled: false,
        checked: false,
    }));
    assert!(off.contains(&TrayMenuItem::Action {
        id: ID_MENU_SETTINGS,
        label: "Settings...".to_string(),
        enabled: true,
        checked: false,
    }));
    assert!(off.contains(&TrayMenuItem::Action {
        id: ID_MENU_AUTOSTART,
        label: "Auto-Start on Login".to_string(),
        enabled: true,
        checked: false,
    }));
    assert!(off.contains(&TrayMenuItem::Action {
        id: ID_MENU_QUIT,
        label: "Quit FlowASR".to_string(),
        enabled: true,
        checked: false,
    }));

    let on = tray_menu_items("FlowASR — Listening", true);
    assert!(on.contains(&TrayMenuItem::Action {
        id: ID_MENU_AUTOSTART,
        label: "Auto-Start on Login".to_string(),
        enabled: true,
        checked: true,
    }));
}

#[cfg(windows)]
#[test]
fn win32_desktop_host_wires_settings_autostart_registry_capsule_and_hotkey_rebinding() {
    use flowasr_core::domain::{HostEvent, TriggerHotkey, TriggerKey};
    use flowasr_core::traits::DesktopHost;
    use flowasr_win32::autostart::win32_autostart::AutoStartRegistry;
    use flowasr_win32::Win32DesktopHost;

    let value_name = format!("FlowASR_Test_DesktopHost_{}", std::process::id());
    let reg = AutoStartRegistry::with_value_name(value_name);
    let _ = reg.disable();

    struct CleanupGuard(AutoStartRegistry);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            let _ = self.0.disable();
        }
    }
    let _cleanup = CleanupGuard(reg.clone());

    let (host, event_rx, tray) =
        Win32DesktopHost::start_with_autostart(TriggerHotkey::right_alt(), reg)
            .expect("start Win32DesktopHost with isolated test registry");

    // 1. Auto-start starts disabled and stays synchronized with tray state.
    assert!(!host.get_auto_start().expect("initial auto-start"));
    assert!(!host.is_tray_auto_start_checked());

    // 2. Open Settings window, toggle Auto-Start ON via DesktopHost, rebind Trigger Hotkey,
    //    drive Capsule Listening -> Revising -> Hidden, then toggle Auto-Start OFF cleanly.
    host.show_settings_window(&TriggerHotkey::right_alt(), false);
    host.set_auto_start(true).expect("enable auto-start");
    assert!(host.get_auto_start().expect("enabled in HKCU Run"));
    assert!(host.is_tray_auto_start_checked());

    host.register_trigger_hotkey(TriggerHotkey::single(TriggerKey::F8))
        .expect("rebind hotkey live");

    host.set_session_active(true);
    host.update_capsule(CapsuleState::Listening { audio_level: 0.65 });
    host.update_capsule(CapsuleState::Revising);
    host.set_session_active(false);
    host.update_capsule(CapsuleState::Hidden);

    host.set_auto_start(false).expect("disable auto-start");
    assert!(!host.get_auto_start().expect("disabled in HKCU Run"));
    assert!(!host.is_tray_auto_start_checked());

    // 3. Shutdown cleanly and pump the UI loop so Settings, Capsule, and Tray process all messages
    //    and destroy all Win32 resources cleanly.
    host.request_tray_shutdown();
    tray.run_message_loop();

    let mut saw_quit = false;
    while let Ok(ev) = event_rx.try_recv() {
        if ev == HostEvent::TrayQuitRequested {
            saw_quit = true;
        }
    }
    assert!(saw_quit);
    drop(host);
}

#[cfg(windows)]
#[test]
fn win32_tray_left_click_menu_commands_and_second_instance_emit_expected_host_events() {
    use flowasr_core::domain::{HostEvent, TriggerHotkey};
    use flowasr_win32::autostart::win32_autostart::AutoStartRegistry;
    use flowasr_win32::tray::{ID_MENU_AUTOSTART, ID_MENU_SETTINGS};
    use flowasr_win32::{notify_existing_instance_to_open_settings, Win32DesktopHost};
    use windows_sys::Win32::Foundation::LPARAM;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        PostMessageW, WM_APP, WM_COMMAND, WM_LBUTTONUP,
    };

    let reg = AutoStartRegistry::with_value_name(format!("FlowASR_Test_Tray_{}", std::process::id()));
    let _ = reg.disable();

    let (host, event_rx, tray) =
        Win32DesktopHost::start_with_autostart(TriggerHotkey::right_alt(), reg)
            .expect("start Win32DesktopHost");
    let tray_hwnd = tray.hwnd();

    unsafe {
        // 1. Left-click on System Tray icon opens Settings.
        PostMessageW(tray_hwnd, WM_APP + 1, 0, WM_LBUTTONUP as LPARAM);
        // 2. Context menu "Settings..." opens Settings.
        PostMessageW(tray_hwnd, WM_COMMAND, ID_MENU_SETTINGS, 0);
        // 3. Context menu "Auto-Start on Login" toggles Auto-Start.
        PostMessageW(tray_hwnd, WM_COMMAND, ID_MENU_AUTOSTART, 0);
    }
    // 4. Second-instance launch signals the existing hidden tray window to open Settings.
    assert!(
        notify_existing_instance_to_open_settings(),
        "second-instance notification must locate the existing tray window"
    );

    host.request_tray_shutdown();
    tray.run_message_loop();

    let events: Vec<HostEvent> = std::iter::from_fn(|| event_rx.try_recv().ok()).collect();
    let open_settings_count = events
        .iter()
        .filter(|e| **e == HostEvent::TrayOpenSettingsRequested)
        .count();
    assert_eq!(
        open_settings_count, 3,
        "left-click, Settings menu item, and second-instance launch must each emit TrayOpenSettingsRequested: {events:?}"
    );
    assert!(
        events.contains(&HostEvent::TrayToggleAutoStartRequested),
        "Auto-Start menu item must emit TrayToggleAutoStartRequested: {events:?}"
    );
    assert!(
        events.contains(&HostEvent::TrayQuitRequested),
        "shutdown must emit TrayQuitRequested: {events:?}"
    );

    drop(host);
}

#[test]
fn safety_guard_state_handles_mouse_wheel_foreground_change_loopback_and_mid_backspace_abort() {
    // Only clicks and wheel interactions count as mouse Safety Guard triggers; passive hover does not.
    assert!(!is_safety_guard_mouse_message(WM_MOUSEMOVE_MSG));
    for msg in [
        WM_LBUTTONDOWN_MSG,
        WM_RBUTTONDOWN_MSG,
        WM_MBUTTONDOWN_MSG,
        WM_XBUTTONDOWN_MSG,
        WM_MOUSEWHEEL_MSG,
        WM_MOUSEHWHEEL_MSG,
    ] {
        assert!(
            is_safety_guard_mouse_message(msg),
            "expected mouse message 0x{msg:04X} to trigger Safety Guard"
        );
    }

    let state = SafetyGuardState::new();
    // Disarmed Safety Guard never trips on mouse or foreground events.
    assert!(state.evaluate_mouse_event(WM_LBUTTONDOWN_MSG, 0).is_none());
    assert!(state.evaluate_foreground_change(0x2222).is_none());

    // Arm with baseline foreground window 0x1111.
    state.arm(0x1111);
    assert!(state.is_active());
    assert!(!state.is_cancelled());

    // Passive mouse move, magic-tagged loopback, and same foreground HWND do NOT trip.
    assert!(state.evaluate_mouse_event(WM_MOUSEMOVE_MSG, 0).is_none());
    assert!(state
        .evaluate_mouse_event(WM_LBUTTONDOWN_MSG, FLOWASR_INJECT_MAGIC)
        .is_none());
    assert!(state.evaluate_foreground_change(0x1111).is_none());
    assert!(!state.is_cancelled());

    // Physical mouse click trips immediately, flips atomic cancel flag, and deduplicates repeat events.
    assert_eq!(
        state.evaluate_mouse_event(WM_LBUTTONDOWN_MSG, 0),
        Some(HostEvent::SafetyGuardTriggered(
            SafetyGuardEvent::MouseInteraction
        ))
    );
    assert!(state.is_cancelled());
    assert!(state.evaluate_mouse_event(WM_RBUTTONDOWN_MSG, 0).is_none());

    // Re-arming for a new Dictation Session clears cancel flag and tracks new foreground HWND.
    state.arm(0x3333);
    assert!(!state.is_cancelled());

    // Simulate foreground focus change mid-backspace-batch after 2 of 6 Backspaces!
    let batches = plan_backspace_batches(6);
    let mut delivered = 0usize;
    let res = PacedInjector::dispatch_batches(
        &batches,
        Duration::ZERO,
        state.cancel_flag(),
        |_batch| {
            delivered += 1;
            if delivered == 2 {
                let ev = state.evaluate_foreground_change(0x4444);
                assert_eq!(
                    ev,
                    Some(HostEvent::SafetyGuardTriggered(
                        SafetyGuardEvent::ForegroundWindowChanged
                    ))
                );
            }
            Ok(())
        },
    );
    assert!(matches!(
        res,
        Err(HostError::AbortedBySafetyGuard { completed: 2 })
    ));
    assert_eq!(delivered, 2);
    assert!(state.is_cancelled());
}

#[cfg(windows)]
#[test]
fn win32_send_input_records_encode_utf16_surrogates_and_magic_tag() {
    use flowasr_win32::injector::win32_input::to_win32_inputs;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT_KEYBOARD, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
    };

    let batches = plan_text_batches("🚀", false);
    assert_eq!(batches.len(), 1);
    let inputs = to_win32_inputs(&batches[0]);
    assert_eq!(inputs.len(), 4);

    unsafe {
        assert_eq!(inputs[0].r#type, INPUT_KEYBOARD);
        assert_eq!(inputs[0].Anonymous.ki.wVk, 0);
        assert_eq!(inputs[0].Anonymous.ki.wScan, 0xD83D);
        assert_eq!(inputs[0].Anonymous.ki.dwFlags, KEYEVENTF_UNICODE);
        assert_eq!(inputs[0].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);

        assert_eq!(inputs[1].Anonymous.ki.wScan, 0xD83D);
        assert_eq!(
            inputs[1].Anonymous.ki.dwFlags,
            KEYEVENTF_UNICODE | KEYEVENTF_KEYUP
        );
        assert_eq!(inputs[1].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);

        assert_eq!(inputs[2].Anonymous.ki.wScan, 0xDE80);
        assert_eq!(inputs[2].Anonymous.ki.dwFlags, KEYEVENTF_UNICODE);
        assert_eq!(inputs[2].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);

        assert_eq!(inputs[3].Anonymous.ki.wScan, 0xDE80);
        assert_eq!(
            inputs[3].Anonymous.ki.dwFlags,
            KEYEVENTF_UNICODE | KEYEVENTF_KEYUP
        );
        assert_eq!(inputs[3].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);
    }
}

#[cfg(windows)]
#[test]
fn win32_desktop_host_creates_hidden_tray_and_keyboard_hook_and_shuts_down_cleanly() {
    use flowasr_core::domain::{HostEvent, TriggerHotkey, TriggerKey};
    use flowasr_core::traits::DesktopHost;
    use flowasr_win32::Win32DesktopHost;
    use windows_sys::Win32::UI::WindowsAndMessaging::IsWindowVisible;

    let (host, event_rx, tray) =
        Win32DesktopHost::start(TriggerHotkey::right_alt()).expect("start Win32DesktopHost");

    // Tray owner window must remain hidden (zero taskbar window while idle).
    let visible = unsafe { IsWindowVisible(tray.hwnd()) };
    assert_eq!(visible, 0, "System Tray owner window must not be visible on taskbar");

    // Exercise Trigger Hotkey update, session toggle, and tooltip update cleanly.
    host.register_trigger_hotkey(TriggerHotkey::single(TriggerKey::CapsLock))
        .expect("re-register trigger hotkey");
    host.set_session_active(true);
    host.update_capsule(CapsuleState::Listening { audio_level: 0.4 });
    host.set_session_active(false);
    host.update_capsule(CapsuleState::Hidden);

    // Request immediate clean shutdown and pump the message loop until WM_DESTROY finishes.
    host.request_tray_shutdown();
    tray.run_message_loop();

    let mut saw_quit = false;
    while let Ok(ev) = event_rx.try_recv() {
        if ev == HostEvent::TrayQuitRequested {
            saw_quit = true;
        }
    }
    assert!(saw_quit, "tray shutdown must emit TrayQuitRequested");

    // Dropping host unhooks WH_KEYBOARD_LL and joins the dedicated hook thread cleanly.
    drop(host);
}

#[cfg(windows)]
#[test]
fn win32_wasapi_default_capture_streams_or_errors_cleanly_without_hanging() {
    use flowasr_core::traits::{AudioFrameEvent, HostError};
    use flowasr_win32::audio::win32_wasapi::start_wasapi_capture;

    match start_wasapi_capture() {
        Ok(handle) => {
            // Capture should deliver 16 kHz mono PCM frames promptly (or DeviceError if unplugged)
            // and stop cleanly when dropped.
            match handle.recv_timeout(Duration::from_secs(2)) {
                Ok(AudioFrameEvent::Pcm16k(samples)) => {
                    assert!(!samples.is_empty(), "WASAPI PCM frame must be non-empty");
                    assert!(
                        samples.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
                        "WASAPI samples must be finite normalized f32 in [-1.0, 1.0]"
                    );
                }
                Ok(AudioFrameEvent::DeviceError(_)) | Ok(AudioFrameEvent::Ended) => {}
                Err(err) => panic!("WASAPI capture timed out or disconnected unexpectedly: {err}"),
            }
            handle.stop();
            drop(handle);
        }
        Err(HostError::AudioCapture(msg)) => {
            // Headless hosts without a default microphone must fail fast and cleanly.
            assert!(!msg.is_empty());
        }
        Err(other) => panic!("unexpected WASAPI error variant: {other:?}"),
    }
}

#[cfg(windows)]
#[test]
fn win32_safety_guard_hooks_install_and_immediately_abort_paced_backspaces_and_text() {
    use flowasr_core::domain::TriggerHotkey;
    use flowasr_core::traits::DesktopHost;
    use flowasr_win32::injector::win32_input::to_win32_inputs;
    use flowasr_win32::safety_guard::SafetyGuardHooks;
    use flowasr_win32::Win32DesktopHost;
    use std::sync::{mpsc, Arc};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::KEYEVENTF_KEYUP;

    // Verify Shift+Enter Win32 INPUT sequence encodes Shift down -> Return down -> Return up -> Shift up
    // with FLOWASR_INJECT_MAGIC on every event.
    let shift_enter_batches = plan_text_batches("A\nB", true);
    let se_inputs = to_win32_inputs(&shift_enter_batches[1]);
    assert_eq!(se_inputs.len(), 4);
    unsafe {
        assert_eq!(se_inputs[0].Anonymous.ki.wVk, VK_SHIFT_CODE);
        assert_eq!(se_inputs[0].Anonymous.ki.dwFlags, 0);
        assert_eq!(se_inputs[0].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);

        assert_eq!(se_inputs[1].Anonymous.ki.wVk, VK_RETURN_CODE);
        assert_eq!(se_inputs[1].Anonymous.ki.dwFlags, 0);
        assert_eq!(se_inputs[1].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);

        assert_eq!(se_inputs[2].Anonymous.ki.wVk, VK_RETURN_CODE);
        assert_eq!(se_inputs[2].Anonymous.ki.dwFlags, KEYEVENTF_KEYUP);
        assert_eq!(se_inputs[2].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);

        assert_eq!(se_inputs[3].Anonymous.ki.wVk, VK_SHIFT_CODE);
        assert_eq!(se_inputs[3].Anonymous.ki.dwFlags, KEYEVENTF_KEYUP);
        assert_eq!(se_inputs[3].Anonymous.ki.dwExtraInfo, FLOWASR_INJECT_MAGIC);
    }

    // Standalone SafetyGuardHooks installs real WH_MOUSE_LL + SetWinEventHook(EVENT_SYSTEM_FOREGROUND).
    let (tx, _rx) = mpsc::channel();
    let standalone_state = Arc::new(SafetyGuardState::new());
    let hooks = SafetyGuardHooks::spawn(Arc::clone(&standalone_state), tx)
        .expect("spawn Win32 SafetyGuardHooks");
    drop(hooks);

    // Win32DesktopHost arms Safety Guard and immediately aborts paced Backspaces and text when tripped
    // (sending zero SendInput keystrokes to the user's desktop).
    let (host, _event_rx, tray) =
        Win32DesktopHost::start(TriggerHotkey::right_alt()).expect("start Win32DesktopHost");
    host.set_session_active(true);
    host.set_safety_guard_active(true)
        .expect("arm safety guard");
    assert!(host.safety_guard_state().is_active());
    assert!(!host.safety_guard_state().is_cancelled());

    // Simulate Safety Guard trip (mouse interaction) and confirm zero Backspaces / chars are emitted.
    assert!(host
        .safety_guard_state()
        .evaluate_mouse_event(WM_LBUTTONDOWN_MSG, 0)
        .is_some());
    let bs_res = host.send_backspaces_paced(5, Duration::from_millis(5));
    assert!(matches!(
        bs_res,
        Err(HostError::AbortedBySafetyGuard { completed: 0 })
    ));

    let text_res = host.inject_text_paced("abc", Duration::from_millis(5), false);
    assert!(matches!(
        text_res,
        Err(HostError::AbortedBySafetyGuard { completed: 0 })
    ));

    // Re-arming for a fresh session resets cancel latch cleanly.
    host.set_safety_guard_active(true)
        .expect("re-arm safety guard");
    assert!(!host.safety_guard_state().is_cancelled());
    host.set_safety_guard_active(false)
        .expect("disarm safety guard");
    assert!(!host.safety_guard_state().is_active());

    host.request_tray_shutdown();
    tray.run_message_loop();
    drop(host);
}

#[test]
fn c5_settings_hotkey_capture_swallows_held_key_autorepeat_and_keeps_trigger_held_clean() {
    use flowasr_core::domain::{HookDecision, TriggerHotkey, TriggerKey};
    use flowasr_win32::hotkey::{HookInputProcessor, HookProcessResult};

    let initial = TriggerHotkey::right_alt();
    let new_hotkey = TriggerHotkey::single(TriggerKey::F8);
    let mut proc = HookInputProcessor::from_hotkey(&initial);

    // 1. Settings starts capturing (capture_hwnd = 0x1234) and user presses & holds F8.
    let cap = proc.process_key(
        TriggerKey::F8.vk_code(),
        true,
        0,
        0x1234,
        initial.encode_atomic(),
        false,
        false,
        100,
    );
    assert_eq!(
        cap,
        HookProcessResult::CapturedForSettings {
            capture_hwnd: 0x1234,
            vk: TriggerKey::F8.vk_code(),
        }
    );

    // 2. Settings clears capture_hwnd and hot-reloads trigger hotkey to F8 while user is STILL holding F8.
    //    OS fires auto-repeat WM_KEYDOWN events -> MUST be swallowed before policy.evaluate!
    for ts in [600u64, 650, 700] {
        let rep = proc.process_key(
            TriggerKey::F8.vk_code(),
            true,
            0,
            0,
            new_hotkey.encode_atomic(),
            false,
            false,
            ts,
        );
        assert_eq!(
            rep,
            HookProcessResult::Suppress,
            "held-key auto-repeat during capture must be suppressed without starting a session"
        );
    }

    // 3. User finally releases F8 -> matching WM_KEYUP is swallowed cleanly.
    let up = proc.process_key(
        TriggerKey::F8.vk_code(),
        false,
        0,
        0,
        new_hotkey.encode_atomic(),
        false,
        false,
        750,
    );
    assert_eq!(up, HookProcessResult::Suppress);

    // 4. Next real press of F8 MUST report is_repeat: false (trigger_held was NOT left stuck true!).
    let next_down = proc.process_key(
        TriggerKey::F8.vk_code(),
        true,
        0,
        0,
        new_hotkey.encode_atomic(),
        false,
        false,
        1000,
    );
    assert_eq!(
        next_down,
        HookProcessResult::Policy(HookDecision {
            suppress_os_key: true,
            event: Some(HostEvent::TriggerHotkeyDown {
                is_repeat: false,
                timestamp_ms: 1000,
            }),
        })
    );
}

#[test]
fn c9_hook_input_processor_enforces_modifier_combo_hotkeys_atomically() {
    use flowasr_core::domain::{HookDecision, TriggerHotkey, TriggerKey};
    use flowasr_win32::hotkey::{HookInputProcessor, HookProcessResult};
    use std::str::FromStr;

    let combo = TriggerHotkey::from_str("Left Ctrl+F8").expect("parse combo");
    let encoded = combo.encode_atomic();
    let mut proc = HookInputProcessor::new(encoded);

    // Bare F8 passes through without suppression.
    assert_eq!(
        proc.process_key(TriggerKey::F8.vk_code(), true, 0, 0, encoded, false, false, 10),
        HookProcessResult::Policy(HookDecision {
            suppress_os_key: false,
            event: None,
        })
    );
    assert_eq!(
        proc.process_key(TriggerKey::F8.vk_code(), false, 0, 0, encoded, false, false, 20),
        HookProcessResult::Policy(HookDecision {
            suppress_os_key: false,
            event: None,
        })
    );

    // Holding Left Ctrl + pressing F8 suppresses F8 and emits TriggerHotkeyDown.
    assert_eq!(
        proc.process_key(
            TriggerKey::LeftCtrl.vk_code(),
            true,
            0,
            0,
            encoded,
            false,
            false,
            100
        ),
        HookProcessResult::Policy(HookDecision {
            suppress_os_key: false,
            event: None,
        })
    );
    assert_eq!(
        proc.process_key(TriggerKey::F8.vk_code(), true, 0, 0, encoded, false, false, 110),
        HookProcessResult::Policy(HookDecision {
            suppress_os_key: true,
            event: Some(HostEvent::TriggerHotkeyDown {
                is_repeat: false,
                timestamp_ms: 110,
            }),
        })
    );
}

#[test]
fn c6_tray_notification_queue_preserves_back_to_back_notifications_in_fifo_order() {
    use flowasr_win32::tray::TrayNotificationQueue;

    let mut queue = TrayNotificationQueue::new();
    queue.push("FlowASR", "Missing Stage-1 Zipformer");
    queue.push("FlowASR", "Missing Stage-2 Qwen3-ASR-0.6B");
    queue.push("FlowASR", "Missing Stage-3 Qwen3-1.7B");

    assert_eq!(queue.len(), 3);
    assert_eq!(
        queue.pop_front(),
        Some(("FlowASR".to_string(), "Missing Stage-1 Zipformer".to_string()))
    );
    assert_eq!(
        queue.pop_front(),
        Some(("FlowASR".to_string(), "Missing Stage-2 Qwen3-ASR-0.6B".to_string()))
    );
    assert_eq!(
        queue.pop_front(),
        Some(("FlowASR".to_string(), "Missing Stage-3 Qwen3-1.7B".to_string()))
    );
    assert!(queue.is_empty());
}

#[test]
fn c11_wasapi_endpoint_filter_ignores_playback_devices_and_matches_active_capture_id() {
    use flowasr_win32::audio::should_reopen_for_device_event;

    let active_mic = "{0.0.1.00000000}.{11111111-2222-3333-4444-555555555555}";
    let speakers = "{0.0.0.00000000}.{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}";
    let other_mic = "{0.0.1.00000000}.{99999999-8888-7777-6666-555555555555}";

    assert!(should_reopen_for_device_event(Some(active_mic), Some(active_mic)));
    assert!(should_reopen_for_device_event(
        Some(active_mic),
        Some(&active_mic.to_ascii_uppercase())
    ));
    assert!(
        !should_reopen_for_device_event(Some(active_mic), Some(speakers)),
        "playback endpoint changes must NOT churn the microphone"
    );
    assert!(
        !should_reopen_for_device_event(Some(active_mic), Some(other_mic)),
        "unrelated secondary capture device changes must NOT churn the active microphone"
    );
    assert!(!should_reopen_for_device_event(Some(active_mic), None));

    // Fallback when active capture ID is unknown: only capture prefix `{0.0.1.*` triggers reopen.
    assert!(should_reopen_for_device_event(None, Some(active_mic)));
    assert!(!should_reopen_for_device_event(None, Some(speakers)));
}

#[cfg(windows)]
#[test]
fn c3_win32_high_res_pacer_sleeps_10x6ms_well_under_120ms() {
    use std::time::Instant;

    // 11 batches -> 10 inter-batch 6 ms sleeps = 60 ms nominal.
    // Without CREATE_WAITABLE_TIMER_HIGH_RESOLUTION / timeBeginPeriod(1), Windows 11's default
    // 15.625 ms tick stretches 10 x 6 ms to ~156 ms (> 120 ms)!
    let batches = plan_text_batches("0123456789A", false);
    assert_eq!(batches.len(), 11);

    let cancel = AtomicBool::new(false);
    let mut sent = 0usize;
    let t0 = Instant::now();
    let count = PacedInjector::dispatch_batches(
        &batches,
        Duration::from_millis(6),
        &cancel,
        |_| {
            sent += 1;
            Ok(())
        },
    )
    .expect("11 paced batches succeed");
    let elapsed = t0.elapsed();

    assert_eq!(count, 11);
    assert_eq!(sent, 11);
    println!("C3 high-res pacing 10 x 6 ms elapsed: {:.1} ms", elapsed.as_secs_f64() * 1000.0);
    assert!(
        elapsed >= Duration::from_millis(45),
        "pacer must actually sleep between batches, got {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(120),
        "Windows high-res pacing for 10 x 6 ms must finish well under 120 ms (avoiding 15.6 ms tick quantization), got {elapsed:?}"
    );
}

#[cfg(windows)]
#[test]
fn c7_and_c12_win32_desktop_host_cancel_flag_and_autostart_error_revert() {
    use flowasr_core::domain::TriggerHotkey;
    use flowasr_core::traits::DesktopHost;
    use flowasr_win32::autostart::win32_autostart::AutoStartRegistry;
    use flowasr_win32::Win32DesktopHost;

    // An overlong (>255 chars) single registry key component makes RegCreateKeyExW return an error
    // deterministically without touching any real Windows Run entry.
    let invalid_subkey = format!("Software\\{}", "x".repeat(300));
    let failing_reg = AutoStartRegistry::with_subkey_and_value(invalid_subkey, "FlowASR_Fail");

    let (host, _event_rx, tray) =
        Win32DesktopHost::start_with_autostart(TriggerHotkey::right_alt(), failing_reg)
            .expect("start Win32DesktopHost");

    // C7: Lock-free session_cancelled flag trips immediately and clears on session start.
    host.set_session_active(true);
    assert!(!host.is_session_cancelled());
    host.hook_shared_state()
        .session_cancelled
        .store(true, Ordering::Release);
    assert!(host.is_session_cancelled());
    host.set_session_active(true);
    assert!(!host.is_session_cancelled());

    // C12: Failed registry write reverts auto-start sync across tray and open Settings window.
    host.show_settings_window(&TriggerHotkey::right_alt(), false);
    assert!(
        host.set_auto_start(true).is_err(),
        "invalid registry subkey must fail set_auto_start"
    );
    assert!(
        !host.is_tray_auto_start_checked(),
        "tray auto-start state must stay reverted to false on registry write failure"
    );

    host.request_tray_shutdown();
    tray.run_message_loop();
    drop(host);
}
