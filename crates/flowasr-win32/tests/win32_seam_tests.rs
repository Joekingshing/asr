use flowasr_core::domain::{
    CapsuleState, FLOWASR_INJECT_MAGIC, VK_BACK_CODE, VK_RETURN_CODE, VK_SHIFT_CODE,
};
use flowasr_core::traits::HostError;
use flowasr_win32::injector::{
    plan_backspace_batches, plan_text_batches, KeyEventKind, PacedInjector,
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
    assert!(matches!(res, Err(HostError::AbortedBySafetyGuard)));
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
