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
    let res = PacedInjector::dispatch_batches_with_progress(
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
    assert!(matches!(res, Err((2, HostError::AbortedBySafetyGuard))));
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
    assert!(matches!(bs_res, Err(HostError::AbortedBySafetyGuard)));
    assert_eq!(host.last_aborted_operation_progress(), Some(0));

    let text_res = host.inject_text_paced("abc", Duration::from_millis(5), false);
    assert!(matches!(text_res, Err(HostError::AbortedBySafetyGuard)));
    assert_eq!(host.last_aborted_operation_progress(), Some(0));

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
