use flowasr_core::config::AppConfig;
use flowasr_core::domain::{
    CapsuleState, HostEvent, Segment, SessionPhase, StreamingUpdate, TriggerHotkey, TriggerKey,
    TriggerMode, FLOWASR_INJECT_MAGIC, VK_ESCAPE_CODE,
};
use flowasr_core::session::DictationController;
use flowasr_core::testing::{FakeDesktopHost, FakeInferenceBackend, SimulatedKeystroke};
use flowasr_core::traits::DesktopHost;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn unique_session_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flowasr_session_test_{}_{}_{}",
        label,
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn toggle_mode_starts_and_stops_dictation_session_and_suppresses_trigger_hotkey() {
    let config = AppConfig {
        trigger_hotkey: TriggerHotkey::single(TriggerKey::RightAlt),
        trigger_mode: TriggerMode::Toggle,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());

    let mut controller =
        DictationController::new(config, host.clone(), backend.clone()).expect("init controller");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert_eq!(
        host.registered_trigger_hotkey(),
        Some(TriggerHotkey::single(TriggerKey::RightAlt))
    );

    // Pressing Right Alt suppresses OS key behavior on down, repeat, and up, and starts a session.
    let down = host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    assert!(down.suppress_os_key, "Right Alt down must be suppressed");
    controller.drain_events(&host).expect("handle start");
    assert_eq!(controller.phase(), SessionPhase::Listening);
    assert!(matches!(
        host.last_capsule_state(),
        Some(CapsuleState::Listening { .. })
    ));

    // OS key auto-repeat while holding Right Alt must stay suppressed and NOT stop Toggle mode.
    let repeat = host.press_physical_key(TriggerKey::RightAlt.vk_code(), 150);
    assert!(repeat.suppress_os_key);
    controller.drain_events(&host).expect("ignore repeat");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    // Releasing Right Alt must also be suppressed and keep Toggle session active.
    let up = host.release_physical_key(TriggerKey::RightAlt.vk_code(), 200);
    assert!(up.suppress_os_key, "Right Alt up must be suppressed");
    controller.drain_events(&host).expect("ignore key up in toggle");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    // Pressing Right Alt a second time stops the Dictation Session and hides the capsule.
    let second_down = host.press_physical_key(TriggerKey::RightAlt.vk_code(), 1000);
    assert!(second_down.suppress_os_key);
    let second_up = host.release_physical_key(TriggerKey::RightAlt.vk_code(), 1050);
    assert!(second_up.suppress_os_key);
    controller.drain_events(&host).expect("handle stop");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
}

#[test]
fn capslock_f8_and_pause_single_key_trigger_hotkeys_suppress_os_behavior() {
    for key in [TriggerKey::CapsLock, TriggerKey::F8, TriggerKey::Pause] {
        let config = AppConfig {
            trigger_hotkey: TriggerHotkey::single(key),
            trigger_mode: TriggerMode::Toggle,
            ..AppConfig::default()
        };
        let host = Arc::new(FakeDesktopHost::new());
        let backend = Arc::new(FakeInferenceBackend::new());
        let mut controller =
            DictationController::new(config, host.clone(), backend).expect("init controller");

        // Unrelated physical key ('A' = 0x41) is never suppressed.
        let unrelated = host.press_physical_key(0x41, 10);
        assert!(!unrelated.suppress_os_key);

        let down = host.press_physical_key(key.vk_code(), 20);
        let up = host.release_physical_key(key.vk_code(), 50);
        assert!(down.suppress_os_key, "{key} down must be suppressed");
        assert!(up.suppress_os_key, "{key} up must be suppressed");

        controller.drain_events(&host).expect("start session");
        assert_eq!(controller.phase(), SessionPhase::Listening);
    }
}

#[test]
fn esc_passes_through_when_idle_and_immediately_aborts_active_dictation_session() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // While idle, Esc is never suppressed.
    assert!(!host.press_physical_key(VK_ESCAPE_CODE, 10).suppress_os_key);
    assert!(!host.release_physical_key(VK_ESCAPE_CODE, 20).suppress_os_key);
    controller.drain_events(&host).expect("idle esc");
    assert_eq!(controller.phase(), SessionPhase::Idle);

    // Start Dictation Session.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 130);
    controller.drain_events(&host).expect("start session");
    assert_eq!(controller.phase(), SessionPhase::Listening);
    assert!(!host.is_audio_capture_stopped());

    // Press Esc while active: suppressed on down, immediately cancels session & stops audio.
    let esc_down = host.press_physical_key(VK_ESCAPE_CODE, 200);
    assert!(esc_down.suppress_os_key, "Esc down must be suppressed while active");
    controller.drain_events(&host).expect("cancel session");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(host.is_audio_capture_stopped());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
    assert!(
        controller.last_completed_session().is_none(),
        "cancelled session should not be recorded as a completed session"
    );

    // Matching Esc release after cancellation is still suppressed to avoid stray KEYUP.
    let esc_up = host.release_physical_key(VK_ESCAPE_CODE, 230);
    assert!(esc_up.suppress_os_key, "matching Esc up should also be suppressed");

    // Subsequent Esc while idle passes through normally again.
    assert!(!host.press_physical_key(VK_ESCAPE_CODE, 300).suppress_os_key);
    assert!(!host.release_physical_key(VK_ESCAPE_CODE, 330).suppress_os_key);
}

#[test]
fn tray_quit_cancels_active_session_and_marks_controller_for_exit() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.push_host_event(HostEvent::TrayQuitRequested);
    controller.drain_events(&host).expect("quit");

    assert!(controller.is_quit_requested());
    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(host.is_audio_capture_stopped());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));
}

#[test]
fn paced_live_stream_types_chinese_english_emoji_surrogates_with_zero_raw_enter() {
    let config = AppConfig {
        typing_pace_ms: 7,
        shift_enter_newlines: false,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas([
        "你好，",
        "FlowASR Rust\r\n",
        "🚀\n完成！",
    ]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // Start Dictation Session.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start");

    // Push 3 audio frames to drive all 3 scripted Live Stream deltas.
    host.push_audio_frame(vec![0.1; 160]);
    host.push_audio_frame(vec![0.2; 160]);
    host.push_audio_frame(vec![0.1; 160]);
    let frames = controller.pump_audio().expect("pump live stream");
    assert_eq!(frames, 3);

    let input = host.input_box_snapshot();
    // Single-line safety: \r\n and \n collapsed to spaces, zero raw Enter, zero dropped chars.
    assert_eq!(input.text(), "你好，FlowASR Rust 🚀 完成！");
    assert_eq!(input.raw_enter_count(), 0);
    assert_eq!(input.shift_enter_count(), 0);

    // Every character keystroke carried the configured 7 ms pace and FLOWASR_INJECT_MAGIC tag,
    // and the non-BMP rocket emoji was recorded as a 2-code-unit UTF-16 surrogate pair.
    let rocket = input.keystrokes().iter().find(|k| {
        matches!(
            k,
            SimulatedKeystroke::UnicodeChar {
                ch: '🚀',
                utf16_units: 2,
                pace,
                extra_info,
            } if *pace == Duration::from_millis(7) && *extra_info == FLOWASR_INJECT_MAGIC
        )
    });
    assert!(
        rocket.is_some(),
        "non-BMP emoji must be injected as a 2-unit UTF-16 surrogate pair with pacing and magic tag"
    );

    // Synthetic loopback events tagged with FLOWASR_INJECT_MAGIC never trigger the hotkey or Safety Guard.
    let loopback = host.simulate_key(
        TriggerKey::RightAlt.vk_code(),
        true,
        FLOWASR_INJECT_MAGIC,
        50,
    );
    assert!(!loopback.suppress_os_key);
    assert!(loopback.event.is_none());

    // InjectedBuffer matches the target input box character-for-character:
    // 21 extended graphemes (and 22 UTF-16 code units due to the non-BMP rocket surrogate pair).
    let active = controller.active_session().expect("session still active");
    assert_eq!(active.injected_buffer.as_str(), "你好，FlowASR Rust 🚀 完成！");
    assert_eq!(active.injected_buffer.grapheme_len(), 21);
    assert_eq!(active.injected_buffer.as_str().encode_utf16().count(), 22);
}

#[test]
fn shift_enter_newlines_option_emits_shift_enter_and_still_zero_raw_enter() {
    let config = AppConfig {
        typing_pace_ms: 6,
        shift_enter_newlines: true,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas([
        "第一行\r\n第二行\n第三行",
    ]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("pump");

    let input = host.input_box_snapshot();
    assert_eq!(input.text(), "第一行\n第二行\n第三行");
    assert_eq!(input.raw_enter_count(), 0);
    assert_eq!(input.shift_enter_count(), 2);
}

#[test]
fn push_to_talk_mode_starts_on_press_and_stops_on_release() {
    let config = AppConfig {
        trigger_mode: TriggerMode::PushToTalk,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    controller.drain_events(&host).expect("down");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 450);
    controller.drain_events(&host).expect("up");
    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(controller.last_completed_session().is_some());
}

#[test]
fn hybrid_mode_short_tap_latches_toggle_and_long_hold_stops_on_release() {
    let config = AppConfig {
        trigger_mode: TriggerMode::Hybrid,
        hybrid_hold_threshold_ms: 300,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init");

    // 1. Short tap (100 ms < 300 ms threshold) latches active until second tap.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 200);
    controller.drain_events(&host).expect("short tap");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 1000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 1050);
    controller.drain_events(&host).expect("second tap stops");
    assert_eq!(controller.phase(), SessionPhase::Idle);

    // 2. Long hold (400 ms >= 300 ms threshold) stops immediately on release.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 2000);
    controller.drain_events(&host).expect("hold start");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 2400);
    controller.drain_events(&host).expect("hold release stops");
    assert_eq!(controller.phase(), SessionPhase::Idle);
}

#[test]
fn safety_guard_abort_and_live_settings_updates_flow_through_desktop_host() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas(["abcdef"]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init");

    // Live Trigger Hotkey reconfiguration and Auto-Start toggle.
    host.push_host_event(HostEvent::SettingsTriggerHotkeyChanged(
        TriggerHotkey::single(TriggerKey::F8),
    ));
    host.push_host_event(HostEvent::SettingsAutoStartChanged(true));
    controller.drain_events(&host).expect("settings update");
    assert_eq!(
        host.registered_trigger_hotkey(),
        Some(TriggerHotkey::single(TriggerKey::F8))
    );
    assert!(host.get_auto_start().expect("auto start"));

    // Start using new F8 Trigger Hotkey; simulate Safety Guard aborting mid-injection.
    host.set_abort_injection_after_chars(Some(2));
    host.press_physical_key(TriggerKey::F8.vk_code(), 10);
    controller.drain_events(&host).expect("start with F8");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("pump aborted by safety guard");

    let session = controller.active_session().expect("session active");
    assert!(session.safety_guard_tripped);
    assert_eq!(host.input_box_snapshot().text(), "ab");
}

#[test]
fn streaming_bilingual_and_emoji_surrogates_inject_cleanly_through_inference_seam() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas([
        "你好，",
        "FlowASR ",
        "🚀",
        " 本地听写测试",
    ]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");

    for _ in 0..4 {
        host.push_audio_frame(vec![0.0; 160]);
    }
    controller.pump_audio().expect("pump bilingual stream");

    let input = host.input_box_snapshot();
    assert!(!input.text().is_empty());
    assert_eq!(input.raw_enter_count(), 0);
    assert!(
        input.text().chars().any(|c| c as u32 > 0xFFFF),
        "Live Stream should exercise non-BMP UTF-16 surrogate pairs: {}",
        input.text()
    );
    assert!(
        input.text().contains("FlowASR"),
        "Live Stream should include English text: {}",
        input.text()
    );
    assert!(
        input.text().chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
        "Live Stream should include Chinese text: {}",
        input.text()
    );
}

#[test]
fn continuous_streaming_splits_multiple_segments_tracks_live_amplitude_and_flushes_final_syllable() {
    let config = AppConfig {
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());

    let seg0_pcm = vec![0.25f32; 3200];
    let seg1_pcm = vec![0.35f32; 2400];

    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "你好".to_string(),
        completed_segment: None,
        audio_level: 0.72,
        ..StreamingUpdate::default()
    });
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "世界".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: seg0_pcm.clone(),
            live_stream_text: "你好世界".to_string(),
        }),
        audio_level: 0.01,
        ..StreamingUpdate::default()
    });
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "改成绿色".to_string(),
        completed_segment: None,
        audio_level: 0.55,
        ..StreamingUpdate::default()
    });
    // Final syllable "吧" is decoded when tail padding flushes the stream on session stop.
    backend.streaming_factory().set_flush_segment(Some(Segment {
        index: 1,
        audio_pcm_16k: seg1_pcm.clone(),
        live_stream_text: "改成绿色吧".to_string(),
    }));

    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // Start Dictation Session.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 40);
    controller.drain_events(&host).expect("start");
    assert_eq!(controller.live_audio_level(), 0.0);

    // First speech frame updates live mic amplitude and types first delta.
    host.push_audio_frame(vec![0.2; 1600]);
    controller.pump_audio().expect("frame 1");
    assert!((controller.live_audio_level() - 0.72).abs() < 1e-5);
    assert_eq!(host.input_box_snapshot().text(), "你好");
    assert_eq!(controller.completed_segments().len(), 0);

    // Pause frame completes Segment 0 with its 16 kHz PCM slice and live transcript.
    host.push_audio_frame(vec![0.0; 1600]);
    controller.pump_audio().expect("frame 2");
    assert!((controller.live_audio_level() - 0.01).abs() < 1e-5);
    assert_eq!(host.input_box_snapshot().text(), "你好世界");
    assert_eq!(controller.completed_segments().len(), 1);
    assert_eq!(controller.completed_segments()[0].index, 0);
    assert_eq!(controller.completed_segments()[0].audio_pcm_16k, seg0_pcm);
    assert_eq!(controller.completed_segments()[0].live_stream_text, "你好世界");
    assert_eq!(controller.active_session().unwrap().segments_completed, 1);

    // Second segment starts streaming.
    host.push_audio_frame(vec![0.3; 1600]);
    controller.pump_audio().expect("frame 3");
    assert!((controller.live_audio_level() - 0.55).abs() < 1e-5);
    assert_eq!(host.input_box_snapshot().text(), "你好世界改成绿色");

    // Stopping flushes Segment 1 and types only the untyped final syllable "吧".
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 2000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 2040);
    controller.drain_events(&host).expect("stop");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert_eq!(controller.live_audio_level(), 0.0);
    assert_eq!(host.input_box_snapshot().text(), "你好世界改成绿色吧");
    assert_eq!(
        host.input_box_snapshot().backspace_count(),
        0,
        "adjacent CJK segments must join without spurious ASCII spaces or unnecessary Backspaces"
    );

    let completed = controller.last_completed_session().expect("completed session");
    assert_eq!(completed.segments_completed, 2);
    assert_eq!(completed.injected_buffer.as_str(), "你好世界改成绿色吧");

    let segments = controller.last_completed_segments();
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].index, 0);
    assert_eq!(segments[1].index, 1);
    assert_eq!(segments[1].audio_pcm_16k, seg1_pcm);
    assert_eq!(segments[1].live_stream_text, "改成绿色吧");
}

#[test]
fn long_silence_auto_stop_is_disabled_by_default_and_stops_toggle_session_when_configured() {
    // Part A: Default Toggle config (long_silence_auto_stop_secs = None) never auto-stops on silence.
    let default_cfg = AppConfig::default();
    assert_eq!(default_cfg.long_silence_auto_stop_secs, None);
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller =
        DictationController::new(default_cfg, host.clone(), backend).expect("init default");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 40);
    controller.drain_events(&host).expect("start default");

    // Feed 60 seconds of silence (600 x 100 ms frames at 16 kHz).
    for _ in 0..600 {
        host.push_audio_frame(vec![0.0; 1600]);
    }
    controller.pump_audio().expect("pump 60s silence");
    assert_eq!(
        controller.phase(),
        SessionPhase::Listening,
        "Toggle mode must NOT auto-stop by default during long silence"
    );
    assert!(!controller.auto_stopped_by_long_silence());
    assert_eq!(controller.silence_elapsed(), Duration::from_secs(60));

    // Part B: Configured long_silence_auto_stop_secs = Some(2) auto-stops after 2s continuous silence.
    let auto_stop_cfg = AppConfig {
        trigger_mode: TriggerMode::Toggle,
        long_silence_auto_stop_secs: Some(2),
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host2 = Arc::new(FakeDesktopHost::new());
    let backend2 = Arc::new(FakeInferenceBackend::new());
    // Frame 0: speech (0.5s)
    backend2.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "第一句".to_string(),
        completed_segment: None,
        audio_level: 0.45,
        ..StreamingUpdate::default()
    });
    // Frames 1..=3: 1.5s of silence (< 2s threshold)
    for _ in 0..3 {
        backend2.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: String::new(),
            completed_segment: None,
            audio_level: 0.005,
            ..StreamingUpdate::default()
        });
    }
    // Frame 4: speech again (0.2s) -> resets silence clock!
    backend2.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "第二句".to_string(),
        completed_segment: None,
        audio_level: 0.30,
        ..StreamingUpdate::default()
    });
    // Remaining frames default to StreamingUpdate::default() (audio_level = 0.0).
    backend2.streaming_factory().set_flush_segment(Some(Segment {
        index: 0,
        audio_pcm_16k: vec![0.1; 1600],
        live_stream_text: "第一句第二句".to_string(),
    }));

    let mut controller2 =
        DictationController::new(auto_stop_cfg, host2.clone(), backend2).expect("init auto-stop");

    host2.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host2.release_physical_key(TriggerKey::RightAlt.vk_code(), 40);
    controller2.drain_events(&host2).expect("start auto-stop");

    // Speech (0.5s) + 1.5s silence -> still listening.
    host2.push_audio_frame(vec![0.2; 8000]);
    for _ in 0..3 {
        host2.push_audio_frame(vec![0.0; 8000]);
    }
    controller2.pump_audio().expect("pump 1.5s silence");
    assert_eq!(controller2.phase(), SessionPhase::Listening);
    assert_eq!(controller2.silence_elapsed(), Duration::from_millis(1500));

    // Speech (0.2s) resets silence elapsed to zero.
    host2.push_audio_frame(vec![0.2; 3200]);
    controller2.pump_audio().expect("pump speech reset");
    assert_eq!(controller2.silence_elapsed(), Duration::ZERO);

    // 2.0s of continuous silence triggers automatic stop and final flush.
    for _ in 0..4 {
        host2.push_audio_frame(vec![0.0; 8000]);
    }
    controller2.pump_audio().expect("pump 2s silence auto-stop");

    assert_eq!(controller2.phase(), SessionPhase::Idle);
    assert!(controller2.auto_stopped_by_long_silence());
    assert!(host2.is_audio_capture_stopped());
    assert_eq!(host2.last_capsule_state(), Some(CapsuleState::Hidden));
    assert!(controller2.last_completed_session().is_some());
    assert_eq!(controller2.last_completed_segments().len(), 1);
}

#[test]
fn microphone_disconnect_error_and_unexpected_stream_end_recover_cleanly_without_hanging_session() {
    let config = AppConfig {
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas(["测试"]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // Scenario A: No microphone available when Trigger Hotkey is pressed.
    host.set_start_audio_error(Some("no default capture endpoint".to_string()));
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    let err = controller.drain_events(&host);
    assert!(err.is_err(), "missing microphone should surface HostError::AudioCapture");
    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(controller.active_session().is_none());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));

    // Scenario B: Microphone connects, session starts, then mid-session DeviceError occurs.
    host.set_start_audio_error(None);
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 130);
    controller.drain_events(&host).expect("start after mic returns");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.push_audio_frame(vec![0.2; 1600]);
    host.push_audio_error("USB microphone unplugged");
    controller.pump_audio().expect("pump device error");

    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(controller.active_session().is_none());
    assert!(host.is_audio_capture_stopped());
    assert_eq!(controller.live_audio_level(), 0.0);
    assert_eq!(
        host.last_capsule_state(),
        Some(CapsuleState::Hidden),
        "DeviceError must hide the capsule cleanly (never leave a stuck error pill on screen)"
    );
    assert!(host
        .notifications()
        .iter()
        .any(|(_, body)| body.contains("USB microphone unplugged")));

    // Scenario C: Unexpected capture channel drop (AudioFrameEvent::Ended / Disconnected)
    // must NEVER hang a Dictation Session in Listening phase.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 300);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 330);
    controller.drain_events(&host).expect("start session 2");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.push_audio_frame(vec![0.2; 1600]);
    host.disconnect_audio_stream();
    controller.pump_audio().expect("pump unexpected disconnect");

    assert_eq!(
        controller.phase(),
        SessionPhase::Idle,
        "unexpected audio stream termination must exit Listening cleanly"
    );
    assert!(controller.active_session().is_none());
    assert!(host.is_audio_capture_stopped());
    assert_eq!(host.last_capsule_state(), Some(CapsuleState::Hidden));

    // A fresh Dictation Session can still start immediately after recovery.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 600);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 630);
    controller.drain_events(&host).expect("start session 3");
    assert_eq!(controller.phase(), SessionPhase::Listening);
}

#[test]
fn settings_hotkey_rebinding_persists_to_config_toml_and_hot_reloads_live_hook() {
    let dir = unique_session_temp_dir("hotkey_rebind");
    let config_path = dir.join("config.toml");
    let config = AppConfig::load_or_create(&config_path).expect("create initial commented config");
    assert_eq!(config.trigger_hotkey, TriggerHotkey::single(TriggerKey::RightAlt));

    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller = DictationController::with_config_path(
        config,
        config_path.clone(),
        host.clone(),
        backend,
    )
    .expect("init controller with config path");

    // Open Settings via System Tray click.
    host.push_host_event(HostEvent::TrayOpenSettingsRequested);
    controller.drain_events(&host).expect("open settings");
    assert!(host.is_settings_window_open());
    assert_eq!(
        host.settings_displayed_hotkey(),
        Some(TriggerHotkey::single(TriggerKey::RightAlt))
    );

    // Rebind Trigger Hotkey to CapsLock via Settings window.
    host.push_host_event(HostEvent::SettingsTriggerHotkeyChanged(
        TriggerHotkey::single(TriggerKey::CapsLock),
    ));
    controller.drain_events(&host).expect("rebind hotkey");

    // 1. Live hook & controller config immediately switched to CapsLock without restarting.
    assert_eq!(
        controller.config().trigger_hotkey,
        TriggerHotkey::single(TriggerKey::CapsLock)
    );
    assert_eq!(
        host.registered_trigger_hotkey(),
        Some(TriggerHotkey::single(TriggerKey::CapsLock))
    );
    assert_eq!(
        host.settings_displayed_hotkey(),
        Some(TriggerHotkey::single(TriggerKey::CapsLock))
    );

    // 2. Old hotkey (Right Alt) now passes through untouched; new hotkey (CapsLock) starts dictation.
    let old_key = host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    assert!(!old_key.suppress_os_key, "old Trigger Hotkey must no longer be suppressed");
    controller.drain_events(&host).expect("ignore old key");
    assert_eq!(controller.phase(), SessionPhase::Idle);

    let new_key_down = host.press_physical_key(TriggerKey::CapsLock.vk_code(), 200);
    assert!(new_key_down.suppress_os_key, "new Trigger Hotkey must be suppressed immediately");
    controller.drain_events(&host).expect("start with new hotkey");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    // 3. config.toml was persisted immediately while preserving default comments.
    let raw = fs::read_to_string(&config_path).expect("read persisted config.toml");
    assert!(raw.contains("# FlowASR Configuration"), "comments must be preserved");
    let reloaded = AppConfig::load_or_create(&config_path).expect("reload persisted config");
    assert_eq!(
        reloaded.trigger_hotkey,
        TriggerHotkey::single(TriggerKey::CapsLock)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn auto_start_toggle_stays_synchronized_across_settings_window_and_system_tray() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::new());
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // Initially disabled across host, tray menu, and settings window.
    assert!(!host.get_auto_start().expect("get auto_start"));
    assert!(!host.tray_auto_start_checked());

    // Open Settings window; reflects current disabled state.
    host.push_host_event(HostEvent::TrayOpenSettingsRequested);
    controller.drain_events(&host).expect("open settings");
    assert!(host.is_settings_window_open());
    assert!(!host.settings_auto_start_checked());

    // Toggle ON from Settings window -> host, tray menu, and settings all synchronize to ON.
    host.push_host_event(HostEvent::SettingsAutoStartChanged(true));
    controller.drain_events(&host).expect("settings enable auto-start");
    assert!(host.get_auto_start().expect("auto-start enabled"));
    assert!(host.tray_auto_start_checked());
    assert!(host.settings_auto_start_checked());

    // Toggle OFF from System Tray right-click menu -> host, tray menu, and open Settings all sync to OFF.
    host.push_host_event(HostEvent::TrayToggleAutoStartRequested);
    controller.drain_events(&host).expect("tray toggle auto-start off");
    assert!(!host.get_auto_start().expect("auto-start disabled"));
    assert!(!host.tray_auto_start_checked());
    assert!(!host.settings_auto_start_checked());

    // Close Settings window, toggle ON from Tray, then re-open Settings -> opens checked.
    host.close_settings_window();
    assert!(!host.is_settings_window_open());
    assert!(!controller.is_quit_requested());

    host.push_host_event(HostEvent::TrayToggleAutoStartRequested);
    controller.drain_events(&host).expect("tray toggle auto-start on");
    assert!(host.get_auto_start().expect("auto-start re-enabled"));
    assert!(host.tray_auto_start_checked());

    host.push_host_event(HostEvent::TrayOpenSettingsRequested);
    controller.drain_events(&host).expect("reopen settings");
    assert!(host.is_settings_window_open());
    assert!(host.settings_auto_start_checked());
}

#[test]
fn closing_settings_window_hides_to_tray_without_disrupting_active_dictation_session() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_live_stream_deltas(["hello ", "FlowASR"]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // Start a Dictation Session.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start session");
    assert_eq!(controller.phase(), SessionPhase::Listening);

    host.push_audio_frame(vec![0.2; 160]);
    controller.pump_audio().expect("pump first delta");

    // Open and then close the Settings window with X while dictation is active.
    host.push_host_event(HostEvent::TrayOpenSettingsRequested);
    controller.drain_events(&host).expect("open settings");
    assert!(host.is_settings_window_open());

    host.close_settings_window();
    assert!(!host.is_settings_window_open());
    assert!(!controller.is_quit_requested());
    assert_eq!(controller.phase(), SessionPhase::Listening);

    // Dictation continues uninterrupted after closing Settings.
    host.push_audio_frame(vec![0.3; 160]);
    controller.pump_audio().expect("pump second delta");
    assert_eq!(host.input_box_snapshot().text(), "hello FlowASR");
}

#[test]
fn capsule_transitions_across_session_start_live_amplitude_revision_completion_and_esc_cancel() {
    let config = AppConfig::default();
    let host = Arc::new(FakeDesktopHost::new());
    let backend = Arc::new(FakeInferenceBackend::with_streaming_updates(vec![
        StreamingUpdate {
            live_stream_delta: "hi".to_string(),
            completed_segment: None,
            audio_level: 0.25,
            ..StreamingUpdate::default()
        },
        StreamingUpdate {
            live_stream_delta: " there".to_string(),
            completed_segment: None,
            audio_level: 1.5, // out-of-range amplitude must clamp to 1.0
            ..StreamingUpdate::default()
        },
        StreamingUpdate {
            live_stream_delta: "".to_string(),
            completed_segment: None,
            audio_level: f32::NAN, // NaN amplitude must sanitize to 0.0
            ..StreamingUpdate::default()
        },
    ]));
    let mut controller =
        DictationController::new(config, host.clone(), backend).expect("init controller");

    // 1. Initial idle state: capsule hidden.
    assert_eq!(host.capsule_history(), vec![CapsuleState::Hidden]);

    // 2. Start Dictation Session -> Listening(0.0), live amplitude updates, then normal stop -> Revising -> Hidden.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start session 1");

    host.push_audio_frame(vec![0.1; 160]);
    host.push_audio_frame(vec![0.9; 160]);
    host.push_audio_frame(vec![0.0; 160]);
    controller.pump_audio().expect("pump live amplitude");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 500);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 520);
    controller.drain_events(&host).expect("stop session 1");

    assert_eq!(
        host.capsule_history(),
        vec![
            CapsuleState::Hidden,
            CapsuleState::Listening { audio_level: 0.0 },
            CapsuleState::Listening { audio_level: 0.25 },
            CapsuleState::Listening { audio_level: 1.0 },
            CapsuleState::Listening { audio_level: 0.0 },
            CapsuleState::Revising,
            CapsuleState::Hidden,
        ]
    );

    // 3. Start second Dictation Session, update amplitude, then cancel via Esc -> Hidden directly (no Revising).
    let before_cancel_len = host.capsule_history().len();
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 1000);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 1020);
    controller.drain_events(&host).expect("start session 2");

    host.push_audio_frame(vec![0.5; 160]);
    controller.pump_audio().expect("pump session 2");

    host.press_physical_key(VK_ESCAPE_CODE, 1100);
    host.release_physical_key(VK_ESCAPE_CODE, 1120);
    controller.drain_events(&host).expect("esc cancel session 2");

    let session2_transitions = &host.capsule_history()[before_cancel_len..];
    assert_eq!(
        session2_transitions,
        &[
            CapsuleState::Listening { audio_level: 0.0 },
            CapsuleState::Listening { audio_level: 0.25 },
            CapsuleState::Hidden,
        ]
    );
}
