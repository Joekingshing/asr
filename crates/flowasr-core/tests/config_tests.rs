use flowasr_core::config::AppConfig;
use flowasr_core::domain::{MemoryMode, TriggerHotkey, TriggerKey, TriggerMode};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn unique_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flowasr_config_test_{}_{}_{}",
        label,
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn load_or_create_generates_commented_default_config_when_absent() {
    let dir = unique_temp_dir("defaults");
    let config_path = dir.join("nested").join("config.toml");

    let cfg = AppConfig::load_or_create(&config_path).expect("load_or_create should succeed");

    assert_eq!(cfg.trigger_hotkey, TriggerHotkey::single(TriggerKey::RightAlt));
    assert_eq!(cfg.trigger_mode, TriggerMode::Toggle);
    assert_eq!(cfg.typing_pace_ms, 6);
    assert!(!cfg.shift_enter_newlines);
    assert_eq!(cfg.pause_silence_ms, 800);
    assert_eq!(cfg.long_silence_auto_stop_secs, None);
    assert_eq!(cfg.memory_mode, MemoryMode::TieredIdleUnload);
    assert_eq!(cfg.gpu_idle_unload_secs, 300);
    assert!(!cfg.personal_vocabulary.is_empty());
    assert!(cfg.personal_vocabulary.terms().contains(&"FlowASR".to_string()));
    assert!(cfg.personal_vocabulary.terms().contains(&"Rust".to_string()));

    let written = fs::read_to_string(&config_path).expect("config.toml must exist on disk");
    assert!(written.contains("# "), "generated config.toml must be commented");
    assert!(written.contains("trigger_hotkey"));
    assert!(written.contains("personal_vocabulary"));
    assert!(written.contains("shift_enter_newlines"));

    // Reloading the generated file must match the returned defaults identically.
    let reloaded = AppConfig::load_or_create(&config_path).expect("reloading generated file");
    assert_eq!(reloaded, cfg);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn load_or_create_applies_partial_overrides_and_keeps_defaults() {
    let dir = unique_temp_dir("overrides");
    let config_path = dir.join("config.toml");

    let custom = r#"
trigger_hotkey = "CapsLock"
trigger_mode = "push-to-talk"
typing_pace_ms = 8
shift_enter_newlines = true
personal_vocabulary = ["FlowASR", "Vulkan", "Radeon"]
"#;
    fs::write(&config_path, custom).expect("write custom config");

    let cfg = AppConfig::load_or_create(&config_path).expect("load custom config");
    assert_eq!(cfg.trigger_hotkey, TriggerHotkey::single(TriggerKey::CapsLock));
    assert_eq!(cfg.trigger_mode, TriggerMode::PushToTalk);
    assert_eq!(cfg.typing_pace_ms, 8);
    assert!(cfg.shift_enter_newlines);
    assert_eq!(
        cfg.personal_vocabulary.terms(),
        &["FlowASR", "Vulkan", "Radeon"]
    );
    // Unspecified fields retain defaults
    assert_eq!(cfg.pause_silence_ms, 800);
    assert_eq!(cfg.gpu_idle_unload_secs, 300);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn load_or_create_rejects_unknown_trigger_hotkey() {
    let dir = unique_temp_dir("invalid_hotkey");
    let config_path = dir.join("config.toml");
    fs::write(&config_path, "trigger_hotkey = \"NotARealKey\"\n").expect("write invalid config");

    let err = AppConfig::load_or_create(&config_path).expect_err("invalid hotkey should fail");
    let msg = err.to_string();
    assert!(
        msg.contains("NotARealKey") || msg.to_lowercase().contains("trigger"),
        "error message should describe the invalid Trigger Hotkey: {msg}"
    );

    let _ = fs::remove_dir_all(&dir);
}
