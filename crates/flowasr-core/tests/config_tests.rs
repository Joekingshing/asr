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

#[test]
fn persist_trigger_hotkey_updates_key_while_preserving_comments_and_other_fields() {
    let dir = unique_temp_dir("persist_hotkey");
    let config_path = dir.join("config.toml");

    let original = r#"# User's custom header comment
# Keep this note intact!
trigger_hotkey = "Right Alt" # preferred default key
typing_pace_ms = 8
shift_enter_newlines = true
personal_vocabulary = ["FlowASR", "Rust", "Antigravity"]

[models]
# Custom model path comment
revision_model = "D:/models/Qwen3-1.7B-Q4_K_M.gguf"
"#;
    fs::write(&config_path, original).expect("write original config");

    AppConfig::persist_trigger_hotkey(&config_path, &TriggerHotkey::single(TriggerKey::CapsLock))
        .expect("persist_trigger_hotkey should succeed");

    let updated_raw = fs::read_to_string(&config_path).expect("read updated config");
    assert!(
        updated_raw.contains("# User's custom header comment"),
        "header comments must be preserved:\n{updated_raw}"
    );
    assert!(
        updated_raw.contains("# Keep this note intact!"),
        "comments must be preserved:\n{updated_raw}"
    );
    assert!(
        updated_raw.contains("# preferred default key"),
        "inline comment on trigger_hotkey line must be preserved:\n{updated_raw}"
    );
    assert!(
        updated_raw.contains("# Custom model path comment"),
        "table comments must be preserved:\n{updated_raw}"
    );
    assert!(
        updated_raw.contains("trigger_hotkey = \"CapsLock\""),
        "trigger_hotkey value must be updated:\n{updated_raw}"
    );

    let reloaded = AppConfig::load_or_create(&config_path).expect("reload updated config");
    assert_eq!(
        reloaded.trigger_hotkey,
        TriggerHotkey::single(TriggerKey::CapsLock)
    );
    assert_eq!(reloaded.typing_pace_ms, 8);
    assert!(reloaded.shift_enter_newlines);
    assert_eq!(
        reloaded.personal_vocabulary.terms(),
        &["FlowASR", "Rust", "Antigravity"]
    );
    assert_eq!(
        reloaded.models.revision_model,
        PathBuf::from("D:/models/Qwen3-1.7B-Q4_K_M.gguf")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn persist_trigger_hotkey_inserts_top_level_key_when_missing_or_creates_commented_file() {
    let dir = unique_temp_dir("persist_hotkey_insert");

    // Case 1: Existing partial file with only a [models] table and comments (no trigger_hotkey line).
    let partial_path = dir.join("partial.toml");
    let partial = r#"# Minimal user config
[models]
revision_model = "custom.gguf"
"#;
    fs::write(&partial_path, partial).expect("write partial config");

    AppConfig::persist_trigger_hotkey(&partial_path, &TriggerHotkey::single(TriggerKey::F8))
        .expect("persist into partial config");

    let reloaded_partial =
        AppConfig::load_or_create(&partial_path).expect("reload partial config");
    assert_eq!(
        reloaded_partial.trigger_hotkey,
        TriggerHotkey::single(TriggerKey::F8)
    );
    assert_eq!(
        reloaded_partial.models.revision_model,
        PathBuf::from("custom.gguf")
    );
    let partial_raw = fs::read_to_string(&partial_path).expect("read partial raw");
    assert!(partial_raw.contains("# Minimal user config"));

    // Case 2: Non-existent file creates commented default with the new hotkey.
    let absent_path = dir.join("nested").join("config.toml");
    AppConfig::persist_trigger_hotkey(&absent_path, &TriggerHotkey::single(TriggerKey::Pause))
        .expect("persist into absent file");

    let absent_raw = fs::read_to_string(&absent_path).expect("read newly created config");
    assert!(absent_raw.contains("# FlowASR Configuration"));
    let reloaded_absent = AppConfig::load_or_create(&absent_path).expect("reload absent config");
    assert_eq!(
        reloaded_absent.trigger_hotkey,
        TriggerHotkey::single(TriggerKey::Pause)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_supports_all_three_memory_modes_snake_and_kebab_aliases_and_documents_model_paths() {
    let dir = unique_temp_dir("memory_modes_aliases");

    let cases = [
        ("tiered-idle-unload", MemoryMode::TieredIdleUnload),
        ("idle_unload", MemoryMode::TieredIdleUnload),
        ("idle-unload", MemoryMode::TieredIdleUnload),
        ("always-resident", MemoryMode::AlwaysResident),
        ("always_resident", MemoryMode::AlwaysResident),
        ("full-unload", MemoryMode::FullUnload),
        ("full_unload", MemoryMode::FullUnload),
    ];

    for (idx, (raw_mode, expected_mode)) in cases.iter().enumerate() {
        let path = dir.join(format!("mode_{idx}.toml"));
        let body = format!(
            r#"
memory_mode = "{raw_mode}"
idle_unload_secs = 420

[models]
streaming_asr_dir = "custom/zipformer"
second_pass_asr_model = "custom/qwen3-asr.gguf"
revision_model = "custom/qwen3-1.7b.gguf"
"#
        );
        fs::write(&path, body).expect("write mode config");

        let cfg = AppConfig::load_or_create(&path)
            .unwrap_or_else(|e| panic!("failed to parse memory_mode='{raw_mode}': {e}"));
        assert_eq!(cfg.memory_mode, *expected_mode);
        assert_eq!(cfg.gpu_idle_unload_secs, 420);
        assert_eq!(
            cfg.models.streaming_zipformer_dir,
            PathBuf::from("custom/zipformer")
        );
        assert_eq!(
            cfg.models.second_pass_asr_model,
            PathBuf::from("custom/qwen3-asr.gguf")
        );
        assert_eq!(
            cfg.models.revision_model,
            PathBuf::from("custom/qwen3-1.7b.gguf")
        );
    }

    let default_toml = AppConfig::default_commented_toml();
    for required_doc in [
        "memory_mode",
        "idle_unload",
        "always_resident",
        "full_unload",
        "idle_unload_secs",
        "gpu_idle_unload_secs",
        "streaming_asr_dir",
        "streaming_zipformer_dir",
        "second_pass_asr_model",
        "revision_model",
    ] {
        assert!(
            default_toml.contains(required_doc),
            "default config.toml comments should clearly document '{required_doc}'"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
