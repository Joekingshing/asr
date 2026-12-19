use flowasr_app::pipeline::LocalPipelineBackend;
use flowasr_core::config::{AppConfig, ModelPathsConfig};
use flowasr_core::domain::{MemoryMode, SessionPhase, TriggerKey};
use flowasr_core::session::DictationController;
use flowasr_core::testing::FakeDesktopHost;
use flowasr_core::traits::InferenceBackend;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

fn unique_app_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flowasr_app_test_{}_{}_{}",
        label,
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn local_pipeline_backend_emits_clear_tray_notifications_and_never_crashes_when_models_missing() {
    let dir = unique_app_temp_dir("missing_all");
    let config_path = dir.join("config.toml");
    let config = AppConfig {
        models: ModelPathsConfig {
            streaming_zipformer_dir: dir.join("absent-zipformer"),
            second_pass_asr_model: dir.join("absent-asr.gguf"),
            second_pass_asr_1_7b_model: dir.join("absent-asr-1.7b.gguf"),
            revision_model: dir.join("absent-rev.gguf"),
        },
        ..AppConfig::default()
    };

    let backend = Arc::new(LocalPipelineBackend::from_config(
        &config,
        Some(&config_path),
    ));
    assert!(backend.second_pass_asr().is_none());
    assert!(backend.revision_engine().is_none());
    assert!(!backend.gpu_lifecycle().is_loaded());
    assert_eq!(backend.gpu_lifecycle().estimated_vram_bytes(), 0);
    assert!(!backend.is_streaming_asr_loaded());

    // GPU load/unload remain clean no-ops when GPU model files are missing.
    backend.gpu_lifecycle().load().expect("no-op load");
    assert!(!backend.gpu_lifecycle().is_loaded());

    let host = Arc::new(FakeDesktopHost::new());
    let mut controller = DictationController::with_config_path(
        config,
        config_path,
        host.clone(),
        backend.clone(),
    )
    .expect("controller must start cleanly even when models are missing");

    let notifications = host.notifications();
    assert!(
        notifications.len() >= 3,
        "expected startup tray notifications for missing Stage-1, Stage-2, and Stage-3 models, got: {notifications:?}"
    );
    assert!(
        notifications
            .iter()
            .any(|(_, b)| b.contains("Streaming Zipformer") && b.contains("config.toml")),
        "missing Zipformer notification must point to config.toml: {notifications:?}"
    );
    assert!(
        notifications
            .iter()
            .any(|(_, b)| b.contains("Qwen3-ASR-0.6B") && b.contains("config.toml") && b.contains("Live Stream")),
        "missing Stage-2 ASR notification must explain Live Stream degradation and config.toml: {notifications:?}"
    );
    assert!(
        notifications
            .iter()
            .any(|(_, b)| b.contains("Qwen3-1.7B") && b.contains("config.toml") && b.contains("Live Stream")),
        "missing Stage-3 Revision notification must explain Live Stream degradation and config.toml: {notifications:?}"
    );

    // Pressing Trigger Hotkey while Zipformer is absent returns an error gracefully without wedging state,
    // and marks `take_last_error_notified` so `main.rs` won't overwrite the actionable notification (C6).
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    assert!(controller.drain_events(&host).is_err());
    assert_eq!(controller.phase(), SessionPhase::Idle);
    assert!(
        controller.take_last_error_notified(),
        "start_session failure must mark its actionable tray notification as already delivered"
    );
    assert!(!controller.take_last_error_notified());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn local_pipeline_backend_resolves_relative_model_paths_from_config_directory() {
    let dir = unique_app_temp_dir("relative_paths");
    let models_dir = dir.join("models");
    fs::create_dir_all(&models_dir).expect("create models subdir");
    let dummy_rev = models_dir.join("Qwen3-1.7B-Q4_K_M.gguf");
    fs::write(&dummy_rev, b"not-a-valid-gguf-but-present").expect("write dummy file");

    let config_path = dir.join("config.toml");
    let config = AppConfig {
        memory_mode: MemoryMode::FullUnload,
        models: ModelPathsConfig {
            streaming_zipformer_dir: PathBuf::from("models/missing-zipformer"),
            second_pass_asr_model: PathBuf::from("models/missing-asr.gguf"),
            second_pass_asr_1_7b_model: PathBuf::from("models/missing-asr-1.7b.gguf"),
            revision_model: PathBuf::from("models/Qwen3-1.7B-Q4_K_M.gguf"),
        },
        ..AppConfig::default()
    };

    let backend = LocalPipelineBackend::from_config(&config, Some(&config_path));
    assert_eq!(backend.resolved_paths().revision_model, dummy_rev);
    assert!(
        backend.revision_engine().is_some(),
        "present revision_model file should wire RevisionEngine"
    );
    assert!(
        backend.second_pass_asr().is_none(),
        "missing second_pass_asr_model file should degrade gracefully to None"
    );
    assert!(
        !backend.gpu_lifecycle().is_loaded(),
        "GPU should start unloaded until needed"
    );

    let _ = fs::remove_dir_all(&dir);
}
