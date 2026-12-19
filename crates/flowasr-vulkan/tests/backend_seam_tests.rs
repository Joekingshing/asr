use flowasr_core::domain::PersonalVocabulary;
use flowasr_core::traits::{GpuLifecycle, InferenceError, RevisionEngine, SecondPassAsr};
use flowasr_vulkan::{VulkanGpuBackend, VulkanGpuConfig};
use std::path::PathBuf;

fn assert_gpu_backend_traits<T: GpuLifecycle + SecondPassAsr + RevisionEngine + Send + Sync>() {}

#[test]
fn vulkan_gpu_backend_conforms_to_core_traits_and_reports_unloaded_cleanly() {
    assert_gpu_backend_traits::<VulkanGpuBackend>();

    let backend = VulkanGpuBackend::new(VulkanGpuConfig {
        second_pass_asr_model: None,
        revision_model: None,
        initial_vocab: PersonalVocabulary::default(),
        ..VulkanGpuConfig::default()
    });

    assert!(!backend.has_second_pass_asr());
    assert!(!backend.has_revision_engine());
    assert!(!backend.is_loaded());
    assert_eq!(backend.estimated_vram_bytes(), 0);

    // No configured GPU models -> load/unload succeed as clean no-ops with 0 B VRAM.
    backend.load().expect("empty load is a no-op");
    assert!(!backend.is_loaded());
    assert_eq!(backend.estimated_vram_bytes(), 0);
    backend.unload().expect("empty unload is a no-op");

    let vocab = PersonalVocabulary::default();
    assert!(matches!(
        backend.transcribe_segment(&[0.0; 160], &vocab, None),
        Err(InferenceError::ModelNotLoaded(_))
    ));
    assert!(matches!(
        backend.warm_system_prompt(&vocab, false),
        Err(InferenceError::ModelNotLoaded(_))
    ));
    assert!(matches!(
        backend.revise("测试", &vocab, false),
        Err(InferenceError::ModelNotLoaded(_))
    ));
}

#[test]
fn vulkan_gpu_backend_reports_missing_model_file_without_panicking_or_leaking_state() {
    let backend = VulkanGpuBackend::new(VulkanGpuConfig {
        second_pass_asr_model: Some(PathBuf::from("/nonexistent/qwen3-asr-0.6b-q4_k.gguf")),
        revision_model: Some(PathBuf::from("/nonexistent/Qwen3-1.7B-Q4_K_M.gguf")),
        initial_vocab: PersonalVocabulary::default(),
        ..VulkanGpuConfig::default()
    });

    assert!(backend.has_second_pass_asr());
    assert!(backend.has_revision_engine());

    let err = backend
        .load()
        .expect_err("missing GGUF files must return an error");
    assert!(
        matches!(
            err,
            InferenceError::ModelMissing(_) | InferenceError::Execution(_)
        ),
        "expected ModelMissing (or Vulkan Execution on headless CI), got {err:?}"
    );
    assert!(!backend.is_loaded());
    assert_eq!(backend.estimated_vram_bytes(), 0);
}
