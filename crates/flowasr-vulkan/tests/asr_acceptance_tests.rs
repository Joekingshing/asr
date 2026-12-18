use flowasr_vulkan::tokenizer::PersonalVocabulary;
use flowasr_vulkan::{AsrConfig, EngineConfig, Qwen3AsrEngine, Qwen3Engine};

fn asr_model_path() -> String {
    std::env::var("FLOWASR_QWEN3_ASR_GGUF").unwrap_or_else(|_| {
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\qwen3-asr-0.6b-q4_k.gguf".into()
    })
}

fn llm_1_7b_model_path() -> String {
    std::env::var("FLOWASR_QWEN3_1_7B_GGUF").unwrap_or_else(|_| {
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\Qwen3-1.7B-Q4_K_M.gguf".into()
    })
}

fn wav_zh() -> String {
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09\test_wavs\zh.wav".into()
}

fn wav_en() -> String {
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09\test_wavs\en.wav".into()
}

fn wav_test_fix() -> String {
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\test_fix.wav".into()
}

fn wav_test_tech() -> String {
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\test_tech.wav".into()
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU, Qwen3-1.7B-Q4_K_M.gguf, and qwen3-asr-0.6b-q4_k.gguf"]
fn radeon_780m_qwen3_asr_coresident_with_1_7b_vram_lifecycle() {
    // 1. Load Stage-3 Revision Qwen3-1.7B first into Heap 0 DEVICE_LOCAL VRAM
    let mut llm = Qwen3Engine::load(llm_1_7b_model_path(), EngineConfig::default())
        .expect("load Qwen3-1.7B on Radeon 780M");
    let dev = llm.device_info().clone();
    assert_eq!(dev.vendor_id, 0x1002, "expected AMD Radeon GPU");
    assert!(dev.api_version >= (1, 3, 0), "expected Vulkan 1.3+");
    assert!(
        dev.cooperative_matrix_supported,
        "expected VK_KHR_cooperative_matrix on Radeon 780M"
    );

    let llm_vram = llm.estimated_vram_bytes();
    assert!(
        llm_vram > 1024 * 1024 * 1024,
        "expected >1 GiB VRAM for Qwen3-1.7B, got {llm_vram}"
    );

    // 2. Load Stage-2 Second-Pass Qwen3-ASR-0.6B co-resident on the same VulkanContext
    let mut asr = Qwen3AsrEngine::load_with_context(
        llm.context().clone(),
        asr_model_path(),
        AsrConfig::default(),
    )
    .expect("load Qwen3-ASR-0.6B co-resident with Qwen3-1.7B in Heap 0");

    let asr_vram = asr.model_vram_bytes();
    let combined_vram = asr.estimated_vram_bytes();
    println!(
        "Co-resident Heap 0 VRAM: 1.7B={:.1} MiB + ASR-0.6B={:.1} MiB = {:.1} MiB / {:.1} MiB ({:.1}%)",
        llm_vram as f64 / (1024.0 * 1024.0),
        asr_vram as f64 / (1024.0 * 1024.0),
        combined_vram as f64 / (1024.0 * 1024.0),
        dev.device_local_heap_bytes as f64 / (1024.0 * 1024.0),
        (combined_vram as f64 / dev.device_local_heap_bytes as f64) * 100.0,
    );

    assert!(asr_vram > 500 * 1024 * 1024, "expected >500 MiB for Qwen3-ASR-0.6B");
    assert_eq!(
        combined_vram,
        llm_vram + asr_vram,
        "shared context must account for exact combined VRAM"
    );
    assert!(
        combined_vram < dev.device_local_heap_bytes,
        "combined co-resident VRAM ({combined_vram}) must fit inside Heap 0 ({})",
        dev.device_local_heap_bytes
    );

    // 3. Execute BOTH ASR and Revision while co-resident in Heap 0
    let vocab = PersonalVocabulary::default_flowasr();
    let asr_out = asr
        .transcribe_wav(wav_test_tech(), &vocab, None)
        .expect("transcribe test_tech.wav while co-resident with Qwen3-1.7B");
    println!(
        "Co-resident ASR test_tech: total={:.1}ms | text={:?}",
        asr_out.timings.total_ms, asr_out.text
    );
    assert!(asr_out.text.contains("Rust"));
    assert!(asr_out.text.contains("Typeless"));
    assert!(asr_out.text.contains("ASR"));

    let rev_out = llm
        .revise("把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧", &vocab)
        .expect("run Revision while co-resident with Qwen3-ASR-0.6B");
    assert_eq!(rev_out.text, "把这个按钮改成绿色，点击弹出一个确认框。");

    // 4. Cleanly unload ASR first, then 1.7B -> VRAM drops all the way to 0 B!
    asr.unload().expect("unload Qwen3-ASR-0.6B");
    assert!(!asr.is_loaded());
    assert_eq!(asr.model_vram_bytes(), 0);
    assert_eq!(
        asr.estimated_vram_bytes(),
        llm_vram,
        "unloading ASR must release exact ASR VRAM while keeping 1.7B intact"
    );

    llm.unload().expect("unload Qwen3-1.7B");
    assert!(!llm.is_loaded());
    assert_eq!(
        llm.estimated_vram_bytes(),
        0,
        "unloading both models must release Heap 0 VRAM back to 0 B"
    );

    // 5. Reload Qwen3-ASR-0.6B and verify bit-identical greedy output
    asr.reload().expect("reload Qwen3-ASR-0.6B");
    assert!(asr.is_loaded());
    assert_eq!(asr.model_vram_bytes(), asr_vram);
    let asr_out2 = asr
        .transcribe_wav(wav_test_tech(), &vocab, None)
        .expect("transcribe after reload");
    assert_eq!(
        asr_out2.token_ids, asr_out.token_ids,
        "reloaded ASR must produce bit-identical greedy tokens"
    );
    asr.unload().expect("final ASR unload");
    assert_eq!(asr.estimated_vram_bytes(), 0);
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU, qwen3-asr-0.6b-q4_k.gguf, and 4 benchmark WAVs"]
fn radeon_780m_qwen3_asr_4_reference_wavs_accuracy_vocab_and_sub_300ms() {
    let mut asr = Qwen3AsrEngine::load(asr_model_path(), AsrConfig::default())
        .expect("load Qwen3-ASR-0.6B on Radeon 780M");
    let vocab = PersonalVocabulary::default_flowasr();

    // Warm-up GPU pipeline & shader caches on first clip before measuring warm Segment latency.
    let _ = asr
        .transcribe_wav(wav_zh(), &vocab, None)
        .expect("warmup transcription");

    // 1. Verify Personal Vocabulary hotword prompting on test_tech.wav:
    let no_vocab_out = asr
        .transcribe_wav(wav_test_tech(), &PersonalVocabulary::new(Vec::new()), None)
        .expect("test_tech without Personal Vocabulary");
    let with_vocab_out = asr
        .transcribe_wav(wav_test_tech(), &vocab, None)
        .expect("test_tech with Personal Vocabulary");
    println!(
        "[vocab A/B] without={:?}\n            with   ={:?} ({:.1}ms)",
        no_vocab_out.text, with_vocab_out.text, with_vocab_out.timings.total_ms
    );
    assert!(
        with_vocab_out.text.contains("Rust")
            && with_vocab_out.text.contains("Typeless")
            && with_vocab_out.text.contains("ASR"),
        "Personal Vocabulary must achieve 100% accuracy on Rust/Typeless/ASR, got {:?}",
        with_vocab_out.text
    );
    assert!(
        with_vocab_out.text.contains('，') && with_vocab_out.text.contains('。'),
        "test_tech must preserve proper punctuation, got {:?}",
        with_vocab_out.text
    );
    assert!(
        with_vocab_out.timings.total_ms < 300.0,
        "test_tech GPU latency {:.1}ms exceeded <300ms budget",
        with_vocab_out.timings.total_ms
    );

    // 2. Verify all 4 reference benchmark WAV clips (zh, en, test_fix, test_tech) < 300 ms:
    let zh = asr
        .transcribe_wav(wav_zh(), &vocab, None)
        .expect("transcribe zh.wav");
    println!(
        "[zh.wav       ] total={:.1}ms (mel={:.1}, enc={:.1}, pre={:.1}, dec={:.1}, {:.1} tok/s) | lang={} | {:?}",
        zh.timings.total_ms,
        zh.timings.mel_ms,
        zh.timings.audio_encoder_ms,
        zh.timings.prefill_ms,
        zh.timings.decode_ms,
        zh.timings.decode_tok_per_sec,
        zh.language,
        zh.text,
    );
    assert_eq!(zh.language, "Chinese");
    assert!(
        (zh.text.contains("開放時間") || zh.text.contains("开放时间"))
            && zh.text.contains('9')
            && zh.text.contains('5')
            && (zh.text.contains('。') || zh.text.contains('：')),
        "unexpected zh.wav transcript: {:?}",
        zh.text
    );
    assert!(
        zh.timings.total_ms < 300.0,
        "zh.wav GPU latency {:.1}ms exceeded <300ms budget",
        zh.timings.total_ms
    );

    let en = asr
        .transcribe_wav(wav_en(), &vocab, None)
        .expect("transcribe en.wav");
    println!(
        "[en.wav       ] total={:.1}ms (mel={:.1}, enc={:.1}, pre={:.1}, dec={:.1}, {:.1} tok/s) | lang={} | {:?}",
        en.timings.total_ms,
        en.timings.mel_ms,
        en.timings.audio_encoder_ms,
        en.timings.prefill_ms,
        en.timings.decode_ms,
        en.timings.decode_tok_per_sec,
        en.language,
        en.text,
    );
    assert_eq!(en.language, "English");
    let en_lower = en.text.to_ascii_lowercase();
    assert!(
        en_lower.contains("tribal chief")
            && en_lower.contains("fifty pieces of gold")
            && en.text.ends_with('.'),
        "unexpected en.wav transcript: {:?}",
        en.text
    );
    assert!(
        en.timings.total_ms < 300.0,
        "en.wav GPU latency {:.1}ms exceeded <300ms budget",
        en.timings.total_ms
    );

    let fix = asr
        .transcribe_wav(wav_test_fix(), &vocab, None)
        .expect("transcribe test_fix.wav");
    println!(
        "[test_fix.wav ] total={:.1}ms (mel={:.1}, enc={:.1}, pre={:.1}, dec={:.1}, {:.1} tok/s) | lang={} | {:?}",
        fix.timings.total_ms,
        fix.timings.mel_ms,
        fix.timings.audio_encoder_ms,
        fix.timings.prefill_ms,
        fix.timings.decode_ms,
        fix.timings.decode_tok_per_sec,
        fix.language,
        fix.text,
    );
    assert_eq!(fix.language, "Chinese");
    assert!(
        fix.text.contains("把这个按钮改成蓝色")
            && fix.text.contains("确认框")
            && fix.text.contains("不对")
            && fix.text.contains("改成绿色吧")
            && (fix.text.contains('。') || fix.text.contains('，')),
        "unexpected test_fix.wav transcript: {:?}",
        fix.text
    );
    assert!(
        fix.timings.total_ms < 300.0,
        "test_fix.wav GPU latency {:.1}ms exceeded <300ms budget",
        fix.timings.total_ms
    );

    asr.unload().expect("clean unload after benchmark");
    assert_eq!(asr.estimated_vram_bytes(), 0);
}
