use flowasr_vulkan::tokenizer::{format_qwen3_chat_no_think, PersonalVocabulary};
use flowasr_vulkan::{EngineConfig, Qwen3Engine};

fn model_path_0_6b() -> String {
    std::env::var("FLOWASR_QWEN3_0_6B_GGUF").unwrap_or_else(|_| {
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\Qwen3-0.6B-Q4_K_M.gguf".into()
    })
}

fn model_path_1_7b() -> String {
    std::env::var("FLOWASR_QWEN3_1_7B_GGUF").unwrap_or_else(|_| {
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\Qwen3-1.7B-Q4_K_M.gguf".into()
    })
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU and local Qwen3-0.6B-Q4_K_M.gguf"]
fn radeon_780m_qwen3_0_6b_parity_and_vram_unload_lifecycle() {
    let mut engine = Qwen3Engine::load(model_path_0_6b(), EngineConfig::default())
        .expect("initialize Radeon 780M Vulkan 1.3 engine with Qwen3-0.6B");

    let dev = engine.device_info();
    println!(
        "0.6B GPU: {} (vendor=0x{:04x}, Vulkan {}.{}.{}, VRAM={:.1} MiB)",
        dev.name,
        dev.vendor_id,
        dev.api_version.0,
        dev.api_version.1,
        dev.api_version.2,
        engine.estimated_vram_bytes() as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(dev.vendor_id, 0x1002, "expected AMD Radeon GPU");
    assert!(dev.api_version >= (1, 3, 0), "expected Vulkan 1.3+");
    assert!(engine.is_loaded());
    let loaded_vram = engine.estimated_vram_bytes();
    assert!(
        loaded_vram > 350 * 1024 * 1024,
        "expected >350 MiB VRAM allocated for Qwen3-0.6B, got {loaded_vram}"
    );

    // Independent oracle from llama-completion.exe (-ngl 99 --temp 0 -no-cnv) on Qwen3-0.6B-Q4_K_M:
    let prompt = format_qwen3_chat_no_think("You are a helpful assistant.", "Count from 1 to 10.");
    let (text, ids, timings) = engine
        .generate_text(&prompt, 32)
        .expect("0.6B greedy generation");
    println!(
        "0.6B output={:?} | prefill={:.1}ms | decode={:.1} tok/s | wall={:.1}ms",
        text.trim(),
        timings.prefill_ms,
        timings.decode_tok_per_sec,
        timings.total_ms,
    );
    assert_eq!(
        text.trim(),
        "1, 2, 3, 4, 5, 6, 7, 8, 9, 10.",
        "Qwen3-0.6B greedy output must match llama.cpp Vulkan oracle verbatim"
    );

    // Verify clean VRAM release on unload and bit-identical reload
    engine.unload().expect("unload VRAM");
    assert!(!engine.is_loaded());
    assert_eq!(
        engine.estimated_vram_bytes(),
        0,
        "VRAM must drop to 0 bytes after unload"
    );

    engine.reload().expect("reload VRAM");
    assert!(engine.is_loaded());
    assert_eq!(engine.estimated_vram_bytes(), loaded_vram);

    let (text2, ids2, _) = engine
        .generate_text(&prompt, 32)
        .expect("0.6B greedy generation after reload");
    assert_eq!(ids2, ids, "greedy token IDs after reload must be bit-identical");
    assert_eq!(text2, text);
}

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU and local Qwen3-1.7B-Q4_K_M.gguf"]
fn radeon_780m_qwen3_1_7b_vram_lifecycle_and_8_case_oracle_parity() {
    let mut engine = Qwen3Engine::load(model_path_1_7b(), EngineConfig::default())
        .expect("initialize Radeon 780M Vulkan 1.3 engine with Qwen3-1.7B");

    let dev = engine.device_info();
    assert_eq!(dev.vendor_id, 0x1002, "expected AMD Radeon 780M GPU");
    assert!(dev.api_version >= (1, 3, 0), "expected Vulkan 1.3+");
    let vram_bytes = engine.estimated_vram_bytes();
    assert!(
        vram_bytes > 1024 * 1024 * 1024,
        "expected >1 GiB DEVICE_LOCAL VRAM for Qwen3-1.7B + KV cache, got {vram_bytes}"
    );
    assert!(
        engine.hyperparams().tied_lm_head,
        "Qwen3-1.7B-Q4_K_M uses tied Q6_K token_embd.weight as lm_head"
    );

    let vocab = PersonalVocabulary::default_flowasr();

    // Independent ground-truth greedy outputs captured from official llama-server.exe Vulkan
    // (run_srv_18101.ps1, temperature=0.0, --reasoning off) on Qwen3-1.7B-Q4_K_M.gguf:
    let reference_8_cases = [
        (
            "cross_clause_fix",
            "把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧",
            "把这个按钮改成绿色，点击弹出一个确认框。",
        ),
        (
            "inline_fix_filler",
            "嗯那个帮我把这个文档发给张三，不不不，发给李四，然后顺便抄送一下王五",
            "帮我把这个文档发给李四，然后顺便抄送一下王五",
        ),
        (
            "drop_item_fix",
            "我想买苹果，香蕉，还有橘子，哦不要香蕉了",
            "我想买苹果，橘子，不要香蕉了",
        ),
        (
            "zh_en_jargon",
            "呃我想用 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs 的时候不要吞文字",
            "我想用 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs 的时候不要吞文字",
        ),
        (
            "no_answering",
            "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点",
            "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点",
        ),
        (
            "inline_list",
            "我想要三个功能，第一支持单键快捷键，第二开机自启动开关，第三延迟在一秒以内",
            "我想要三个功能，第一支持单键快捷键，第二开机自启动开关，第三延迟在一秒以内。",
        ),
        (
            "full_cancel",
            "明天下午三点开个会讨论一下架构，算了全删掉不要了",
            "明天下午三点开个会讨论一下架构。",
        ),
        (
            "clean_preserve",
            "今天天气不错我们去散步吧",
            "今天天气不错，我们去散步吧。",
        ),
    ];

    for (name, raw, oracle_expected) in reference_8_cases {
        let out = engine
            .revise(raw, &vocab)
            .unwrap_or_else(|e| panic!("case {name} failed: {e}"));
        println!(
            "[{name}] prefill={:.1}ms | decode={:.1} tok/s | wall={:.1}ms | out={:?}",
            out.timings.prefill_ms,
            out.timings.decode_tok_per_sec,
            out.timings.total_ms,
            out.text,
        );
        // Exact bit-identical greedy parity with llama.cpp Vulkan oracle across all 8 cases:
        assert_eq!(
            out.text, oracle_expected,
            "case {name} diverged from llama-server.exe Vulkan oracle"
        );
        // Single-line safety invariant across all 8 cases:
        assert!(
            !out.text.contains('\n') && !out.text.contains('\r'),
            "case {name} violated single-line safety: {:?}",
            out.text
        );
    }

    // Explicit semantic checks on key Revision capabilities:
    // 1. Cross-clause Self-Correction & anti-answering already asserted via exact oracle equality above.
    // 2. [CLEAR] full-cancellation sentinel detection on GPU:
    let clear_out = engine
        .revise("明天上午开会，算了全删掉不要了", &vocab)
        .expect("clear sentinel test");
    println!(
        "[clear_sentinel] wall={:.1}ms | is_clear={} | out={:?}",
        clear_out.timings.total_ms, clear_out.is_clear, clear_out.text
    );
    assert!(
        clear_out.is_clear && clear_out.text == "[CLEAR]",
        "expected [CLEAR] sentinel, got {:?}",
        clear_out.text
    );

    // 3. Personal Vocabulary casing applied by Qwen3-1.7B on GPU:
    let vocab_out = engine
        .revise("帮我用 rust 写个 python 脚本", &vocab)
        .expect("vocab casing test");
    println!(
        "[vocab_casing] wall={:.1}ms | out={:?}",
        vocab_out.timings.total_ms, vocab_out.text
    );
    assert!(
        vocab_out.text.contains("Rust") && vocab_out.text.contains("Python"),
        "expected Rust & Python casing, got {:?}",
        vocab_out.text
    );

    // Verify clean VRAM release on unload
    engine.unload().expect("unload Qwen3-1.7B VRAM");
    assert!(!engine.is_loaded());
    assert_eq!(engine.estimated_vram_bytes(), 0);
}
