use std::path::PathBuf;

use flowasr_vulkan::tokenizer::{format_qwen3_chat_no_think, PersonalVocabulary};
use flowasr_vulkan::{EngineConfig, Qwen3Engine};

fn bench_root() -> PathBuf {
    std::env::var_os("FLOWASR_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("flowasr-bench"))
}

fn model_path_0_6b() -> PathBuf {
    std::env::var_os("FLOWASR_QWEN3_0_6B_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| bench_root().join("models").join("Qwen3-0.6B-Q4_K_M.gguf"))
}

fn model_path_1_7b() -> PathBuf {
    std::env::var_os("FLOWASR_QWEN3_1_7B_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| bench_root().join("models").join("Qwen3-1.7B-Q4_K_M.gguf"))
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

    let vocab = PersonalVocabulary::default();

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
            .revise(raw, &vocab, false)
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
        .revise("明天上午开会，算了全删掉不要了", &vocab, false)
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
        .revise("帮我用 rust 写个 python 脚本", &vocab, false)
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

#[test]
#[ignore = "requires host AMD Radeon 780M Vulkan 1.3 GPU and local Qwen3-1.7B-Q4_K_M.gguf"]
fn radeon_780m_qwen3_1_7b_wmma_pinned_kv_speculative_parity_and_381ms_gate() {
    let vocab = PersonalVocabulary::default();
    let mut engine = Qwen3Engine::load(model_path_1_7b(), EngineConfig::default())
        .expect("initialize Radeon 780M Vulkan 1.3 engine with Qwen3-1.7B");

    // 1. Assert RDNA 3 Wave32 VK_KHR_cooperative_matrix (WMMA) is active
    let dev = engine.device_info();
    assert_eq!(dev.vendor_id, 0x1002, "expected AMD Radeon 780M GPU");
    assert!(
        dev.supports_wave32_control,
        "expected Vulkan 1.3 Wave32 subgroup size control on Radeon 780M"
    );
    assert!(
        dev.cooperative_matrix_wmma,
        "expected RDNA 3 VK_KHR_cooperative_matrix 16x16x16 FP16->FP32 support on Radeon 780M"
    );
    assert!(
        engine.is_wmma_active(),
        "WMMA compute pipelines must be active on Radeon 780M"
    );

    // 2. Assert startup pinned KV prefix exists and repeat warm_system_prompt is a 0 ms no-op
    assert!(
        engine.is_prefix_pinned_for(&vocab, false),
        "system prompt + default Personal Vocabulary prefix must be pinned on load"
    );
    let pinned_len = engine.pinned_prefix_tokens();
    assert!(
        pinned_len > 250,
        "expected >250 static pinned prefix tokens, got {pinned_len}"
    );
    let warm_reuse = engine
        .warm_system_prompt(&vocab, false)
        .expect("idempotent warm_system_prompt");
    assert!(warm_reuse.reused, "expected 0 ms pinned prefix reuse");
    assert_eq!(warm_reuse.prefill_ms, 0.0);
    assert!(warm_reuse.wmma_active);

    let reference_8_cases = [
        (
            "cross_clause_fix",
            "把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧",
            "把这个按钮改成绿色，点击弹出一个确认框。",
            false,
        ),
        (
            "inline_fix_filler",
            "嗯那个帮我把这个文档发给张三，不不不，发给李四，然后顺便抄送一下王五",
            "帮我把这个文档发给李四，然后顺便抄送一下王五",
            false,
        ),
        (
            "drop_item_fix",
            "我想买苹果，香蕉，还有橘子，哦不要香蕉了",
            "我想买苹果，橘子，不要香蕉了",
            false,
        ),
        (
            "zh_en_jargon",
            "呃我想用 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs 的时候不要吞文字",
            "我想用 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs 的时候不要吞文字",
            true,
        ),
        (
            "no_answering",
            "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点",
            "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点",
            true,
        ),
        (
            "inline_list",
            "我想要三个功能，第一支持单键快捷键，第二开机自启动开关，第三延迟在一秒以内",
            "我想要三个功能，第一支持单键快捷键，第二开机自启动开关，第三延迟在一秒以内。",
            true,
        ),
        (
            "full_cancel",
            "明天下午三点开个会讨论一下架构，算了全删掉不要了",
            "明天下午三点开个会讨论一下架构。",
            false,
        ),
        (
            "clean_preserve",
            "今天天气不错我们去散步吧",
            "今天天气不错，我们去散步吧。",
            false,
        ),
    ];

    // 3. Verify 100% bit-identical speculative vs standard GPU decoding, 0 ms system prefill,
    //    copy-heavy speculative speedup, and <= 381 ms warm average wall latency across all 8 cases.
    let mut sum_spec_wall = 0.0;
    let mut sum_std_wall = 0.0;

    for (name, raw, oracle_expected, is_copy_heavy) in reference_8_cases {
        // Run speculative first so it does not benefit from GPU clock warm-up by standard decode
        let spec_out = engine
            .revise(raw, &vocab, false)
            .unwrap_or_else(|e| panic!("speculative case {name} failed: {e}"));
        let std_out = engine
            .revise_standard(raw, &vocab, false)
            .unwrap_or_else(|e| panic!("standard case {name} failed: {e}"));

        assert_eq!(
            spec_out.timings.system_prefill_ms, 0.0,
            "case {name} must pay 0 ms repeated system-prompt prefill"
        );
        assert_eq!(
            std_out.timings.system_prefill_ms, 0.0,
            "standard case {name} must also reuse pinned prefix at 0 ms"
        );
        assert_eq!(spec_out.timings.pinned_prefix_tokens, pinned_len);
        assert!(spec_out.timings.wmma_active);
        assert!(spec_out.timings.speculative.enabled);

        assert_eq!(
            spec_out.token_ids, std_out.token_ids,
            "case {name}: speculative greedy token IDs must be 100% bit-identical to standard GPU decode"
        );
        assert_eq!(
            spec_out.text, oracle_expected,
            "case {name}: output diverged from llama-server.exe Vulkan oracle"
        );

        let decode_speedup = std_out.timings.decode_ms / spec_out.timings.decode_ms.max(1e-6);
        let wall_speedup = std_out.timings.total_ms / spec_out.timings.total_ms.max(1e-6);
        println!(
            "[{name}] dyn_prefill={:.1}ms | spec_wall={:.1}ms ({:.1} tok/s, acc={}/{}) vs std_wall={:.1}ms ({:.1} tok/s) | dec_speedup={:.2}x wall_speedup={:.2}x",
            spec_out.timings.prefill_ms,
            spec_out.timings.total_ms,
            spec_out.timings.decode_tok_per_sec,
            spec_out.timings.speculative.accepted_tokens,
            spec_out.timings.speculative.drafted_tokens,
            std_out.timings.total_ms,
            std_out.timings.decode_tok_per_sec,
            decode_speedup,
            wall_speedup,
        );

        if is_copy_heavy {
            assert!(
                decode_speedup >= 2.0,
                "copy-heavy case {name} expected >= 2.0x speculative decode speedup, got {decode_speedup:.2}x"
            );
            assert!(
                spec_out.timings.total_ms < std_out.timings.total_ms,
                "copy-heavy case {name} speculative wall ({:.1} ms) must beat standard ({:.1} ms)",
                spec_out.timings.total_ms,
                std_out.timings.total_ms
            );
        }

        sum_spec_wall += spec_out.timings.total_ms;
        sum_std_wall += std_out.timings.total_ms;
    }

    let mean_spec_wall = sum_spec_wall / (reference_8_cases.len() as f64);
    let mean_std_wall = sum_std_wall / (reference_8_cases.len() as f64);
    println!(
        "8-case warm mean: speculative={mean_spec_wall:.1} ms (target <= 381.0 ms) vs standard={mean_std_wall:.1} ms ({:.2}x speedup)",
        mean_std_wall / mean_spec_wall.max(1e-6)
    );
    assert!(
        mean_spec_wall <= 381.0,
        "warm average Revision latency ({mean_spec_wall:.1} ms) exceeded 381.0 ms target"
    );

    // 4. Verify Personal Vocabulary change invalidates & re-pins KV prefix ONCE, then reuses at 0 ms
    let custom_vocab = PersonalVocabulary::new(["FlowASR", "Vulkan", "Radeon", "Rust"]);
    let changed_out = engine
        .revise("今天天气不错我们去散步吧", &custom_vocab, false)
        .expect("revise with changed Personal Vocabulary");
    assert!(
        changed_out.timings.system_prefill_ms > 0.0,
        "changing Personal Vocabulary must invalidate and recompute the pinned system prefix"
    );
    assert!(engine.is_prefix_pinned_for(&custom_vocab, false));
    assert!(!engine.is_prefix_pinned_for(&vocab, false));

    let repeat_custom = engine
        .revise("帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点", &custom_vocab, false)
        .expect("repeat revise with same changed Personal Vocabulary");
    assert_eq!(
        repeat_custom.timings.system_prefill_ms, 0.0,
        "subsequent Revision with unchanged custom Personal Vocabulary must pay 0 ms system prefill"
    );
    assert_eq!(
        repeat_custom.text,
        "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点"
    );

    // 5. Verify clean VRAM unload back to 0 B
    engine.unload().expect("unload Qwen3-1.7B VRAM");
    assert!(!engine.is_loaded());
    assert_eq!(engine.estimated_vram_bytes(), 0);
}
