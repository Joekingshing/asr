use std::env;
use std::process;

use flowasr_vulkan::tokenizer::{format_qwen3_chat_no_think, PersonalVocabulary};
use flowasr_vulkan::{EngineConfig, Qwen3Engine};

const DEFAULT_MODEL_WIN: &str =
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\Qwen3-1.7B-Q4_K_M.gguf";

const BENCH_8_CASES: &[(&str, &str)] = &[
    (
        "cross_clause_fix",
        "把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧",
    ),
    (
        "inline_fix_filler",
        "嗯那个帮我把这个文档发给张三，不不不，发给李四，然后顺便抄送一下王五",
    ),
    (
        "drop_item_fix",
        "我想买苹果，香蕉，还有橘子，哦不要香蕉了",
    ),
    (
        "zh_en_jargon",
        "呃我想用 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs 的时候不要吞文字",
    ),
    (
        "no_answering",
        "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点",
    ),
    (
        "inline_list",
        "我想要三个功能，第一支持单键快捷键，第二开机自启动开关，第三延迟在一秒以内",
    ),
    (
        "full_cancel",
        "明天下午三点开个会讨论一下架构，算了全删掉不要了",
    ),
    ("clean_preserve", "今天天气不错我们去散步吧"),
];

fn print_usage() {
    eprintln!(
        "Usage: qwen3_cli [OPTIONS]\n\
         \n\
         Options:\n\
           --model <PATH>         Path to Qwen3 GGUF model (default: {DEFAULT_MODEL_WIN})\n\
           --raw <TEXT>           Run a single <raw> Revision prompt on GPU\n\
           --chat <USER_TEXT>     Run a direct thinking-disabled Qwen3 chat prompt\n\
           --vocab <CSV>          Comma-separated Personal Vocabulary override\n\
           --bench-8-cases        Run the reference 8-case suite (speculative vs standard parity & speedup)\n\
           --no-spec              Disable speculative copy-decoding for --raw / --bench-8-cases\n\
           --max-draft <N>        Max draft tokens per speculative verify batch (default: 15)\n\
           --max-tokens <N>       Max generated tokens (default: 128)\n\
           --ctx <N>              KV cache context length (default: 2048)"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model_path = DEFAULT_MODEL_WIN.to_string();
    let mut raw_text: Option<String> = None;
    let mut chat_text: Option<String> = None;
    let mut vocab = PersonalVocabulary::default_flowasr();
    let mut bench_8 = false;
    let mut config = EngineConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --model");
                    process::exit(2);
                }
                model_path = args[i].clone();
            }
            "--raw" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --raw");
                    process::exit(2);
                }
                raw_text = Some(args[i].clone());
            }
            "--chat" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --chat");
                    process::exit(2);
                }
                chat_text = Some(args[i].clone());
            }
            "--vocab" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --vocab");
                    process::exit(2);
                }
                let terms = args[i]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                vocab = PersonalVocabulary::new(terms);
            }
            "--bench-8-cases" => {
                bench_8 = true;
            }
            "--no-spec" => {
                config.speculative_decoding = false;
            }
            "--max-draft" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --max-draft");
                    process::exit(2);
                }
                config.speculative_config.max_draft_tokens =
                    args[i].parse().expect("valid integer for --max-draft");
            }
            "--max-tokens" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --max-tokens");
                    process::exit(2);
                }
                config.max_new_tokens = args[i].parse().expect("valid integer for --max-tokens");
            }
            "--ctx" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --ctx");
                    process::exit(2);
                }
                config.max_seq_len = args[i].parse().expect("valid integer for --ctx");
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    if raw_text.is_none() && chat_text.is_none() && !bench_8 {
        bench_8 = true;
    }
    config.initial_vocab = Some(vocab.clone());

    let mut engine = match Qwen3Engine::load(&model_path, config.clone()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Failed to initialize Qwen3Engine: {e}");
            process::exit(1);
        }
    };

    let dev = engine.device_info();
    let hp = engine.hyperparams();
    println!(
        "GPU: {} (vendor=0x{:04x}, device=0x{:04x}, Vulkan {}.{}.{}, subgroup={}, wave32_ctrl={}, wmma_16x16x16={}, queue_family={} dedicated={})",
        dev.name,
        dev.vendor_id,
        dev.device_id,
        dev.api_version.0,
        dev.api_version.1,
        dev.api_version.2,
        dev.subgroup_size,
        dev.supports_wave32_control,
        dev.cooperative_matrix_wmma,
        dev.queue_family_index,
        dev.dedicated_compute_queue,
    );
    println!(
        "Model: {} ({} layers, d={}, ffn={}, H={}/{}, hd={}, tied_lm_head={}) | VRAM={:.1} MiB | Load={:.1} ms | PinnedPrefix={} tok ({:.1} ms) | WMMA={}",
        model_path,
        hp.block_count,
        hp.embedding_length,
        hp.feed_forward_length,
        hp.head_count,
        hp.head_count_kv,
        hp.head_dim,
        hp.tied_lm_head,
        engine.estimated_vram_bytes() as f64 / (1024.0 * 1024.0),
        engine.load_ms(),
        engine.pinned_prefix_tokens(),
        engine.startup_warm_ms(),
        engine.is_wmma_active(),
    );

    if let Some(chat) = chat_text {
        let prompt = format_qwen3_chat_no_think("You are a helpful assistant.", &chat);
        match engine.generate_text(&prompt, config.max_new_tokens) {
            Ok((text, _, t)) => {
                println!("Output: {}", text.trim());
                println!(
                    "Metrics: prompt={} tok, gen={} tok | prefill={:.1} ms | decode={:.1} ms ({:.1} tok/s) | total={:.1} ms | wmma={}",
                    t.prompt_tokens,
                    t.generated_tokens,
                    t.prefill_ms,
                    t.decode_ms,
                    t.decode_tok_per_sec,
                    t.total_ms,
                    t.wmma_active,
                );
            }
            Err(e) => {
                eprintln!("Generation error: {e}");
                process::exit(1);
            }
        }
    }

    if let Some(raw) = raw_text {
        match engine.revise(&raw, &vocab) {
            Ok(out) => {
                let t = &out.timings;
                println!("Raw:    {raw}");
                println!("Output: {}", out.text);
                println!(
                    "Metrics: prompt={} tok (pinned={} + dyn={}), gen={} tok | sys_prefill={:.1} ms | dyn_prefill={:.1} ms | decode={:.1} ms ({:.1} tok/s) | total={:.1} ms | wmma={} | spec_acc={}/{} ({:.1}%)",
                    t.prompt_tokens,
                    t.pinned_prefix_tokens,
                    t.dynamic_prompt_tokens,
                    t.generated_tokens,
                    t.system_prefill_ms,
                    t.prefill_ms,
                    t.decode_ms,
                    t.decode_tok_per_sec,
                    t.total_ms,
                    t.wmma_active,
                    t.speculative.accepted_tokens,
                    t.speculative.drafted_tokens,
                    t.speculative.acceptance_rate * 100.0,
                );
            }
            Err(e) => {
                eprintln!("Revision error: {e}");
                process::exit(1);
            }
        }
    }

    if bench_8 {
        println!("\n=== 8-Case Chinese-English Dictation Suite (Pinned KV + WMMA + Speculative vs Standard) ===");
        let mut sum_prefill_spec = 0.0;
        let mut sum_decode_spec = 0.0;
        let mut sum_wall_spec = 0.0;
        let mut sum_wall_std = 0.0;
        let mut sum_decode_std = 0.0;
        let mut sum_tps_spec = 0.0;
        let mut sum_tps_std = 0.0;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut all_bit_identical = true;

        for (name, raw) in BENCH_8_CASES {
            let spec_out = if config.speculative_decoding {
                match engine.revise(raw, &vocab) {
                    Ok(out) => out,
                    Err(e) => {
                        eprintln!("[{name}] SPECULATIVE ERROR: {e}");
                        process::exit(1);
                    }
                }
            } else {
                match engine.revise_standard(raw, &vocab) {
                    Ok(out) => out,
                    Err(e) => {
                        eprintln!("[{name}] STANDARD ERROR: {e}");
                        process::exit(1);
                    }
                }
            };
            let std_out = if config.speculative_decoding {
                match engine.revise_standard(raw, &vocab) {
                    Ok(out) => out,
                    Err(e) => {
                        eprintln!("[{name}] STANDARD ERROR: {e}");
                        process::exit(1);
                    }
                }
            } else {
                spec_out.clone()
            };

            let identical = spec_out.token_ids == std_out.token_ids;
            if !identical {
                all_bit_identical = false;
            }

            let ts = &spec_out.timings;
            let tb = &std_out.timings;
            sum_prefill_spec += ts.prefill_ms;
            sum_decode_spec += ts.decode_ms;
            sum_wall_spec += ts.total_ms;
            sum_wall_std += tb.total_ms;
            sum_decode_std += tb.decode_ms;
            sum_tps_spec += ts.decode_tok_per_sec;
            sum_tps_std += tb.decode_tok_per_sec;
            total_drafted += ts.speculative.drafted_tokens;
            total_accepted += ts.speculative.accepted_tokens;

            let decode_speedup = if ts.decode_ms > 0.0 {
                tb.decode_ms / ts.decode_ms
            } else {
                1.0
            };
            let wall_speedup = if ts.total_ms > 0.0 {
                tb.total_ms / ts.total_ms
            } else {
                1.0
            };

            println!(
                "[{name}] sys={:.1}ms dyn_prefill={:.1}ms ({} tok) | spec={:.1}ms ({:.1} tok/s, acc={}/{} {:.0}%) vs std={:.1}ms ({:.1} tok/s) | wall={:.1}ms vs {:.1}ms ({:.2}x dec, {:.2}x wall) | exact={}",
                ts.system_prefill_ms,
                ts.prefill_ms,
                ts.dynamic_prompt_tokens,
                ts.decode_ms,
                ts.decode_tok_per_sec,
                ts.speculative.accepted_tokens,
                ts.speculative.drafted_tokens,
                ts.speculative.acceptance_rate * 100.0,
                tb.decode_ms,
                tb.decode_tok_per_sec,
                ts.total_ms,
                tb.total_ms,
                decode_speedup,
                wall_speedup,
                identical,
            );
            println!("  -> {}", spec_out.text);
            if !identical {
                println!("  !! STD TEXT: {}", std_out.text);
                println!("  !! SPEC IDS: {:?}", spec_out.token_ids);
                println!("  !! STD  IDS: {:?}", std_out.token_ids);
            }
        }

        let n = BENCH_8_CASES.len() as f64;
        let mean_wall_spec = sum_wall_spec / n;
        let mean_wall_std = sum_wall_std / n;
        let agg_acc_pct = if total_drafted > 0 {
            (total_accepted as f64 / total_drafted as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "\nMean across {} cases:\n  \
             Warm Speculative: dyn_prefill={:.1} ms | decode={:.1} ms ({:.1} tok/s) | wall={:.1} ms (target <= 381.0 ms)\n  \
             Warm Standard:    decode={:.1} ms ({:.1} tok/s) | wall={:.1} ms\n  \
             Speculative gain: {:.2}x wall ({:.2}x decode) | accepted={}/{} ({:.1}%) | bit_identical_all_8={}",
            BENCH_8_CASES.len(),
            sum_prefill_spec / n,
            sum_decode_spec / n,
            sum_tps_spec / n,
            mean_wall_spec,
            sum_decode_std / n,
            sum_tps_std / n,
            mean_wall_std,
            mean_wall_std / mean_wall_spec.max(1e-6),
            sum_decode_std / sum_decode_spec.max(1e-6),
            total_accepted,
            total_drafted,
            agg_acc_pct,
            all_bit_identical,
        );
        if !all_bit_identical {
            eprintln!("ERROR: speculative token sequences diverged from standard GPU decode!");
            process::exit(1);
        }
    }

    if let Err(e) = engine.unload() {
        eprintln!("Unload warning: {e}");
    }
    println!(
        "After unload: is_loaded={}, VRAM={} bytes",
        engine.is_loaded(),
        engine.estimated_vram_bytes()
    );
}
