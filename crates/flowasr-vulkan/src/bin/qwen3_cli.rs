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
           --bench-8-cases        Run the reference 8-case Chinese-English dictation suite\n\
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
        "GPU: {} (vendor=0x{:04x}, device=0x{:04x}, Vulkan {}.{}.{}, subgroup={}, queue_family={} dedicated={})",
        dev.name,
        dev.vendor_id,
        dev.device_id,
        dev.api_version.0,
        dev.api_version.1,
        dev.api_version.2,
        dev.subgroup_size,
        dev.queue_family_index,
        dev.dedicated_compute_queue,
    );
    println!(
        "Model: {} ({} layers, d={}, ffn={}, H={}/{}, hd={}, tied_lm_head={}) | VRAM={:.1} MiB | Load={:.1} ms",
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
    );

    if let Some(chat) = chat_text {
        let prompt = format_qwen3_chat_no_think("You are a helpful assistant.", &chat);
        match engine.generate_text(&prompt, config.max_new_tokens) {
            Ok((text, _, t)) => {
                println!("Output: {}", text.trim());
                println!(
                    "Metrics: prompt={} tok, gen={} tok | prefill={:.1} ms | decode={:.1} ms ({:.1} tok/s) | total={:.1} ms",
                    t.prompt_tokens,
                    t.generated_tokens,
                    t.prefill_ms,
                    t.decode_ms,
                    t.decode_tok_per_sec,
                    t.total_ms,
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
                println!("Raw:    {raw}");
                println!("Output: {}", out.text);
                println!(
                    "Metrics: prompt={} tok, gen={} tok | prefill={:.1} ms | decode={:.1} ms ({:.1} tok/s) | total={:.1} ms",
                    out.timings.prompt_tokens,
                    out.timings.generated_tokens,
                    out.timings.prefill_ms,
                    out.timings.decode_ms,
                    out.timings.decode_tok_per_sec,
                    out.timings.total_ms,
                );
            }
            Err(e) => {
                eprintln!("Revision error: {e}");
                process::exit(1);
            }
        }
    }

    if bench_8 {
        println!("\n=== 8-Case Chinese-English Dictation Suite ===");
        let mut sum_prefill = 0.0;
        let mut sum_decode_tps = 0.0;
        let mut sum_total = 0.0;
        for (name, raw) in BENCH_8_CASES {
            match engine.revise(raw, &vocab) {
                Ok(out) => {
                    let t = &out.timings;
                    sum_prefill += t.prefill_ms;
                    sum_decode_tps += t.decode_tok_per_sec;
                    sum_total += t.total_ms;
                    println!(
                        "[{name}] prefill={:.1} ms ({} tok) | decode={:.1} tok/s ({} tok, {:.1} ms) | wall={:.1} ms",
                        t.prefill_ms,
                        t.prompt_tokens,
                        t.decode_tok_per_sec,
                        t.generated_tokens,
                        t.decode_ms,
                        t.total_ms,
                    );
                    println!("  -> {}", out.text);
                }
                Err(e) => {
                    eprintln!("[{name}] ERROR: {e}");
                    process::exit(1);
                }
            }
        }
        let n = BENCH_8_CASES.len() as f64;
        println!(
            "\nMean across {} cases: prefill={:.1} ms | decode={:.1} tok/s | wall={:.1} ms",
            BENCH_8_CASES.len(),
            sum_prefill / n,
            sum_decode_tps / n,
            sum_total / n,
        );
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
