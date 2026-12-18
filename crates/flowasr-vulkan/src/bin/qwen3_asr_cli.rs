use std::path::PathBuf;
use std::process::ExitCode;

use flowasr_vulkan::tokenizer::PersonalVocabulary;
use flowasr_vulkan::{AsrConfig, EngineConfig, Qwen3AsrEngine, Qwen3Engine};

const DEFAULT_ASR_MODEL: &str =
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\qwen3-asr-0.6b-q4_k.gguf";
const DEFAULT_LLM_MODEL: &str =
    r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\models\Qwen3-1.7B-Q4_K_M.gguf";

const BENCH_WAVS: [(&str, &str); 4] = [
    (
        "zh.wav",
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09\test_wavs\zh.wav",
    ),
    (
        "en.wav",
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09\test_wavs\en.wav",
    ),
    (
        "test_fix.wav",
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\test_fix.wav",
    ),
    (
        "test_tech.wav",
        r"C:\Users\joe\AppData\Local\Temp\flowasr-bench\asr-test\test_tech.wav",
    ),
];

fn print_usage() {
    eprintln!(
        "Usage: qwen3_asr_cli [OPTIONS]\n\
         \n\
         Options:\n\
           --model <path>           Path to Qwen3-ASR-0.6B GGUF (default: {DEFAULT_ASR_MODEL})\n\
           --wav <path>             Transcribe a single 16 kHz mono WAV clip\n\
           --bench-4-wavs           Run warmup + benchmark all 4 reference WAV clips\n\
           --check-coresident <p>   Also load Qwen3-1.7B GGUF co-resident in Heap 0 and test unload\n\
           --vocab <csv>            Comma-separated Personal Vocabulary terms (default: FlowASR set)\n\
           --no-vocab               Run with empty Personal Vocabulary\n\
           --lang <name>            Optional forced language (e.g. Chinese, English)\n\
           --draft-hint <text>      Optional Stage-1 draft hint\n\
           --max-tokens <n>         Max generated tokens (default: 256)\n\
           --max-seq <n>            KV cache capacity (default: 1024)\n"
    );
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    let mut model_path = PathBuf::from(DEFAULT_ASR_MODEL);
    let mut wav_path: Option<PathBuf> = None;
    let mut bench_4_wavs = false;
    let mut coresident_llm: Option<PathBuf> = None;
    let mut vocab = PersonalVocabulary::default_flowasr();
    let mut force_language: Option<String> = None;
    let mut draft_hint: Option<String> = None;
    let mut max_new_tokens = 256usize;
    let mut max_seq_len = 1024usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = PathBuf::from(args.get(i).ok_or("--model requires a path")?);
            }
            "--wav" => {
                i += 1;
                wav_path = Some(PathBuf::from(args.get(i).ok_or("--wav requires a path")?));
            }
            "--bench-4-wavs" => bench_4_wavs = true,
            "--check-coresident" => {
                i += 1;
                let p = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or(DEFAULT_LLM_MODEL);
                coresident_llm = Some(PathBuf::from(p));
            }
            "--vocab" => {
                i += 1;
                let csv = args.get(i).ok_or("--vocab requires comma-separated terms")?;
                let terms = csv
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                vocab = PersonalVocabulary::new(terms);
            }
            "--no-vocab" => {
                vocab = PersonalVocabulary::new(Vec::new());
            }
            "--lang" => {
                i += 1;
                force_language = Some(args.get(i).ok_or("--lang requires a value")?.clone());
            }
            "--draft-hint" => {
                i += 1;
                draft_hint = Some(args.get(i).ok_or("--draft-hint requires text")?.clone());
            }
            "--max-tokens" => {
                i += 1;
                max_new_tokens = args
                    .get(i)
                    .ok_or("--max-tokens requires a number")?
                    .parse()?;
            }
            "--max-seq" => {
                i += 1;
                max_seq_len = args.get(i).ok_or("--max-seq requires a number")?.parse()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
        i += 1;
    }

    let asr_cfg = AsrConfig {
        max_seq_len,
        max_new_tokens,
        force_language,
    };

    if let Some(llm_path) = coresident_llm {
        println!("Loading Qwen3-1.7B ({}) ...", llm_path.display());
        let mut llm = Qwen3Engine::load(&llm_path, EngineConfig::default())?;
        let llm_vram = llm.estimated_vram_bytes();
        let dev = llm.device_info();
        println!(
            "GPU: {} | Vulkan {}.{}.{} | coopmat={} | Heap0={:.2} GiB",
            dev.name,
            dev.api_version.0,
            dev.api_version.1,
            dev.api_version.2,
            dev.cooperative_matrix_supported,
            dev.device_local_heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        println!(
            "  Qwen3-1.7B VRAM: {:.1} MiB (load {:.1} ms)",
            llm_vram as f64 / (1024.0 * 1024.0),
            llm.load_ms()
        );

        let shared_ctx = llm.context().clone();
        println!(
            "Loading Qwen3-ASR-0.6B co-resident ({}) ...",
            model_path.display()
        );
        let mut asr = Qwen3AsrEngine::load_with_context(shared_ctx, &model_path, asr_cfg)?;
        let asr_vram = asr.model_vram_bytes();
        let combined_vram = asr.estimated_vram_bytes();
        println!(
            "  Qwen3-ASR-0.6B VRAM: {:.1} MiB (load {:.1} ms)",
            asr_vram as f64 / (1024.0 * 1024.0),
            asr.load_ms()
        );
        println!(
            "  Combined Co-Resident VRAM: {:.1} MiB / {:.1} MiB Heap 0 ({:.1}%)",
            combined_vram as f64 / (1024.0 * 1024.0),
            asr.device_info().device_local_heap_bytes as f64 / (1024.0 * 1024.0),
            (combined_vram as f64 / asr.device_info().device_local_heap_bytes as f64) * 100.0
        );

        if bench_4_wavs {
            run_bench_4_wavs(&mut asr, &vocab, draft_hint.as_deref())?;
        } else if let Some(ref w) = wav_path {
            run_single_wav(&mut asr, w, &vocab, draft_hint.as_deref())?;
        }

        asr.unload()?;
        println!(
            "  After ASR unload: {:.1} MiB remaining (ASR owned: {} B)",
            asr.estimated_vram_bytes() as f64 / (1024.0 * 1024.0),
            asr.model_vram_bytes()
        );
        llm.unload()?;
        println!(
            "  After both unloaded: {} B remaining",
            llm.estimated_vram_bytes()
        );
        return Ok(());
    }

    let mut asr = Qwen3AsrEngine::load(&model_path, asr_cfg)?;
    let dev = asr.device_info();
    println!(
        "GPU: {} (vendor=0x{:04x}, device=0x{:04x}, Vulkan {}.{}.{}, coopmat={}, wave={}, queue_family={}, dedicated_compute={})",
        dev.name,
        dev.vendor_id,
        dev.device_id,
        dev.api_version.0,
        dev.api_version.1,
        dev.api_version.2,
        dev.cooperative_matrix_supported,
        dev.subgroup_size,
        dev.queue_family_index,
        dev.dedicated_compute_queue,
    );
    println!(
        "Model: {} | load={:.1}ms | VRAM={:.1} MiB / {:.2} GiB Heap 0",
        model_path.display(),
        asr.load_ms(),
        asr.model_vram_bytes() as f64 / (1024.0 * 1024.0),
        dev.device_local_heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    if bench_4_wavs {
        run_bench_4_wavs(&mut asr, &vocab, draft_hint.as_deref())?;
    } else if let Some(w) = wav_path {
        run_single_wav(&mut asr, &w, &vocab, draft_hint.as_deref())?;
    } else {
        print_usage();
    }

    asr.unload()?;
    println!("After unload: VRAM = {} B", asr.estimated_vram_bytes());
    Ok(())
}

fn run_single_wav(
    asr: &mut Qwen3AsrEngine,
    wav_path: &PathBuf,
    vocab: &PersonalVocabulary,
    draft_hint: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let out = asr.transcribe_wav(wav_path, vocab, draft_hint)?;
    let t = &out.timings;
    println!(
        "WAV: {}\n  lang={:?} | mel={:.2}ms | enc={:.2}ms | prefill={:.2}ms | decode={:.2}ms ({:.1} tok/s, {} tok) | TOTAL={:.2}ms\n  raw={:?}\n  text={:?}",
        wav_path.display(),
        out.language,
        t.mel_ms,
        t.audio_encoder_ms,
        t.prefill_ms,
        t.decode_ms,
        t.decode_tok_per_sec,
        t.generated_tokens,
        t.total_ms,
        out.raw_text,
        out.text,
    );
    Ok(())
}

fn run_bench_4_wavs(
    asr: &mut Qwen3AsrEngine,
    vocab: &PersonalVocabulary,
    draft_hint: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    // One warm-up call so GPU clocks & shader caches settle before measuring the 4 benchmark clips.
    let _ = asr.transcribe_wav(BENCH_WAVS[0].1, vocab, draft_hint)?;

    let mut total_sum = 0.0f64;
    let mut max_ms = 0.0f64;
    println!("\n=== 4-Clip Qwen3-ASR-0.6B Radeon 780M Vulkan Benchmark ===");
    for (name, path) in BENCH_WAVS {
        let out = asr.transcribe_wav(path, vocab, draft_hint)?;
        let t = &out.timings;
        total_sum += t.total_ms;
        max_ms = max_ms.max(t.total_ms);
        println!(
            "[{name:13}] mel={:4.1}ms | enc={:5.1}ms | prefill={:5.1}ms | decode={:5.1}ms ({:5.1} tok/s, {:2} tok) | TOTAL={:5.1}ms | lang={:<7} | {}",
            t.mel_ms,
            t.audio_encoder_ms,
            t.prefill_ms,
            t.decode_ms,
            t.decode_tok_per_sec,
            t.generated_tokens,
            t.total_ms,
            out.language,
            out.text,
        );
    }
    println!(
        "=== 4-Clip Mean: {:.1} ms | Max: {:.1} ms (target <300 ms) ===",
        total_sum / 4.0,
        max_ms
    );
    Ok(())
}
