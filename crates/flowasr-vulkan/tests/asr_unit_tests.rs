use flowasr_vulkan::gguf::{
    dequantize_f16, dequantize_q8_0_block, GgufFile,
};
use flowasr_vulkan::qwen3_asr::{
    build_asr_context, build_asr_prompt_tokens, compute_conv_chunk_plan, parse_asr_output,
    AsrSpecialTokenIds,
};
use flowasr_vulkan::tokenizer::{PersonalVocabulary, Qwen3Tokenizer};
use half::f16;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_minimal_qwen3_asr_gguf() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
    buf.extend_from_slice(&28u64.to_le_bytes()); // n_kv

    let write_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    };
    let write_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let write_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    write_kv_str(&mut buf, "general.architecture", "qwen3asr");
    write_kv_u32(&mut buf, "qwen3asr.sample_rate", 16000);
    write_kv_u32(&mut buf, "qwen3asr.n_mels", 128);
    write_kv_u32(&mut buf, "qwen3asr.n_fft", 400);
    write_kv_u32(&mut buf, "qwen3asr.win_length", 400);
    write_kv_u32(&mut buf, "qwen3asr.hop_length", 160);
    write_kv_u32(&mut buf, "qwen3asr.audio.n_layers", 18);
    write_kv_u32(&mut buf, "qwen3asr.audio.d_model", 896);
    write_kv_u32(&mut buf, "qwen3asr.audio.n_heads", 14);
    write_kv_u32(&mut buf, "qwen3asr.audio.head_dim", 64);
    write_kv_u32(&mut buf, "qwen3asr.audio.ff_dim", 3584);
    write_kv_u32(&mut buf, "qwen3asr.audio.conv_channels", 480);
    write_kv_u32(&mut buf, "qwen3asr.audio.proj_dim", 1024);
    write_kv_u32(&mut buf, "qwen3asr.audio.max_source_pos", 1500);
    write_kv_u32(&mut buf, "qwen3asr.llm.n_layers", 28);
    write_kv_u32(&mut buf, "qwen3asr.llm.d_model", 1024);
    write_kv_u32(&mut buf, "qwen3asr.llm.n_heads", 16);
    write_kv_u32(&mut buf, "qwen3asr.llm.n_kv_heads", 8);
    write_kv_u32(&mut buf, "qwen3asr.llm.head_dim", 128);
    write_kv_u32(&mut buf, "qwen3asr.llm.ff_dim", 3072);
    write_kv_f32(&mut buf, "qwen3asr.llm.rope_theta", 1_000_000.0);
    write_kv_f32(&mut buf, "qwen3asr.llm.rms_norm_eps", 1e-6);
    write_kv_u32(&mut buf, "qwen3asr.llm.vocab_size", 263);
    write_kv_u32(&mut buf, "qwen3asr.llm.max_pos", 65536);
    write_kv_u32(&mut buf, "qwen3asr.audio_start_token_id", 259);
    write_kv_u32(&mut buf, "qwen3asr.audio_end_token_id", 260);
    write_kv_u32(&mut buf, "qwen3asr.audio_pad_token_id", 261);
    write_kv_u32(&mut buf, "qwen3asr.eos_token_id", 258);

    // Note: intentionally omit tokenizer.ggml.token_type (matching cstr/qwen3-asr-0.6b-GGUF!)
    // Tensors:
    // 0: token_embd.weight [256, 2] Q4_K (288 bytes)
    push_str(&mut buf, "token_embd.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
    buf.extend_from_slice(&0u64.to_le_bytes());

    // 1: audio.mel_window [4] F32 (16 bytes)
    push_str(&mut buf, "audio.mel_window");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&288u64.to_le_bytes());

    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    buf.resize(buf.len() + 288, 0);
    for v in [0.0f32, 0.5, 1.0, 0.5] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

#[test]
fn parses_qwen3_asr_hyperparams_and_dequantizes_q8_0_and_f16() {
    let gguf = GgufFile::from_bytes(build_minimal_qwen3_asr_gguf()).expect("parse qwen3asr GGUF");
    let hp = gguf
        .qwen3_asr_hyperparams()
        .expect("parse Qwen3AsrHyperParams");

    assert_eq!(hp.sample_rate, 16_000);
    assert_eq!(hp.n_mels, 128);
    assert_eq!(hp.audio_layers, 18);
    assert_eq!(hp.audio_d_model, 896);
    assert_eq!(hp.audio_heads, 14);
    assert_eq!(hp.audio_head_dim, 64);
    assert_eq!(hp.audio_ff_dim, 3584);
    assert_eq!(hp.audio_conv_channels, 480);
    assert_eq!(hp.audio_proj_dim, 1024);
    assert_eq!(hp.llm.block_count, 28);
    assert_eq!(hp.llm.embedding_length, 1024);
    assert_eq!(hp.llm.head_count, 16);
    assert_eq!(hp.llm.head_count_kv, 8);
    assert_eq!(hp.llm.head_dim, 128);
    assert_eq!(hp.audio_start_token_id, 259);
    assert_eq!(hp.audio_end_token_id, 260);
    assert_eq!(hp.audio_pad_token_id, 261);
    assert_eq!(hp.eos_token_id, 258);

    let win = gguf.read_tensor_f32("audio.mel_window").expect("read F32");
    assert_eq!(win, vec![0.0, 0.5, 1.0, 0.5]);

    // Verify Q8_0 dequantization: 2-byte f16 scale + 32 signed i8 quants
    let mut block = [0u8; 34];
    block[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    for i in 0..32usize {
        block[2 + i] = ((i as i8) - 16) as u8;
    }
    let mut out = [0.0f32; 32];
    dequantize_q8_0_block(&block, &mut out);
    assert!((out[0] - (-4.0)).abs() < 1e-5);
    assert!((out[16] - 0.0).abs() < 1e-5);
    assert!((out[31] - 3.75).abs() < 1e-5);

    // Verify F16 dequantization
    let f16_vals = [f16::from_f32(-1.5), f16::from_f32(0.0), f16::from_f32(3.25)];
    let mut f16_bytes = Vec::new();
    for v in f16_vals {
        f16_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut f32_out = vec![0.0f32; 3];
    dequantize_f16(&f16_bytes, &mut f32_out).expect("dequantize F16");
    assert!((f32_out[0] - (-1.5)).abs() < 1e-4);
    assert_eq!(f32_out[1], 0.0);
    assert!((f32_out[2] - 3.25).abs() < 1e-4);
}

#[test]
fn tokenizer_infers_qwen_special_tokens_when_token_type_metadata_is_absent() {
    // Build a synthetic GGUF with tokenizer.ggml.tokens + merges, NO tokenizer.ggml.token_type
    let mut bs: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        byte_to_char[b as usize] = char::from_u32(c).unwrap();
    }
    let mut tokens: Vec<String> = byte_to_char.iter().map(char::to_string).collect();
    tokens.push("<|endoftext|>".into()); // 256
    tokens.push("<|im_start|>".into()); // 257
    tokens.push("<|im_end|>".into()); // 258
    tokens.push("<|audio_start|>".into()); // 259
    tokens.push("<|audio_end|>".into()); // 260
    tokens.push("<|audio_pad|>".into()); // 261
    tokens.push("<asr_text>".into()); // 262

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());

    push_str(&mut buf, "qwen3asr.eos_token_id");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&258u32.to_le_bytes());

    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in &tokens {
        push_str(&mut buf, t);
    }

    push_str(&mut buf, "tokenizer.ggml.merges");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    let gguf = GgufFile::from_bytes(buf).expect("parse tokenizer GGUF");
    let tok = Qwen3Tokenizer::from_gguf(&gguf).expect("load tokenizer without token_type");
    assert_eq!(tok.eos_token_id(), 258);
    assert!(tok.is_stop_token(258));
    assert!(tok.is_stop_token(256));

    let ids = tok
        .encode("<|im_start|>a<|audio_start|><|audio_pad|><|audio_end|><|im_end|><asr_text>", true)
        .expect("encode special tokens");
    assert_eq!(ids[0], 257);
    assert_eq!(ids[2], 259);
    assert_eq!(ids[3], 261);
    assert_eq!(ids[4], 260);
    assert_eq!(ids[5], 258);
    assert_eq!(ids[6], 262);
}

#[test]
fn builds_asr_prompt_with_personal_vocabulary_and_exact_audio_pad_splice_span() {
    // Reuse synthetic GGUF tokenizer with special tokens 256..=262
    let mut bs: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        byte_to_char[b as usize] = char::from_u32(c).unwrap();
    }
    let mut tokens: Vec<String> = byte_to_char.iter().map(char::to_string).collect();
    let mut types = vec![1i32; 256];
    for s in [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
        "<asr_text>",
    ] {
        tokens.push(s.into());
        types.push(3);
    }
    let tok = Qwen3Tokenizer::from_parts(tokens, types, Vec::new(), 258).expect("tokenizer");
    let special = AsrSpecialTokenIds {
        im_start: 257,
        im_end: 258,
        audio_start: 259,
        audio_end: 260,
        audio_pad: 261,
        asr_text: Some(262),
    };

    let vocab = PersonalVocabulary::new(vec!["Rust".into(), "Typeless".into(), "ASR".into()]);
    let ctx = build_asr_context(&vocab, None);
    assert!(ctx.contains("Rust"));
    assert!(ctx.contains("Typeless"));
    assert!(ctx.contains("ASR"));

    let empty_ctx = build_asr_context(&PersonalVocabulary::new(vec![]), None);
    assert!(empty_ctx.is_empty());

    let (prompt_ids, pad_start) =
        build_asr_prompt_tokens(&tok, 13, &vocab, None, None, special).expect("build prompt");
    assert_eq!(prompt_ids[0], special.im_start);
    assert_eq!(prompt_ids[pad_start - 1], special.audio_start);
    assert_eq!(
        &prompt_ids[pad_start..pad_start + 13],
        &vec![special.audio_pad; 13]
    );
    assert_eq!(prompt_ids[pad_start + 13], special.audio_end);

    // Forced language appends `language Chinese<asr_text>` after assistant header
    let (forced_ids, _) =
        build_asr_prompt_tokens(&tok, 5, &vocab, Some("Chinese"), None, special)
            .expect("forced prompt");
    assert_eq!(*forced_ids.last().unwrap(), 262);
}

#[test]
fn parses_qwen3_asr_language_tag_and_conv_chunk_plans() {
    assert_eq!(
        parse_asr_output(
            "language Chinese<asr_text>我想用 Rust 写一个类似 Typeless 的本地 ASR 工具。",
            None
        ),
        (
            "Chinese".to_string(),
            "我想用 Rust 写一个类似 Typeless 的本地 ASR 工具。".to_string()
        )
    );
    assert_eq!(
        parse_asr_output("language English<asr_text>Hello world.", None),
        ("English".to_string(), "Hello world.".to_string())
    );
    assert_eq!(
        parse_asr_output("language None<asr_text>", None),
        (String::new(), String::new())
    );
    assert_eq!(
        parse_asr_output("我想用 Rust。", Some("Chinese")),
        ("Chinese".to_string(), "我想用 Rust。".to_string())
    );
    assert_eq!(
        parse_asr_output("plain transcript", None),
        (String::new(), "plain transcript".to_string())
    );

    // Short clip (< 100 mel frames): single unpadded chunk
    let p_short = compute_conv_chunk_plan(50);
    assert_eq!(p_short.num_chunks, 1);
    assert_eq!(p_short.t_chunk_in, 50);
    assert_eq!(p_short.t_chunk_out, 7);
    assert_eq!(p_short.total_audio_tokens, 7);

    // Multi-chunk clip (776 mel frames = test_tech.wav): 8 chunks of 100 -> 13 out each, 101 valid
    let p_tech = compute_conv_chunk_plan(776);
    assert_eq!(p_tech.num_chunks, 8);
    assert_eq!(p_tech.t_chunk_in, 100);
    assert_eq!(p_tech.t_chunk_out, 13);
    assert_eq!(p_tech.total_audio_tokens, 101);
}
