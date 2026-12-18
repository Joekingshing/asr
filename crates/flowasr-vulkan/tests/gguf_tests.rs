use flowasr_vulkan::gguf::{
    dequantize_q4_k_block, dequantize_q6_k_block, GgmlType, GgufFile, GgufValue,
};
use half::f16;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_minimal_qwen3_gguf(include_output_weight: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    let n_tensors: u64 = if include_output_weight { 3 } else { 2 };
    buf.extend_from_slice(&n_tensors.to_le_bytes());
    let n_kv: u64 = 13;
    buf.extend_from_slice(&n_kv.to_le_bytes());

    // Helper closures for KV types
    let write_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(buf, v);
    };
    let write_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let write_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let write_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.push(u8::from(v));
    };

    write_kv_str(&mut buf, "general.architecture", "qwen3");
    write_kv_u32(&mut buf, "qwen3.block_count", 28);
    write_kv_u32(&mut buf, "qwen3.context_length", 40960);
    write_kv_u32(&mut buf, "qwen3.embedding_length", 1024);
    write_kv_u32(&mut buf, "qwen3.feed_forward_length", 3072);
    write_kv_u32(&mut buf, "qwen3.attention.head_count", 16);
    write_kv_u32(&mut buf, "qwen3.attention.head_count_kv", 8);
    write_kv_u32(&mut buf, "qwen3.attention.key_length", 128);
    write_kv_f32(&mut buf, "qwen3.rope.freq_base", 1_000_000.0);
    write_kv_f32(&mut buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    write_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 151645);
    write_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", false);
    // tokenizer.ggml.tokens array of 4 strings
    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    buf.extend_from_slice(&4u64.to_le_bytes());
    for tok in ["!", "\"", "#", "$"] {
        push_str(&mut buf, tok);
    }

    // Tensor 0: output_norm.weight, dims [4], F32 (16 bytes), offset 0
    push_str(&mut buf, "output_norm.weight");
    buf.extend_from_slice(&1u32.to_le_bytes()); // ndim
    buf.extend_from_slice(&4u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

    // Tensor 1: token_embd.weight, dims [256, 2], Q6_K (420 bytes), offset 32
    push_str(&mut buf, "token_embd.weight");
    buf.extend_from_slice(&2u32.to_le_bytes()); // ndim
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&14u32.to_le_bytes()); // Q6_K
    buf.extend_from_slice(&32u64.to_le_bytes()); // offset 32

    if include_output_weight {
        push_str(&mut buf, "output.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K (288 bytes)
        buf.extend_from_slice(&480u64.to_le_bytes());
    }

    // Pad header to default 32-byte alignment
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }

    // Tensor 0 data at data_offset + 0: [1.0, 2.5, -3.25, 4.0]
    let norm_vals = [1.0f32, 2.5, -3.25, 4.0];
    for v in norm_vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // Pad to offset 32
    buf.resize(buf.len() + 16, 0);

    // Tensor 1 data at data_offset + 32: 420 bytes tagged with recognizable pattern
    for i in 0..420usize {
        buf.push((i % 251) as u8);
    }

    if include_output_weight {
        // Pad from 32+420=452 to 480
        buf.resize(buf.len() + 28, 0);
        buf.resize(buf.len() + 288, 0xAA);
    }

    buf
}

#[test]
fn parses_gguf_v3_metadata_aligned_tensors_and_detects_tied_lm_head() {
    let bytes = build_minimal_qwen3_gguf(false);
    let gguf = GgufFile::from_bytes(bytes).expect("valid GGUF v3");

    assert_eq!(gguf.version(), 3);
    assert_eq!(
        gguf.metadata("general.architecture"),
        Some(&GgufValue::String("qwen3".to_string()))
    );

    let hp = gguf.qwen3_hyperparams().expect("valid Qwen3 hyperparams");
    assert_eq!(hp.block_count, 28);
    assert_eq!(hp.embedding_length, 1024);
    assert_eq!(hp.head_count, 16);
    assert_eq!(hp.head_count_kv, 8);
    assert_eq!(hp.head_dim, 128);
    assert_eq!(hp.vocab_size, 4);
    assert_eq!(hp.eos_token_id, 151645);
    assert!(!hp.add_bos_token);
    assert!(hp.tied_lm_head, "missing output.weight must mark tied_lm_head");

    let norm_bytes = gguf
        .read_tensor_bytes("output_norm.weight")
        .expect("read F32 tensor");
    let norm_floats: Vec<f32> = norm_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(norm_floats, vec![1.0, 2.5, -3.25, 4.0]);

    let embd_info = gguf.tensor_info("token_embd.weight").expect("embd info");
    assert_eq!(embd_info.ggml_type, GgmlType::Q6K);
    assert_eq!(embd_info.byte_size, 420);
    let embd_bytes = gguf
        .read_tensor_bytes("token_embd.weight")
        .expect("read Q6_K tensor");
    assert_eq!(embd_bytes.len(), 420);
    assert_eq!(embd_bytes[0], 0);
    assert_eq!(embd_bytes[419], (419 % 251) as u8);
}

#[test]
fn detects_untied_lm_head_when_output_weight_exists() {
    let bytes = build_minimal_qwen3_gguf(true);
    let gguf = GgufFile::from_bytes(bytes).expect("valid GGUF v3");
    let hp = gguf.qwen3_hyperparams().expect("hyperparams");
    assert!(!hp.tied_lm_head);
    assert_eq!(
        gguf.tensor_info("output.weight").unwrap().ggml_type,
        GgmlType::Q4K
    );
}

#[test]
fn dequantizes_q4_k_superblock_matching_ggml_bit_layout() {
    // Construct a known Q4_K super-block (144 bytes) with distinct scales and mins across all 8 sub-blocks
    // including high-bit unpacking for j >= 4!
    let mut block = [0u8; 144];
    // d = 0.5, dmin = 0.25
    block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    block[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());

    // Pack 8 6-bit scales sc[0..8] = [2, 3, 4, 5, 17, 34, 51, 63]
    // and 8 6-bit mins m[0..8]    = [1, 2, 3, 4, 18, 35, 52, 60]
    let sc: [u8; 8] = [2, 3, 4, 5, 17, 34, 51, 63];
    let m: [u8; 8] = [1, 2, 3, 4, 18, 35, 52, 60];
    for j in 0..4 {
        block[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        block[4 + j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        block[4 + j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }

    // Fill qs[0..128]: for chunk c in 0..4, l in 0..32:
    // low nibble = (l + c) % 16, high nibble = (15 - l + c) % 16
    for c in 0..4 {
        for l in 0..32 {
            let lo = ((l + c) & 0x0F) as u8;
            let hi = (15usize.wrapping_sub(l).wrapping_add(c) & 0x0F) as u8;
            block[16 + c * 32 + l] = lo | (hi << 4);
        }
    }

    let mut out = [0.0f32; 256];
    dequantize_q4_k_block(&block, &mut out);

    // Spot-check exact hand-calculated values across low sub-blocks (j < 4) and high sub-blocks (j >= 4):
    // chunk=0, l=0 -> idx 0: sc[0]=2 (d1=1.0), m[0]=1 (m1=0.25), q=0 => 1.0*0 - 0.25 = -0.25
    assert!((out[0] - (-0.25)).abs() < 1e-5, "idx 0 got {}", out[0]);
    // chunk=0, l=5 -> idx 5: d1=1.0, m1=0.25, q=5 => 4.75
    assert!((out[5] - 4.75).abs() < 1e-5, "idx 5 got {}", out[5]);
    // chunk=0, l=5 high -> idx 37: sc[1]=3 (d2=1.5), m[1]=2 (m2=0.5), q=10 => 1.5*10 - 0.5 = 14.5
    assert!((out[37] - 14.5).abs() < 1e-5, "idx 37 got {}", out[37]);
    // chunk=2, l=1 -> idx 129: sc[4]=17 (d1=8.5), m[4]=18 (m1=4.5), q=(1+2)=3 => 8.5*3 - 4.5 = 21.0
    assert!((out[129] - 21.0).abs() < 1e-5, "idx 129 got {}", out[129]);
    // chunk=3, l=31 high -> idx 255: sc[7]=63 (d2=31.5), m[7]=60 (m2=15.0), q=((15-31)+3)&15 = 3 => 31.5*3 - 15.0 = 79.5
    assert!((out[255] - 79.5).abs() < 1e-5, "idx 255 got {}", out[255]);
}

#[test]
fn dequantizes_q6_k_superblock_matching_ggml_bit_layout() {
    // Construct a known Q6_K super-block (210 bytes):
    // ql[0..128], qh[128..192], scales[192..208] (i8), d[208..210] (f16)
    let mut block = [0u8; 210];
    // d = 0.5
    block[208..210].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());

    // Signed scales[0..16] = [-8, -7, ..., -1, 1, 2, ..., 8]
    let scales: [i8; 16] = [-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
    for (i, &s) in scales.iter().enumerate() {
        block[192 + i] = s as u8;
    }

    // Set specific quants for half=0, l=0 (indices 0, 32, 64, 96):
    // q1 (idx 0)  = 35 (lo=3,  hi=2 -> 35 - 32 = +3)
    // q2 (idx 32) = 17 (lo=1,  hi=1 -> 17 - 32 = -15)
    // q3 (idx 64) = 50 (lo=2,  hi=3 -> 50 - 32 = +18)
    // q4 (idx 96) = 4  (lo=4,  hi=0 -> 4  - 32 = -28)
    block[0] = 3 | (2 << 4); // ql[0]: low=q1_lo(3), high=q3_lo(2)
    block[32] = 1 | (4 << 4); // ql[32]: low=q2_lo(1), high=q4_lo(4)
    block[128] = 2 | (1 << 2) | (3 << 4); // qh[0] (q4_hi=0)

    // Also test half=1, l=20 (is=1, indices 148, 180, 212, 244):
    // q1=63 (lo=15, hi=3 -> +31), q2=0 (lo=0, hi=0 -> -32), q3=32 (lo=0, hi=2 -> 0), q4=40 (lo=8, hi=2 -> +8)
    block[64 + 20] = 15;
    block[64 + 32 + 20] = 8 << 4;
    block[128 + 32 + 20] = 3 | (2 << 4) | (2 << 6);

    let mut out = [0.0f32; 256];
    dequantize_q6_k_block(&block, &mut out);

    // half=0, l=0, is=0 -> scale indices 0, 2, 4, 6 => -8, -6, -4, -2
    // d=0.5 => val = 0.5 * scale * q
    assert!((out[0] - (0.5 * -8.0 * 3.0)).abs() < 1e-5, "idx 0 got {}", out[0]);
    assert!((out[32] - (0.5 * -6.0 * -15.0)).abs() < 1e-5, "idx 32 got {}", out[32]);
    assert!((out[64] - (0.5 * -4.0 * 18.0)).abs() < 1e-5, "idx 64 got {}", out[64]);
    assert!((out[96] - (0.5 * -2.0 * -28.0)).abs() < 1e-5, "idx 96 got {}", out[96]);

    // half=1, l=20, is=1 -> scale indices 8+1+0=9, 11, 13, 15 => 2, 4, 6, 8
    assert!((out[148] - (0.5 * 2.0 * 31.0)).abs() < 1e-5, "idx 148 got {}", out[148]);
    assert!((out[180] - (0.5 * 4.0 * -32.0)).abs() < 1e-5, "idx 180 got {}", out[180]);
    assert!((out[212] - 0.0).abs() < 1e-5, "idx 212 got {}", out[212]);
    assert!((out[244] - (0.5 * 8.0 * 8.0)).abs() < 1e-5, "idx 244 got {}", out[244]);
}
