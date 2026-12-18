use flowasr_asr_stream::onnx_runtime::{dynamic_quantize_linear, OnnxSession, OnnxTensor, TensorData};
use std::path::Path;
use std::time::Instant;

#[test]
fn dynamic_quantize_linear_matches_onnx_spec_for_mixed_and_zero_inputs() {
    let x = OnnxTensor::from_f32(vec![1, 4], vec![-1.0, 0.0, 0.5, 2.0]);
    let (y, scale, zp) = dynamic_quantize_linear(&x).expect("dql");
    assert_eq!(y.shape, vec![1, 4]);
    let s = scale.as_f32().unwrap()[0];
    let z = match &zp.data {
        TensorData::U8(v) => v[0],
        _ => panic!("expected u8 zp"),
    };
    // Range [-1.0, 2.0] => scale = 3.0 / 255.0, zp = round(1.0 / scale) = 85.
    assert!((s - (3.0 / 255.0)).abs() < 1e-6);
    assert_eq!(z, 85);
    let q = match &y.data {
        TensorData::U8(v) => v.as_slice(),
        _ => panic!("expected u8 y"),
    };
    // 0.5 / (3/255) = 42.5 -> round_ties_even = 42 -> 42 + 85 = 127.
    assert_eq!(q, &[0, 85, 127, 255]);

    // All-zero input must not produce NaN.
    let zeros = OnnxTensor::zeros_f32(vec![2, 3]);
    let (zy, zs, zzp) = dynamic_quantize_linear(&zeros).expect("dql zeros");
    assert!(zs.as_f32().unwrap()[0].is_finite());
    assert_eq!(zzp.data, TensorData::U8(vec![0]));
    assert_eq!(zy.data, TensorData::U8(vec![0; 6]));
}

#[test]
fn onnx_session_returns_io_error_for_missing_file() {
    let res = OnnxSession::load_file(Path::new("/nonexistent/flowasr_missing_model.onnx"), 2);
    assert!(res.is_err());
}

#[ignore = "requires downloaded sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 ONNX files"]
#[test]
fn real_zipformer_onnx_models_execute_under_150ms_per_window() {
    let model_dir = std::env::var_os("FLOWASR_ZIPFORMER_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("FLOWASR_BENCH_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("flowasr-bench"))
                .join("models")
                .join("sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20")
        });
    let dir = model_dir.as_path();

    let t0 = Instant::now();
    let enc = OnnxSession::load_file(&dir.join("encoder-epoch-99-avg-1.int8.onnx"), 2)
        .expect("load encoder");
    let dec = OnnxSession::load_file(&dir.join("decoder-epoch-99-avg-1.onnx"), 1)
        .expect("load decoder");
    let joiner = OnnxSession::load_file(&dir.join("joiner-epoch-99-avg-1.int8.onnx"), 1)
        .expect("load joiner");
    println!("Loaded 3 Zipformer models in {:?}", t0.elapsed());

    assert_eq!(enc.metadata().get("model_type").map(String::as_str), Some("zipformer"));

    let layers = [2usize, 4, 3, 2, 4];
    let left_ctx = [64usize, 32, 16, 8, 32];
    let mut states: Vec<OnnxTensor> = Vec::with_capacity(35);
    for &l in &layers { states.push(OnnxTensor::zeros_i64(vec![l, 1])); }
    for &l in &layers { states.push(OnnxTensor::zeros_f32(vec![l, 1, 384])); }
    for (&l, &c) in layers.iter().zip(&left_ctx) { states.push(OnnxTensor::zeros_f32(vec![l, c, 1, 192])); }
    for (&l, &c) in layers.iter().zip(&left_ctx) { states.push(OnnxTensor::zeros_f32(vec![l, c, 1, 96])); }
    for (&l, &c) in layers.iter().zip(&left_ctx) { states.push(OnnxTensor::zeros_f32(vec![l, c, 1, 96])); }
    for &l in &layers { states.push(OnnxTensor::zeros_f32(vec![l, 1, 384, 30])); }
    for &l in &layers { states.push(OnnxTensor::zeros_f32(vec![l, 1, 384, 30])); }

    let input_names: Vec<String> = enc.input_names().to_vec();
    let mut step_ms = Vec::new();
    for step in 0..5 {
        let mut inputs = Vec::with_capacity(36);
        inputs.push((input_names[0].as_str(), OnnxTensor::zeros_f32(vec![1, 39, 80])));
        for (i, st) in states.into_iter().enumerate() {
            inputs.push((input_names[1 + i].as_str(), st));
        }
        let ts = Instant::now();
        let mut outs = enc.run(inputs).expect("run encoder");
        let dt = ts.elapsed();
        let enc_out = outs.remove(0);
        assert_eq!(enc_out.shape, vec![1, 8, 512]);
        assert!(enc_out.as_f32().unwrap().iter().all(|v| v.is_finite()));
        println!("Step {step}: encoder {:?} (first 4: {:?})", dt, &enc_out.as_f32().unwrap()[..4]);
        step_ms.push(dt.as_secs_f64() * 1000.0);
        states = outs;
    }
    let avg_warm_ms: f64 = step_ms[1..].iter().sum::<f64>() / (step_ms.len() - 1) as f64;
    println!("Warm average encoder window latency: {avg_warm_ms:.2} ms");
    assert!(
        avg_warm_ms < 150.0,
        "encoder window latency must be < 150 ms, got {avg_warm_ms:.2} ms"
    );

    let dec_outs = dec
        .run(vec![("y", OnnxTensor::from_i64(vec![1, 2], vec![0, 0]))])
        .expect("run decoder");
    assert_eq!(dec_outs[0].shape, vec![1, 512]);
    assert!(dec_outs[0].as_f32().unwrap().iter().all(|v| v.is_finite()));

    let j_outs = joiner
        .run(vec![
            ("encoder_out", OnnxTensor::zeros_f32(vec![1, 512])),
            ("decoder_out", dec_outs[0].clone()),
        ])
        .expect("run joiner");
    assert_eq!(j_outs[0].shape, vec![1, 6254]);
    assert!(j_outs[0].as_f32().unwrap().iter().all(|v| v.is_finite()));
}
