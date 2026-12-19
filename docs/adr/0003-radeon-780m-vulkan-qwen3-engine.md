# Bespoke Radeon 780M Vulkan 1.3 Pure-Rust Qwen3 Engine for v1

For v1, we build a dedicated pure-Rust Vulkan 1.3 GPU inference engine (`ash` + precompiled SPIR-V compute shaders targeting RDNA 3 `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, FP16/INT8, and Wave32/Wave64) specialized for the `Qwen3` GQA Transformer family (`Qwen3-ASR-0.6B` and `Qwen3-1.7B`) on the local AMD Radeon 780M (`gfx1103`), rather than shipping `llama.cpp` or targeting CPU or ROCm. On-device benchmarks showed the Radeon 780M Vulkan GPU outperforms the 8-core Ryzen 7 8845HS CPU by 3.3×–4.5× on short-prompt prefill and 2.1×–2.3× on decode, while specializing to one GPU and one Transformer architecture lets us embed dictation-specific optimizations (pinned system-prompt KV cache, prompt-lookup speculative copy-decoding, and Stage-1-seeded ASR verification) with zero C++ or multi-GB SDK bloat.

## Considered Options

- **CPU AVX-512 VNNI engine**: Rejected after real hardware benchmarks showed Vulkan GPU beat 8-thread Zen 4 CPU by 2.3× on decode and 3.3×–4.5× on prefill while also avoiding CPU contention with foreground apps.
- **AMD ROCm / HIP on Windows**: Rejected because ROCm is not installed on this host, native Windows `gfx1103` APU support remains fragile (preview stacks, DLL workarounds, queue hangs), and memory-bandwidth-bound token decode matches Vulkan speed anyway.
- **`llama.cpp` generic backend**: Deferred to [Joekingshing/asr#1](https://github.com/Joekingshing/asr/issues/1) for future cross-hardware open-source portability once the Radeon 780M engine is proven; inference backends sit behind clean Rust traits so `llama.cpp` can be added later without changing the app pipeline.

## Consequences

- v1 ships as a single lightweight Windows executable relying only on the system AMD Adrenalin `vulkan-1.dll`, with zero CUDA, ROCm, or Vulkan SDK runtime dependencies.
- Users without a Vulkan 1.3 cooperative-matrix GPU will need the `llama.cpp` fallback tracked in `#1` before broad open-source release.
- Static linking is required for any `sherpa-onnx` streaming frontend to prevent Windows 11 24H2's built-in `C:\Windows\System32\onnxruntime.dll` (v1.17.1) from shadowing newer ONNX Runtime builds.
