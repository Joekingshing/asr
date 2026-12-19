# Multi-Stage Local Pipeline for Sub-Second Streaming and Self-Correction

We split local speech processing into three stages—a lightweight streaming bilingual ASR (`Streaming Zipformer`) for the **Live Stream**, a high-accuracy second-pass speech model (`Qwen3-ASR-0.6B`) on each **Segment**, and a compact local LLM (`Qwen3-1.7B`) for **Revision**—instead of relying on a single ASR model. Pure ASR models transcribe verbatim and cannot semantically apply spoken **Self-Correction** (removing meta-utterances like "不对，改成绿色吧" while rewriting earlier text), while single LLM-backed ASR models cannot sustain <150 ms streaming latency alone.

## Considered Options

- **Single streaming ASR + regex rules**: Lowest memory (~300 MB), but cannot resolve semantic **Self-Correction** and misses English technical terms in Chinese-English code-switching.
- **`SenseVoice-Small` as second-pass ASR**: Fast on CPU (RTF 0.037), but local testing on mixed Mandarin-English tech speech misrecognized `Rust`, `Typeless`, and `ASR`, whereas `Qwen3-ASR-0.6B` with **Personal Vocabulary** hotwords achieved 100% accuracy on the same clips.
- **`Qwen3-0.6B` / `Qwen3.5-0.8B` / `Qwen3.5-2B` as Revision LLM**: Sub-1B models hallucinated or inverted self-corrections; `Qwen3.5-2B` missed an inline recipient correction and its hybrid Gated DeltaNet state prevented fast KV-slice speculative decoding, whereas `Qwen3-1.7B` handled core self-corrections reliably, ran 26% faster on GPU decode, reached 89.6 tok/s with prompt-lookup speculative decoding, and shares the exact GQA Transformer decoder architecture with `Qwen3-ASR-0.6B`.

## Consequences

- Streaming ASR stays warm-resident (~120 MB) for zero-latency **Live Stream** startup, while GPU models (~1.7 GB combined) fit inside the Radeon 780M's 3.75 GiB `DEVICE_LOCAL` heap and auto-unload after idle timeout, reloading asynchronously when the **Trigger Hotkey** is pressed.
- **Revision** wraps transcripts in `<raw>` delimiters with explicit anti-answering rules so dictated prompts are never answered by the local LLM.
