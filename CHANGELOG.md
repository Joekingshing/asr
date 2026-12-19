# Changelog

All notable changes to FlowASR (`Joekingshing/asr`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-19

Initial v1 release of **FlowASR**, a fully offline, native Windows 11 voice dictation application delivering real-time **Live Stream** text injection with retroactive **Revision** (#12).

### Added

- **Native Windows 11 App & Dictation Session Architecture** (`flowasr-core`, `flowasr-win32`, `flowasr-app`): Single-executable `FlowASR.exe` built in Rust with system tray lifecycle, global **Trigger Hotkey** (`toggle`, `push-to-talk`, and `hybrid` modes; default `Right Alt`), Unicode `SendInput` pacing, and TOML configuration (`config.toml`).
- **Real-Time Streaming Zipformer Live Stream** (`flowasr-asr-stream`, `flowasr-win32`): 16 kHz WASAPI microphone capture, pause VAD **Segment** boundary detection, and a pure-Rust bilingual ZH/EN Streaming Zipformer runtime producing incremental **Live Stream** text directly into the focused input field.
- **Radeon 780M Vulkan 1.3 GPU Engine** (`flowasr-vulkan`): Custom Vulkan 1.3 compute backend (`ash` + SPIR-V) executing second-pass **Qwen3-ASR-0.6B** re-recognition and **Qwen3-1.7B** **Revision** with RDNA 3 WMMA prefill, pinned system-prompt KV cache, and speculative copy-decoding.
- **Minimal-Diff Backspace Revision & Safety Guard** (`flowasr-core`, `flowasr-win32`): Longest-common-prefix grapheme diffing over the **Injected Buffer** to replace only the changed suffix via minimal Backspace keystrokes, **Self-Correction** handling, **Personal Vocabulary** normalization, safe single-line formatting (never emitting bare `Enter`), and a Win32 **Safety Guard** that immediately aborts pending **Revision** edits on manual keyboard input, mouse interaction, or window focus change.
- **Minimalist Settings Window & Status Capsule** (`flowasr-win32`): Two-control native Settings window (interactive **Trigger Hotkey** capture button and Windows login `HKCU` auto-start checkbox) plus a translucent, non-activating bottom status capsule.
- **End-to-End GPU Pipeline & Tiered Idle VRAM Unload** (`flowasr-app`, `flowasr-core`, `flowasr-vulkan`): Full orchestration linking WASAPI capture, Streaming Zipformer **Live Stream**, second-pass Qwen3-ASR-0.6B, and Qwen3-1.7B **Revision**, with configurable memory residency (`tiered-idle-unload` default unloading GPU weights after 5 minutes idle while keeping lightweight streaming components resident, `always-resident`, and `full-unload`).
- **Domain & Engineering Documentation**: Canonical domain language in `GLOSSARY.md`, architecture decision records (`docs/adr/0001`–`0003`), and Gitflow guidelines (`docs/agents/gitflow.md`).
