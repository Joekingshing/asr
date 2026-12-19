# Local Deployment & Windows Builds

Canonical Windows installation directory for FlowASR binaries, configs, and local model weights.

## Target layout

Deliver all Windows release binaries, configs, and downloaded model assets directly to **`E:\FlowASR`** (`/mnt/e/FlowASR`):

```text
E:\FlowASR\
├── FlowASR.exe
├── config.toml
├── README.txt
└── models\
    ├── sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20\
    ├── qwen3-asr-0.6b-q4_k.gguf
    ├── qwen3-asr-1.7b-q4_k.gguf
    └── Qwen3-1.7B-Q4_K_M.gguf
```

## Runtime config sync

When `FlowASR.exe` launches without `--config`, it reads `%APPDATA%\FlowASR\config.toml` (`/mnt/c/Users/joe/AppData/Roaming/FlowASR/config.toml`). Whenever updating `E:\FlowASR\config.toml` with new schema fields, model paths, or defaults, synchronize `%APPDATA%\FlowASR\config.toml` as well so double-clicking `E:\FlowASR\FlowASR.exe` picks up the changes immediately.

## Cross-compiling from WSL2

Build the native Windows release binary with `zig-win-cc`:

```bash
CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=/home/joe/.local/bin/zig-win-cc \
  cargo build --release --target x86_64-pc-windows-gnullvm --bin FlowASR
```

Output path: `target/x86_64-pc-windows-gnullvm/release/FlowASR.exe`.

## Deploying & running Windows GPU tests from WSL2

- **Run Windows binaries from a native Windows drive** (`E:\FlowASR` or `C:\...`), as launching Vulkan `.exe` binaries from WSL2 `\\wsl.localhost` paths stalls Vulkan initialization over 9P.
- **Check for a running instance before overwriting `E:\FlowASR\FlowASR.exe`**: run `powershell.exe -NoProfile -Command "Get-Process FlowASR -ErrorAction SilentlyContinue | Select-Object Id, Path"`. If `E:\FlowASR\FlowASR.exe` is locked by a running process, rename the active binary (`FlowASR.exe` → `FlowASR.prev.exe`) before copying the new build into place, then tell the user to quit the tray instance and relaunch `E:\FlowASR\FlowASR.exe`.

## Completion criterion

A local deployment is complete when:

1. `E:\FlowASR\FlowASR.exe` and `E:\FlowASR\config.toml` are updated (and any new models reside in `E:\FlowASR\models\`).
2. `%APPDATA%\FlowASR\config.toml` is synchronized with `E:\FlowASR\config.toml`.
3. `/mnt/e/FlowASR/FlowASR.exe --config 'E:\FlowASR\config.toml' --check-config` exits `0`.
