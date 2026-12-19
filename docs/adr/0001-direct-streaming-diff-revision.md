# Direct Paced Streaming with Minimal-Diff Backspace Revision

We type the **Live Stream** directly into the active Windows input field via paced `SendInput(KEYEVENTF_UNICODE)` and apply post-speech **Revision** by backspacing only the changed suffix of the **Injected Buffer**, rather than buffering the entire **Dictation Session** and pasting via the clipboard at the end. Terminal and CLI apps (such as Antigravity CLI running in Windows Terminal / ConPTY) drop characters on bulk clipboard pastes or unpaced bursts, and the user wants immediate character-by-character feedback as they speak while still allowing retroactive **Self-Correction**.

## Considered Options

- **End-of-session clipboard paste (`Ctrl+V`)**: Simplest rewrite model, but drops characters in ConPTY/CLI inputs, collides with clipboard contents, and delays all visual output until recording ends.
- **Floating preview pill with per-sentence commit**: Avoids mid-sentence backspaces, but characters do not appear directly in the active input box while speaking.

## Consequences

- Every character injection must be paced (default ~5–8 ms/char, with proper UTF-16 surrogate-pair handling) and never emit raw `Enter` by default so CLI/chat inputs are not prematurely submitted.
- A **Safety Guard** (`WH_KEYBOARD_LL`, `WH_MOUSE_LL`, and foreground-window hook) is mandatory to cancel pending **Revision** backspaces immediately if the user manually types, clicks, or changes focus.
