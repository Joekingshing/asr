# Local Streaming Dictation

Real-time, fully offline desktop voice dictation that streams speech directly into any focused input field and refines it retroactively without cloud APIs.

## Language

**Trigger Hotkey**:
The user-configured key (single key or key combination) that starts and stops a **Dictation Session**.
_Avoid_: Shortcut, wake key, binder

**Dictation Session**:
A single continuous voice-input run from activation by the **Trigger Hotkey** until dictation stops and final **Revision** finishes.
_Avoid_: Recording, utterance run, transcription job

**Segment**:
A pause-delimited stretch of speech within a **Dictation Session** that triggers high-accuracy re-recognition and fast **Revision**.
_Avoid_: Chunk, clause, utterance

**Live Stream**:
The incremental text produced in real time while the user speaks during a **Dictation Session** and typed directly into the active input field.
_Avoid_: Partial preview, draft text, raw output

**Injected Buffer**:
The exact sequence of characters already typed into the active input field during the current **Dictation Session**, tracked so a **Revision** knows what may be safely rewritten.
_Avoid_: Typed cache, screen mirror, output history

**Self-Correction**:
A spoken retraction within a **Dictation Session** that overrides earlier content in the **Injected Buffer** while the corrective meta-utterance itself is stripped from the final text.
_Avoid_: Undo phrase, retraction, meta-command

**Revision**:
A post-speech refinement pass over a **Segment** and the session's **Injected Buffer** that removes filler words, fixes punctuation or phrasing, and applies **Self-Correction** by replacing only the changed suffix.
_Avoid_: Polish, post-edit, cleanup, rewrite

**Personal Vocabulary**:
User-maintained domain terms and proper nouns supplied to bias recognition and **Revision** against mishearing specialized words.
_Avoid_: Hotwords, custom dictionary, lexicon

**Safety Guard**:
The invariant that immediately aborts pending **Revision** edits whenever manual keyboard input, mouse interaction, or window focus changes invalidate the **Injected Buffer**.
_Avoid_: Focus lock, abort flag, edit guard
