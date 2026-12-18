use crate::domain::InjectedBuffer;
use unicode_segmentation::UnicodeSegmentation;

/// Minimal edit plan transforming the current **Injected Buffer** into a **Revision** target
/// by keeping their longest common extended Unicode grapheme prefix intact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffEdit {
    /// Number of extended Unicode grapheme clusters shared as an unchanged leading prefix.
    pub common_prefix_graphemes: usize,
    /// Minimum number of Backspace keystrokes required to erase the diverged suffix of the
    /// Injected Buffer (counted in extended Unicode grapheme clusters, never UTF-16 code units).
    pub backspaces: usize,
    /// Replacement text suffix to type after sending `backspaces`.
    pub replacement_suffix: String,
}

impl DiffEdit {
    /// Returns `true` when no Backspaces and no replacement text need to be emitted.
    pub fn is_empty(&self) -> bool {
        self.backspaces == 0 && self.replacement_suffix.is_empty()
    }
}

/// Computes the longest common extended Unicode grapheme prefix between `current` and `target`,
/// returning the exact minimal Backspace count and replacement suffix.
///
/// Counting by extended Unicode grapheme clusters (matching `InjectedBuffer::pop_graphemes` and
/// Windows Terminal / Win32 input Backspace semantics) guarantees that non-BMP emoji and surrogate
/// pairs never over-delete preceding characters.
pub fn plan_minimal_diff(current: &str, target: &str) -> DiffEdit {
    let mut current_graphemes = current.graphemes(true);
    let mut target_graphemes = target.grapheme_indices(true).peekable();

    let mut common_prefix_graphemes = 0usize;

    loop {
        match (current_graphemes.next(), target_graphemes.peek().copied()) {
            (Some(cur_g), Some((_, tgt_g))) if cur_g == tgt_g => {
                common_prefix_graphemes += 1;
                target_graphemes.next();
            }
            (Some(_), maybe_tgt) => {
                // First diverged grapheme in `current` plus all remaining graphemes in `current`.
                let backspaces = 1 + current_graphemes.count();
                let target_suffix_byte_idx = maybe_tgt.map(|(idx, _)| idx).unwrap_or(target.len());
                return DiffEdit {
                    common_prefix_graphemes,
                    backspaces,
                    replacement_suffix: target[target_suffix_byte_idx..].to_string(),
                };
            }
            (None, maybe_tgt) => {
                let target_suffix_byte_idx = maybe_tgt.map(|(idx, _)| idx).unwrap_or(target.len());
                return DiffEdit {
                    common_prefix_graphemes,
                    backspaces: 0,
                    replacement_suffix: target[target_suffix_byte_idx..].to_string(),
                };
            }
        }
    }
}

/// Computes the minimal Revision edit against the current `InjectedBuffer`.
pub fn plan_buffer_diff(buffer: &InjectedBuffer, target: &str) -> DiffEdit {
    plan_minimal_diff(buffer.as_str(), target)
}
