use crate::domain::{PersonalVocabulary, RevisionOutput};

/// Returns `true` for horizontal separators that may vary between spoken ASR transcripts and
/// canonical **Personal Vocabulary** terms (e.g. `"anti gravity"` vs `"Antigravity"`,
/// `"grill with docs"` vs `"grill-with-docs"`). Line breaks and sentence punctuation are
/// intentionally excluded so normalization never merges across lines or clauses.
fn is_flexible_separator(c: char) -> bool {
    matches!(c, ' ' | '\t' | '-' | '_')
}

fn to_lower_single(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

struct CompiledVocabEntry<'a> {
    canonical: &'a str,
    skeleton: Vec<char>,
}

/// Deterministically normalizes **Personal Vocabulary** entries for exact casing and hyphenation
/// (e.g. `anti gravity` -> `Antigravity`, `grill with docs` -> `grill-with-docs`, `rust` -> `Rust`),
/// matching case-insensitively across space/hyphen/underscore variations while preserving
/// surrounding Chinese/English text and respecting ASCII word boundaries.
pub fn normalize_personal_vocabulary(text: &str, vocab: &PersonalVocabulary) -> String {
    if text.is_empty() || vocab.is_empty() {
        return text.to_string();
    }

    let mut entries: Vec<CompiledVocabEntry<'_>> = vocab
        .terms()
        .iter()
        .filter_map(|term| {
            let skeleton: Vec<char> = term
                .chars()
                .filter(|c| !is_flexible_separator(*c))
                .map(to_lower_single)
                .collect();
            if skeleton.is_empty() {
                None
            } else {
                Some(CompiledVocabEntry {
                    canonical: term.as_str(),
                    skeleton,
                })
            }
        })
        .collect();

    if entries.is_empty() {
        return text.to_string();
    }

    // Prefer longer canonical skeletons first (e.g. "FlowASR" before "ASR").
    entries.sort_by(|a, b| b.skeleton.len().cmp(&a.skeleton.len()));

    let chars: Vec<char> = text.chars().collect();
    let lower: Vec<char> = chars.iter().copied().map(to_lower_single).collect();

    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < chars.len() {
        if !is_flexible_separator(chars[i]) {
            if let Some((canonical, next_i)) = find_best_vocab_match(&chars, &lower, i, &entries) {
                out.push_str(canonical);
                i = next_i;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    out
}

fn find_best_vocab_match<'a>(
    chars: &[char],
    lower: &[char],
    start: usize,
    entries: &[CompiledVocabEntry<'a>],
) -> Option<(&'a str, usize)> {
    let mut best: Option<(&'a str, usize, usize)> = None; // (canonical, skeleton_len, next_idx)

    for entry in entries {
        if let Some((_, best_skel_len, _)) = best {
            if entry.skeleton.len() < best_skel_len {
                break;
            }
        }

        let first = entry.skeleton[0];
        if lower[start] != first {
            continue;
        }

        // Left boundary: do not match inside a larger ASCII word (e.g. "rust" in "trust").
        // Adjacent CJK characters, whitespace, punctuation, and start-of-text are valid boundaries.
        if (first.is_ascii_alphanumeric() || first == '.')
            && start > 0
            && chars[start - 1].is_ascii_alphanumeric()
        {
            continue;
        }

        let mut pos = start;
        let mut matched = true;
        for &expected in &entry.skeleton[1..] {
            pos += 1;
            while pos < chars.len() && is_flexible_separator(chars[pos]) {
                pos += 1;
            }
            if pos >= chars.len() || lower[pos] != expected {
                matched = false;
                break;
            }
        }
        if !matched {
            continue;
        }

        let next_idx = pos + 1;
        let last = *entry.skeleton.last().unwrap_or(&first);
        // Right boundary: do not match a prefix of a larger ASCII word (e.g. "rust" in "rusty").
        if last.is_ascii_alphanumeric()
            && next_idx < chars.len()
            && chars[next_idx].is_ascii_alphanumeric()
        {
            continue;
        }

        let replace = match best {
            None => true,
            Some((_, best_skel_len, best_next)) => {
                entry.skeleton.len() > best_skel_len
                    || (entry.skeleton.len() == best_skel_len && next_idx > best_next)
            }
        };
        if replace {
            best = Some((entry.canonical, entry.skeleton.len(), next_idx));
        }
    }

    best.map(|(canonical, _, next_idx)| (canonical, next_idx))
}

fn is_cjk_fullwidth_punctuation(c: char) -> bool {
    matches!(
        c,
        '，' | '。'
            | '：'
            | '；'
            | '！'
            | '？'
            | '、'
            | '（'
            | '）'
            | '「'
            | '」'
            | '『'
            | '』'
            | '【'
            | '】'
            | '《'
            | '》'
            | '〈'
            | '〉'
            | '“'
            | '”'
            | '‘'
            | '’'
    )
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF   // CJK Unified Ideographs Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
            | 0x3000..=0x303F // CJK Symbols and Punctuation
            | 0xFF00..=0xFFEF // Halfwidth and Fullwidth Forms
    )
}

/// Formats **Revision** text for safe terminal and chat input.
///
/// - When `shift_enter_newlines` is `false` (default), strictly enforces single-line safety:
///   every line break (`\r\n`, `\n`, `\r`) is collapsed so bare `Enter` is never emitted and
///   spoken lists render cleanly inline.
/// - When `shift_enter_newlines` is `true`, normalizes `\r\n` and `\r` to `\n` and preserves
///   explicit line breaks between non-empty lines so `DesktopHost` emits `Shift+Enter` instead
///   of bare `Enter`.
pub fn format_revision_text(text: &str, shift_enter_newlines: bool) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized
        .split('\n')
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();

    if lines.is_empty() {
        return String::new();
    }

    if shift_enter_newlines {
        return lines.join("\n");
    }

    let mut out = String::with_capacity(text.len());
    for line in lines {
        if !out.is_empty() {
            let needs_space = out
                .chars()
                .last()
                .map(|c| !c.is_whitespace() && !is_cjk_fullwidth_punctuation(c))
                .unwrap_or(false)
                && !line.starts_with(is_cjk_fullwidth_punctuation);
            if needs_space {
                out.push(' ');
            }
        }
        out.push_str(line);
    }
    out
}

/// Parses a **Revision** model response, detecting the `[CLEAR]` sentinel (case-insensitive,
/// ignoring surrounding whitespace and accidental trailing sentence punctuation).
pub fn parse_revision_sentinel(revision_response: &str) -> RevisionOutput {
    let trimmed = revision_response.trim();
    let stripped = trimmed.trim_end_matches(|c: char| {
        matches!(c, '.' | '。' | '!' | '！' | '?' | '？' | ',' | '，' | ' ')
    });
    if stripped.eq_ignore_ascii_case("[CLEAR]") {
        RevisionOutput::Clear
    } else {
        RevisionOutput::Text(trimmed.to_string())
    }
}

fn is_phrase_separator(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '，' | ',' | '。' | '.' | '！' | '!' | '？' | '?' | '；' | ';' | '、' | '：' | ':'
        )
}

fn is_trailing_modal_particle(c: char) -> bool {
    matches!(c, '吧' | '啊' | '呀' | '啦')
}

const ZH_SESSION_CLEAR_SELF_CORRECTION_PHRASES: &[&str] = &[
    "算了全删掉不要了",
    "算了全部删掉不要了",
    "算了全都删掉不要了",
    "算了全删掉",
    "算了全部删掉",
    "算了全都删掉",
    "算了全删了",
    "算了全部删了",
    "算了全都删了",
    "算了全删除",
    "算了全部删除",
    "算了都不要了",
    "算了全不要了",
    "算了不要了",
    "全删掉不要了",
    "全部删掉不要了",
    "全都删掉不要了",
    "全删了不要了",
    "全部删了不要了",
    "全删掉",
    "全部删掉",
    "全都删掉",
    "全删了",
    "全部删了",
    "全都删了",
    "全部清空",
    "清空全部",
    "整句删掉",
    "整句删除",
    "整句不要了",
    "这一句不要了",
    "这句不要了",
    "这句话不要了",
    "取消整句",
];

const EN_SESSION_CLEAR_SELF_CORRECTION_PHRASES: &[&str] = &[
    "never mind delete everything",
    "delete everything never mind",
    "scratch that delete everything",
    "clear everything",
    "delete all of that",
    "scratch all of that",
];

/// Deterministic fallback detector for explicit full-session **Self-Correction** clear phrases
/// (e.g. `"算了全删掉不要了"`, `"全删掉不要了"`, `"整句删掉"`).
///
/// Only triggers when the clear phrase occupies the trailing span starting at a separator boundary
/// or start-of-transcript, avoiding false positives on partial **Self-Correction**
/// (e.g. `"哦不要香蕉了"`) or coding prompts (e.g. `"帮我把临时文件全删掉"`).
pub fn is_session_clear_self_correction(transcript: &str) -> bool {
    let trimmed = transcript.trim_end_matches(is_phrase_separator).trim();
    if trimmed.is_empty() {
        return false;
    }

    // Collect separator-boundary byte indices: start of text plus any position immediately
    // following a separator.
    let mut boundaries = vec![0usize];
    let mut prev_was_sep = false;
    for (idx, ch) in trimmed.char_indices() {
        if is_phrase_separator(ch) {
            prev_was_sep = true;
        } else {
            if prev_was_sep {
                boundaries.push(idx);
            }
            prev_was_sep = false;
        }
    }

    // Check Chinese explicit session-clear Self-Correction phrases from the tail (up to last 4
    // separator boundaries so comma-split phrases like "算了，全删掉，不要了" match as one unit).
    let zh_window_start = boundaries.len().saturating_sub(4);
    for &start in &boundaries[zh_window_start..] {
        let compact: String = trimmed[start..]
            .chars()
            .filter(|c| !is_phrase_separator(*c))
            .collect();
        let normalized = compact.trim_end_matches(is_trailing_modal_particle);
        if ZH_SESSION_CLEAR_SELF_CORRECTION_PHRASES.contains(&normalized) {
            return true;
        }
    }

    // Check English explicit session-clear Self-Correction phrases starting at punctuation boundaries.
    let mut en_boundaries = vec![0usize];
    let mut prev_punct = false;
    for (idx, ch) in trimmed.char_indices() {
        if matches!(
            ch,
            ',' | '.' | '!' | '?' | ';' | ':' | '\n' | '\r' | '，' | '。' | '！' | '？' | '；'
        ) {
            prev_punct = true;
        } else if !ch.is_whitespace() {
            if prev_punct {
                en_boundaries.push(idx);
            }
            prev_punct = false;
        }
    }

    let en_window_start = en_boundaries.len().saturating_sub(3);
    for &start in &en_boundaries[en_window_start..] {
        let words: Vec<String> = trimmed[start..]
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_ascii_lowercase())
            .collect();
        if words.is_empty() {
            continue;
        }
        let joined = words.join(" ");
        if EN_SESSION_CLEAR_SELF_CORRECTION_PHRASES.contains(&joined.as_str()) {
            return true;
        }
    }

    false
}

/// Combines already-committed session text with the next **Segment** transcript for whole-session
/// **Revision** and cross-segment **Self-Correction**.
pub fn join_session_transcript(committed: &str, next_segment: &str) -> String {
    let next = next_segment.trim();
    if next.is_empty() {
        return committed.to_string();
    }
    if committed.is_empty() {
        return next.to_string();
    }

    let left_char = committed.chars().last();
    let right_char = next.chars().next();

    let left_needs_no_space = left_char
        .map(|c| c.is_whitespace() || is_cjk_fullwidth_punctuation(c))
        .unwrap_or(true);
    let right_needs_no_space = right_char
        .map(|c| {
            c.is_whitespace()
                || is_cjk_fullwidth_punctuation(c)
                || matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | ')')
        })
        .unwrap_or(true);
    let both_cjk = left_char.is_some_and(is_cjk_char) && right_char.is_some_and(is_cjk_char);

    if left_needs_no_space || right_needs_no_space || both_cjk {
        format!("{committed}{next}")
    } else {
        format!("{committed} {next}")
    }
}
