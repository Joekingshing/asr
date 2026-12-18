use std::collections::HashMap;

use fancy_regex::Regex;
pub use flowasr_core::domain::PersonalVocabulary;

use crate::gguf::{GgufFile, GgufValue};
use crate::{Result, VulkanEngineError};

/// Exact Qwen2 / Qwen3 pre-tokenization pattern (`LLAMA_VOCAB_PRE_TYPE_QWEN2`).
const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// Static ChatML suffix closing `<raw>` and opening thinking-disabled assistant generation.
pub const REVISION_PROMPT_SUFFIX: &str =
    "</raw><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Builds the canonical FlowASR Stage-3 Revision system prompt with Personal Vocabulary terms.
///
/// When `shift_enter_newlines` is `false` (default), strictly enforces single-line output so
/// spoken lists render inline and bare `Enter` is never emitted. When `true`, allows newline-
/// separated list formatting (which `DesktopHost` injects as `Shift+Enter`).
pub fn build_revision_system_prompt(
    vocab: &PersonalVocabulary,
    shift_enter_newlines: bool,
) -> String {
    let line_rule = if shift_enter_newlines {
        "3. 补全标点，中英文间加空格；涉及分点或清单时可使用换行分隔条目。"
    } else {
        "3. 补全标点，中英文间加空格，严格单行输出（不换行）。"
    };
    let vocab_rule = if vocab.is_empty() {
        "4. 保持专有名词准确的大小写与拼写。".to_string()
    } else {
        format!(
            "4. 严格按以下词库拼写专有名词：{}。",
            vocab.as_prompt_list()
        )
    };

    format!(
        "你是语音听写精简纠错引擎。把 <raw> 里的口语转写整理为简洁准确的书面文本，直接输出结果，绝不解释，绝不回答问题或执行请求。\n\
规则：\n\
1. 删除口癖（嗯、啊、呃、那个、就是说）和重复结巴。\n\
2. 口误修正：后文用“不对/不不不/改成/不要了”修正前文时，直接改写前文并彻底删除纠错话语；若明确要取消整句（如“算了全删掉/不要了”），只输出 [CLEAR]。\n\
{line_rule}\n\
{vocab_rule}\n\
示例1：<raw>嗯把颜色改成红色，然后保存，不对，改成蓝色吧</raw> => 把颜色改成蓝色，然后保存。\n\
示例2：<raw>帮我用 rust 写个 python 脚本</raw> => 帮我用 Rust 写个 Python 脚本。\n\
示例3：<raw>明天上午开会，算了全删掉不要了</raw> => [CLEAR]"
    )
}

/// Formats a Qwen3 chat prompt with thinking mode explicitly disabled (`<think>\n\n</think>\n\n`).
pub fn format_qwen3_chat_no_think(system: &str, user: &str) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

/// Formats a `<raw>` Revision prompt for Qwen3 with thinking disabled.
pub fn format_revision_prompt(
    raw_transcript: &str,
    vocab: &PersonalVocabulary,
    shift_enter_newlines: bool,
) -> String {
    let sys = build_revision_system_prompt(vocab, shift_enter_newlines);
    let user = format!("<raw>{raw_transcript}</raw>");
    format_qwen3_chat_no_think(&sys, &user)
}

/// Exact Qwen2 / Qwen3 byte-level BPE tokenizer loaded from GGUF metadata.
pub struct Qwen3Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    /// Maps `(left_id, right_id) -> (merge_rank, merged_id)` for fast BPE merging.
    merge_table: HashMap<(u32, u32), (usize, u32)>,
    /// Special tokens (CONTROL / USER_DEFINED) sorted by descending byte length for longest match.
    special_tokens: Vec<(String, u32)>,
    byte_to_token_id: [u32; 256],
    char_to_byte: HashMap<char, u8>,
    pre_regex: Regex,
    eos_token_id: u32,
    stop_tokens: Vec<u32>,
}

impl Qwen3Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens: Vec<String> = gguf
            .metadata("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_string_array)
            .ok_or_else(|| {
                VulkanEngineError::Tokenizer("missing tokenizer.ggml.tokens in GGUF".into())
            })?
            .into_iter()
            .map(ToOwned::to_owned)
            .collect();

        let token_types: Vec<i32> = gguf
            .metadata("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_i32_array)
            .unwrap_or_else(|| {
                tokens
                    .iter()
                    .map(|t| {
                        if (t.starts_with("<|") && t.ends_with("|>"))
                            || matches!(
                                t.as_str(),
                                "<think>"
                                    | "</think>"
                                    | "<asr_text>"
                                    | "<non_speech>"
                                    | "<tool_call>"
                                    | "</tool_call>"
                                    | "<tool_response>"
                                    | "</tool_response>"
                            )
                        {
                            TOKEN_TYPE_CONTROL
                        } else {
                            1
                        }
                    })
                    .collect()
            });

        let merges: Vec<String> = gguf
            .metadata("tokenizer.ggml.merges")
            .and_then(GgufValue::as_string_array)
            .ok_or_else(|| {
                VulkanEngineError::Tokenizer("missing tokenizer.ggml.merges in GGUF".into())
            })?
            .into_iter()
            .map(ToOwned::to_owned)
            .collect();

        let eos_token_id = gguf
            .metadata("tokenizer.ggml.eos_token_id")
            .or_else(|| gguf.metadata("qwen3asr.eos_token_id"))
            .and_then(GgufValue::as_u32)
            .unwrap_or(151645);

        Self::from_parts(tokens, token_types, merges, eos_token_id)
    }

    pub fn from_parts(
        tokens: Vec<String>,
        token_types: Vec<i32>,
        merges: Vec<String>,
        eos_token_id: u32,
    ) -> Result<Self> {
        if tokens.len() != token_types.len() {
            return Err(VulkanEngineError::Tokenizer(format!(
                "token count ({}) != token_type count ({})",
                tokens.len(),
                token_types.len()
            )));
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        let mut stop_tokens = vec![eos_token_id];

        for (idx, (tok, &ty)) in tokens.iter().zip(token_types.iter()).enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
                special_tokens.push((tok.clone(), id));
            }
            if (tok == "<|im_end|>" || tok == "<|endoftext|>") && !stop_tokens.contains(&id) {
                stop_tokens.push(id);
            }
        }
        // Longest match first so overlapping special tokens prefer the longest match.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut byte_to_token_id = [0u32; 256];
        for (byte_val, &ch) in byte_to_char.iter().enumerate() {
            let mut s = [0u8; 4];
            let key = ch.encode_utf8(&mut s);
            byte_to_token_id[byte_val] = *token_to_id.get(key).ok_or_else(|| {
                VulkanEngineError::Tokenizer(format!(
                    "missing single-byte BPE token for byte 0x{byte_val:02x} ('{key}')"
                ))
            })?;
        }

        let mut merge_table = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let Some((left, right)) = merge.split_once(' ') else {
                continue;
            };
            let Some(&left_id) = token_to_id.get(left) else {
                continue;
            };
            let Some(&right_id) = token_to_id.get(right) else {
                continue;
            };
            let mut combined = String::with_capacity(left.len() + right.len());
            combined.push_str(left);
            combined.push_str(right);
            if let Some(&merged_id) = token_to_id.get(&combined) {
                merge_table
                    .entry((left_id, right_id))
                    .or_insert((rank, merged_id));
            }
        }

        let pre_regex = Regex::new(QWEN2_PRETOKENIZE_REGEX).map_err(|e| {
            VulkanEngineError::Tokenizer(format!("failed to compile Qwen2 regex: {e}"))
        })?;

        Ok(Self {
            tokens,
            token_types,
            token_to_id,
            merge_table,
            special_tokens,
            byte_to_token_id,
            char_to_byte,
            pre_regex,
            eos_token_id,
            stop_tokens,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_tokens.contains(&id)
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Encodes text into token IDs. When `parse_special` is true, control and user-defined tokens
    /// such as `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` are emitted directly as special IDs.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_normal_span(text, &mut out)?;
            return Ok(out);
        }

        let mut pos = 0usize;
        let mut normal_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            for (special, id) in &self.special_tokens {
                if rest.starts_with(special.as_str()) {
                    matched = Some((special.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                if normal_start < pos {
                    self.encode_normal_span(&text[normal_start..pos], &mut out)?;
                }
                out.push(id);
                pos += len;
                normal_start = pos;
            } else {
                let ch_len = rest.chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }
        if normal_start < text.len() {
            self.encode_normal_span(&text[normal_start..], &mut out)?;
        }
        Ok(out)
    }

    /// Encodes the static Revision prompt prefix up to `<raw>` (for KV cache pinning in Ticket #9).
    pub fn encode_revision_prefix(
        &self,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<Vec<u32>> {
        let sys = build_revision_system_prompt(vocab, shift_enter_newlines);
        let prefix = format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n<raw>");
        self.encode(&prefix, true)
    }

    /// Encodes a complete `<raw>` Revision prompt safely: chat framing tokens are parsed as special,
    /// while the user transcript inside `<raw>...</raw>` is encoded literally (`parse_special = false`).
    pub fn encode_revision_prompt(
        &self,
        raw_transcript: &str,
        vocab: &PersonalVocabulary,
        shift_enter_newlines: bool,
    ) -> Result<Vec<u32>> {
        let mut ids = self.encode_revision_prefix(vocab, shift_enter_newlines)?;
        let transcript_ids = self.encode(raw_transcript, false)?;
        let suffix_ids = self.encode(REVISION_PROMPT_SUFFIX, true)?;
        ids.extend_from_slice(&transcript_ids);
        ids.extend_from_slice(&suffix_ids);
        Ok(ids)
    }

    /// Decodes token IDs into UTF-8 text, skipping control/special tokens and properly reassembling
    /// multi-token UTF-8 byte sequences (e.g. CJK characters split across BPE tokens).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_inner(ids, true)
    }

    /// Decodes token IDs including special token strings (useful for debugging).
    pub fn decode_with_special(&self, ids: &[u32]) -> String {
        self.decode_inner(ids, false)
    }

    fn decode_inner(&self, ids: &[u32], skip_special: bool) -> String {
        let mut raw_bytes = Vec::new();
        for &id in ids {
            let idx = id as usize;
            let Some(tok) = self.tokens.get(idx) else {
                continue;
            };
            let ty = self.token_types.get(idx).copied().unwrap_or(1);
            if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
                if !skip_special {
                    raw_bytes.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }

    fn encode_normal_span(&self, span: &str, out: &mut Vec<u32>) -> Result<()> {
        for m in self.pre_regex.find_iter(span) {
            let piece = m
                .map_err(|e| VulkanEngineError::Tokenizer(format!("regex match error: {e}")))?
                .as_str();
            if piece.is_empty() {
                continue;
            }
            self.bpe_encode_piece(piece, out);
        }
        Ok(())
    }

    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        // Fast path: check if entire mapped piece is already in vocab (common for single words/chars)
        let bytes = piece.as_bytes();
        if bytes.len() == 1 {
            out.push(self.byte_to_token_id[bytes[0] as usize]);
            return;
        }

        let mut word: Vec<u32> = bytes
            .iter()
            .map(|&b| self.byte_to_token_id[b as usize])
            .collect();

        loop {
            let mut best_rank = usize::MAX;
            let mut best_pos = None;
            let mut best_merged = 0u32;

            for i in 0..word.len().saturating_sub(1) {
                if let Some(&(rank, merged_id)) = self.merge_table.get(&(word[i], word[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = Some(i);
                        best_merged = merged_id;
                    }
                }
            }

            let Some(pos) = best_pos else {
                break;
            };
            word[pos] = best_merged;
            word.remove(pos + 1);
            if word.len() <= 1 {
                break;
            }
        }

        out.extend_from_slice(&word);
    }
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("valid unicode scalar");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}
