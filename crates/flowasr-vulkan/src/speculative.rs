//! Prompt-lookup n-gram copy-decoding drafter and bit-identical greedy speculative verifier.
//!
//! Dictation Revision preserves most of the `<raw>` transcript verbatim (fixing fillers,
//! punctuation, Personal Vocabulary casing, and localized Self-Corrections). By indexing the
//! `<raw>` transcript token span with a forward-tracking cursor, `PromptLookupDrafter` proposes
//! unchanged continuation spans of up to `max_draft_tokens` (default 15, verification batch
//! size <= 16) that are verified in a single batched WMMA GPU pass.

/// Configuration for prompt-lookup speculative copy-decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeConfig {
    /// Maximum number of draft tokens proposed per verification pass (default: 15, batch <= 16).
    pub max_draft_tokens: usize,
    /// Maximum n-gram length to match against the source transcript (default: 4).
    pub max_ngram: usize,
    /// Minimum n-gram length to match against the source transcript (default: 1).
    pub min_ngram: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            max_draft_tokens: 15,
            max_ngram: 4,
            min_ngram: 1,
        }
    }
}

/// Telemetry collected during a speculative (or standard) decode run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeculativeStats {
    pub enabled: bool,
    pub verify_steps: usize,
    pub fallback_single_steps: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub bonus_tokens: usize,
    pub acceptance_rate: f64,
    pub mean_tokens_per_step: f64,
}

/// Target model seam verified by [`run_speculative_greedy`].
pub trait SpeculativeTarget {
    type Error;

    /// Current active sequence length materialized in the KV cache.
    fn kv_seq_len(&self) -> usize;

    /// Runs a batched causal forward pass over `tokens`, appending them to the KV cache and
    /// returning one greedy argmax prediction per position (`out.len() == tokens.len()`).
    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<u32>, Self::Error>;

    /// Truncates the KV cache back to `new_len` on draft rejection or early stop.
    fn rollback_kv(&mut self, new_len: usize) -> Result<(), Self::Error>;
}

/// Prompt-lookup n-gram copy drafter with a forward-tracking cursor over the `<raw>` transcript.
pub struct PromptLookupDrafter<'a> {
    source_tokens: &'a [u32],
    config: SpeculativeConfig,
    cursor: usize,
    last_match_continuation: Option<usize>,
}

impl<'a> PromptLookupDrafter<'a> {
    pub fn new(source_tokens: &'a [u32], config: SpeculativeConfig) -> Self {
        Self {
            source_tokens,
            config,
            cursor: 0,
            last_match_continuation: None,
        }
    }

    /// Proposes up to `limit` continuation tokens from `source_tokens` matching the longest
    /// suffix n-gram of `generated`. Prefers the earliest match at or after `self.cursor`,
    /// falling back to earlier positions if none exists ahead of the cursor.
    pub fn draft(&mut self, generated: &[u32], limit: usize) -> Vec<u32> {
        self.last_match_continuation = None;
        let cap = limit.min(self.config.max_draft_tokens);
        if cap == 0 || generated.is_empty() || self.source_tokens.len() < 2 {
            return Vec::new();
        }

        let max_n = self
            .config
            .max_ngram
            .min(generated.len())
            .min(self.source_tokens.len() - 1);
        let min_n = self.config.min_ngram.max(1);
        if max_n < min_n {
            return Vec::new();
        }

        for n in (min_n..=max_n).rev() {
            let needle = &generated[generated.len() - n..];
            // A match at `pos` needs at least one continuation token at `pos + n`.
            let max_start = self.source_tokens.len() - n;
            let search_cursor = self.cursor.min(max_start);

            let matched_pos = find_subslice(
                &self.source_tokens[search_cursor..],
                needle,
                max_start - search_cursor,
            )
            .map(|rel| search_cursor + rel)
            .or_else(|| find_subslice(self.source_tokens, needle, search_cursor));

            if let Some(pos) = matched_pos {
                let cont_start = pos + n;
                let cont_end = (cont_start + cap).min(self.source_tokens.len());
                if cont_start < cont_end {
                    self.last_match_continuation = Some(cont_start);
                    return self.source_tokens[cont_start..cont_end].to_vec();
                }
            }
        }

        Vec::new()
    }

    /// Advances the forward-tracking cursor when drafted tokens are accepted by the target model.
    /// Leaves the cursor unchanged on zero acceptance so a rejected jump near the end of the
    /// transcript does not skip past remaining unchanged middle clauses.
    pub fn record_acceptance(&mut self, accepted_count: usize) {
        if accepted_count > 0 {
            if let Some(cont_start) = self.last_match_continuation {
                self.cursor = (cont_start + accepted_count).min(self.source_tokens.len());
            }
        }
        self.last_match_continuation = None;
    }
}

/// Finds the earliest index `i < search_limit` where `haystack[i..i + needle.len()] == needle`.
fn find_subslice(haystack: &[u32], needle: &[u32], search_limit: usize) -> Option<usize> {
    if needle.is_empty() || search_limit == 0 || haystack.len() < needle.len() {
        return None;
    }
    let end = search_limit.min(haystack.len() - needle.len() + 1);
    let first = needle[0];
    for i in 0..end {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
    }
    None
}

/// Executes greedy speculative copy-decoding with guaranteed bit-identical output to standard
/// autoregressive greedy decoding.
///
/// Precondition: the prompt has already been prefilled into `target`'s KV cache, and
/// `first_token` is the greedy argmax token predicted from the last prompt position (NOT yet
/// stored in the KV cache).
pub fn run_speculative_greedy<T: SpeculativeTarget>(
    target: &mut T,
    source_tokens: &[u32],
    first_token: u32,
    max_new_tokens: usize,
    config: SpeculativeConfig,
    is_stop: impl Fn(u32) -> bool,
) -> Result<(Vec<u32>, SpeculativeStats), T::Error> {
    let mut stats = SpeculativeStats {
        enabled: true,
        ..Default::default()
    };

    if max_new_tokens == 0 || is_stop(first_token) {
        return Ok((Vec::new(), stats));
    }

    let mut generated = Vec::with_capacity(max_new_tokens);
    generated.push(first_token);

    let mut drafter = PromptLookupDrafter::new(source_tokens, config);
    let mut kv_len = target.kv_seq_len();
    let mut pending_token = first_token;
    let mut batch = Vec::with_capacity(17);

    while generated.len() < max_new_tokens {
        let remaining = max_new_tokens - generated.len();
        // A verification batch `[pending_token, d_0..d_{k-1}]` can emit up to `k + 1` tokens
        // (all `k` accepted drafts plus 1 bonus token), so cap draft length to `remaining - 1`.
        let draft_limit = remaining.saturating_sub(1);
        let draft = drafter.draft(&generated, draft_limit);

        if draft.is_empty() {
            stats.fallback_single_steps += 1;
            let preds = target.verify_batch(&[pending_token])?;
            debug_assert_eq!(preds.len(), 1);
            kv_len += 1;

            let next = preds[0];
            if is_stop(next) {
                break;
            }
            generated.push(next);
            pending_token = next;
            continue;
        }

        stats.verify_steps += 1;
        stats.drafted_tokens += draft.len();

        batch.clear();
        batch.push(pending_token);
        batch.extend_from_slice(&draft);

        let preds = target.verify_batch(&batch)?;
        debug_assert_eq!(preds.len(), batch.len());

        let mut accepted = 0usize;
        let mut stopped = false;
        let mut mismatched = false;

        for (j, &draft_tok) in draft.iter().enumerate() {
            let target_tok = preds[j];
            if is_stop(target_tok) {
                target.rollback_kv(kv_len + 1 + j)?;
                drafter.record_acceptance(accepted);
                stopped = true;
                break;
            }

            generated.push(target_tok);

            if target_tok == draft_tok {
                accepted += 1;
                stats.accepted_tokens += 1;
                if generated.len() >= max_new_tokens {
                    target.rollback_kv(kv_len + 1 + j)?;
                    drafter.record_acceptance(accepted);
                    stopped = true;
                    break;
                }
            } else {
                // `target_tok` replaces rejected `draft_tok`; keep `pending_token` and the
                // `j` previously accepted draft tokens in KV cache, discarding `draft[j..]`.
                target.rollback_kv(kv_len + 1 + j)?;
                kv_len += 1 + j;
                drafter.record_acceptance(accepted);
                pending_token = target_tok;
                mismatched = true;
                break;
            }
        }

        if stopped {
            break;
        }

        if !mismatched {
            // Every draft token matched; KV cache already holds `[pending_token, draft..]` cleanly!
            drafter.record_acceptance(accepted);
            kv_len += 1 + draft.len();

            if generated.len() >= max_new_tokens {
                break;
            }

            let bonus = preds[draft.len()];
            if is_stop(bonus) {
                break;
            }
            stats.bonus_tokens += 1;
            generated.push(bonus);
            pending_token = bonus;
        }
    }

    if stats.drafted_tokens > 0 {
        stats.acceptance_rate = (stats.accepted_tokens as f64) / (stats.drafted_tokens as f64);
    }
    let total_steps = stats.verify_steps + stats.fallback_single_steps;
    let decoded_after_prefill = generated.len().saturating_sub(1);
    if total_steps > 0 {
        stats.mean_tokens_per_step = (decoded_after_prefill as f64) / (total_steps as f64);
    }

    Ok((generated, stats))
}
