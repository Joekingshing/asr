use flowasr_vulkan::speculative::{
    run_speculative_greedy, PromptLookupDrafter, SpeculativeConfig, SpeculativeTarget,
};

/// Deterministic oracle language model backed by a known target token sequence.
///
/// Models an exact autoregressive KV cache: feeding token `t` at position `pos` stores `(pos, t)`
/// into `kv_history`, and predicting at `pos` returns `target[pos - prompt_len]` if the entire
/// history matches the expected prefix (otherwise returns a deterministic mismatch token that
/// depends on the diverged history, catching any stale/un-rolled-back KV cache entry!).
struct ExactSequenceOracle {
    prompt_len: usize,
    target_tokens: Vec<u32>,
    eos_token: u32,
    kv_history: Vec<u32>,
    batch_calls: usize,
}

impl ExactSequenceOracle {
    fn new(prompt_len: usize, target_tokens: Vec<u32>, eos_token: u32) -> Self {
        Self {
            prompt_len,
            target_tokens,
            eos_token,
            kv_history: vec![0; prompt_len],
            batch_calls: 0,
        }
    }
}

impl SpeculativeTarget for ExactSequenceOracle {
    type Error = String;

    fn kv_seq_len(&self) -> usize {
        self.kv_history.len()
    }

    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        self.batch_calls += 1;
        let mut preds = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            self.kv_history.push(tok);
            let gen_len = self.kv_history.len() - self.prompt_len;
            let prefix_matches = gen_len <= self.target_tokens.len()
                && self.kv_history[self.prompt_len..] == self.target_tokens[..gen_len];
            let next = if prefix_matches {
                if gen_len < self.target_tokens.len() {
                    self.target_tokens[gen_len]
                } else {
                    self.eos_token
                }
            } else {
                9000 + (tok % 97)
            };
            preds.push(next);
        }
        Ok(preds)
    }

    fn rollback_kv(&mut self, new_len: usize) -> Result<(), String> {
        if new_len > self.kv_history.len() {
            return Err(format!(
                "invalid rollback from {} to {}",
                self.kv_history.len(),
                new_len
            ));
        }
        self.kv_history.truncate(new_len);
        Ok(())
    }
}

#[test]
fn verbatim_copy_drafts_and_verifies_in_far_fewer_passes_with_bit_identical_tokens() {
    let source: Vec<u32> = (100..124).collect();
    let mut target = source.clone();
    target.push(900);
    let eos = 151645;
    let prompt_len = 290;

    let mut oracle = ExactSequenceOracle::new(prompt_len, target.clone(), eos);
    let (got, stats) = run_speculative_greedy(
        &mut oracle,
        &source,
        target[0],
        64,
        SpeculativeConfig {
            max_draft_tokens: 15,
            max_ngram: 4,
            min_ngram: 1,
        },
        |t| t == eos,
    )
    .expect("speculative decode");

    assert_eq!(got, target, "must be 100% bit-identical to target sequence");
    assert!(stats.enabled);
    assert!(
        stats.accepted_tokens >= 20,
        "expected high acceptance on verbatim copy, got {stats:?}"
    );
    assert!(
        oracle.batch_calls <= 4,
        "expected <= 4 GPU passes for 25-token copy (vs 25 autoregressive), got {}",
        oracle.batch_calls
    );
}

#[test]
fn mid_sentence_self_correction_and_repeated_punctuation_rolls_back_kv_and_tracks_forward_cursor() {
    let source = vec![10, 11, 12, 13, 50, 20, 21, 22, 23, 50, 30, 50, 12, 14, 31];
    let target = vec![10, 11, 12, 14, 50, 20, 21, 22, 23, 99];
    let eos = 151645;
    let prompt_len = 290;

    let mut oracle = ExactSequenceOracle::new(prompt_len, target.clone(), eos);
    let (got, stats) = run_speculative_greedy(
        &mut oracle,
        &source,
        target[0],
        64,
        SpeculativeConfig::default(),
        |t| t == eos,
    )
    .expect("speculative decode with self-correction");

    assert_eq!(
        got, target,
        "self-corrected sentence must match bit-identically"
    );
    assert!(
        stats.accepted_tokens >= 6,
        "forward cursor should match both copied spans (accepted >= 6), got {stats:?}"
    );
    assert!(
        oracle.batch_calls < target.len(),
        "speculative passes ({}) should be fewer than autoregressive steps ({})",
        oracle.batch_calls,
        target.len()
    );
}

#[test]
fn handles_zero_acceptance_early_eos_and_max_new_tokens_exact_boundaries() {
    let source = vec![10, 11, 12, 13, 14];
    let target = vec![10, 888, 889];
    let eos = 151645;
    let mut oracle = ExactSequenceOracle::new(100, target.clone(), eos);
    let (got, stats) = run_speculative_greedy(
        &mut oracle,
        &source,
        target[0],
        16,
        SpeculativeConfig::default(),
        |t| t == eos,
    )
    .expect("zero-acceptance decode");
    assert_eq!(got, target);
    assert_eq!(stats.accepted_tokens, 0);

    let target_early_eos = vec![10, 11, 12];
    let mut oracle_eos = ExactSequenceOracle::new(100, target_early_eos.clone(), eos);
    let (got_eos, _) = run_speculative_greedy(
        &mut oracle_eos,
        &source,
        target_early_eos[0],
        16,
        SpeculativeConfig::default(),
        |t| t == eos,
    )
    .expect("early EOS inside draft");
    assert_eq!(got_eos, target_early_eos);

    let mut oracle_cap = ExactSequenceOracle::new(100, source.clone(), eos);
    let (got_cap, _) = run_speculative_greedy(
        &mut oracle_cap,
        &source,
        source[0],
        3,
        SpeculativeConfig::default(),
        |t| t == eos,
    )
    .expect("max_new_tokens cap");
    assert_eq!(got_cap, vec![10, 11, 12]);

    let mut oracle_empty = ExactSequenceOracle::new(100, vec![], eos);
    let (got_empty, _) = run_speculative_greedy(
        &mut oracle_empty,
        &source,
        eos,
        16,
        SpeculativeConfig::default(),
        |t| t == eos,
    )
    .expect("immediate EOS");
    assert!(got_empty.is_empty());
    assert_eq!(oracle_empty.batch_calls, 0);
}

#[test]
fn prompt_lookup_drafter_prefers_longest_ngram_and_respects_draft_limit() {
    let source = vec![1, 2, 3, 40, 41, 9, 2, 3, 50, 51, 52, 53];
    let mut drafter = PromptLookupDrafter::new(
        &source,
        SpeculativeConfig {
            max_draft_tokens: 8,
            max_ngram: 4,
            min_ngram: 1,
        },
    );

    let draft = drafter.draft(&[9, 2, 3], 3);
    assert_eq!(draft, vec![50, 51, 52]);
}
