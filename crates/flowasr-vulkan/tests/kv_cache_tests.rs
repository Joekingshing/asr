use flowasr_vulkan::kv_cache::KvSequenceState;
use flowasr_vulkan::tokenizer::PersonalVocabulary;

#[test]
fn pinned_prefix_supports_zero_copy_rollback_and_invalidates_on_vocab_newline_or_overwrite() {
    let mut kv = KvSequenceState::new(2048);
    let vocab_a = PersonalVocabulary::default();
    let vocab_b = PersonalVocabulary::new(["FlowASR", "Vulkan"]);

    assert_eq!(kv.pinned_prefix_len(), 0);
    assert!(!kv.matches_pinned_prefix(&vocab_a, false));

    // Prefill 290 static system+prefix tokens and pin them for vocab_a (single-line)
    let prefix_a: Vec<u32> = (1..=290).collect();
    assert_eq!(kv.advance(prefix_a.len()).unwrap(), 0);
    kv.pin_current_prefix(vocab_a.clone(), false, prefix_a.clone())
        .expect("pin prefix A");
    assert_eq!(kv.pinned_prefix_len(), 290);
    assert!(kv.matches_pinned_prefix(&vocab_a, false));
    assert!(!kv.matches_pinned_prefix(&vocab_a, true));
    assert!(!kv.matches_pinned_prefix(&vocab_b, false));
    assert_eq!(kv.pinned_tokens(), prefix_a.as_slice());

    // Simulate Revision 1: 30 dynamic prompt tokens + 15 generated tokens, then rollback to pin
    assert_eq!(kv.advance(30).unwrap(), 290);
    assert_eq!(kv.advance(15).unwrap(), 320);
    assert_eq!(kv.seq_len(), 335);

    // Speculative rollback inside dynamic region preserves pin
    kv.truncate(325).expect("speculative rollback above pin");
    assert!(kv.matches_pinned_prefix(&vocab_a, false));

    // Rollback to pinned prefix for Revision 2 -> instant O(1) reset to 290, pin preserved!
    assert_eq!(kv.rollback_to_pinned().expect("rollback to pin"), 290);
    assert_eq!(kv.seq_len(), 290);
    assert!(kv.matches_pinned_prefix(&vocab_a, false));

    // Personal Vocabulary changes to vocab_b -> cache miss -> invalidate & re-pin
    assert!(!kv.matches_pinned_prefix(&vocab_b, false));
    kv.invalidate_pin();
    assert_eq!(kv.seq_len(), 0);
    assert_eq!(kv.pinned_prefix_len(), 0);

    let prefix_b: Vec<u32> = (1000..1260).collect();
    assert_eq!(kv.advance(prefix_b.len()).unwrap(), 0);
    kv.pin_current_prefix(vocab_b.clone(), true, prefix_b)
        .expect("pin prefix B");
    assert_eq!(kv.pinned_prefix_len(), 260);
    assert!(kv.matches_pinned_prefix(&vocab_b, true));
    assert!(!kv.matches_pinned_prefix(&vocab_b, false));
    assert!(!kv.matches_pinned_prefix(&vocab_a, true));

    // Truncating BELOW the pinned boundary or calling clear() must invalidate the pin so
    // non-Revision prompts overwriting slot 0 can never leave a stale pin behind!
    kv.truncate(100).expect("truncate below pin");
    assert_eq!(kv.pinned_prefix_len(), 0);
    assert!(!kv.matches_pinned_prefix(&vocab_b, true));
}
