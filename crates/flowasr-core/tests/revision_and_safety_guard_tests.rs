use flowasr_core::config::AppConfig;
use flowasr_core::diff::{plan_buffer_diff, plan_minimal_diff, DiffEdit};
use flowasr_core::domain::{
    InjectedBuffer, PersonalVocabulary, RevisionOutput, SafetyGuardEvent, Segment, SessionPhase,
    StreamingUpdate, TriggerKey, FLOWASR_INJECT_MAGIC,
};
use flowasr_core::session::DictationController;
use flowasr_core::testing::{FakeDesktopHost, FakeInferenceBackend, StaticRevisionEngine};
use flowasr_core::text::{
    format_revision_text, is_session_clear_self_correction, normalize_personal_vocabulary,
    parse_revision_sentinel,
};
use flowasr_core::traits::{InferenceError, RevisionEngine, SecondPassAsr};
use std::sync::{Arc, Mutex};

#[test]
fn minimal_diff_computes_exact_grapheme_backspaces_for_chinese_english_and_emoji_surrogates() {
    // Cross-clause Chinese Revision: unchanged prefix "把这个按钮改成" (7 graphemes) untouched.
    let edit = plan_minimal_diff(
        "把这个按钮改成蓝色，点击弹出一个确认框",
        "把这个按钮改成绿色，点击弹出一个确认框。",
    );
    assert_eq!(
        edit,
        DiffEdit {
            common_prefix_graphemes: 7,
            backspaces: 12,
            replacement_suffix: "绿色，点击弹出一个确认框。".to_string(),
        }
    );

    // Non-BMP emoji (2 UTF-16 code units, 1 grapheme) must count as 1 Backspace, never 2!
    let emoji_edit = plan_minimal_diff("Hi 🚀!", "Hi 🎉!");
    assert_eq!(
        emoji_edit,
        DiffEdit {
            common_prefix_graphemes: 3,
            backspaces: 2, // '🚀' + '!' = 2 graphemes (NOT 3 UTF-16 code units)
            replacement_suffix: "🎉!".to_string(),
        }
    );

    // Multi-codepoint ZWJ family emoji is a single extended grapheme cluster = 1 Backspace.
    let zwj_edit = plan_minimal_diff("Team 👨‍👩‍👧‍👦 ok", "Team 🚀 ok");
    assert_eq!(
        zwj_edit,
        DiffEdit {
            common_prefix_graphemes: 5,
            backspaces: 4, // "👨‍👩‍👧‍👦" + ' ' + 'o' + 'k' = 4 graphemes
            replacement_suffix: "🚀 ok".to_string(),
        }
    );

    // Identical text is a zero-backspace no-op.
    let noop = plan_minimal_diff("今天天气不错。", "今天天气不错。");
    assert!(noop.is_empty());
    assert_eq!(noop.backspaces, 0);
    assert_eq!(noop.replacement_suffix, "");

    // Pure append needs 0 Backspaces.
    let append = plan_minimal_diff("今天天气不错", "今天天气不错。");
    assert_eq!(append.backspaces, 0);
    assert_eq!(append.replacement_suffix, "。");

    // Full clear against InjectedBuffer emits exact grapheme count backspaces and empty suffix.
    let mut buf = InjectedBuffer::new();
    buf.push_str("你好 🚀");
    let clear = plan_buffer_diff(&buf, "");
    assert_eq!(
        clear,
        DiffEdit {
            common_prefix_graphemes: 0,
            backspaces: 4, // '你', '好', ' ', '🚀'
            replacement_suffix: String::new(),
        }
    );
}

#[test]
fn personal_vocabulary_normalizer_enforces_exact_casing_and_hyphenation_without_false_positives() {
    let vocab = PersonalVocabulary::default();

    // Exact benchmark case #4 with missed model capitalization and spaced/hyphenated terms.
    let raw = "我想用 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs 的时候不要吞文字。";
    assert_eq!(
        normalize_personal_vocabulary(raw, &vocab),
        "我想用 Rust 写一个类似 Typeless 的本地 ASR 工具，在 Antigravity 里用 grill-with-docs 的时候不要吞文字。"
    );

    // Works with Chinese directly adjacent (no ASCII spaces), hyphens, underscores, mixed case,
    // and prefers longest match ("FlowASR" over "ASR") on "flow asr" / "flow-asr".
    assert_eq!(
        normalize_personal_vocabulary("用sherpa onnx和flow asr以及anti-gravity与FLOW_ASR", &vocab),
        "用sherpa-onnx和FlowASR以及Antigravity与FlowASR"
    );

    // Must NOT corrupt unrelated English words containing vocabulary terms as substrings.
    assert_eq!(
        normalize_personal_vocabulary("trust the rusty laser pipeline", &vocab),
        "trust the rusty laser pipeline"
    );

    // Must NOT merge across punctuation or newlines.
    assert_eq!(
        normalize_personal_vocabulary("anti, gravity\nflow\nasr", &vocab),
        "anti, gravity\nflow\nASR"
    );

    // Custom user terms with punctuation/dots/plus signs preserve exact spelling.
    let custom = PersonalVocabulary::new(["Qwen3-1.7B", "llama.cpp", "C++", "VS Code"]);
    assert_eq!(
        normalize_personal_vocabulary("在 vs-code 里用 c++ 跑 qwen3 1.7b 和 llama.cpp", &custom),
        "在 VS Code 里用 C++ 跑 Qwen3-1.7B 和 llama.cpp"
    );
}

#[test]
fn single_line_formatter_inlines_spoken_lists_by_default_and_preserves_breaks_for_shift_enter() {
    let spoken_list = "我想要三个功能：\r\n1. 支持单键快捷键\n2. 开机自启动开关\n\n3. 延迟在一秒以内\n";

    // Default single-line safe mode: zero '\n' and zero '\r'; spoken list rendered cleanly inline.
    let inline = format_revision_text(spoken_list, false);
    assert!(!inline.contains('\n'));
    assert!(!inline.contains('\r'));
    assert_eq!(
        inline,
        "我想要三个功能：1. 支持单键快捷键 2. 开机自启动开关 3. 延迟在一秒以内"
    );

    // Chinese comma/period followed by newline joins cleanly without awkward extra ASCII space.
    assert_eq!(
        format_revision_text("第一项，\n第二项。\r\n第三项", false),
        "第一项，第二项。第三项"
    );

    // English multi-line text joins with a single space.
    assert_eq!(
        format_revision_text("  Hello\r\n\r\nWorld  ", false),
        "Hello World"
    );

    // When shift_enter_newlines = true, preserves normalized '\n' (no '\r') for Shift+Enter injection.
    let multiline = format_revision_text(spoken_list, true);
    assert!(!multiline.contains('\r'));
    assert_eq!(
        multiline,
        "我想要三个功能：\n1. 支持单键快捷键\n2. 开机自启动开关\n3. 延迟在一秒以内"
    );
}

#[test]
fn clear_sentinel_and_session_clear_self_correction_distinguish_full_cancel_from_partial_edits() {
    // Model [CLEAR] sentinel detection handles whitespace, casing, and accidental punctuation.
    assert_eq!(parse_revision_sentinel("[CLEAR]"), RevisionOutput::Clear);
    assert_eq!(parse_revision_sentinel("  [clear]。\n"), RevisionOutput::Clear);
    assert_eq!(
        parse_revision_sentinel("正常文本。"),
        RevisionOutput::Text("正常文本。".to_string())
    );

    // Explicit full-session clear Self-Correction phrases trigger deterministic fallback.
    for phrase in [
        "明天下午三点开个会讨论一下架构，算了全删掉不要了",
        "明天下午三点开会，算了，全删掉，不要了！",
        "全删掉不要了",
        "明天开会 全删掉不要了。",
        "把这个按钮改成蓝色，算了全删掉吧",
        "明天开会，算了不要了。",
        "明天开会，整句删掉",
        "明天开会，全部清空。",
        "schedule a meeting tomorrow, never mind delete everything.",
    ] {
        assert!(
            is_session_clear_self_correction(phrase),
            "expected session-clear Self-Correction detection for: {phrase}"
        );
    }

    // Partial Self-Correction, item drops, and normal coding prompts MUST NOT trigger session clear.
    for keep in [
        "把这个按钮改成蓝色，点击弹出一个确认框，不对，改成绿色吧",
        "嗯那个帮我把这个文档发给张三，不不不，发给李四，然后顺便抄送一下王五",
        "我想买苹果，香蕉，还有橘子，哦不要香蕉了",
        "帮我用 Rust 写一个快速排序函数，时间复杂度尽量低一点",
        "帮我把临时文件全删掉",
        "帮我把旧代码全部删除",
        "今天天气不错我们去散步吧",
    ] {
        assert!(
            !is_session_clear_self_correction(keep),
            "must NOT false-positive session-clear Self-Correction on: {keep}"
        );
    }
}

struct FnRevisionEngine<F> {
    inputs: Arc<Mutex<Vec<String>>>,
    func: F,
}

impl<F> FnRevisionEngine<F>
where
    F: Fn(&str) -> RevisionOutput + Send + Sync,
{
    fn new(inputs: Arc<Mutex<Vec<String>>>, func: F) -> Self {
        Self { inputs, func }
    }
}

impl<F> RevisionEngine for FnRevisionEngine<F>
where
    F: Fn(&str) -> RevisionOutput + Send + Sync,
{
    fn warm_system_prompt(
        &self,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<(), InferenceError> {
        Ok(())
    }

    fn revise(
        &self,
        raw_transcript: &str,
        _vocab: &PersonalVocabulary,
        _shift_enter_newlines: bool,
    ) -> Result<RevisionOutput, InferenceError> {
        self.inputs
            .lock()
            .unwrap()
            .push(raw_transcript.to_string());
        Ok((self.func)(raw_transcript))
    }
}

struct StaticSecondPassAsr {
    transcript: String,
}

impl SecondPassAsr for StaticSecondPassAsr {
    fn transcribe_segment(
        &self,
        _pcm_16k: &[f32],
        _vocab: &PersonalVocabulary,
        _live_stream_hint: Option<&str>,
    ) -> Result<String, InferenceError> {
        Ok(self.transcript.clone())
    }
}

#[test]
fn segment_revision_applies_minimal_diff_backspaces_personal_vocab_and_single_line_safety() {
    let config = AppConfig {
        typing_pace_ms: 0,
        shift_enter_newlines: false,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let revision_inputs = Arc::new(Mutex::new(Vec::new()));

    let live_text = "我想用 🚀 rust 写一个类似 typeless 的本地 asr 工具，在 anti gravity 里用 grill with docs";
    let backend = FakeInferenceBackend::new()
        .with_second_pass(Box::new(StaticSecondPassAsr {
            transcript: live_text.to_string(),
        }))
        .with_revision(Box::new(FnRevisionEngine::new(
            Arc::clone(&revision_inputs),
            |_raw| {
                // Simulate a model that forgot Personal Vocabulary casing/hyphenation AND emitted a newline.
                RevisionOutput::Text(
                    "我想用 🚀 rust 写一个类似 typeless 的本地 asr 工具，\n在 anti gravity 里用 grill with docs。"
                        .to_string(),
                )
            },
        )));

    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: live_text.to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 160],
            live_stream_text: live_text.to_string(),
        }),
        audio_level: 0.4,
        ..StreamingUpdate::default()
    });

    let mut controller =
        DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("pump and revise segment");

    let expected = "我想用 🚀 Rust 写一个类似 Typeless 的本地 ASR 工具，在 Antigravity 里用 grill-with-docs。";
    let expected_diff = plan_minimal_diff(live_text, expected);

    let input = host.input_box_snapshot();
    assert_eq!(input.text(), expected);
    assert_eq!(input.raw_enter_count(), 0);
    assert_eq!(input.shift_enter_count(), 0);
    // Prefix "我想用 🚀 " (6 graphemes, including 2-UTF16-unit 🚀!) MUST remain untouched!
    assert_eq!(expected_diff.common_prefix_graphemes, 6);
    assert_eq!(
        input.backspace_count(),
        expected_diff.backspaces,
        "must emit exact minimal grapheme Backspaces without touching unchanged prefix"
    );

    let active = controller.active_session().expect("session still listening");
    assert_eq!(active.phase, SessionPhase::Listening);
    assert_eq!(active.injected_buffer.as_str(), expected);
    assert_eq!(active.segments_completed, 1);
    assert_eq!(revision_inputs.lock().unwrap().len(), 1);
}

#[test]
fn revision_respects_shift_enter_newlines_config_and_never_emits_bare_enter() {
    let config = AppConfig {
        typing_pace_ms: 0,
        shift_enter_newlines: true,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = FakeInferenceBackend::with_live_stream_deltas(["功能清单第一单键触发第二自动启动"])
        .with_revision(Box::new(StaticRevisionEngine {
            output: RevisionOutput::Text("功能清单：\r\n1. 单键触发\n2. 自动启动".to_string()),
        }));

    let mut controller =
        DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start");
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("pump live stream");

    // Stop dictation -> triggers session-end Revision.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 200);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 230);
    controller.drain_events(&host).expect("stop and revise");

    let input = host.input_box_snapshot();
    assert_eq!(input.text(), "功能清单：\n1. 单键触发\n2. 自动启动");
    assert_eq!(input.raw_enter_count(), 0);
    assert_eq!(input.shift_enter_count(), 2);
    assert_eq!(
        controller
            .last_completed_session()
            .expect("completed")
            .injected_buffer
            .as_str(),
        "功能清单：\n1. 单键触发\n2. 自动启动"
    );
}

#[test]
fn cross_segment_self_correction_revises_earlier_segment_and_strips_correction_segment() {
    let config = AppConfig {
        typing_pace_ms: 0,
        shift_enter_newlines: false,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    // Pre-existing text in the terminal before dictation starts MUST remain untouched.
    host.seed_existing_input_text("> ");

    let revision_inputs = Arc::new(Mutex::new(Vec::new()));
    let backend = FakeInferenceBackend::new().with_revision(Box::new(FnRevisionEngine::new(
        Arc::clone(&revision_inputs),
        |raw| {
            if raw.contains("不对，改成绿色吧") {
                RevisionOutput::Text("把这个按钮改成绿色，点击弹出一个确认框。".to_string())
            } else {
                RevisionOutput::Text("把这个按钮改成蓝色，点击弹出一个确认框。".to_string())
            }
        },
    )));

    // Segment 1: initial dictated Segment followed by a ~0.8 s pause.
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "把这个按钮改成蓝色，点击弹出一个确认框".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 160],
            live_stream_text: "把这个按钮改成蓝色，点击弹出一个确认框".to_string(),
        }),
        audio_level: 0.5,
        ..StreamingUpdate::default()
    });
    // Segment 2 (same Dictation Session): spoken Self-Correction overriding "蓝色" -> "绿色".
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "不对，改成绿色吧".to_string(),
        completed_segment: None,
        audio_level: 0.4,
        ..StreamingUpdate::default()
    });
    backend.streaming_factory().set_flush_segment(Some(Segment {
        index: 1,
        audio_pcm_16k: vec![0.1; 160],
        live_stream_text: "不对，改成绿色吧".to_string(),
    }));

    let mut controller =
        DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start");

    // Drive Segment 1 and verify punctuation append used 0 Backspaces.
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("segment 1");
    assert_eq!(
        host.input_box_snapshot().text(),
        "> 把这个按钮改成蓝色，点击弹出一个确认框。"
    );
    assert_eq!(host.input_box_snapshot().backspace_count(), 0);

    // Drive Segment 2 Live Stream, then stop session to run cross-segment Self-Correction Revision.
    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("segment 2 live");
    assert_eq!(
        host.input_box_snapshot().text(),
        "> 把这个按钮改成蓝色，点击弹出一个确认框。不对，改成绿色吧"
    );

    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 500);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 530);
    controller.drain_events(&host).expect("stop and revise");

    let input = host.input_box_snapshot();
    assert_eq!(input.text(), "> 把这个按钮改成绿色，点击弹出一个确认框。");
    // "把这个按钮改成" (7 graphemes) stayed untouched; remaining 21 graphemes
    // ("蓝色，点击弹出一个确认框。不对，改成绿色吧") were minimally backspaced.
    assert_eq!(input.backspace_count(), 21);
    assert_eq!(input.raw_enter_count(), 0);

    let inputs = revision_inputs.lock().unwrap();
    assert_eq!(inputs.len(), 2);
    assert_eq!(
        inputs[1],
        "把这个按钮改成蓝色，点击弹出一个确认框。不对，改成绿色吧"
    );

    let finished = controller.last_completed_session().expect("finished");
    assert_eq!(
        finished.injected_buffer.as_str(),
        "把这个按钮改成绿色，点击弹出一个确认框。"
    );
    assert_eq!(finished.segments_completed, 2);
}

#[test]
fn clear_sentinel_and_fallback_self_correction_clear_only_current_session_injected_buffer() {
    // 1. Model returns "[CLEAR]" sentinel across segments, then user dictates a fresh sentence.
    {
        let config = AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        };
        let host = Arc::new(FakeDesktopHost::new());
        host.seed_existing_input_text("Prompt: ");

        let revision_inputs = Arc::new(Mutex::new(Vec::new()));
        let backend = FakeInferenceBackend::new().with_revision(Box::new(FnRevisionEngine::new(
            Arc::clone(&revision_inputs),
            |raw| {
                if raw.contains("算了全删掉不要了") {
                    RevisionOutput::Text("[CLEAR]".to_string())
                } else if raw == "重新开始" {
                    RevisionOutput::Text("重新开始。".to_string())
                } else {
                    RevisionOutput::Text(format!("{raw}。"))
                }
            },
        )));

        backend.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: "明天下午三点开会".to_string(),
            completed_segment: Some(Segment {
                index: 0,
                audio_pcm_16k: vec![0.1; 160],
                live_stream_text: "明天下午三点开会".to_string(),
            }),
            audio_level: 0.4,
            ..StreamingUpdate::default()
        });
        backend.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: "算了全删掉不要了".to_string(),
            completed_segment: Some(Segment {
                index: 1,
                audio_pcm_16k: vec![0.1; 160],
                live_stream_text: "算了全删掉不要了".to_string(),
            }),
            audio_level: 0.4,
            ..StreamingUpdate::default()
        });
        backend.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: "重新开始".to_string(),
            completed_segment: Some(Segment {
                index: 2,
                audio_pcm_16k: vec![0.1; 160],
                live_stream_text: "重新开始".to_string(),
            }),
            audio_level: 0.4,
            ..StreamingUpdate::default()
        });

        let mut controller =
            DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");
        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("start");

        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("seg 1");
        assert_eq!(host.input_box_snapshot().text(), "Prompt: 明天下午三点开会。");

        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("seg 2 clear");
        // Entire session InjectedBuffer cleared (9 + 8 = 17 backspaces); pre-existing "Prompt: " intact!
        assert_eq!(host.input_box_snapshot().text(), "Prompt: ");
        assert_eq!(host.input_box_snapshot().backspace_count(), 17);
        assert!(controller
            .active_session()
            .expect("active")
            .injected_buffer
            .is_empty());

        // Subsequent dictation in the same session starts fresh without the cleared sentence.
        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("seg 3 fresh");
        assert_eq!(host.input_box_snapshot().text(), "Prompt: 重新开始。");
        assert_eq!(revision_inputs.lock().unwrap().last().unwrap(), "重新开始");
    }

    // 2. Deterministic session-clear Self-Correction fallback clears InjectedBuffer even when the model misses [CLEAR].
    {
        let config = AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        };
        let host = Arc::new(FakeDesktopHost::new());
        host.seed_existing_input_text("$ ");

        let backend = FakeInferenceBackend::with_live_stream_deltas(["明天开会，全删掉不要了"])
            .with_revision(Box::new(StaticRevisionEngine {
                // Model forgot to output [CLEAR]!
                output: RevisionOutput::Text("明天开会，全删掉不要了。".to_string()),
            }));

        let mut controller =
            DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");
        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("start");

        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("live");
        assert_eq!(host.input_box_snapshot().text(), "$ 明天开会，全删掉不要了");

        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 200);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 230);
        controller.drain_events(&host).expect("stop and fallback clear");

        assert_eq!(host.input_box_snapshot().text(), "$ ");
        assert_eq!(host.input_box_snapshot().backspace_count(), 11);
        assert!(controller
            .last_completed_session()
            .expect("finished")
            .injected_buffer
            .is_empty());
    }
}

#[test]
fn safety_guard_cancels_queued_revision_for_all_three_triggers_and_protects_user_text() {
    for trigger in [
        SafetyGuardEvent::PhysicalKeyPressed,
        SafetyGuardEvent::MouseInteraction,
        SafetyGuardEvent::ForegroundWindowChanged,
    ] {
        // Test BOTH when the controller drains the SafetyGuardTriggered event before Revision
        // AND when the host atomic cancel flag races ahead of event draining!
        for drain_before_revision in [true, false] {
            let config = AppConfig {
                typing_pace_ms: 0,
                ..AppConfig::default()
            };
            let host = Arc::new(FakeDesktopHost::new());
            let backend = FakeInferenceBackend::new().with_revision(Box::new(StaticRevisionEngine {
                output: RevisionOutput::Text("把这个按钮改成绿色。".to_string()),
            }));
            backend.streaming_factory().enqueue_update(StreamingUpdate {
                live_stream_delta: "把这个按钮改成蓝色".to_string(),
                completed_segment: None,
                audio_level: 0.4,
                ..StreamingUpdate::default()
            });
            backend.streaming_factory().enqueue_update(StreamingUpdate {
                live_stream_delta: String::new(),
                completed_segment: Some(Segment {
                    index: 0,
                    audio_pcm_16k: vec![0.1; 160],
                    live_stream_text: "把这个按钮改成蓝色".to_string(),
                }),
                audio_level: 0.0,
                ..StreamingUpdate::default()
            });

            let mut controller =
                DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");
            host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
            host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
            controller.drain_events(&host).expect("start");

            // Frame 1 injects Live Stream text.
            host.push_audio_frame(vec![0.1; 160]);
            controller.pump_audio().expect("live stream");
            assert_eq!(host.input_box_snapshot().text(), "把这个按钮改成蓝色");

            // Trigger Safety Guard via the real seam condition under test.
            match trigger {
                SafetyGuardEvent::PhysicalKeyPressed => {
                    let decision = host.press_physical_key(0x58, 100); // physical 'X'
                    assert!(
                        !decision.suppress_os_key,
                        "physical typing must never be suppressed by Safety Guard"
                    );
                    // Simulate user's physical key landing in the target box.
                    host.seed_existing_input_text("X");
                }
                SafetyGuardEvent::MouseInteraction => {
                    assert!(host.trigger_mouse_interaction().is_some());
                }
                SafetyGuardEvent::ForegroundWindowChanged => {
                    assert!(host.trigger_foreground_window_change().is_some());
                }
            }

            if drain_before_revision {
                controller.drain_events(&host).expect("drain safety guard");
            }

            // Frame 2 completes the segment and attempts Revision -> MUST emit ZERO Backspaces!
            host.push_audio_frame(vec![0.1; 160]);
            controller.pump_audio().expect("segment revision aborted");

            let expected_screen = if trigger == SafetyGuardEvent::PhysicalKeyPressed {
                "把这个按钮改成蓝色X"
            } else {
                "把这个按钮改成蓝色"
            };
            let input = host.input_box_snapshot();
            assert_eq!(
                input.text(),
                expected_screen,
                "trigger={trigger:?}, drain_before={drain_before_revision}: user text must be untouched"
            );
            assert_eq!(
                input.backspace_count(),
                0,
                "trigger={trigger:?}, drain_before={drain_before_revision}: zero Backspaces allowed"
            );
            assert!(
                controller
                    .active_session()
                    .expect("session still tracked")
                    .safety_guard_tripped
            );
            assert_eq!(
                controller
                    .active_session()
                    .expect("active")
                    .injected_buffer
                    .as_str(),
                "把这个按钮改成蓝色"
            );

            // Stopping the session afterward must also emit ZERO Backspaces.
            host.press_physical_key(TriggerKey::RightAlt.vk_code(), 300);
            host.release_physical_key(TriggerKey::RightAlt.vk_code(), 330);
            controller.drain_events(&host).expect("stop");
            assert_eq!(host.input_box_snapshot().backspace_count(), 0);
            assert_eq!(host.input_box_snapshot().text(), expected_screen);
        }
    }
}

#[test]
fn safety_guard_aborts_mid_backspace_batch_for_all_triggers_and_keeps_injected_buffer_consistent() {
    for trigger in [
        SafetyGuardEvent::PhysicalKeyPressed,
        SafetyGuardEvent::MouseInteraction,
        SafetyGuardEvent::ForegroundWindowChanged,
    ] {
        let config = AppConfig {
            typing_pace_ms: 0,
            ..AppConfig::default()
        };
        let host = Arc::new(FakeDesktopHost::new());
        let backend = FakeInferenceBackend::new().with_revision(Box::new(StaticRevisionEngine {
            // Wants to backspace 12 graphemes ("蓝色，点击弹出一个确认框") and type replacement.
            output: RevisionOutput::Text("把这个按钮改成绿色，点击弹出一个确认框。".to_string()),
        }));
        backend.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: "把这个按钮改成蓝色，点击弹出一个确认框".to_string(),
            completed_segment: None,
            audio_level: 0.4,
            ..StreamingUpdate::default()
        });
        backend.streaming_factory().enqueue_update(StreamingUpdate {
            live_stream_delta: String::new(),
            completed_segment: Some(Segment {
                index: 0,
                audio_pcm_16k: vec![0.1; 160],
                live_stream_text: "把这个按钮改成蓝色，点击弹出一个确认框".to_string(),
            }),
            audio_level: 0.0,
            ..StreamingUpdate::default()
        });

        let mut controller =
            DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");
        host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
        host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
        controller.drain_events(&host).expect("start");

        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("live");

        // Arm mid-backspace-batch Safety Guard trigger after 3 of 12 Backspaces.
        let user_suffix = if trigger == SafetyGuardEvent::PhysicalKeyPressed {
            Some("USER")
        } else {
            None
        };
        host.schedule_mid_backspace_safety_guard(3, trigger, user_suffix);

        host.push_audio_frame(vec![0.1; 160]);
        controller.pump_audio().expect("mid-batch abort");

        // Exactly 3 Backspaces ("确认框") were delivered before immediate abort;
        // remaining 9 Backspaces and replacement suffix were NEVER emitted!
        let input = host.input_box_snapshot();
        assert_eq!(input.backspace_count(), 3, "trigger={trigger:?}");
        let expected_injected = "把这个按钮改成蓝色，点击弹出一个";
        let expected_screen = match user_suffix {
            Some(u) => format!("{expected_injected}{u}"),
            None => expected_injected.to_string(),
        };
        assert_eq!(input.text(), expected_screen, "trigger={trigger:?}");

        let active = controller.active_session().expect("active");
        assert!(active.safety_guard_tripped);
        assert_eq!(
            active.injected_buffer.as_str(),
            expected_injected,
            "InjectedBuffer must stay consistent with the 3 Backspaces sent before abort"
        );
    }
}

#[test]
fn synthetic_magic_loopback_never_trips_safety_guard_and_new_session_rearms_cleanly() {
    let config = AppConfig {
        typing_pace_ms: 0,
        ..AppConfig::default()
    };
    let host = Arc::new(FakeDesktopHost::new());
    let backend = FakeInferenceBackend::new().with_revision(Box::new(StaticRevisionEngine {
        output: RevisionOutput::Text("你好，Rust。".to_string()),
    }));
    backend.streaming_factory().enqueue_update(StreamingUpdate {
        live_stream_delta: "你好 rust".to_string(),
        completed_segment: Some(Segment {
            index: 0,
            audio_pcm_16k: vec![0.1; 160],
            live_stream_text: "你好 rust".to_string(),
        }),
        audio_level: 0.4,
        ..StreamingUpdate::default()
    });

    let mut controller =
        DictationController::new(config, host.clone(), Arc::new(backend)).expect("init");

    // Session 1: trip Safety Guard via mouse click, then end session.
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 10);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 30);
    controller.drain_events(&host).expect("start 1");
    assert!(host.trigger_mouse_interaction().is_some());
    controller.drain_events(&host).expect("drain trip");
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 100);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 120);
    controller.drain_events(&host).expect("stop 1");

    // Session 2: Safety Guard re-arms cleanly; synthetic FLOWASR_INJECT_MAGIC events do NOT trip it!
    host.press_physical_key(TriggerKey::RightAlt.vk_code(), 200);
    host.release_physical_key(TriggerKey::RightAlt.vk_code(), 220);
    controller.drain_events(&host).expect("start 2");

    let loopback = host.simulate_key(0x41, true, FLOWASR_INJECT_MAGIC, 230);
    assert!(loopback.event.is_none());
    assert!(!loopback.suppress_os_key);
    controller.drain_events(&host).expect("no-op loopback");

    host.push_audio_frame(vec![0.1; 160]);
    controller.pump_audio().expect("revise session 2");
    assert_eq!(host.input_box_snapshot().text(), "你好，Rust。");
    assert!(!controller
        .active_session()
        .expect("active")
        .safety_guard_tripped);
}
