//! Manual CPU checks against pinned real checkpoints. No Hub access unless run.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use vllm_cpp::{
    Device, Engine, FinishReason, ModelParams, RequestOutcome, SamplingParams, StreamControl,
    StructuredOutput,
};

type Checkpoint = (&'static str, &'static str);
const GEMMA: Checkpoint = (
    "unsloth/gemma-3-270m-it",
    "23cf460f6bb16954176b3ddcc8d4f250501458a9",
);
const QWEN: Checkpoint = (
    "Qwen/Qwen3-0.6B",
    "c1899de289a04d12100db370d81485cdf75e47ca",
);
const MOON: &str = "The Moon orbits";

fn model_path((repo, revision): Checkpoint) -> PathBuf {
    if let Some(path) = std::env::var_os("VLLM_CPP_TEST_MODEL") {
        return path.into();
    }
    #[cfg(feature = "hf")]
    {
        let model = vllm_cpp::HuggingFaceModel::safetensors(repo).revision(revision);
        model
            .clone()
            .offline(true)
            .resolve()
            .or_else(|_| model.resolve())
            .unwrap()
    }
    #[cfg(not(feature = "hf"))]
    panic!("enable `hf` for {repo}@{revision} or set VLLM_CPP_TEST_MODEL to a local checkpoint");
}

fn with_engine(checkpoint: Checkpoint, test: impl FnOnce(&Engine)) {
    // Serialize the CPU-heavy tests and reuse each loaded model. A failed
    // assertion must not stop later tests from acquiring the engine.
    static GEMMA_ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
    static QWEN_ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
    let cache = if checkpoint == QWEN {
        &QWEN_ENGINE
    } else {
        &GEMMA_ENGINE
    };
    let mut slot = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let engine = slot.get_or_insert_with(|| {
        let path = model_path(checkpoint);
        Engine::load_with_params(
            &ModelParams::default()
                .with_model_path(path)
                .unwrap()
                .with_device(Device::Cpu)
                .with_num_blocks(64)
                .with_max_model_len(256)
                .with_max_num_seqs(4)
                .with_max_num_batched_tokens(256),
        )
        .expect("load real checkpoint on CPU")
    });
    test(engine);
}

#[test]
#[ignore = "requires the Gemma checkpoint"]
fn greedy_completion_and_streaming_match() {
    with_engine(GEMMA, |engine| {
        let params = SamplingParams::greedy().with_max_tokens(12);
        let blocked = engine.complete(MOON, &params).unwrap();
        assert!(
            blocked.text.trim_start().starts_with("the Earth"),
            "{blocked:?}"
        );
        assert!(blocked.prompt_tokens > 0);
        assert_eq!(blocked.completion_tokens, 12);
        assert_eq!(blocked.finish_reason, Some(FinishReason::Length));
        let mut streamed = String::new();
        let mut finished = false;
        let outcome = engine
            .complete_stream(MOON, &params, |event| {
                streamed.push_str(&event.delta);
                finished |= event.finished;
                if event.finished {
                    StreamControl::Stop
                } else {
                    StreamControl::Continue
                }
            })
            .unwrap();
        assert!(finished);
        assert!(!outcome.stopped_by_callback);
        assert_eq!(streamed, blocked.text);
    });
}

#[test]
#[ignore = "requires the Gemma checkpoint"]
fn stop_string_reports_stop_and_is_not_emitted() {
    with_engine(GEMMA, |engine| {
        let params = SamplingParams::greedy()
            .with_max_tokens(12)
            .with_stop("Earth")
            .unwrap();
        let output = engine.complete(MOON, &params).unwrap();
        assert_eq!(output.text.trim(), "the");
        assert_eq!(output.finish_reason, Some(FinishReason::Stop));
    });
}

#[test]
#[ignore = "requires the Gemma checkpoint"]
fn structured_choice_is_enforced() {
    with_engine(GEMMA, |engine| {
        // Each allowed output is one Gemma token. With a longer budget,
        // native async decoding can emit a token past the accepted choice.
        let params = SamplingParams::greedy().with_max_tokens(1);
        let prompt = "The capital of France is";
        let unconstrained = engine.complete(prompt, &params).unwrap();
        assert!(unconstrained.text.contains("Paris"), "{unconstrained:?}");
        let params = params
            .with_structured_output(StructuredOutput::Choice(vec!["7".into(), "8".into()]))
            .unwrap();
        let output = engine.complete(prompt, &params).unwrap();
        assert!(["7", "8"].contains(&output.text.trim()), "{output:?}");
        assert_eq!(output.finish_reason, Some(FinishReason::Length));
    });
}

#[test]
#[ignore = "requires the Gemma checkpoint"]
fn structured_json_schema_is_enforced() {
    with_engine(GEMMA, |engine| {
        let schema = json!({
            "type": "object",
            "properties": { "answer": { "type": "integer", "enum": [42] } },
            "required": ["answer"], "additionalProperties": false,
        });
        let params = SamplingParams::greedy()
            .with_max_tokens(32)
            .with_structured_output(StructuredOutput::JsonSchema(schema.to_string()))
            .unwrap();
        let output = engine
            .complete("The capital of France is", &params)
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&output.text)
                .unwrap_or_else(|e| panic!("{e}: {output:?}")),
            json!({"answer":42})
        );
    });
}

#[test]
#[ignore = "requires the Gemma checkpoint"]
fn chat_returns_json_and_streams_the_same_answer() {
    with_engine(GEMMA, |engine| {
        let request = json!({
            "messages": [{"role": "user", "content": "In one sentence, what does the Moon orbit?"}],
            "temperature": 0, "max_tokens": 24,
        });
        #[cfg(feature = "serde")]
        let response = engine.chat(&request).unwrap();
        #[cfg(not(feature = "serde"))]
        let response: Value =
            serde_json::from_str(&engine.chat_json(&request.to_string()).unwrap()).unwrap();
        assert_eq!(response["object"], "chat.completion");
        let choice = &response["choices"][0];
        assert_eq!(choice["message"]["role"], "assistant");
        let answer = choice["message"]["content"].as_str().unwrap();
        assert!(answer.contains("Earth"), "{response}");
        let mut streamed = String::new();
        let mut finish = None;
        let mut terminal = false;
        let outcome = engine
            .chat_stream_json(&request.to_string(), |event| {
                if event.finished {
                    terminal = true;
                    return StreamControl::Stop;
                }
                let chunk: Value = serde_json::from_str(&event.delta).unwrap();
                assert_eq!(chunk["object"], "chat.completion.chunk");
                let choice = &chunk["choices"][0];
                if let Some(text) = choice["delta"]["content"].as_str() {
                    streamed.push_str(text);
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    finish = Some(reason.to_owned());
                }
                StreamControl::Continue
            })
            .unwrap();
        assert!(terminal);
        assert!(!outcome.stopped_by_callback);
        assert_eq!(finish.as_deref(), choice["finish_reason"].as_str());
        assert_eq!(streamed, answer);
    });
}

#[test]
#[ignore = "requires the Gemma checkpoint"]
fn concurrent_requests_match_independent_completions() {
    with_engine(GEMMA, |engine| {
        let params = SamplingParams::greedy().with_max_tokens(8);
        let prompts = [MOON, "The capital of France is"];
        let expected = prompts.map(|prompt| engine.complete(prompt, &params).unwrap().text);
        assert!(expected[0].contains("Earth"), "{expected:?}");
        assert!(expected[1].contains("Paris"), "{expected:?}");
        let ready = Barrier::new(prompts.len());
        thread::scope(|scope| {
            let workers = prompts.map(|prompt| {
                let (params, ready) = (&params, &ready);
                scope.spawn(move || {
                    let text = Arc::new(Mutex::new(String::new()));
                    ready.wait();
                    let mut request = engine
                        .submit(prompt, params, {
                            let text = Arc::clone(&text);
                            move |event| {
                                text.lock().unwrap().push_str(&event.delta);
                                StreamControl::Continue
                            }
                        })
                        .unwrap();
                    assert_eq!(request.wait().unwrap(), RequestOutcome::Completed);
                    let output = text.lock().unwrap().clone();
                    output
                })
            });
            assert_eq!(workers.map(|worker| worker.join().unwrap()), expected);
        });
    });
}

#[test]
#[ignore = "requires Qwen3's tokenizer, not Gemma's"]
fn qwen_pretokenized_hello_matches_text_input_and_truncates() {
    with_engine(QWEN, |engine| {
        let params = SamplingParams::greedy().with_max_tokens(4);
        let full = engine.complete_tokens(&[9707], &params, 8, true).unwrap();
        assert_eq!(full.token_ids.len(), 4);
        assert_eq!(full.truncated, Some(false));
        assert_eq!(
            full.completion.unwrap(),
            engine.complete("Hello", &params).unwrap()
        );
        let short = engine.complete_tokens(&[9707], &params, 2, false).unwrap();
        assert_eq!(short.token_ids, full.token_ids[..2]);
        assert!(short.completion.is_none());
        assert_eq!(short.truncated, None);
        let short_with_metadata = engine.complete_tokens(&[9707], &params, 2, true).unwrap();
        assert_eq!(short_with_metadata.token_ids, short.token_ids);
        assert_eq!(short_with_metadata.truncated, Some(true));
    });
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a local Qwen3-0.6B checkpoint and ROCm; inspect dispatch separately"]
fn qwen_rocm_auto_repeats_greedy_tokens() {
    let path = std::env::var_os("VLLM_CPP_TEST_MODEL")
        .expect("set VLLM_CPP_TEST_MODEL to a local Qwen3-0.6B safetensors snapshot");
    let model = ModelParams::default()
        .with_model_path(PathBuf::from(path))
        .unwrap()
        .with_device(Device::Auto)
        .with_num_blocks(64)
        .with_max_model_len(256)
        .with_max_num_seqs(1)
        .with_max_num_batched_tokens(256);
    let engine = Engine::load_with_params(&model).expect("load Qwen3-0.6B with Auto");
    let params = SamplingParams::greedy().with_max_tokens(4);
    let run = || engine.complete_tokens(&[9707], &params, 4, true).unwrap();
    let first = run();
    assert_eq!(first.token_ids.len(), 4);
    assert_eq!(first.truncated, Some(false));
    for _ in 0..2 {
        let next = run();
        assert_eq!(next.token_ids, first.token_ids);
        assert_eq!(next.completion, first.completion);
    }
    println!("tokens={:?}", first.token_ids);
    // Auto can resolve to CPU; repeatability alone does not qualify ROCm.
}
