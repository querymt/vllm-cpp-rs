//! Safe API lifecycle coverage against an offline, deterministic Llama checkpoint.

#[path = "support/tiny_model.rs"]
mod tiny_model;

use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Barrier, Mutex};
use std::thread;
use tiny_model::TinyModel;
use vllm_cpp::{
    Device, Engine, Error, FinishReason, ModelParams, Request, RequestOutcome, SamplingParams,
    StreamControl,
};

struct Fixture {
    engine: Engine,
    _model: TinyModel,
}

impl std::ops::Deref for Fixture {
    type Target = Engine;

    fn deref(&self) -> &Engine {
        &self.engine
    }
}

fn engine() -> Fixture {
    let model = TinyModel::new().unwrap();
    let engine = load_engine(model.path());
    Fixture {
        engine,
        _model: model,
    }
}

fn load_engine(path: &Path) -> Engine {
    Engine::load_with_params(
        &ModelParams::default()
            .with_model_path(path)
            .unwrap()
            .with_device(Device::Cpu)
            .with_num_blocks(16)
            .with_max_model_len(128)
            .with_max_num_seqs(4)
            .with_max_num_batched_tokens(128),
    )
    .unwrap()
}

fn greedy(tokens: i32) -> SamplingParams {
    SamplingParams::greedy().with_max_tokens(tokens)
}

fn assert_usable(engine: &Engine) {
    assert_eq!(engine.complete("a", &greedy(3)).unwrap().text, "bcb");
}

struct DropProbe(mpsc::Sender<thread::ThreadId>);

impl Drop for DropProbe {
    fn drop(&mut self) {
        let _ = self.0.send(thread::current().id());
    }
}

#[test]
fn loads_eight_engines_concurrently() {
    const WORKERS: usize = 8;
    let model = TinyModel::new().unwrap();
    let path = model.path();
    let start = Barrier::new(WORKERS);
    thread::scope(|scope| {
        let workers: [_; WORKERS] = std::array::from_fn(|_| {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                assert_usable(&load_engine(path));
            })
        });
        for worker in workers {
            worker.join().unwrap();
        }
    });
}

#[test]
fn blocking_and_streaming_complete_with_the_same_text() {
    let engine = engine();
    let params = greedy(3);
    let result = engine.complete("a", &params).unwrap();
    assert_eq!(result.text, "bcb");
    assert_eq!(result.prompt_tokens, 2);
    assert_eq!(result.completion_tokens, 3);
    assert_eq!(result.finish_reason, Some(FinishReason::Length));

    let mut streamed = String::new();
    let mut events = Vec::new();
    let outcome = engine
        .complete_stream("a", &params, |event| {
            streamed.push_str(&event.delta);
            events.push(event.finished);
            StreamControl::Continue
        })
        .unwrap();
    assert!(!outcome.stopped_by_callback);
    assert_eq!(events.pop(), Some(true));
    assert!(events.into_iter().all(|finished| !finished));
    assert_eq!(streamed, result.text);
}

fn pause_before_terminal() -> (SamplingParams, mpsc::Sender<()>) {
    let (release, resume) = mpsc::channel();
    let resume = Mutex::new(resume);
    let calls = AtomicUsize::new(0);
    let params = greedy(8).with_logits_processor(move |_, _| {
        // Delivery can coalesce deltas all the way to the terminal event.
        // The depth-two scheduler can publish the first delta while the third
        // sampling call waits, but cannot complete before the test releases it.
        if calls.fetch_add(1, Ordering::Relaxed) == 2 {
            let _ = resume.lock().unwrap().recv();
        }
    });
    (params, release)
}

#[test]
fn cancelling_in_the_first_nonterminal_callback_is_not_completion() {
    let engine = engine();
    let (params, release) = pause_before_terminal();
    let (publish, handle) = mpsc::channel::<Request>();
    let (report, result) = mpsc::channel();
    let mut gate = Some(release);
    let request = engine
        .submit("a", &params, move |event| {
            if let Some(gate) = gate.take() {
                let mut request = handle.recv().unwrap();
                let was_done = request.is_done();
                let cancelled = request.cancel().and_then(|()| request.cancel());
                drop(gate);
                report.send((event, was_done, cancelled, request)).unwrap();
            }
            StreamControl::Continue
        })
        .unwrap();
    publish.send(request).unwrap();
    let (first, was_done, cancelled, mut request) = result.recv().unwrap();
    assert!(!first.finished);
    assert_ne!(first.delta, "");
    assert!(!was_done);
    cancelled.unwrap();
    assert_eq!(request.wait().unwrap(), RequestOutcome::Cancelled);
    assert!(request.is_done());
    assert_eq!(request.native_error().unwrap(), None);
    assert_usable(&engine);
}

#[test]
fn engine_clones_submit_and_wait_on_several_threads() {
    let engine = engine();
    let params = greedy(3);
    let inputs = [("a", "bcb"), ("b", "cbc"), ("c", "bcb")];
    let start = Barrier::new(inputs.len());
    thread::scope(|scope| {
        let workers = inputs.map(|(prompt, expected)| {
            let engine = engine.clone();
            let (params, start) = (&params, &start);
            scope.spawn(move || {
                let (send, receive) = mpsc::channel();
                start.wait();
                let mut request = engine
                    .submit(prompt, params, move |event| {
                        send.send(event.delta).unwrap();
                        StreamControl::Continue
                    })
                    .unwrap();
                assert_eq!(request.wait().unwrap(), RequestOutcome::Completed);
                drop(request); // Releases the sending half.
                assert_eq!(receive.into_iter().collect::<String>(), expected);
            })
        });
        for worker in workers {
            worker.join().unwrap();
        }
    });
}

#[test]
fn blocking_and_submitted_callback_panics_are_contained() {
    let engine = engine();
    let params = greedy(8);
    // Blocking streams resume the panic on the caller, outside the C ABI.
    let blocking = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.complete_stream("a", &params, |_| panic!("blocking callback"))
    }));
    assert!(blocking.is_err());
    assert_usable(&engine);

    let mut request = engine
        .submit("a", &params, |_| panic!("submitted callback"))
        .unwrap();
    assert_eq!(request.wait(), Err(Error::CallbackPanicked));
    assert!(request.is_done());
    drop(request);
    assert_usable(&engine);
}

#[test]
fn logits_processor_forces_a_token_and_masks_nan() {
    let engine = engine();
    for mask_with in [f32::NEG_INFINITY, f32::NAN] {
        let params = greedy(3).with_logits_processor(move |_, logits| {
            logits.fill(mask_with);
            logits[1] = 100.0;
        });
        let output = engine.complete("a", &params).unwrap();
        assert_eq!(output.text, "aaa");
        assert_eq!(output.completion_tokens, 3);
        assert_eq!(output.finish_reason, Some(FinishReason::Length));
    }
}

#[test]
fn logits_processor_panic_is_contained_in_blocking_and_submitted_requests() {
    let engine = engine();
    let params = greedy(3).with_logits_processor(|_, _| panic!("processor"));
    assert_eq!(
        engine.complete("a", &params),
        Err(Error::LogitsProcessorPanicked)
    );
    assert_usable(&engine);
    let mut request = engine
        .submit("a", &params, |_| StreamControl::Continue)
        .unwrap();
    assert_eq!(request.wait(), Err(Error::LogitsProcessorPanicked));
    drop(request);
    assert_usable(&engine);
}

#[test]
fn logits_processor_cannot_wait_or_reenter_its_engine_and_drops_off_worker() {
    let engine = engine();
    let (publish, handle) = mpsc::channel::<Request>();
    let handle = Mutex::new(Some(handle));
    let (report, result) = mpsc::channel();
    let (drop_sender, dropped) = mpsc::channel();
    let params = greedy(8).with_logits_processor({
        let engine = engine.clone();
        let probe = DropProbe(drop_sender);
        move |_, _| {
            let _keep_alive = &probe;
            let Some(handle) = handle.lock().unwrap().take() else {
                return;
            };
            let mut request = handle.recv().unwrap();
            let wait = request.wait();
            let completion = engine.complete("a", &greedy(1));
            report
                .send((thread::current().id(), wait, completion))
                .unwrap();
            // Releasing the last owners from inside the worker must not self-join.
            drop(request);
        }
    });
    let request = engine
        .submit("a", &params, |_| StreamControl::Continue)
        .unwrap();
    drop(params);
    publish.send(request).unwrap();
    let (worker, wait, completion) = result.recv().unwrap();
    assert_eq!(
        wait,
        Err(Error::RequestCallbackThread { operation: "wait" })
    );
    assert_eq!(
        completion,
        Err(Error::RequestCallbackThread {
            operation: "complete"
        })
    );
    assert_ne!(dropped.recv().unwrap(), worker);
    assert_usable(&engine);
}

#[test]
fn request_outcomes_are_stable_after_wait() {
    let engine = engine();
    for (stop, expect) in [
        (None, RequestOutcome::Completed),
        (Some(false), RequestOutcome::StoppedByCallback),
        (Some(true), RequestOutcome::Completed),
    ] {
        let (params, mut release) = if stop == Some(false) {
            let (params, release) = pause_before_terminal();
            (params, Some(release))
        } else {
            (greedy(3), None)
        };
        let mut request = engine
            .submit("a", &params, move |event| {
                drop(release.take());
                if stop == Some(event.finished) {
                    StreamControl::Stop
                } else {
                    StreamControl::Continue
                }
            })
            .unwrap();
        assert_eq!(request.wait().unwrap(), expect);
        assert!(request.is_done());
        assert_eq!(request.native_error().unwrap(), None);
        request.cancel().unwrap(); // An already delivered outcome is unchanged.
        assert_eq!(request.wait().unwrap(), expect);
    }
}

#[test]
fn dropping_a_live_request_cancels_and_joins_delivery() {
    let engine = engine();
    let (started, live) = mpsc::channel();
    let (release, resume) = mpsc::channel::<()>();
    let (drop_sender, dropped) = mpsc::channel();
    let probe = DropProbe(drop_sender);
    let (params, resume_decode) = pause_before_terminal();
    let mut first = true;
    let request = engine
        .submit("a", &params, move |event| {
            let _keep_alive = &probe;
            if first {
                first = false;
                started.send(event.finished).unwrap();
                let _ = resume.recv();
            }
            StreamControl::Continue
        })
        .unwrap();
    let finished = live.recv().unwrap();
    let was_done = request.is_done();
    let worker = thread::spawn(move || {
        drop(request);
        thread::current().id()
    });
    drop(release);
    drop(resume_decode);
    let drop_thread = worker.join().unwrap();
    assert!(!finished);
    assert!(!was_done);
    assert_eq!(dropped.try_recv().unwrap(), drop_thread);
    assert_usable(&engine);
}

#[test]
fn callback_can_drop_its_own_request_but_not_wait_on_it() {
    let engine = engine();
    let (publish, handle) = mpsc::channel::<Request>();
    let (report, result) = mpsc::channel();
    let (drop_sender, dropped) = mpsc::channel();
    let probe = DropProbe(drop_sender);
    let mut handle = Some(handle);
    let request = engine
        .submit("a", &greedy(8), move |_| {
            let _keep_alive = &probe;
            if let Some(handle) = handle.take() {
                let mut request = handle.recv().unwrap();
                let wait = request.wait();
                drop(request);
                report.send((thread::current().id(), wait)).unwrap();
            }
            StreamControl::Stop
        })
        .unwrap();
    publish.send(request).unwrap();
    let (delivery, wait) = result.recv().unwrap();
    assert_eq!(
        wait,
        Err(Error::RequestCallbackThread { operation: "wait" })
    );
    assert_ne!(dropped.recv().unwrap(), delivery);
    assert_usable(&engine);
}

#[test]
fn outstanding_request_keeps_the_engine_alive() {
    let engine = engine();
    let (started, live) = mpsc::channel();
    let (release, resume) = mpsc::channel::<()>();
    let (send, text) = mpsc::channel();
    let mut first = true;
    let mut request = engine
        .submit("a", &greedy(3), move |event| {
            if first {
                first = false;
                started.send(()).unwrap();
                let _ = resume.recv();
            }
            send.send(event.delta).unwrap();
            StreamControl::Continue
        })
        .unwrap();
    live.recv().unwrap();
    drop(engine.engine); // Keep the fixture files, not the Engine.
    drop(release);
    assert_eq!(request.wait().unwrap(), RequestOutcome::Completed);
    drop(request);
    assert_eq!(text.into_iter().collect::<String>(), "bcb");
}

#[test]
fn rejects_a_missing_model_path() {
    let model = TinyModel::new().unwrap();
    assert!(matches!(
        Engine::load(model.path().join("missing")),
        Err(Error::ModelLoad { .. })
    ));
}

#[cfg(feature = "hf")]
#[test]
fn loads_a_pinned_tiny_model_from_the_offline_hub_cache() {
    use vllm_cpp::{HuggingFaceError, HuggingFaceModel};

    let fixture = TinyModel::new().unwrap();
    let revision = "0123456789abcdef0123456789abcdef01234567";
    let cache = fixture.path().join("cache");
    let model = HuggingFaceModel::safetensors("owner/tiny")
        .revision(revision)
        .cache_dir(&cache)
        .offline(true);
    assert!(matches!(
        model.resolve(),
        Err(HuggingFaceError::CacheMiss { .. })
    ));

    let repo = cache.join("models--owner--tiny");
    let snapshot = repo.join("snapshots").join(revision);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs").join(revision), revision).unwrap();
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        std::fs::copy(fixture.path().join(file), snapshot.join(file)).unwrap();
    }

    let resolved = model.resolve().unwrap();
    assert_eq!(resolved, snapshot);
    assert_usable(&load_engine(&resolved));
}

#[test]
fn native_model_control_errors_are_not_replaced() {
    let model = TinyModel::new().unwrap();
    let make = || {
        ModelParams::default()
            .with_model_path(model.path())
            .unwrap()
            .with_device(Device::Cpu)
            .with_num_blocks(16)
            .with_max_model_len(128)
    };
    for (params, expected) in [
        (
            make()
                .with_offload_config(r#"{"offload_backend":"bogus"}"#)
                .unwrap(),
            "offload_backend",
        ),
        (
            make().with_kv_transfer_config("{not json").unwrap(),
            "kv-transfer-config",
        ),
        (make().with_kv_cache_dtype("bogus").unwrap(), "bogus"),
        (
            make().with_mmproj_path("projector.gguf").unwrap(),
            "--mmproj",
        ),
        (
            make().with_limit_mm_per_prompt(r#"{"image":-1}"#).unwrap(),
            "image",
        ),
    ] {
        let error = Engine::load_with_params(&params).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
    let params = make()
        .with_offload_config("{}")
        .unwrap()
        .with_kv_cache_dtype("auto")
        .unwrap();
    for window in [
        vllm_cpp::Toggle::Default,
        vllm_cpp::Toggle::Off,
        vllm_cpp::Toggle::On,
    ] {
        assert_usable(
            &Engine::load_with_params(&params.clone().with_sliding_window(window)).unwrap(),
        );
    }
}

#[test]
#[ignore = "requires the upstream synthetic Dots3Note checkpoint with tokenizer"]
fn multipart_chat_matches_the_c_abi() {
    use serde_json::json;
    let path = std::env::var("VLLM_CPP_TEST_DOTS3").expect("set VLLM_CPP_TEST_DOTS3");
    let params = ModelParams::default()
        .with_model_path(&path)
        .unwrap()
        .with_device(Device::Cpu)
        .with_block_size(16)
        .with_num_blocks(64)
        .with_max_model_len(128)
        .with_limit_mm_per_prompt(r#"{"image":1}"#)
        .unwrap();
    let engine = Engine::load_with_params(&params).unwrap();
    let image = format!("data:image/x-raw-rgb;base64,{}", "A".repeat(256));
    let request = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"hello"},{"type":"image_url","image_url":{"url":image}}
    ]}],"temperature":0,"max_tokens":4});
    let input = request.to_string();
    let (native, diagnostic) = native_multipart_chat(&path, &input);
    let response: Value = serde_json::from_str(&engine.chat_json(&input).unwrap()).unwrap();
    assert_eq!(response["choices"], native["choices"]);
    assert_eq!(response["usage"], native["usage"]);
    assert_eq!(response["usage"]["prompt_tokens"], 7);
    #[cfg(feature = "serde")]
    assert_eq!(engine.chat(&request).unwrap()["choices"], native["choices"]);

    let error = engine
        .chat_stream_json(&input, |_| panic!("media stream called back"))
        .unwrap_err();
    assert!(matches!(error, Error::Runtime { message } if message == diagnostic));
    #[cfg(feature = "serde")]
    assert!(
        matches!(engine.chat_stream_json(&serde_json::to_string(&request).unwrap(), |_| panic!("media stream called back")),
        Err(Error::Runtime { message }) if message == diagnostic)
    );

    let text =
        json!({"messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":4});
    let mut terminal = 0;
    let mut chunks = 0;
    engine
        .chat_stream_json(&text.to_string(), |event| {
            terminal += usize::from(event.finished);
            chunks += usize::from(!event.finished);
            StreamControl::Continue
        })
        .unwrap();
    assert_eq!(terminal, 1);
    assert!(chunks > 0);

    let language_only = Engine::load_with_params(&params.with_language_model_only(true)).unwrap();
    let error = language_only.chat_json(&input).unwrap_err();
    assert!(error.to_string().contains("limit"), "{error}");
    let mut over_limit = request;
    let content = over_limit["messages"][0]["content"].as_array_mut().unwrap();
    content.push(content[1].clone());
    let error = engine.chat_json(&over_limit.to_string()).unwrap_err();
    assert!(error.to_string().contains("limit"), "{error}");
}

fn native_multipart_chat(path: &str, request: &str) -> (Value, String) {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;
    use vllm_cpp_sys as ffi;

    unsafe extern "C" fn count(_: *const c_char, _: bool, data: *mut c_void) -> bool {
        // SAFETY: this callback receives the live, unique counter below.
        unsafe { *data.cast::<usize>() += 1 };
        true
    }

    assert_eq!(vllm_cpp::abi_version(), vllm_cpp::expected_abi_version());
    let path = CString::new(path).unwrap();
    let input = CString::new(request).unwrap();
    let mut engine = ptr::null_mut();
    let mut output = ptr::null_mut();
    let mut calls = 0_usize;
    // SAFETY: ABI matched, inputs are live, outputs are writable, and both
    // native allocations are released by the matching API.
    let (native, diagnostic) = unsafe {
        let mut defaults = ffi::vllm_model_params_default();
        defaults.model_path = path.as_ptr();
        defaults.device = 1;
        defaults.block_size = 16;
        defaults.num_blocks = 64;
        defaults.max_model_len = 128;
        defaults.limit_mm_per_prompt = c"{\"image\":1}".as_ptr();
        assert_eq!(
            ffi::vllm_engine_load(&raw const defaults, &raw mut engine),
            ffi::vllm_status_VLLM_OK
        );
        assert_eq!(
            ffi::vllm_chat(engine, input.as_ptr(), &raw mut output),
            ffi::vllm_status_VLLM_OK
        );
        let native = CStr::from_ptr(output).to_owned();
        ffi::vllm_string_free(output);
        let status = ffi::vllm_chat_stream(
            engine,
            input.as_ptr(),
            Some(count),
            ptr::from_mut(&mut calls).cast(),
        );
        let diagnostic = CStr::from_ptr(ffi::vllm_last_error()).to_owned();
        ffi::vllm_engine_free(engine);
        assert_eq!(status, ffi::vllm_status_VLLM_ERR_RUNTIME);
        (native, diagnostic)
    };
    assert_eq!(calls, 0);
    (
        serde_json::from_slice(native.to_bytes()).unwrap(),
        diagnostic.into_string().unwrap(),
    )
}

#[test]
fn native_chat_template_kwargs_and_tools() {
    use serde_json::json;
    let model = TinyModel::new().unwrap();
    let config = json!({"eos_token":"</s>","chat_template":
        "{% if enable_thinking is not defined %}a{% elif enable_thinking %}bb{% else %}ccc{% endif %}{% if tools %} {{ tools[0].function.name }}{% endif %}"});
    std::fs::write(
        model.path().join("tokenizer_config.json"),
        config.to_string(),
    )
    .unwrap();
    let engine = load_engine(model.path());
    let base =
        json!({"messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":1});
    let mut off = base.clone();
    off["chat_template_kwargs"] = json!({"enable_thinking":false});
    let mut tools = base.clone();
    tools["tools"] =
        json!([{"type":"function","function":{"name":"bob","parameters":{"type":"object"}}}]);
    let mut no_tools = tools.clone();
    no_tools["tool_choice"] = json!("none");
    for (request, length) in [(&base, 2), (&off, 4), (&tools, 6), (&no_tools, 2)] {
        let response: Value =
            serde_json::from_str(&engine.chat_json(&request.to_string()).unwrap()).unwrap();
        assert_eq!(response["usage"]["prompt_tokens"], length);
        assert!(response["choices"][0]["message"]["tool_calls"].is_null());
        #[cfg(feature = "serde")]
        assert_eq!(engine.chat(request).unwrap()["usage"], response["usage"]);
    }
    let mut invalid = base;
    invalid["chat_template_kwargs"] = json!({"messages":[]});
    let raw = engine.chat_json(&invalid.to_string()).unwrap_err();
    assert!(
        matches!(&raw, Error::InvalidArgument { message } if message.contains("the renderer supplies it"))
    );
    assert!(
        matches!(engine.chat_stream_json(&invalid.to_string(), |_| panic!("rejected chat called back")),
        Err(Error::InvalidArgument { message }) if message.contains("the renderer supplies it"))
    );
    #[cfg(feature = "serde")]
    assert_eq!(
        engine.chat(&invalid).unwrap_err().to_string(),
        raw.to_string()
    );
}

#[test]
fn speculative_acceptance_is_cumulative_and_guarded() {
    let model = TinyModel::new().unwrap();
    let mut plain = load_engine(model.path());
    let zero = plain.speculative_acceptance().unwrap();
    assert_eq!(
        (
            zero.drafts_proposed,
            zero.drafts_accepted,
            zero.drafted_request_steps
        ),
        (0, 0, 0)
    );
    assert_eq!(plain.speculative_acceptance().unwrap(), zero);
    let clone = plain.clone();
    assert!(plain.speculative_acceptance().is_err());
    drop(clone);
    let mut pending = plain
        .submit("a", &greedy(3), |_| StreamControl::Stop)
        .unwrap();
    assert!(plain.speculative_acceptance().is_err());
    pending.wait().unwrap();
    drop(pending);
    assert!(plain.speculative_acceptance().is_err());
    assert_usable(&plain);

    let params = ModelParams::default().with_model_path(model.path()).unwrap()
        .with_device(Device::Cpu).with_num_blocks(16).with_max_model_len(128)
        .with_speculative_config(r#"{"method":"ngram","num_speculative_tokens":2,"prompt_lookup_min":1,"prompt_lookup_max":2}"#).unwrap();
    let mut spec = Engine::load_with_params(&params).unwrap();
    assert_eq!(spec.speculative_acceptance().unwrap(), zero);
    let prompt = "abcbcbcbcbcb";
    let want = plain.complete(prompt, &greedy(12)).unwrap().text;
    let mut before = zero;
    for _ in 0..2 {
        assert_eq!(spec.complete(prompt, &greedy(12)).unwrap().text, want);
        let after = spec.speculative_acceptance().unwrap();
        let proposed = after.drafts_proposed - before.drafts_proposed;
        let accepted = after.drafts_accepted - before.drafts_accepted;
        let steps = after.drafted_request_steps - before.drafted_request_steps;
        assert!(
            proposed >= accepted && accepted > 0 && proposed >= steps && steps > 0,
            "{before:?} -> {after:?}"
        );
        assert_eq!(spec.speculative_acceptance().unwrap(), after);
        eprintln!("native ngram deltas: proposed={proposed}, accepted={accepted}, steps={steps}");
        before = after;
    }
}

#[test]
fn speculative_acceptance_refuses_transcription() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../vllm-cpp-sys/vllm.cpp/tests/vllm/models/fixtures/parakeet_e2e/ctc");
    let mut loaded = Engine::load_with_params(
        &ModelParams::default()
            .with_device(Device::Cpu)
            .with_model_path(fixture)
            .unwrap(),
    )
    .unwrap();
    assert!(
        matches!(loaded.speculative_acceptance(), Err(Error::InvalidArgument { message })
        if message.contains("transcription-only"))
    );
}

#[test]
fn native_context_boundaries_leave_the_engine_usable() {
    use serde_json::json;
    let engine = engine();
    let params = greedy(1);
    // Metaspace prepends one token. The chat template also appends " a".
    let chat = |n: usize| {
        json!({"messages":[{"role":"user","content":"a".repeat(n)}],
        "temperature":0,"max_tokens":1})
        .to_string()
    };
    assert_eq!(
        engine
            .complete(&"a".repeat(126), &params)
            .unwrap()
            .prompt_tokens,
        127
    );
    assert_eq!(
        engine
            .complete_tokens(&[1; 127], &params, 1, true)
            .unwrap()
            .completion
            .unwrap()
            .prompt_tokens,
        127
    );
    let rendered: Value = serde_json::from_str(&engine.chat_json(&chat(124)).unwrap()).unwrap();
    assert_eq!(rendered["usage"]["prompt_tokens"], 127);
    for n in [128, 129] {
        for error in [
            engine.complete(&"a".repeat(n - 1), &params).unwrap_err(),
            engine
                .complete_tokens(&vec![1; n], &params, 1, true)
                .unwrap_err(),
            engine.chat_json(&chat(n - 3)).unwrap_err(),
            engine
                .chat_stream_json(&chat(n - 3), |_| panic!("over-limit chat called back"))
                .unwrap_err(),
        ] {
            assert!(
                error.to_string().contains("maximum model length of 128"),
                "{error}"
            );
        }
        assert_usable(&engine);
    }
    // Native can emit extra tokens after accepting a choice with a longer budget.
    let constrained = greedy(1)
        .with_structured_output(vllm_cpp::StructuredOutput::Choice(vec!["c".into()]))
        .unwrap();
    let mut output = String::new();
    let mut terminal = 0;
    engine
        .complete_stream("a", &constrained, |event| {
            output.push_str(&event.delta);
            terminal += usize::from(event.finished);
            StreamControl::Continue
        })
        .unwrap();
    assert_eq!(output, "c");
    assert_eq!(terminal, 1);
    assert_usable(&engine);
}

#[test]
fn chat_uses_the_model_template() {
    let engine = engine();
    let request = r#"{"messages":[{"role":"user","content":"b"}],"temperature":0,"max_tokens":3}"#;
    let response: Value = serde_json::from_str(&engine.chat_json(request).unwrap()).unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "bcb");
    assert_eq!(response["usage"]["prompt_tokens"], 4); // Template produces "b a".
    assert_eq!(response["usage"]["completion_tokens"], 3);

    #[cfg(feature = "serde")]
    {
        let typed = engine
            .chat(&serde_json::from_str(request).unwrap())
            .unwrap();
        assert_eq!(typed["choices"], response["choices"]);
        assert_eq!(typed["usage"], response["usage"]);
    }
}
