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
