#[path = "support/tiny_model.rs"]
mod tiny_model;

use serde_json::Value;
use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;
use sys::{vllm_status_VLLM_ERR_MODEL_LOAD as MODEL_LOAD, vllm_status_VLLM_OK as OK};
use tiny_model::TinyModel;
use vllm_cpp_sys as sys;

struct Engine(*mut sys::vllm_engine);
struct Request<'a>(*mut sys::vllm_request, PhantomData<&'a ()>);
struct Completion(sys::vllm_completion);
struct Response(*mut c_char);

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: Owns the handle; all requests are freed before the engine.
        unsafe { sys::vllm_engine_free(self.0) };
    }
}

impl Drop for Request<'_> {
    fn drop(&mut self) {
        // SAFETY: Owns the handle; the engine and callback data are still alive.
        unsafe { sys::vllm_request_free(self.0) };
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        // SAFETY: Owns the result, initialized either empty or by native code.
        unsafe { sys::vllm_completion_free(&mut self.0) };
    }
}

impl Drop for Response {
    fn drop(&mut self) {
        // SAFETY: Owns the chat result (or a null pointer on failure).
        unsafe { sys::vllm_string_free(self.0) };
    }
}

fn expect_status(actual: sys::vllm_status, expected: sys::vllm_status) {
    if actual != expected {
        // SAFETY: The thread-local error is a valid C string until the next API call.
        let error = unsafe { CStr::from_ptr(sys::vllm_last_error()) };
        panic!("expected status {expected}, got {actual}: {error:?}");
    }
}

fn load(path: &Path) -> (sys::vllm_status, Engine) {
    let path = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: Defaults take no arguments. The path and output slot live through load.
    unsafe {
        let mut params = sys::vllm_model_params_default();
        params.model_path = path.as_ptr();
        params.device = 1; // CPU, even if the build includes an accelerator.
        params.block_size = 32;
        params.num_blocks = 16;
        params.max_model_len = 128;
        params.max_num_seqs = 4;
        params.max_num_batched_tokens = 128;
        let mut engine = Engine(ptr::null_mut());
        (sys::vllm_engine_load(&params, &mut engine.0), engine)
    }
}

fn greedy(max_tokens: i32) -> sys::vllm_sampling_params {
    // SAFETY: Returns a POD struct by value and takes no arguments.
    let mut params = unsafe { sys::vllm_sampling_params_default() };
    params.temperature = 0.0;
    params.max_tokens = max_tokens;
    params
}

fn empty_completion() -> Completion {
    Completion(sys::vllm_completion {
        text: ptr::null_mut(),
        finish_reason: ptr::null(),
        prompt_tokens: 0,
        completion_tokens: 0,
    })
}

fn check_completion(out: &Completion, expected: &CStr) {
    assert_eq!(out.0.prompt_tokens, 2);
    assert_eq!(out.0.completion_tokens, 3);
    assert!(!out.0.text.is_null() && !out.0.finish_reason.is_null());
    // SAFETY: Successful, still-owned completion and its static finish reason.
    unsafe {
        assert_eq!(CStr::from_ptr(out.0.text), expected);
        assert_eq!(CStr::from_ptr(out.0.finish_reason), c"length");
    }
}

fn complete(engine: &Engine) {
    let mut out = empty_completion();
    // SAFETY: Engine is live and the arguments and output slot live through the call.
    expect_status(
        unsafe { sys::vllm_complete(engine.0, c"a".as_ptr(), &greedy(3), &mut out.0) },
        OK,
    );
    check_completion(&out, c"bcb");
}

#[derive(Default)]
struct Stream {
    text: Vec<u8>,
    finished: Vec<bool>,
}

unsafe extern "C" fn collect(delta: *const c_char, finished: bool, data: *mut c_void) -> bool {
    // SAFETY: The caller keeps a Mutex<Stream> alive through delivery; delta is borrowed.
    let stream = unsafe { &*data.cast::<Mutex<Stream>>() };
    let mut stream = stream.lock().unwrap();
    // SAFETY: Native supplies a NUL-terminated delta, valid during this callback.
    stream
        .text
        .extend_from_slice(unsafe { CStr::from_ptr(delta) }.to_bytes());
    stream.finished.push(finished);
    true
}

fn check_stream(state: &Mutex<Stream>, expected: &[u8]) {
    let state = state.lock().unwrap();
    assert_eq!(state.text, expected);
    // Native may coalesce deltas if the delivery thread falls behind.
    assert!(
        matches!(state.finished.as_slice(), [before @ .., true] if before.iter().all(|&done| !done))
    );
}

#[derive(Default)]
struct Cancellation {
    state: Mutex<CancelState>,
    ready: Condvar,
}

#[derive(Default)]
struct CancelState {
    handle: Option<AtomicPtr<sys::vllm_request>>,
    first: Option<(bool, bool, sys::vllm_status)>,
    n_callbacks: usize,
    n_samples: usize,
}

unsafe extern "C" fn cancel_first(delta: *const c_char, finished: bool, data: *mut c_void) -> bool {
    // SAFETY: The caller keeps Cancellation alive through request and engine teardown.
    let cancellation = unsafe { &*data.cast::<Cancellation>() };
    // Native can begin delivery before submit has returned its handle.
    let mut state = cancellation
        .ready
        .wait_while(cancellation.state.lock().unwrap(), |s| s.handle.is_none())
        .unwrap();
    state.n_callbacks += 1;
    if state.first.is_none() {
        let Some(handle) = state.handle.as_ref() else {
            return false;
        };
        // SAFETY: The handle has been published after submit and remains live through wait.
        let status = unsafe { sys::vllm_request_cancel(handle.load(Ordering::Relaxed)) };
        // SAFETY: Native supplies a NUL-terminated delta for the duration of this call.
        let nonempty = !unsafe { CStr::from_ptr(delta) }.is_empty();
        state.first = Some((finished, nonempty, status));
        cancellation.ready.notify_all();
    }
    true
}

unsafe extern "C" fn pause_decode(_: *const i32, _: i32, _: *mut f32, _: i32, data: *mut c_void) {
    // SAFETY: This state outlives the engine, which may still be sampling after cancel.
    let cancellation = unsafe { &*data.cast::<Cancellation>() };
    let mut state = cancellation.state.lock().unwrap();
    // The pinned async scheduler samples up to two batches before publishing the
    // first delta. Count calls, not token history, which lags on this path.
    state.n_samples += 1;
    if state.n_samples <= 2 {
        return;
    }
    // Leave room for the first delta to arrive, but prevent a natural finish.
    drop(
        cancellation
            .ready
            .wait_while(state, |s| {
                s.first.is_none()
                    && !s
                        .handle
                        .as_ref()
                        .is_some_and(|h| h.load(Ordering::Relaxed).is_null())
            })
            .unwrap(),
    );
}

fn cancel_during_callback(engine: &Engine, cancellation: &Cancellation) {
    let mut params = greedy(8);
    let data = ptr::from_ref(cancellation).cast_mut().cast();
    params.logits_processor = Some(pause_decode);
    params.logits_processor_user_data = data;
    let mut request = Request(ptr::null_mut(), PhantomData);
    // SAFETY: Engine and both callbacks' state outlive the request and its cleanup.
    let status = unsafe {
        sys::vllm_request_submit(
            engine.0,
            c"a".as_ptr(),
            &params,
            Some(cancel_first),
            data,
            &mut request.0,
        )
    };
    cancellation.state.lock().unwrap().handle = Some(AtomicPtr::new(request.0));
    cancellation.ready.notify_all();
    expect_status(status, OK);
    assert!(!request.0.is_null());
    // SAFETY: This is the submitting thread and the request is live.
    expect_status(unsafe { sys::vllm_request_wait(request.0) }, OK);
    let state = cancellation.state.lock().unwrap();
    assert_eq!(state.first, Some((false, true, OK)));
    assert_eq!(state.n_callbacks, 1);
    // SAFETY: The request handle is live and wait has joined its callback delivery.
    assert!(unsafe { sys::vllm_request_done(request.0) });
}

unsafe extern "C" fn force_a(_: *const i32, _: i32, logits: *mut f32, vocab: i32, _: *mut c_void) {
    // SAFETY: Native lends this contiguous, writable row for the duration of the callback.
    let row = unsafe { std::slice::from_raw_parts_mut(logits, vocab as usize) };
    row.fill(-1e30);
    if let Some(a) = row.get_mut(1) {
        *a = 1e30;
    }
}

fn pretokenized(
    engine: &Engine,
    params: &sys::vllm_sampling_params,
    expected: [i32; 3],
    text: &CStr,
) {
    let prompt = [0, 1]; // "a" with the Metaspace prefix.
    let mut tokens = [-1; 3];
    let mut count = 0;
    let mut out = empty_completion();
    // SAFETY: Engine is live; arrays, params, count, and completion storage live through the call.
    expect_status(
        unsafe {
            sys::vllm_complete_tokens(
                engine.0,
                prompt.as_ptr(),
                2,
                params,
                tokens.as_mut_ptr(),
                3,
                &mut count,
                &mut out.0,
            )
        },
        OK,
    );
    assert_eq!(count, 3);
    assert_eq!(tokens, expected);
    check_completion(&out, text);
}

fn chat(engine: &Engine) {
    let json = c"{\"messages\":[{\"role\":\"user\",\"content\":\"b\"}],\"temperature\":0,\"max_tokens\":3}";
    let mut response = Response(ptr::null_mut());
    // SAFETY: The request and output slot are valid for the duration of the call.
    expect_status(
        unsafe { sys::vllm_chat(engine.0, json.as_ptr(), &mut response.0) },
        OK,
    );
    let response_ptr = NonNull::new(response.0).expect("chat returned no response");
    // SAFETY: The result is a NUL-terminated string owned by response.
    let body: Value =
        serde_json::from_slice(unsafe { CStr::from_ptr(response_ptr.as_ptr()) }.to_bytes())
            .unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "bcb");
    assert_eq!(body["usage"]["prompt_tokens"], 4); // "b a", including the prefix.
    assert_eq!(body["usage"]["completion_tokens"], 3);
}

fn submit<'a>(engine: &'a Engine, prompt: &CStr, state: &'a Mutex<Stream>) -> Request<'a> {
    let mut request = Request(ptr::null_mut(), PhantomData);
    // SAFETY: The returned request borrows the engine and callback state until free.
    expect_status(
        unsafe {
            sys::vllm_request_submit(
                engine.0,
                prompt.as_ptr(),
                &greedy(3),
                Some(collect),
                ptr::from_ref(state).cast_mut().cast(),
                &mut request.0,
            )
        },
        OK,
    );
    assert!(!request.0.is_null());
    request
}

fn timed<T>(label: &str, run: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = run();
    eprintln!("{label}: {:.3} ms", start.elapsed().as_secs_f64() * 1_000.0);
    result
}

#[test]
fn tiny_model_native_lifecycle() {
    let model = timed("write fixture", || TinyModel::new().unwrap());
    timed("bad model path", || {
        let (status, engine) = load(&model.path().join("missing"));
        expect_status(status, MODEL_LOAD);
        assert!(engine.0.is_null());
        // SAFETY: No intervening ABI call has invalidated the load error.
        assert!(!unsafe { CStr::from_ptr(sys::vllm_last_error()) }.is_empty());
    });

    let cancellation = Cancellation::default();
    let engine = timed("load CPU engine", || {
        let (status, engine) = load(model.path());
        expect_status(status, OK);
        assert!(!engine.0.is_null());
        engine
    });
    timed("greedy completion", || complete(&engine));
    timed("stream", || {
        let state = Mutex::<Stream>::default();
        // SAFETY: Callback state lives until the blocking streaming call returns.
        expect_status(
            unsafe {
                sys::vllm_complete_stream(
                    engine.0,
                    c"a".as_ptr(),
                    &greedy(3),
                    Some(collect),
                    ptr::from_ref(&state).cast_mut().cast(),
                )
            },
            OK,
        );
        check_stream(&state, b"bcb");
    });
    timed("cancel in first callback", || {
        cancel_during_callback(&engine, &cancellation)
    });
    timed("concurrent requests", || {
        let states = [(); 3].map(|()| Mutex::<Stream>::default());
        let requests = [c"a", c"b", c"c"]
            .into_iter()
            .zip(&states)
            .map(|(prompt, state)| submit(&engine, prompt, state))
            .collect::<Vec<_>>();
        for (request, (state, expected)) in requests
            .iter()
            .zip(states.iter().zip([b"bcb", b"cbc", b"bcb"]))
        {
            // SAFETY: Parent engine and user data remain live through wait and free.
            expect_status(unsafe { sys::vllm_request_wait(request.0) }, OK);
            check_stream(state, expected);
        }
    });
    timed("pre-tokenized completion", || {
        pretokenized(&engine, &greedy(3), [2, 3, 2], c"bcb")
    });
    timed("host logits processor", || {
        let mut params = greedy(3);
        params.logits_processor = Some(force_a);
        pretokenized(&engine, &params, [1, 1, 1], c"aaa");
    });
    timed("chat", || chat(&engine));
    timed("drop without wait and reuse engine", || {
        let state = Mutex::<Stream>::default();
        drop(submit(&engine, c"a", &state));
        complete(&engine);
    });
    timed("engine teardown", || drop(engine));
}
