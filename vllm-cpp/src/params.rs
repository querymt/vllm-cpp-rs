use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::CString;
use std::fmt;
use std::mem::{align_of, size_of};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use vllm_cpp_sys as ffi;

use crate::abi::Compatibility;
use crate::error::{invalid_configuration, Error};

const NATIVE_DEFAULT_MAX_TOKENS: u32 = 16;

/// Device selection for a text, transcription, or embedding engine.
///
/// [`Auto`](Self::Auto) preserves native platform selection. [`Cuda`](Self::Cuda)
/// requires the CUDA platform; native loading fails rather than falling back to
/// another device when CUDA is unavailable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Device {
    /// Let vllm.cpp select the available platform.
    #[default]
    Auto,
    /// Require the CPU platform.
    Cpu,
    /// Require the CUDA platform without fallback.
    Cuda,
}

impl Device {
    pub(crate) const fn as_native(self) -> i32 {
        match self {
            Self::Auto => 0,
            Self::Cpu => 1,
            Self::Cuda => 2,
        }
    }
}

/// Native scheduler admission order.
///
/// Raw and serde chat request JSON can carry a `priority` field that the native
/// OpenAI-compatible path parses and submits. Direct completion, completion
/// streaming, and [`crate::Request`] submissions currently default to priority zero
/// and tie by arrival; caller-selected priorities for those direct APIs require a
/// future C ABI/API change.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SchedulerPolicy {
    /// Process requests in arrival order.
    #[default]
    Fcfs,
    /// Order requests by priority and then arrival time.
    ///
    /// This variant selects the native priority queue; it does not itself assign a
    /// priority to a request.
    Priority,

    /// Prefer requests sharing the longest cached prefix.
    LongestPrefixMatch,
}

impl SchedulerPolicy {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Fcfs => "fcfs",
            Self::Priority => "priority",
            Self::LongestPrefixMatch => "lpm",
        }
    }
}

/// A native tri-state setting whose default is resolved by vllm.cpp.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Toggle {
    /// Let vllm.cpp resolve the model or environment default.
    #[default]
    Default,
    /// Force the feature on.
    On,
    /// Force the feature off.
    Off,
}

impl Toggle {
    pub(crate) const fn as_native(self) -> i32 {
        match self {
            Self::Default => 0,
            Self::On => 1,
            Self::Off => 2,
        }
    }
}

type DynLogitsProcessor = dyn Fn(&[i32], &mut [f32]) + Send + Sync + 'static;

struct LogitsProcessor(Option<Box<DynLogitsProcessor>>);

impl Drop for LogitsProcessor {
    fn drop(&mut self) {
        // Request free joins delivery, not sampling. An in-flight invocation
        // can release the last Arc and its captures may own the engine itself.
        if inside_processor() {
            let callback = self.0.take();
            crate::request::reap(move || drop(callback));
        }
    }
}

impl fmt::Debug for LogitsProcessor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LogitsProcessor { .. }")
    }
}

/// One engine-side structured decoding constraint.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StructuredOutput {
    JsonSchema(String),
    Regex(String),
    Choice(Vec<String>),
    Grammar(String),
    JsonObject,
}

/// Owned sampling configuration for one generation request.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    temperature: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    max_tokens: Option<u32>,
    seed: Option<u64>,
    presence_penalty: f32,
    frequency_penalty: f32,
    repetition_penalty: f32,
    min_tokens: u32,
    ignore_eos: bool,
    stop: Vec<String>,
    structured_output: Option<StructuredOutput>,
    logits_processor: Option<Arc<LogitsProcessor>>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            max_tokens: Some(NATIVE_DEFAULT_MAX_TOKENS),
            seed: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            min_tokens: 0,
            ignore_eos: false,
            stop: Vec::new(),
            structured_output: None,
            logits_processor: None,
        }
    }
}

impl SamplingParams {
    /// Returns deterministic argmax sampling with native defaults otherwise.
    #[must_use]
    pub fn greedy() -> Self {
        Self::default().temperature(0.0)
    }

    #[must_use]
    pub fn temperature(mut self, value: f32) -> Self {
        self.temperature = value;
        self
    }

    #[must_use]
    pub fn top_p(mut self, value: f32) -> Self {
        self.top_p = value;
        self
    }

    #[must_use]
    pub fn top_k(mut self, value: i32) -> Self {
        self.top_k = value;
        self
    }

    #[must_use]
    pub fn min_p(mut self, value: f32) -> Self {
        self.min_p = value;
        self
    }

    /// Sets a finite generation limit.
    ///
    /// Zero is invalid; use [`unbounded`](Self::unbounded) to request native
    /// unbounded generation explicitly.
    #[must_use]
    pub fn max_tokens(mut self, value: u32) -> Self {
        self.max_tokens = Some(value);
        self
    }

    /// Removes the generation limit.
    #[must_use]
    pub fn unbounded(mut self) -> Self {
        self.max_tokens = None;
        self
    }

    #[must_use]
    pub fn seed(mut self, value: u64) -> Self {
        self.seed = Some(value);
        self
    }

    #[must_use]
    pub fn clear_seed(mut self) -> Self {
        self.seed = None;
        self
    }

    #[must_use]
    pub fn presence_penalty(mut self, value: f32) -> Self {
        self.presence_penalty = value;
        self
    }

    #[must_use]
    pub fn frequency_penalty(mut self, value: f32) -> Self {
        self.frequency_penalty = value;
        self
    }

    #[must_use]
    pub fn repetition_penalty(mut self, value: f32) -> Self {
        self.repetition_penalty = value;
        self
    }

    #[must_use]
    pub fn min_tokens(mut self, value: u32) -> Self {
        self.min_tokens = value;
        self
    }

    #[must_use]
    pub fn ignore_eos(mut self, value: bool) -> Self {
        self.ignore_eos = value;
        self
    }

    #[must_use]
    pub fn stop(mut self, value: impl Into<String>) -> Self {
        self.stop.push(value.into());
        self
    }

    #[must_use]
    pub fn stop_all<I, S>(mut self, values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.stop.extend(values.into_iter().map(Into::into));
        self
    }

    #[must_use]
    pub fn structured_output(mut self, value: StructuredOutput) -> Self {
        self.structured_output = Some(value);
        self
    }

    /// Installs a host-side processor that can inspect generated token IDs and
    /// mutate one request's logits before each sampling step.
    ///
    /// The processor may run concurrently for different requests, so it must be
    /// `Send + Sync`. Cloned parameters share the processor. A panic is contained
    /// before the C boundary and reported as [`Error::LogitsProcessorPanicked`]
    /// after the bounded generation call or from [`crate::Request::wait`]. The
    /// callback state remains registered through the call or request lifetime;
    /// stale native invocations after cleanup become no-ops.
    #[must_use]
    pub fn logits_processor<F>(mut self, processor: F) -> Self
    where
        F: Fn(&[i32], &mut [f32]) + Send + Sync + 'static,
    {
        self.logits_processor = Some(Arc::new(LogitsProcessor(Some(Box::new(processor)))));
        self
    }

    /// Removes a previously configured custom logits processor.
    #[must_use]
    pub fn clear_logits_processor(mut self) -> Self {
        self.logits_processor = None;
        self
    }

    pub(crate) fn marshal(
        &self,
        compatibility: &Compatibility,
        engine: usize,
    ) -> Result<MarshaledSamplingParams, Error> {
        MarshaledSamplingParams::new(self, compatibility, engine)
    }
}

pub(crate) struct MarshaledSamplingParams {
    raw: ffi::vllm_sampling_params,
    _stop: Vec<CString>,
    _stop_pointers: Vec<*const c_char>,
    _structured_string: Option<CString>,
    _choices: Vec<CString>,
    _choice_pointers: Vec<*const c_char>,
    logits_processor: Option<LogitsProcessorRegistration>,
}

impl MarshaledSamplingParams {
    fn new(
        params: &SamplingParams,
        compatibility: &Compatibility,
        engine: usize,
    ) -> Result<Self, Error> {
        let mut raw = compatibility.sampling_params_default();
        raw.temperature = params.temperature;
        raw.top_p = params.top_p;
        raw.top_k = params.top_k;
        raw.min_p = params.min_p;
        raw.max_tokens = optional_u32_to_i32(params.max_tokens, "max_tokens")?;
        raw.seed = params.seed.unwrap_or(0);
        raw.has_seed = i32::from(params.seed.is_some());
        raw.presence_penalty = params.presence_penalty;
        raw.frequency_penalty = params.frequency_penalty;
        raw.repetition_penalty = params.repetition_penalty;
        raw.min_tokens = u32_to_i32(params.min_tokens, "min_tokens")?;
        raw.ignore_eos = i32::from(params.ignore_eos);

        let stop = strings_to_cstrings(&params.stop, "stop string")?;
        let stop_pointers = stop.iter().map(|value| value.as_ptr()).collect::<Vec<_>>();
        raw.stop = pointer_or_null(&stop_pointers);
        raw.n_stop = length_to_i32(stop_pointers.len(), "stop strings")?;

        let mut structured_string = None;
        let mut choices = Vec::new();
        let mut choice_pointers = Vec::new();
        if let Some(structured) = &params.structured_output {
            match structured {
                StructuredOutput::JsonSchema(value) => {
                    structured_string = Some(to_cstring(value, "JSON schema")?);
                    raw.structured_json = structured_string.as_ref().unwrap().as_ptr();
                }
                StructuredOutput::Regex(value) => {
                    structured_string = Some(to_cstring(value, "structured regex")?);
                    raw.structured_regex = structured_string.as_ref().unwrap().as_ptr();
                }
                StructuredOutput::Choice(values) => {
                    if values.is_empty() {
                        return Err(invalid_configuration(
                            "structured choices must contain at least one value",
                        ));
                    }
                    choices = strings_to_cstrings(values, "structured choice")?;
                    choice_pointers = choices
                        .iter()
                        .map(|value| value.as_ptr())
                        .collect::<Vec<_>>();
                    raw.structured_choice = pointer_or_null(&choice_pointers);
                    raw.n_structured_choice =
                        length_to_i32(choice_pointers.len(), "structured choices")?;
                }
                StructuredOutput::Grammar(value) => {
                    structured_string = Some(to_cstring(value, "structured grammar")?);
                    raw.structured_grammar = structured_string.as_ref().unwrap().as_ptr();
                }
                StructuredOutput::JsonObject => raw.structured_json_object = 1,
            }
        }

        let mut logits_processor = None;
        if let Some(processor) = &params.logits_processor {
            if params.max_tokens.is_none() {
                return Err(invalid_configuration(
                    "custom logits processors require bounded max_tokens because the native callback cannot abort generation",
                ));
            }
            let registration = LogitsProcessorRegistration::new(Arc::clone(processor), engine)?;
            raw.logits_processor = Some(logits_processor_trampoline);
            raw.logits_processor_user_data = registration.user_data();
            logits_processor = Some(registration);
        }

        Ok(Self {
            raw,
            _stop: stop,
            _stop_pointers: stop_pointers,
            _structured_string: structured_string,
            _choices: choices,
            _choice_pointers: choice_pointers,
            logits_processor,
        })
    }

    pub(crate) const fn raw(&self) -> &ffi::vllm_sampling_params {
        &self.raw
    }

    pub(crate) fn logits_processor_error(&self) -> Option<Error> {
        self.logits_processor
            .as_ref()
            .and_then(LogitsProcessorRegistration::error)
    }

    pub(crate) fn take_logits_processor(&mut self) -> Option<LogitsProcessorRegistration> {
        self.logits_processor.take()
    }
}

const PROCESSOR_OK: u8 = 0;
const PROCESSOR_PANICKED: u8 = 1;
const PROCESSOR_INVALID_INPUT: u8 = 2;

static NEXT_PROCESSOR_ID: AtomicUsize = AtomicUsize::new(1);
static LOGITS_PROCESSORS: OnceLock<Mutex<HashMap<usize, Weak<LogitsProcessorState>>>> =
    OnceLock::new();

pub(crate) struct LogitsProcessorRegistration {
    id: usize,
    state: Arc<LogitsProcessorState>,
}

impl LogitsProcessorRegistration {
    fn new(callback: Arc<LogitsProcessor>, engine: usize) -> Result<Self, Error> {
        crate::request::start_reaper()?;
        // Never reuse an ID: a stale native invocation must not hit a new request.
        let id = NEXT_PROCESSOR_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| invalid_configuration("processor IDs exhausted"))?;
        let state = Arc::new(LogitsProcessorState {
            callback,
            engine,
            failure: AtomicU8::new(PROCESSOR_OK),
        });
        lock_unpoisoned(logits_processor_registry()).insert(id, Arc::downgrade(&state));
        Ok(Self { id, state })
    }

    fn user_data(&self) -> *mut c_void {
        ptr::without_provenance_mut(self.id)
    }

    pub(crate) fn error(&self) -> Option<Error> {
        self.state.error()
    }
}

impl Drop for LogitsProcessorRegistration {
    fn drop(&mut self) {
        lock_unpoisoned(logits_processor_registry()).remove(&self.id);
    }
}

fn logits_processor_registry() -> &'static Mutex<HashMap<usize, Weak<LogitsProcessorState>>> {
    LOGITS_PROCESSORS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn registered_logits_processor(id: usize) -> Option<Arc<LogitsProcessorState>> {
    lock_unpoisoned(logits_processor_registry())
        .get(&id)
        .and_then(Weak::upgrade)
}

struct LogitsProcessorState {
    callback: Arc<LogitsProcessor>,
    engine: usize,
    failure: AtomicU8,
}

impl LogitsProcessorState {
    pub(crate) fn error(&self) -> Option<Error> {
        match self.failure.load(Ordering::Acquire) {
            PROCESSOR_OK => None,
            PROCESSOR_PANICKED => Some(Error::LogitsProcessorPanicked),
            PROCESSOR_INVALID_INPUT => Some(Error::Runtime {
                message: "native logits processor callback received invalid pointers or lengths"
                    .to_owned(),
            }),
            _ => Some(Error::Runtime {
                message: "native logits processor callback entered an unknown failure state"
                    .to_owned(),
            }),
        }
    }

    fn record_failure(&self, failure: u8) {
        let _ = self.failure.compare_exchange(
            PROCESSOR_OK,
            failure,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

thread_local! {
    static PROCESSING: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) fn inside_processor() -> bool {
    PROCESSING.get().is_some()
}

pub(crate) fn check_blocking(engine: usize, operation: &'static str) -> Result<(), Error> {
    if PROCESSING.get() == Some(engine) {
        return Err(Error::RequestCallbackThread { operation });
    }
    Ok(())
}

struct RestoreProcessor(Option<usize>);
impl Drop for RestoreProcessor {
    fn drop(&mut self) {
        PROCESSING.set(self.0);
    }
}

unsafe extern "C" fn logits_processor_trampoline(
    token_ids: *const i32,
    n_token_ids: i32,
    logits: *mut f32,
    vocab_size: i32,
    user_data: *mut c_void,
) {
    // The local Arc can be the final owner after concurrent request teardown.
    // Its user captures, guards, and every early return must unwind inside Rust.
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
        if user_data.is_null() {
            return;
        }
        // Declare before state so even early returns drop the last processor
        // Arc while the worker marker is still set.
        let _restore = RestoreProcessor(PROCESSING.get());
        let Some(state) = registered_logits_processor(user_data.addr()) else {
            return;
        };
        PROCESSING.set(Some(state.engine));
        if state.failure.load(Ordering::Acquire) != PROCESSOR_OK {
            return;
        }
        if n_token_ids < 0
            || vocab_size <= 0
            || (n_token_ids > 0 && token_ids.is_null())
            || logits.is_null()
            || (n_token_ids > 0 && !valid_slice_layout(token_ids, n_token_ids as usize))
            || !valid_slice_layout(logits, vocab_size as usize)
        {
            state.record_failure(PROCESSOR_INVALID_INPUT);
            return;
        }

        let tokens = if n_token_ids == 0 {
            &[]
        } else {
            // SAFETY: the native callback contract lends this aligned token slice for
            // this invocation, and the validated length fits Rust slice bounds.
            unsafe { slice::from_raw_parts(token_ids, n_token_ids as usize) }
        };
        // SAFETY: the native callback contract lends this aligned, uniquely mutable
        // logits row for this invocation, and the validated length fits slice bounds.
        let logits = unsafe { slice::from_raw_parts_mut(logits, vocab_size as usize) };
        let callback = state.callback.0.as_ref().expect("live processor");
        let result = catch_unwind(AssertUnwindSafe(|| callback(tokens, logits)));
        // Native top-k/top-p use C++ ordering algorithms. NaN breaks strict
        // weak ordering, even if the processor panicked after writing it.
        for value in logits {
            if value.is_nan() {
                *value = f32::NEG_INFINITY;
            }
        }
        if let Err(payload) = result {
            state.record_failure(PROCESSOR_PANICKED);
            crate::request::reap(move || drop(payload));
        }
    })) {
        discard_panic_payload(payload);
    }
}

fn valid_slice_layout<T>(pointer: *const T, length: usize) -> bool {
    !pointer.is_null()
        && (pointer as usize) % align_of::<T>() == 0
        && length <= (isize::MAX as usize) / size_of::<T>()
}

fn discard_panic_payload(payload: Box<dyn std::any::Any + Send>) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
        std::mem::forget(payload);
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn to_cstring(value: &str, field: &'static str) -> Result<CString, Error> {
    CString::new(value).map_err(|_| Error::InteriorNul { field })
}

fn strings_to_cstrings(values: &[String], field: &'static str) -> Result<Vec<CString>, Error> {
    values
        .iter()
        .map(|value| to_cstring(value, field))
        .collect()
}

fn pointer_or_null(values: &[*const c_char]) -> *const *const c_char {
    if values.is_empty() {
        ptr::null()
    } else {
        values.as_ptr()
    }
}

fn optional_u32_to_i32(value: Option<u32>, field: &'static str) -> Result<i32, Error> {
    match value {
        Some(0) => Err(invalid_configuration(format!(
            "{field} must be greater than zero; use unbounded() for no limit"
        ))),
        Some(value) => u32_to_i32(value, field),
        None => Ok(0),
    }
}

fn u32_to_i32(value: u32, field: &'static str) -> Result<i32, Error> {
    i32::try_from(value)
        .map_err(|_| invalid_configuration(format!("{field} exceeds native i32 range")))
}

fn length_to_i32(value: usize, field: &'static str) -> Result<i32, Error> {
    i32::try_from(value).map_err(|_| invalid_configuration(format!("too many {field}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;

    fn register(
        callback: impl Fn(&[i32], &mut [f32]) + Send + Sync + 'static,
    ) -> LogitsProcessorRegistration {
        LogitsProcessorRegistration::new(Arc::new(LogitsProcessor(Some(Box::new(callback)))), 1)
            .unwrap()
    }

    fn invoke(id: usize, row: &mut [f32]) {
        let tokens = [3, 5];
        // SAFETY: both arrays are live, disjoint and correctly sized. The ID
        // is an opaque registry key, never dereferenced by the trampoline.
        unsafe {
            logits_processor_trampoline(
                tokens.as_ptr(),
                2,
                row.as_mut_ptr(),
                i32::try_from(row.len()).unwrap(),
                ptr::without_provenance_mut(id),
            )
        };
    }

    #[test]
    fn masks_nan_and_rejects_same_engine_reentry() {
        let registration = register(|tokens, row| {
            assert_eq!(tokens, &[3, 5]);
            for op in ["complete", "complete_tokens", "chat", "wait"] {
                assert_eq!(
                    check_blocking(1, op),
                    Err(Error::RequestCallbackThread { operation: op })
                );
                assert!(check_blocking(2, op).is_ok());
            }
            row[0] = f32::NAN;
        });
        let mut row = [0., f32::INFINITY, f32::NEG_INFINITY, 1.];
        invoke(registration.id, &mut row);
        assert_eq!(registration.error(), None);
        assert_eq!(
            row,
            [f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY, 1.]
        );
        assert!(!inside_processor());
    }

    #[test]
    fn masks_nan_on_panic_and_skips_failed_or_stale_processors() {
        let registration = register(|_, row| {
            row[0] = f32::NAN;
            panic!("processor");
        });
        let mut row = [1.];
        invoke(registration.id, &mut row);
        assert_eq!(row, [f32::NEG_INFINITY]);
        assert_eq!(registration.error(), Some(Error::LogitsProcessorPanicked));
        row[0] = 2.;
        invoke(registration.id, &mut row);
        let id = register(|_, row| row[0] = 0.).id;
        invoke(id, &mut row);
        assert_eq!(row, [2.]);
        assert!(!inside_processor());
    }

    #[test]
    fn concurrent_unregister_drops_captures_off_worker() {
        struct Capture(mpsc::Sender<thread::ThreadId>);
        impl Drop for Capture {
            fn drop(&mut self) {
                self.0.send(thread::current().id()).unwrap();
                panic!("capture destructor");
            }
        }
        let (tx, rx) = mpsc::channel();
        let capture = Capture(tx);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let worker_barrier = barrier.clone();
        let registration = register(move |_, _| {
            let _keep = &capture;
            worker_barrier.wait();
            worker_barrier.wait();
        });
        let id = registration.id;
        let worker = thread::spawn(move || invoke(id, &mut [0.]));
        barrier.wait();
        drop(registration);
        barrier.wait();
        assert_ne!(rx.recv().unwrap(), worker.thread().id());
        worker.join().unwrap();
    }
}
