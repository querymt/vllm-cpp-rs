use std::any::Any;
use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{self, NonNull};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::{self, ThreadId};

use vllm_cpp_sys as ffi;

use crate::callback::{StreamControl, StreamEvent};
use crate::engine::{Engine, EngineInner};
use crate::error::{status_result, Error};
use crate::params::{
    check_blocking, inside_processor, to_cstring, LogitsProcessorRegistration, SamplingParams,
};

/// How a successfully waited non-blocking request ended.
///
/// This is a Rust-side classification because the native ABI does not expose its
/// cancellation flag. Callback panic/error takes precedence, followed by an
/// explicit callback stop, an observed terminal callback, and cancellation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RequestOutcome {
    /// Native generation delivered its terminal callback.
    Completed,
    /// The Rust callback returned [`StreamControl::Stop`] before the terminal event.
    StoppedByCallback,
    /// Rust requested cancellation before completion was observable.
    Cancelled,
}

/// An owned non-blocking streaming request.
///
/// A request keeps its parent [`Engine`] alive. Lifecycle methods require mutable
/// access, and the request is intentionally `Send` but not `Sync`.
pub struct Request {
    owners: Option<RequestOwners>,
    cancellation_requested: bool,
}

struct RequestOwners {
    raw: NonNull<ffi::vllm_request>,
    callback: Arc<AsyncCallbackState>,
    logits_processor: Option<LogitsProcessorRegistration>,
    engine: Arc<EngineInner>,
}

// SAFETY: The native request API allows exclusive lifecycle operations on other threads.
// Callback state is synchronized, and the engine is shared through Arc.
// NonNull keeps this bundle (and thus Request) !Sync.
unsafe impl Send for RequestOwners {}

impl std::fmt::Debug for Request {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Request")
            .field("raw", &self.owners().raw)
            .field("cancellation_requested", &self.cancellation_requested)
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// Submits a non-blocking streaming completion to the shared engine.
    ///
    /// The callback runs on a native delivery thread and receives an owned UTF-8
    /// copy of each delta. A callback panic is contained and later reported by
    /// [`Request::wait`] as [`Error::CallbackPanicked`].
    ///
    /// # Errors
    /// Returns an error if input conversion, registration, or native submission fails.
    pub fn submit<F>(
        &self,
        prompt: &str,
        params: &SamplingParams,
        callback: F,
    ) -> Result<Request, Error>
    where
        F: FnMut(StreamEvent) -> StreamControl + Send + 'static,
    {
        start_reaper()?;
        let prompt = to_cstring(prompt, "prompt")?;
        let (raw_params, logits_processor) = params.for_request(self.inner.raw.as_ptr().addr())?;
        let callback = Arc::new(AsyncCallbackState::new(callback));
        let mut output = ptr::null_mut();
        self.inner.mark_acceptance_unfenced();
        // SAFETY: the engine is retained by the returned Request, native code
        // copies prompt/parameters before returning, and Arc::as_ptr stays valid
        // even during submission and moves. Native code starts delivery only on
        // success; on failure the local Arc can drop when submit returns.
        let status = unsafe {
            ffi::vllm_request_submit(
                self.inner.raw.as_ptr(),
                prompt.as_ptr(),
                &raw const raw_params,
                Some(async_callback_trampoline),
                Arc::as_ptr(&callback).cast_mut().cast(),
                &raw mut output,
            )
        };
        status_result(status)?;
        // SAFETY: VLLM_OK publishes the live request handle.
        let raw = unsafe { NonNull::new_unchecked(output) };
        Ok(Request {
            owners: Some(RequestOwners {
                raw,
                callback,
                logits_processor,
                engine: Arc::clone(&self.inner),
            }),
            cancellation_requested: false,
        })
    }
}

impl Request {
    /// Returns whether native callback delivery has finished.
    #[must_use]
    pub fn is_done(&self) -> bool {
        // SAFETY: the live request supports atomic probes during delivery.
        unsafe { ffi::vllm_request_done(self.owners().raw.as_ptr()) }
    }

    /// Requests cancellation.
    ///
    /// Cancellation is idempotent. The ABI does not report whether this call
    /// changed native state, so [`wait`](Self::wait) returns
    /// [`RequestOutcome::Cancelled`] when cancellation succeeded after a false
    /// completion probe and no terminal callback was subsequently observed. A
    /// terminal callback wins that race unless the callback panics.
    ///
    /// # Errors
    /// Returns an error if native cancellation fails.
    pub fn cancel(&mut self) -> Result<(), Error> {
        let was_done = self.is_done();
        // SAFETY: mutable access serializes safe lifecycle calls and raw is live.
        let status = unsafe { ffi::vllm_request_cancel(self.owners().raw.as_ptr()) };
        status_result(status)?;
        self.cancellation_requested |= !was_done;
        Ok(())
    }

    /// Waits for callback delivery to finish and returns its terminal outcome.
    ///
    /// Calling this from this request's own callback returns
    /// [`Error::RequestCallbackThread`] without entering native code.
    ///
    /// # Errors
    /// Returns an error for callback failure, self-wait, or a native request failure.
    pub fn wait(&mut self) -> Result<RequestOutcome, Error> {
        check_blocking(self.owners().engine.raw.as_ptr().addr(), "wait")?;
        if self.owners().callback.is_delivery_thread() {
            return Err(Error::RequestCallbackThread { operation: "wait" });
        }
        // SAFETY: mutable access serializes safe lifecycle calls, raw is live,
        // and the delivery-thread case was rejected before the FFI call.
        let status = unsafe { ffi::vllm_request_wait(self.owners().raw.as_ptr()) };
        let native_result = status_result(status);
        if let Some(error) = self
            .owners()
            .logits_processor
            .as_ref()
            .and_then(LogitsProcessorRegistration::error)
        {
            return Err(error);
        }
        let callback_result = self.owners().callback.result(self.cancellation_requested);
        match callback_result {
            Err(error) => Err(error),
            Ok(Some(outcome)) => native_result.map(|()| outcome),
            Ok(None) => {
                native_result?;
                Err(Error::Runtime {
                    message: "request completed without a terminal callback or locally observable stop/cancellation"
                        .to_owned(),
                })
            }
        }
    }

    /// Copies the native request diagnostic after completion.
    ///
    /// Returns `None` while the request is running or when it completed without
    /// a native diagnostic. Callback panics are reported by [`wait`](Self::wait)
    /// rather than through this native string.
    ///
    /// # Errors
    /// Returns an error if the diagnostic is not valid UTF-8.
    pub fn native_error(&self) -> Result<Option<String>, Error> {
        if !self.is_done() {
            return Ok(None);
        }
        // SAFETY: done has acquired native publication of the request-owned error
        // string, and raw remains live for this copy.
        let pointer = unsafe { ffi::vllm_request_error(self.owners().raw.as_ptr()) };
        // SAFETY: the C contract promises a NUL-terminated string valid until
        // request_free; this method copies it before returning.
        let error = unsafe { CStr::from_ptr(pointer) }
            .to_str()
            .map_err(|_| Error::InvalidUtf8 {
                field: "request error",
            })?
            .to_owned();
        Ok((!error.is_empty()).then_some(error))
    }

    fn owners(&self) -> &RequestOwners {
        self.owners.as_ref().expect("only taken in Drop")
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        let defer = self.owners().callback.is_delivery_thread() || inside_processor();
        let owners = self.owners.take().expect("only taken in Drop");
        if defer {
            reap(move || owners.free());
        } else {
            owners.free();
        }
    }
}

impl RequestOwners {
    fn free(self) {
        // SAFETY: sole owner, not on this request's delivery thread. Native
        // free cancels and joins delivery before we release user_data.
        unsafe { ffi::vllm_request_free(self.raw.as_ptr()) };
        drop_contained(self.callback);
        drop_contained(self.logits_processor);
        drop(self.engine);
    }
}

fn drop_contained<T>(value: T) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(value))) {
        // If destroying the panic payload itself panics, stop here rather than
        // unwind out of the reaper or retry an unbounded chain of destructors.
        if let Err(nested) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
            std::mem::forget(nested);
        }
    }
}

struct CallbackOutcome {
    stopped: bool,
    saw_finished: bool,
    error: Option<Error>,
    panic: Option<Box<dyn Any + Send>>,
    delivery_thread: Option<ThreadId>,
}

struct AsyncCallbackState {
    callback: Mutex<Box<dyn FnMut(StreamEvent) -> StreamControl + Send + 'static>>,
    outcome: Mutex<CallbackOutcome>,
}

impl AsyncCallbackState {
    fn new<F>(callback: F) -> Self
    where
        F: FnMut(StreamEvent) -> StreamControl + Send + 'static,
    {
        Self {
            callback: Mutex::new(Box::new(callback)),
            outcome: Mutex::new(CallbackOutcome {
                stopped: false,
                saw_finished: false,
                error: None,
                panic: None,
                delivery_thread: None,
            }),
        }
    }

    fn record_delivery_thread(&self) {
        // Native code invokes user_data only from this request's single library-owned
        // delivery thread. Retain its ID through cleanup instead of marking only
        // an active trampoline, so every possible Rust re-entry from that thread
        // remains ineligible for synchronous wait/free.
        lock_unpoisoned(&self.outcome).delivery_thread = Some(thread::current().id());
    }

    fn is_delivery_thread(&self) -> bool {
        lock_unpoisoned(&self.outcome)
            .delivery_thread
            .as_ref()
            .is_some_and(|id| *id == thread::current().id())
    }

    fn record_error(&self, error: Error) {
        let mut outcome = lock_unpoisoned(&self.outcome);
        outcome.error = Some(error);
        outcome.stopped = true;
    }

    fn record_result(
        &self,
        result: Result<StreamControl, Box<dyn Any + Send>>,
        finished: bool,
    ) -> bool {
        let mut outcome = lock_unpoisoned(&self.outcome);
        outcome.saw_finished |= finished;
        match result {
            Ok(StreamControl::Continue) => true,
            Ok(StreamControl::Stop) => {
                outcome.stopped |= !finished;
                false
            }
            Err(payload) => {
                outcome.panic = Some(payload);
                outcome.stopped = true;
                false
            }
        }
    }

    fn result(&self, cancellation_requested: bool) -> Result<Option<RequestOutcome>, Error> {
        let outcome = lock_unpoisoned(&self.outcome);
        if outcome.panic.is_some() {
            return Err(Error::CallbackPanicked);
        }
        if let Some(error) = &outcome.error {
            return Err(error.clone());
        }
        if outcome.stopped {
            return Ok(Some(RequestOutcome::StoppedByCallback));
        }
        if outcome.saw_finished {
            return Ok(Some(RequestOutcome::Completed));
        }
        if cancellation_requested {
            return Ok(Some(RequestOutcome::Cancelled));
        }
        Ok(None)
    }
}

unsafe extern "C" fn async_callback_trampoline(
    delta_text: *const c_char,
    finished: bool,
    user_data: *mut c_void,
) -> bool {
    // SAFETY: submit retains the Arc behind user_data through request_free,
    // which joins delivery. All mutations use interior synchronization.
    let state = unsafe { &*user_data.cast::<AsyncCallbackState>() };
    state.record_delivery_thread();
    // SAFETY: native code lends a NUL-terminated string for this invocation.
    let delta = if let Ok(delta) = unsafe { CStr::from_ptr(delta_text) }.to_str() {
        delta.to_owned()
    } else {
        state.record_error(Error::InvalidUtf8 {
            field: "stream delta",
        });
        return false;
    };
    let event = StreamEvent { delta, finished };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut callback = lock_unpoisoned(&state.callback);
        callback(event)
    }));
    state.record_result(result, finished)
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

type Job = Box<dyn FnOnce() + Send>;
static REAPER: OnceLock<Result<mpsc::Sender<Job>, String>> = OnceLock::new();

pub(crate) fn start_reaper() -> Result<(), Error> {
    match REAPER.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<Job>();
        thread::Builder::new()
            .name("vllm-request-reaper".to_owned())
            .spawn(move || {
                for job in receiver {
                    job();
                }
            })
            .map(|_| sender)
            .map_err(|error| error.to_string())
    }) {
        Ok(_) => Ok(()),
        Err(message) => Err(Error::Runtime {
            message: format!("failed to start cleanup reaper: {message}"),
        }),
    }
}

pub(crate) fn defer_drop(value: impl Send + 'static) {
    reap(move || drop_contained(value));
}

fn reap(job: impl FnOnce() + Send + 'static) {
    // Started before submission/registration. Never drop a live job on the
    // sending thread: it could release user_data before delivery joins.
    let Some(Ok(sender)) = REAPER.get() else {
        std::process::abort()
    };
    if let Err(_unsent) = sender.send(Box::new(job)) {
        std::process::abort();
    }
}
