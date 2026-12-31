use std::ffi::{CStr, OsString};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use vllm_cpp_sys as ffi;

use crate::abi::check_abi;
use crate::callback::{
    callback_trampoline, CallbackState, StreamControl, StreamEvent, StreamOutcome,
};
use crate::error::{invalid_configuration, status_result, Error};
use crate::params::{
    to_cstring, LogitsProcessorRegistration, ModelParams, SamplingParams, TranscriptionParams,
    VideoModelParams, VideoMuxParams, VideoParams,
};

/// A cloneable, `Send + Sync` vllm.cpp text-generation engine.
#[derive(Clone)]
pub struct Engine {
    pub(crate) inner: Arc<EngineInner>,
}

pub(crate) struct TextTask;
#[derive(Debug)]
struct TranscriptionTask;
#[derive(Debug)]
struct EmbeddingTask;

#[derive(Debug)]
pub(crate) struct OwnedEngine<Task> {
    pub(crate) raw: NonNull<ffi::vllm_engine>,
    acceptance_unfenced: AtomicBool,
    _task: PhantomData<Task>,
}
pub(crate) type EngineInner = OwnedEngine<TextTask>;

impl EngineInner {
    // Native abort enqueues work without waiting for the runner.
    pub(crate) fn mark_acceptance_unfenced(&self) {
        self.acceptance_unfenced.store(true, Ordering::Relaxed);
    }

    fn finish_counted_completion(
        &self,
        status: ffi::vllm_status,
        raw: &mut MaybeUninit<ffi::vllm_completion>,
        processor: Option<&LogitsProcessorRegistration>,
        params: &SamplingParams,
    ) -> Result<Completion, Error> {
        let result = finish_completion(status, raw, processor)
            .and_then(|result| completion_from_raw(result.0));
        let fenced = match result
            .as_ref()
            .ok()
            .and_then(|value| value.finish_reason.as_ref())
        {
            Some(FinishReason::Length) => true,
            Some(FinishReason::Stop) => params.stop().len() == 0,
            _ => false,
        };
        if !fenced {
            self.mark_acceptance_unfenced();
        }
        result
    }
}

/// A movable owner for blocking native transcription.
///
/// This engine is `Send` but not `Sync`: native transcription does not lock
/// the handle, so transcription requires exclusive access.
#[derive(Debug)]
pub struct TranscriptionEngine {
    inner: OwnedEngine<TranscriptionTask>,
}

impl TranscriptionEngine {
    pub(crate) fn raw_mut(&mut self) -> *mut ffi::vllm_engine {
        self.inner.raw.as_ptr()
    }
}

/// A shareable embedding engine. Native code serializes batches per handle.
#[derive(Debug)]
pub struct EmbeddingEngine {
    inner: OwnedEngine<EmbeddingTask>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Engine")
            .field("raw", &self.inner.raw)
            .finish_non_exhaustive()
    }
}

/// Independent engine-wide totals; these are not per-request statistics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpeculativeAcceptance {
    /// Draft tokens verified by the target.
    pub drafts_proposed: i64,
    /// Draft tokens accepted by the target.
    pub drafts_accepted: i64,
    /// Request steps that verified at least one draft.
    pub drafted_request_steps: i64,
}

/// Why native generation finished.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FinishReason {
    /// Reached EOS or a stop string.
    Stop,
    /// Reached the token budget.
    Length,
    /// Native generation was aborted.
    Abort,
    /// Native generation reported an error.
    Error,
    /// Native repetition detection ended generation.
    Repetition,
    /// Native code supplied the `unknown` reason.
    Unknown,
    /// A reason not recognized by these bindings.
    Other(String),
}

/// A Rust-owned blocking completion result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Completion {
    /// Detokenized completion text.
    pub text: String,
    /// Native finish reason, if supplied.
    pub finish_reason: Option<FinishReason>,
    /// Number of input tokens.
    pub prompt_tokens: u32,
    /// Number of generated tokens.
    pub completion_tokens: u32,
}

/// A Rust-owned pre-tokenized completion result.
///
/// [`Self::token_ids`] contains only IDs that fit the caller's reporting buffer.
/// Exact truncation is available only when completion metadata is requested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenCompletion {
    /// Generated token IDs written to the output buffer.
    pub token_ids: Vec<i32>,
    /// Completion text and metadata when requested.
    pub completion: Option<Completion>,
    /// Whether native generation produced additional IDs, if metadata was requested.
    pub truncated: Option<bool>,
}

/// A Rust-owned transcription result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcription {
    /// Decoded transcript, if available.
    pub text: Option<String>,
    /// Native transcription token IDs.
    pub token_ids: Vec<i32>,
}

/// A Rust-owned row-major embedding batch.
///
/// Rows preserve input order. The flattened values and all row views remain
/// independent of native result storage.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingResult {
    values: Vec<f32>,
    dimension: usize,
    prompt_tokens: u32,
}

impl EmbeddingResult {
    /// Returns all row-major values.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Returns the number of embedding rows.
    #[must_use]
    pub fn n_embeddings(&self) -> usize {
        self.values
            .len()
            .checked_div(self.dimension)
            .unwrap_or_default()
    }

    /// Returns the number of values in each row.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the total number of native input tokens for the batch.
    #[must_use]
    pub fn prompt_tokens(&self) -> u32 {
        self.prompt_tokens
    }

    /// Returns one row, or `None` when `index` is out of bounds.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&[f32]> {
        self.rows().nth(index)
    }

    /// Iterates over rows in input order.
    pub fn rows(&self) -> std::slice::ChunksExact<'_, f32> {
        self.values.chunks_exact(self.dimension.max(1))
    }
}

/// Rust-owned output from one completed video generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VideoResult {
    /// Directory containing the generated PPM frames.
    pub frame_dir: PathBuf,
    /// Generated WAV path.
    pub audio_path: PathBuf,
    /// Number of generated frames.
    pub frame_count: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame rate.
    pub fps: u32,
    /// Audio sample rate in hertz.
    pub sample_rate: u32,
    /// Separate ffmpeg arguments, including the executable.
    pub mux_argv: Vec<OsString>,
}

// Native vllm.cpp v0.0.2 can crash with a double free in init_none_hash
// when two engines load at once. Make all safe vllm_engine_load calls take turns.
pub(crate) static ENGINE_LOAD: Mutex<()> = Mutex::new(());

impl<Task> OwnedEngine<Task> {
    pub(crate) fn load(params: &ModelParams) -> Result<Self, Error> {
        check_abi()?;
        let mut output = ptr::null_mut();
        let status = {
            let _guard = ENGINE_LOAD
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: ABI checked, params owns all input strings for this call
            // and output is writable. Native publishes ownership only on success.
            unsafe { ffi::vllm_engine_load(&raw const params.raw, &raw mut output) }
        };
        status_result(status)?;
        let raw =
            NonNull::new(output).ok_or_else(|| invalid_native_output("engine", "null handle"))?;
        Ok(Self {
            raw,
            acceptance_unfenced: AtomicBool::new(false),
            _task: PhantomData,
        })
    }
}
impl<Task> Drop for OwnedEngine<Task> {
    fn drop(&mut self) {
        // SAFETY: each OwnedEngine exclusively owns one live handle. Native
        // teardown joins engine workers before returning.
        unsafe { ffi::vllm_engine_free(self.raw.as_ptr()) };
    }
}

// SAFETY: vllm.cpp documents concurrent text completion submissions as
// thread-safe, and Arc keeps the text engine live through active operations.
unsafe impl Send for OwnedEngine<TextTask> {}
// SAFETY: shared text owners submit through native AsyncLLM; Arc prevents
// destruction from racing an operation. No other task owner receives this impl.
unsafe impl Sync for OwnedEngine<TextTask> {}

// SAFETY: the native handle has no thread affinity; transcription requires &mut.
unsafe impl Send for OwnedEngine<TranscriptionTask> {}
// SAFETY: native embedding calls serialize per handle, and Drop is exclusive.
unsafe impl Send for OwnedEngine<EmbeddingTask> {}
// SAFETY: vllm_embed serializes all access to its pooling engine with embed_mutex.
unsafe impl Sync for OwnedEngine<EmbeddingTask> {}

impl Engine {
    /// Copies cumulative native speculative-decoding counters, without resetting them.
    ///
    /// This read is available before inference and after normal blocking text or
    /// token completions (request completion metadata for tokens). On this ABI,
    /// chat, streaming, submitted requests and abnormal completion may leave
    /// queued native work without an observable fence; they disable reads for
    /// this handle, without changing inference behavior.
    ///
    /// # Errors
    /// Returns an error if another handle or request exists, the native runner
    /// may still be active, or the checkpoint does not support text generation.
    pub fn speculative_acceptance(&mut self) -> Result<SpeculativeAcceptance, Error> {
        let inner = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            invalid_configuration(
                "speculative acceptance requires the sole engine handle and no live requests",
            )
        })?;
        if *inner.acceptance_unfenced.get_mut() {
            return Err(invalid_configuration(
                "native runner quiescence is not known after this inference path",
            ));
        }
        let mut out = MaybeUninit::uninit();
        // SAFETY: sole ownership rules out new work. Accepted blocking paths
        // publish core-generated terminal output after runner verification;
        // paths that can return without that fence prohibit this access.
        status_result(unsafe {
            ffi::vllm_engine_spec_acceptance(inner.raw.as_ptr(), out.as_mut_ptr())
        })?;
        // SAFETY: the successful call initializes all three counters.
        let out = unsafe { out.assume_init() };
        Ok(SpeculativeAcceptance {
            drafts_proposed: out.drafts_proposed,
            drafts_accepted: out.drafts_accepted,
            drafted_request_steps: out.drafted_request_steps,
        })
    }

    /// Loads a local model using native defaults.
    ///
    /// Safe engine loads take turns: concurrent native loads can crash in
    /// vllm.cpp v0.0.2 with a double free in `init_none_hash`.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch, invalid path, or failed load.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    /// Loads a checkpoint with the specified native model parameters.
    ///
    /// Like [`Self::load`], this serializes native loads to avoid the
    /// v0.0.2 `init_none_hash` double free.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch or if the checkpoint cannot be loaded.
    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        let inner = OwnedEngine::load(params)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }
}
impl TranscriptionEngine {
    /// Loads a local model using native defaults.
    ///
    /// Safe engine loads take turns: concurrent native loads can crash in
    /// vllm.cpp v0.0.2 with a double free in `init_none_hash`.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch, invalid path, or failed load.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    /// Loads a checkpoint with the specified native model parameters.
    ///
    /// Like [`Self::load`], this serializes native loads to avoid the
    /// v0.0.2 `init_none_hash` double free.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch or if the checkpoint cannot be loaded.
    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        let inner = OwnedEngine::load(params)?;
        Ok(Self { inner })
    }
}
impl EmbeddingEngine {
    /// Loads a local model using native defaults.
    ///
    /// Safe engine loads take turns: concurrent native loads can crash in
    /// vllm.cpp v0.0.2 with a double free in `init_none_hash`.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch, invalid path, or failed load.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    /// Loads a checkpoint with the specified native model parameters.
    ///
    /// Like [`Self::load`], this serializes native loads to avoid the
    /// v0.0.2 `init_none_hash` double free.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch or if the checkpoint cannot be loaded.
    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        let inner = OwnedEngine::load(params)?;
        Ok(Self { inner })
    }
}

impl Engine {
    /// Runs one blocking text completion.
    ///
    /// # Errors
    /// Returns an error if input conversion, generation, or the logits processor fails.
    pub fn complete(&self, prompt: &str, params: &SamplingParams) -> Result<Completion, Error> {
        crate::params::check_blocking(self.inner.raw.as_ptr().addr(), "complete")?;
        let prompt = to_cstring(prompt, "prompt")?;
        let (raw_params, processor) = params.for_request(self.inner.raw.as_ptr().addr())?;
        let mut raw = MaybeUninit::<ffi::vllm_completion>::uninit();
        // SAFETY: the engine is owned and live, all pointers remain valid for the
        // call, and out storage is initialized by native code on success.
        let status = unsafe {
            ffi::vllm_complete(
                self.inner.raw.as_ptr(),
                prompt.as_ptr(),
                &raw const raw_params,
                raw.as_mut_ptr(),
            )
        };
        self.inner
            .finish_counted_completion(status, &mut raw, processor.as_ref(), params)
    }

    /// Runs one blocking completion from a pre-tokenized prompt.
    ///
    /// `prompt_tokens` is borrowed only for this call. `max_output_tokens` limits
    /// how many generated IDs are reported; it does not limit generation. Set
    /// `include_completion` to request text and exact truncation metadata.
    ///
    /// Use only IDs from this model's tokenizer. CPU and CUDA reject
    /// out-of-range IDs with an error, but the native v0.0.2 Vulkan embedding
    /// gather can read out of bounds. The bindings do not check token IDs.
    ///
    /// # Errors
    /// Returns an error if the buffer size is unrepresentable or generation fails.
    pub fn complete_tokens(
        &self,
        prompt_tokens: &[i32],
        params: &SamplingParams,
        max_output_tokens: usize,
        include_completion: bool,
    ) -> Result<TokenCompletion, Error> {
        crate::params::check_blocking(self.inner.raw.as_ptr().addr(), "complete_tokens")?;
        let prompt_len = i32::try_from(prompt_tokens.len())
            .map_err(|_| invalid_configuration("too many prompt tokens"))?;
        let capacity = i32::try_from(max_output_tokens)
            .map_err(|_| invalid_configuration("max_output_tokens exceeds i32"))?;
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(max_output_tokens)
            .map_err(|_| invalid_configuration("cannot allocate token output"))?;
        tokens.resize(max_output_tokens, 0);
        let (raw_params, processor) = params.for_request(self.inner.raw.as_ptr().addr())?;
        let mut written = 0;
        let mut raw = MaybeUninit::uninit();
        // SAFETY: live engine, inputs and registration; checked counts match
        // the two disjoint buffers. Native initializes the result on success.
        let status = unsafe {
            ffi::vllm_complete_tokens(
                self.inner.raw.as_ptr(),
                prompt_tokens.as_ptr(),
                prompt_len,
                &raw const raw_params,
                tokens.as_mut_ptr(),
                capacity,
                &raw mut written,
                if include_completion {
                    raw.as_mut_ptr()
                } else {
                    ptr::null_mut()
                },
            )
        };
        let completion = if include_completion {
            Some(self.inner.finish_counted_completion(
                status,
                &mut raw,
                processor.as_ref(),
                params,
            )?)
        } else {
            self.inner.mark_acceptance_unfenced();
            status_result(status)?;
            if let Some(error) = processor
                .as_ref()
                .and_then(LogitsProcessorRegistration::error)
            {
                return Err(error);
            }
            None
        };
        let written = usize::try_from(written)
            .map_err(|_| invalid_native_output("written token count", "count is negative"))?;
        tokens.truncate(written);
        let truncated = completion
            .as_ref()
            .map(|result| written < result.completion_tokens as usize);
        Ok(TokenCompletion {
            token_ids: tokens,
            completion,
            truncated,
        })
    }

    /// Runs one blocking streaming text completion.
    ///
    /// A callback panic is resumed only after native code has aborted the request
    /// and returned across the FFI boundary.
    ///
    /// # Errors
    /// Returns an error if input conversion, generation, or the logits processor fails.
    ///
    /// # Panics
    /// Resumes a callback panic on the caller after native streaming returns.
    pub fn complete_stream<F>(
        &self,
        prompt: &str,
        params: &SamplingParams,
        mut callback: F,
    ) -> Result<StreamOutcome, Error>
    where
        F: FnMut(StreamEvent) -> StreamControl,
    {
        crate::params::check_blocking(self.inner.raw.as_ptr().addr(), "complete_stream")?;
        let prompt = to_cstring(prompt, "prompt")?;
        let (raw_params, processor) = params.for_request(self.inner.raw.as_ptr().addr())?;
        let mut state = CallbackState::new(&mut callback);
        self.inner.mark_acceptance_unfenced();
        // SAFETY: state has a stable stack address for this blocking call; the C
        // API does not retain user_data after returning.
        let status = unsafe {
            ffi::vllm_complete_stream(
                self.inner.raw.as_ptr(),
                prompt.as_ptr(),
                &raw const raw_params,
                Some(callback_trampoline::<F>),
                ptr::from_mut(&mut state).cast(),
            )
        };
        if let Some(payload) = state.take_panic() {
            std::panic::resume_unwind(payload);
        }
        if let Some(error) = state.take_error() {
            return Err(error);
        }
        if let Some(error) = processor
            .as_ref()
            .and_then(LogitsProcessorRegistration::error)
        {
            return Err(error);
        }
        status_result(status)?;
        Ok(StreamOutcome {
            stopped_by_callback: state.stopped(),
        })
    }

    /// Runs one blocking OpenAI-style chat request and returns response JSON.
    ///
    /// # Errors
    /// Returns an error for rejected JSON, generation failure, or invalid output UTF-8.
    pub fn chat_json(&self, request_json: &str) -> Result<String, Error> {
        crate::params::check_blocking(self.inner.raw.as_ptr().addr(), "chat_json")?;
        let request = to_cstring(request_json, "chat request JSON")?;
        let mut output: *mut c_char = ptr::null_mut();
        self.inner.mark_acceptance_unfenced();
        // SAFETY: the engine and request pointers are valid for the call and the
        // returned string is released by NativeStringGuard.
        let status =
            unsafe { ffi::vllm_chat(self.inner.raw.as_ptr(), request.as_ptr(), &raw mut output) };
        status_result(status)?;
        // SAFETY: successful native chat publishes an owned response string.
        let output = unsafe { NonNull::new_unchecked(output) };
        NativeStringGuard(output).copy_to_string("chat response")
    }

    /// Runs one blocking OpenAI-style streaming chat request.
    ///
    /// # Errors
    /// Returns an error for rejected JSON, generation failure, or invalid output UTF-8.
    ///
    /// # Panics
    /// Resumes a callback panic on the caller after native streaming returns.
    pub fn chat_stream_json<F>(
        &self,
        request_json: &str,
        mut callback: F,
    ) -> Result<StreamOutcome, Error>
    where
        F: FnMut(StreamEvent) -> StreamControl,
    {
        crate::params::check_blocking(self.inner.raw.as_ptr().addr(), "chat_stream_json")?;
        let request = to_cstring(request_json, "chat request JSON")?;
        let mut state = CallbackState::new(&mut callback);
        self.inner.mark_acceptance_unfenced();
        // SAFETY: state remains valid for this blocking call and native code does
        // not retain it after returning.
        let status = unsafe {
            ffi::vllm_chat_stream(
                self.inner.raw.as_ptr(),
                request.as_ptr(),
                Some(callback_trampoline::<F>),
                ptr::from_mut(&mut state).cast(),
            )
        };
        if let Some(payload) = state.take_panic() {
            std::panic::resume_unwind(payload);
        }
        if let Some(error) = state.take_error() {
            return Err(error);
        }
        status_result(status)?;
        Ok(StreamOutcome {
            stopped_by_callback: state.stopped(),
        })
    }

    /// Submits an OpenAI-style chat request as a JSON value.
    ///
    /// # Errors
    /// Returns an error if JSON conversion or native chat fails.
    #[cfg(feature = "serde")]
    pub fn chat(&self, request: &serde_json::Value) -> Result<serde_json::Value, Error> {
        let request_json = serde_json::to_string(request).map_err(|error| Error::Json {
            context: "failed to serialize chat request",
            message: error.to_string(),
        })?;
        let response = self.chat_json(&request_json)?;
        serde_json::from_str(&response).map_err(|error| Error::Json {
            context: "failed to parse chat response",
            message: error.to_string(),
        })
    }
}

fn finish_completion<'a>(
    status: ffi::vllm_status,
    raw: &'a mut MaybeUninit<ffi::vllm_completion>,
    processor: Option<&LogitsProcessorRegistration>,
) -> Result<NativeCompletion<'a>, Error> {
    let result = status_result(status).map(|()| {
        // SAFETY: both completion entry points initialize every field on OK.
        NativeCompletion(unsafe { raw.assume_init_mut() })
    });
    if let Some(error) = processor.and_then(LogitsProcessorRegistration::error) {
        return Err(error);
    }
    result
}

impl TranscriptionEngine {
    /// Transcribes one WAV file or PCM buffer.
    ///
    /// # Errors
    /// Returns an error for an unsupported task, invalid audio, or failed inference.
    pub fn transcribe(&mut self, params: &TranscriptionParams<'_>) -> Result<Transcription, Error> {
        let mut out = MaybeUninit::uninit();
        // SAFETY: exclusive live engine, borrowed path or PCM valid for the
        // entire blocking call and writable result storage.
        status_result(unsafe {
            ffi::vllm_transcribe(
                self.inner.raw.as_ptr(),
                &raw const params.raw,
                out.as_mut_ptr(),
            )
        })?;
        // SAFETY: VLLM_OK initialized every field and transferred ownership.
        let result = NativeTranscription(unsafe { out.assume_init() });
        transcription_from_raw(&result.0)
    }
}

impl EmbeddingEngine {
    /// Embeds the batch in input order.
    ///
    /// # Errors
    /// Returns an error for an unsupported task, invalid inputs, or failed inference.
    pub fn embed<I, S>(&self, texts: I) -> Result<EmbeddingResult, Error>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let strings = texts
            .into_iter()
            .map(|text| to_cstring(text.as_ref(), "embedding text"))
            .collect::<Result<Vec<_>, _>>()?;
        let count = i32::try_from(strings.len())
            .map_err(|_| invalid_configuration("too many embedding inputs"))?;
        let pointers: Vec<_> = strings.iter().map(|s| s.as_ptr()).collect();
        let mut out = MaybeUninit::uninit();
        // SAFETY: live engine, count matches the array of live
        // NUL-terminated inputs, and out points to writable result storage.
        status_result(unsafe {
            ffi::vllm_embed(
                self.inner.raw.as_ptr(),
                pointers.as_ptr(),
                count,
                out.as_mut_ptr(),
            )
        })?;
        // SAFETY: VLLM_OK initialized every field and transferred ownership.
        let result = NativeEmbedding(unsafe { out.assume_init() });
        embedding_from_raw(&result.0)
    }
}

/// A shareable native video engine with per-handle serialization.
#[derive(Debug)]
pub struct VideoEngine {
    raw: NonNull<ffi::vllm_video_engine>,
    family: String,
    native_lock: Mutex<()>,
}

// SAFETY: the handle has no thread affinity and can be dropped on any thread.
unsafe impl Send for VideoEngine {}
// SAFETY: generation and phase-path copying use the same lock; the cached
// family is immutable and Drop is exclusive.
unsafe impl Sync for VideoEngine {}

impl VideoEngine {
    /// Loads a video checkpoint set with native family detection or selection.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch or if native code rejects the
    /// checkpoint or configuration.
    pub fn load(params: &VideoModelParams) -> Result<Self, Error> {
        check_abi()?;
        let mut output = ptr::null_mut();
        let status = {
            let _guard = ENGINE_LOAD
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: ABI checked, params owns all inputs and output is writable.
            params.with_native(|raw| unsafe { ffi::vllm_video_engine_load(raw, &raw mut output) })
        };
        status_result(status)?;
        let raw = NonNull::new(output)
            .ok_or_else(|| invalid_native_output("video engine", "null handle"))?;
        let mut engine = Self {
            raw,
            family: String::new(),
            native_lock: Mutex::new(()),
        };
        // SAFETY: this new handle is live and its immutable family string is handle-owned.
        let family = unsafe { ffi::vllm_video_engine_family(raw.as_ptr()) };
        if family.is_null() {
            return Err(invalid_native_output("video family", "null name"));
        }
        // SAFETY: native guarantees a terminated family name for the live handle.
        unsafe { CStr::from_ptr(family) }
            .to_str()
            .map_err(|_| Error::InvalidUtf8 {
                field: "video family",
            })?
            .clone_into(&mut engine.family);
        Ok(engine)
    }

    /// Returns the family resolved at load time.
    #[must_use]
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Copies the last native phase-log path, or returns `None` if absent.
    /// A later render can change the file; this snapshots the path, not its contents.
    ///
    /// # Errors
    /// Returns an error if the path cannot be represented on this platform.
    pub fn last_phase_log(&self) -> Result<Option<PathBuf>, Error> {
        let _guard = self
            .native_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: the lock excludes generation until the borrowed path has been copied.
        let path = unsafe { ffi::vllm_video_last_phase_log(self.raw.as_ptr()) };
        if path.is_null() {
            Ok(None)
        } else {
            c_path_to_owned(path, "video phase log").map(Some)
        }
    }

    /// Writes or truncates PPM frames and audio.wav. Failures can leave
    /// partial files. Use a fresh, trusted output directory.
    ///
    /// # Errors
    /// Returns an error for invalid parameters, failed inference, or output I/O.
    pub fn generate(&self, params: &VideoParams) -> Result<VideoResult, Error> {
        let _guard = self
            .native_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = MaybeUninit::uninit();
        // SAFETY: the guard gives this call exclusive native access; all
        // input paths remain live and output storage is writable.
        status_result(params.with_native(|raw| unsafe {
            ffi::vllm_video_generate(self.raw.as_ptr(), raw, out.as_mut_ptr())
        }))?;
        // SAFETY: VLLM_OK initialized every field and transferred ownership.
        let result = NativeVideo(unsafe { out.assume_init() });
        video_result_from_raw(&result.0)
    }
}

impl Drop for VideoEngine {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the successfully loaded engine.
        unsafe { ffi::vllm_video_engine_free(self.raw.as_ptr()) };
    }
}

/// Composes ffmpeg arguments without executing a process or touching files.
/// Keep arguments separate; the native command includes `-y` (overwrite).
///
/// # Errors
/// Returns an error for an ABI mismatch or if native code rejects the mux parameters.
pub fn compose_video_mux_argv(params: &VideoMuxParams) -> Result<Vec<OsString>, Error> {
    check_abi()?;
    let mut argv = ptr::null_mut();
    let mut count = 0;
    // SAFETY: ABI checked, input strings stay live and outputs are writable and distinct.
    status_result(unsafe {
        ffi::vllm_video_mux_argv(&raw const params.raw, &raw mut argv, &raw mut count)
    })?;
    let guard = NativeArgv(argv, count);
    video_mux_argv_from_raw(guard.0, guard.1, "mux argv")
}

struct NativeArgv(*mut *mut c_char, i32);
impl Drop for NativeArgv {
    fn drop(&mut self) {
        // SAFETY: the unmodified pair was transferred by vllm_video_mux_argv.
        unsafe { ffi::vllm_video_mux_argv_free(self.0, self.1) };
    }
}

struct NativeCompletion<'a>(&'a mut ffi::vllm_completion);
impl Drop for NativeCompletion<'_> {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successful native completion result.
        unsafe { ffi::vllm_completion_free(self.0) };
    }
}

struct NativeTranscription(ffi::vllm_transcription);
impl Drop for NativeTranscription {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successful native transcription result.
        unsafe { ffi::vllm_transcription_free(&raw mut self.0) };
    }
}

struct NativeEmbedding(ffi::vllm_embedding_result);
impl Drop for NativeEmbedding {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successful native embedding_result result.
        unsafe { ffi::vllm_embedding_result_free(&raw mut self.0) };
    }
}

struct NativeVideo(ffi::vllm_video_result);
impl Drop for NativeVideo {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successful native video_result result.
        unsafe { ffi::vllm_video_result_free(&raw mut self.0) };
    }
}

pub(crate) struct NativeStringGuard(pub(crate) NonNull<c_char>);

impl NativeStringGuard {
    pub(crate) fn copy_to_string(&self, field: &'static str) -> Result<String, Error> {
        c_string_to_owned(self.0.as_ptr(), field)
    }
}

impl Drop for NativeStringGuard {
    fn drop(&mut self) {
        // SAFETY: this guard uniquely owns a string allocated by the native library.
        unsafe { ffi::vllm_string_free(self.0.as_ptr()) };
    }
}

fn video_result_from_raw(raw: &ffi::vllm_video_result) -> Result<VideoResult, Error> {
    Ok(VideoResult {
        frame_dir: c_path_to_owned(raw.frame_dir, "video frame directory")?,
        audio_path: c_path_to_owned(raw.audio_path, "video audio path")?,
        frame_count: native_count_to_u32(raw.frame_count, "video frame count")?,
        width: native_count_to_u32(raw.width, "video width")?,
        height: native_count_to_u32(raw.height, "video height")?,
        fps: native_count_to_u32(raw.fps, "video fps")?,
        sample_rate: native_count_to_u32(raw.sample_rate, "video sample rate")?,
        mux_argv: video_mux_argv_from_raw(raw.mux_argv, raw.mux_argc, "video result mux argv")?,
    })
}

fn video_mux_argv_from_raw(
    argv: *mut *mut c_char,
    count: i32,
    field: &'static str,
) -> Result<Vec<OsString>, Error> {
    let count = usize::try_from(count)
        .map_err(|_| invalid_native_output(field, "argument count is negative"))?;
    // SAFETY: the native argv owner lives through conversion.
    unsafe { native_slice(argv, count, field) }?
        .iter()
        .map(|&pointer| c_os_string_to_owned(pointer, field))
        .collect()
}

fn transcription_from_raw(raw: &ffi::vllm_transcription) -> Result<Transcription, Error> {
    let text = (raw.has_text != 0)
        .then(|| c_string_to_owned(raw.text, "transcription text"))
        .transpose()?;
    let token_count = usize::try_from(raw.n_token_ids)
        .map_err(|_| invalid_native_output("transcription token count", "count is negative"))?;
    // SAFETY: the native transcription owns the array through the copy.
    let token_ids =
        unsafe { native_slice(raw.token_ids, token_count, "transcription token IDs") }?.to_vec();
    Ok(Transcription { text, token_ids })
}

fn embedding_from_raw(raw: &ffi::vllm_embedding_result) -> Result<EmbeddingResult, Error> {
    let rows = usize::try_from(raw.n_embeddings)
        .map_err(|_| invalid_native_output("embedding row count", "count is negative"))?;
    let dimension = usize::try_from(raw.dim)
        .map_err(|_| invalid_native_output("embedding dimension", "dimension is negative"))?;
    let prompt_tokens = native_count_to_u32(raw.prompt_tokens, "embedding prompt token count")?;
    let value_count = rows
        .checked_mul(dimension)
        .ok_or_else(|| invalid_native_output("embedding values", "count overflows usize"))?;
    // SAFETY: the native embedding result owns the array through the copy.
    let values = unsafe { native_slice(raw.values, value_count, "embedding values") }?.to_vec();
    Ok(EmbeddingResult {
        values,
        dimension,
        prompt_tokens,
    })
}

// SAFETY: callers must keep the native owner alive for the returned borrow.
unsafe fn native_slice<'a, T>(
    pointer: *const T,
    length: usize,
    field: &'static str,
) -> Result<&'a [T], Error> {
    if length == 0 {
        return Ok(&[]);
    }
    if pointer.is_null() {
        return Err(invalid_native_output(
            field,
            "null pointer with nonzero count",
        ));
    }
    // SAFETY: native result storage is aligned and valid for this number of elements.
    Ok(unsafe { std::slice::from_raw_parts(pointer, length) })
}

fn invalid_native_output(field: &'static str, message: &'static str) -> Error {
    Error::InvalidNativeOutput { field, message }
}

fn completion_from_raw(raw: &ffi::vllm_completion) -> Result<Completion, Error> {
    if raw.text.is_null() {
        return Err(invalid_native_output("completion text", "pointer is null"));
    }
    let text = c_string_to_owned(raw.text, "completion text")?;
    let finish_reason = if raw.finish_reason.is_null() {
        None
    } else {
        Some(parse_finish_reason(c_string_to_owned(
            raw.finish_reason,
            "finish reason",
        )?))
    };
    Ok(Completion {
        text,
        finish_reason,
        prompt_tokens: native_count_to_u32(raw.prompt_tokens, "prompt token count")?,
        completion_tokens: native_count_to_u32(raw.completion_tokens, "completion token count")?,
    })
}

fn parse_finish_reason(value: String) -> FinishReason {
    match value.as_str() {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "abort" => FinishReason::Abort,
        "error" => FinishReason::Error,
        "repetition" => FinishReason::Repetition,
        "unknown" => FinishReason::Unknown,
        _ => FinishReason::Other(value),
    }
}

fn native_count_to_u32(value: i32, field: &'static str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| invalid_native_output(field, "count is negative"))
}

fn c_string_to_owned(pointer: *const c_char, field: &'static str) -> Result<String, Error> {
    // SAFETY: callers pass a live native NUL-terminated string.
    unsafe { CStr::from_ptr(pointer) }
        .to_str()
        .map(str::to_owned)
        .map_err(|_| Error::InvalidUtf8 { field })
}

fn c_path_to_owned(pointer: *const c_char, field: &'static str) -> Result<PathBuf, Error> {
    if pointer.is_null() {
        return Err(invalid_native_output(field, "path pointer is null"));
    }
    // SAFETY: successful native video outputs are live NUL-terminated strings
    // until their enclosing result or argv guard is dropped.
    let value = unsafe { CStr::from_ptr(pointer) };
    Ok(PathBuf::from(c_os_string_from_cstr(value, field)?))
}

fn c_os_string_to_owned(pointer: *const c_char, field: &'static str) -> Result<OsString, Error> {
    if pointer.is_null() {
        return Err(invalid_native_output(field, "string pointer is null"));
    }
    // SAFETY: callers validate native ownership and keep the allocation live.
    c_os_string_from_cstr(unsafe { CStr::from_ptr(pointer) }, field)
}

#[cfg(unix)]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the non-Unix path conversion is fallible"
)]
fn c_os_string_from_cstr(value: &CStr, _: &'static str) -> Result<OsString, Error> {
    use std::os::unix::ffi::OsStringExt;

    Ok(OsString::from_vec(value.to_bytes().to_vec()))
}

#[cfg(not(unix))]
fn c_os_string_from_cstr(value: &CStr, field: &'static str) -> Result<OsString, Error> {
    value
        .to_str()
        .map(OsString::from)
        .map_err(|_| Error::InvalidUtf8 { field })
}

#[cfg(test)]
#[path = "video_tests.rs"]
mod video_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversion_error_still_frees_completion() {
        let mut raw = ffi::vllm_completion {
            text: ptr::null_mut(),
            finish_reason: ptr::null(),
            prompt_tokens: 3,
            completion_tokens: 1,
        };
        {
            // Null text is safe to free and makes conversion fail. The real
            // native free also clears both counters, observable after Drop.
            let guard = NativeCompletion(&mut raw);
            assert!(completion_from_raw(guard.0).is_err());
        }
        assert_eq!((raw.prompt_tokens, raw.completion_tokens), (0, 0));
    }

    #[cfg(unix)]
    #[test]
    fn unix_paths_are_not_decoded_as_utf8() {
        use std::os::unix::ffi::OsStrExt;
        let path = c"dir/\xff";
        let copied = c_path_to_owned(path.as_ptr(), "path").unwrap();
        assert_eq!(copied.as_os_str().as_bytes(), path.to_bytes());
        let params = VideoMuxParams::default()
            .with_frame_pattern("frame_%06d.ppm")
            .unwrap()
            .with_output_path(copied)
            .unwrap();
        assert_eq!(
            compose_video_mux_argv(&params)
                .unwrap()
                .last()
                .unwrap()
                .as_bytes(),
            path.to_bytes()
        );
    }
}
