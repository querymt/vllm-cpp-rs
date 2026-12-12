use std::ffi::{CStr, OsString};
use std::marker::PhantomData;
use std::mem::{align_of, size_of, MaybeUninit};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};

use std::sync::Arc;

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
struct TranscriptionTask;
struct EmbeddingTask;

pub(crate) struct OwnedEngine<Task> {
    pub(crate) raw: NonNull<ffi::vllm_engine>,
    _task: PhantomData<Task>,
}
pub(crate) type EngineInner = OwnedEngine<TextTask>;

/// A thread-local RAII owner for blocking native transcription.
///
/// ABI 17 has no task query, so loading cannot prove that a checkpoint supports
/// transcription. Native task selection and wrong-task [`Error::InvalidArgument`]
/// diagnostics remain authoritative. This owner is neither `Send` nor `Sync` and
/// operations require exclusive access.
pub struct TranscriptionEngine {
    inner: OwnedEngine<TranscriptionTask>,
}

/// A thread-local RAII owner for blocking native embeddings.
///
/// ABI 17 has no task query, so loading cannot prove that a checkpoint supports
/// embeddings. Native task selection and wrong-task [`Error::InvalidArgument`]
/// diagnostics remain authoritative. Native embedding batches are serialized;
/// this Rust owner is neither `Send` nor `Sync` and operations require exclusive
/// access.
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

/// Why native generation finished.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FinishReason {
    Stop,
    Length,
    Abort,
    Error,
    Repetition,
    Unknown,
    Other(String),
}

/// A Rust-owned blocking completion result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Completion {
    pub text: String,
    pub finish_reason: Option<FinishReason>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// A Rust-owned pre-tokenized completion result.
///
/// [`Self::token_ids`] contains only IDs that fit the caller's reporting buffer.
/// [`Self::truncated`] reports whether native generation produced additional IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenCompletion {
    pub token_ids: Vec<i32>,
    pub completion: Option<Completion>,
    pub truncated: bool,
}

/// A Rust-owned transcription result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcription {
    pub text: Option<String>,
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
        self.values.len() / self.dimension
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
        self.values.chunks_exact(self.dimension)
    }
}

/// Rust-owned output from one completed video generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VideoResult {
    pub frame_dir: PathBuf,
    pub audio_path: PathBuf,
    pub frame_count: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub sample_rate: u32,
    pub mux_argv: Vec<OsString>,
}

impl<Task> OwnedEngine<Task> {
    fn load(params: &ModelParams) -> Result<Self, Error> {
        check_abi()?;
        let mut output = ptr::null_mut();
        // SAFETY: ABI checked, params owns all input strings for this call
        // and output is writable. Native publishes ownership only on success.
        status_result(unsafe { ffi::vllm_engine_load(&params.raw, &mut output) })?;
        let raw =
            NonNull::new(output).ok_or_else(|| invalid_native_output("engine", "null handle"))?;
        Ok(Self {
            raw,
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

impl Engine {
    /// Loads a local model using native defaults.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        let inner = OwnedEngine::load(params)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }
}
impl TranscriptionEngine {
    /// Loads a local model using native defaults.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        let inner = OwnedEngine::load(params)?;
        Ok(Self { inner })
    }
}
impl EmbeddingEngine {
    /// Loads a local model using native defaults.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        let inner = OwnedEngine::load(params)?;
        Ok(Self { inner })
    }
}

impl Engine {
    /// Runs one blocking text completion.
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
                &raw_params,
                raw.as_mut_ptr(),
            )
        };
        let result = finish_completion(status, &mut raw, processor.as_ref())?;
        completion_from_raw(result.0)
    }

    /// Runs one blocking completion from a pre-tokenized prompt.
    ///
    /// `prompt_tokens` is borrowed only for this call. `max_output_tokens` limits
    /// how many generated IDs are reported; it does not limit generation. Native
    /// completion metadata is always requested to determine truncation accurately,
    /// even when `include_completion` omits it from the Rust result. All returned
    /// data is Rust-owned.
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
                &raw_params,
                tokens.as_mut_ptr(),
                capacity,
                &mut written,
                raw.as_mut_ptr(),
            )
        };
        let result = finish_completion(status, &mut raw, processor.as_ref())?;
        token_completion_from_raw(
            tokens,
            written,
            prompt_tokens.len(),
            include_completion,
            result.0,
        )
    }

    /// Runs one blocking streaming text completion.
    ///
    /// A callback panic is resumed only after native code has aborted the request
    /// and returned across the FFI boundary.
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
        // SAFETY: state has a stable stack address for this blocking call; the C
        // API does not retain user_data after returning.
        let status = unsafe {
            ffi::vllm_complete_stream(
                self.inner.raw.as_ptr(),
                prompt.as_ptr(),
                &raw_params,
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
    pub fn chat_json(&self, request_json: &str) -> Result<String, Error> {
        crate::params::check_blocking(self.inner.raw.as_ptr().addr(), "chat_json")?;
        let request = to_cstring(request_json, "chat request JSON")?;
        let mut output: *mut c_char = ptr::null_mut();
        // SAFETY: the engine and request pointers are valid for the call and the
        // returned string is released by NativeStringGuard.
        let status =
            unsafe { ffi::vllm_chat(self.inner.raw.as_ptr(), request.as_ptr(), &mut output) };
        status_result(status)?;
        let output = NonNull::new(output).ok_or_else(|| Error::Runtime {
            message: "vllm_chat succeeded without a response".to_owned(),
        })?;
        let guard = NativeStringGuard(output);
        c_string_to_owned(guard.0.as_ptr(), "chat response")
    }

    /// Runs one blocking OpenAI-style streaming chat request.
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
    pub fn transcribe(&mut self, params: &TranscriptionParams<'_>) -> Result<Transcription, Error> {
        let mut out = MaybeUninit::uninit();
        // SAFETY: exclusive live engine, borrowed path or PCM valid for the
        // entire blocking call and writable result storage.
        status_result(unsafe {
            ffi::vllm_transcribe(self.inner.raw.as_ptr(), &params.raw, out.as_mut_ptr())
        })?;
        // SAFETY: VLLM_OK initialized every field and transferred ownership.
        let result = NativeTranscription(unsafe { out.assume_init() });
        transcription_from_raw(&result.0)
    }
}

impl EmbeddingEngine {
    pub fn embed<I, S>(&mut self, texts: I) -> Result<EmbeddingResult, Error>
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
        // SAFETY: exclusive live engine, count matches the array of live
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
        embedding_from_raw(&result.0, strings.len())
    }
}

/// Thread-local owner of a MiniMax-H3 video engine.
pub struct VideoEngine {
    raw: NonNull<ffi::vllm_video_engine>,
}

impl VideoEngine {
    pub fn load(params: &VideoModelParams) -> Result<Self, Error> {
        check_abi()?;
        let mut output = ptr::null_mut();
        // SAFETY: ABI checked, params owns all inputs and output is writable.
        status_result(unsafe { ffi::vllm_video_engine_load(&params.raw, &mut output) })?;
        let raw = NonNull::new(output)
            .ok_or_else(|| invalid_native_output("video engine", "null handle"))?;
        Ok(Self { raw })
    }

    /// Writes or truncates PPM frames and audio.wav. Failures can leave
    /// partial files. Use a fresh, trusted output directory.
    pub fn generate(&mut self, params: &VideoParams) -> Result<VideoResult, Error> {
        let mut out = MaybeUninit::uninit();
        // SAFETY: exclusive engine and all input paths remain live during
        // generation, with writable output storage.
        status_result(unsafe {
            ffi::vllm_video_generate(self.raw.as_ptr(), &params.raw, out.as_mut_ptr())
        })?;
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
pub fn compose_video_mux_argv(params: &VideoMuxParams) -> Result<Vec<OsString>, Error> {
    check_abi()?;
    let mut argv = ptr::null_mut();
    let mut argc = 0;
    // SAFETY: ABI checked, all input strings live through the call and both
    // output pointers designate distinct writable storage.
    status_result(unsafe { ffi::vllm_video_mux_argv(&params.raw, &mut argv, &mut argc) })?;
    let guard = NativeArgv(argv, argc);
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
        unsafe { ffi::vllm_transcription_free(&mut self.0) };
    }
}

struct NativeEmbedding(ffi::vllm_embedding_result);
impl Drop for NativeEmbedding {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successful native embedding_result result.
        unsafe { ffi::vllm_embedding_result_free(&mut self.0) };
    }
}

struct NativeVideo(ffi::vllm_video_result);
impl Drop for NativeVideo {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successful native video_result result.
        unsafe { ffi::vllm_video_result_free(&mut self.0) };
    }
}

struct NativeStringGuard(NonNull<c_char>);

impl Drop for NativeStringGuard {
    fn drop(&mut self) {
        // SAFETY: vllm_chat allocated this string and this guard owns it once.
        unsafe { ffi::vllm_string_free(self.0.as_ptr()) };
    }
}

fn video_result_from_raw(raw: &ffi::vllm_video_result) -> Result<VideoResult, Error> {
    Ok(VideoResult {
        frame_dir: c_path_to_owned(raw.frame_dir, "video frame directory")?,
        audio_path: c_path_to_owned(raw.audio_path, "video audio path")?,
        frame_count: positive_native_i32(raw.frame_count, "video frame count")?,
        width: positive_native_i32(raw.width, "video width")?,
        height: positive_native_i32(raw.height, "video height")?,
        fps: positive_native_i32(raw.fps, "video fps")?,
        sample_rate: positive_native_i32(raw.sample_rate, "video sample rate")?,
        mux_argv: video_mux_argv_from_raw(raw.mux_argv, raw.mux_argc, "video result mux argv")?,
    })
}

fn video_mux_argv_from_raw(
    argv: *mut *mut c_char,
    argc: i32,
    field: &'static str,
) -> Result<Vec<OsString>, Error> {
    let argc = usize::try_from(argc)
        .map_err(|_| invalid_native_output(field, "argument count is negative"))?;
    if argc == 0 {
        return Err(invalid_native_output(field, "argument count is zero"));
    }
    let terminated_count = argc
        .checked_add(1)
        .ok_or_else(|| invalid_native_output(field, "argument count overflows usize"))?;
    validate_pointer_count(argv.cast_const(), terminated_count, field)?;
    // SAFETY: validation established an aligned, non-null, addressable array of
    // argc entries plus its required terminator, live under the native guard.
    let pointers = unsafe { std::slice::from_raw_parts(argv.cast_const(), terminated_count) };
    if !pointers[argc].is_null() {
        return Err(invalid_native_output(
            field,
            "trailing argv entry is not null",
        ));
    }

    let mut args = Vec::new();
    args.try_reserve_exact(argc)
        .map_err(|_| invalid_native_output(field, "argument vector cannot be allocated"))?;
    for &pointer in &pointers[..argc] {
        if pointer.is_null() {
            return Err(invalid_native_output(field, "argument entry is null"));
        }
        args.push(c_os_string_to_owned(pointer, field)?);
    }
    Ok(args)
}

fn positive_native_i32(value: i32, field: &'static str) -> Result<u32, Error> {
    if value <= 0 {
        return Err(invalid_native_output(field, "value is not positive"));
    }
    Ok(value as u32)
}

fn token_completion_from_raw(
    mut token_ids: Vec<i32>,
    written: i32,
    prompt_len: usize,
    include_completion: bool,
    raw: &ffi::vllm_completion,
) -> Result<TokenCompletion, Error> {
    let written = usize::try_from(written)
        .map_err(|_| invalid_native_output("written token count", "count is negative"))?;
    if written > token_ids.len() {
        return Err(invalid_native_output(
            "written token count",
            "count exceeds output capacity",
        ));
    }
    let native_prompt = usize::try_from(raw.prompt_tokens)
        .map_err(|_| invalid_native_output("prompt token count", "count is negative"))?;
    if native_prompt != prompt_len {
        return Err(invalid_native_output(
            "prompt token count",
            "count does not match the input prompt",
        ));
    }
    let total = usize::try_from(raw.completion_tokens)
        .map_err(|_| invalid_native_output("completion token count", "count is negative"))?;
    if written != total.min(token_ids.len()) {
        return Err(invalid_native_output(
            "written token count",
            "count does not match completion metadata and capacity",
        ));
    }

    let completion = include_completion
        .then(|| completion_from_raw(raw))
        .transpose()?;
    token_ids.truncate(written);
    Ok(TokenCompletion {
        token_ids,
        completion,
        truncated: written < total,
    })
}

fn transcription_from_raw(raw: &ffi::vllm_transcription) -> Result<Transcription, Error> {
    let text = match raw.has_text {
        0 if raw.text.is_null() => None,
        0 => {
            return Err(invalid_native_output(
                "transcription text",
                "pointer is non-null when has_text is zero",
            ));
        }
        1 if raw.text.is_null() => {
            return Err(invalid_native_output(
                "transcription text",
                "pointer is null when has_text is one",
            ));
        }
        1 => Some(c_string_to_owned(raw.text, "transcription text")?),
        _ => {
            return Err(invalid_native_output(
                "transcription has_text",
                "value is not zero or one",
            ));
        }
    };
    let token_count = usize::try_from(raw.n_token_ids)
        .map_err(|_| invalid_native_output("transcription token count", "count is negative"))?;
    let token_ids = checked_copy_slice(raw.token_ids, token_count, "transcription token IDs")?;
    Ok(Transcription { text, token_ids })
}

fn embedding_from_raw(
    raw: &ffi::vllm_embedding_result,
    expected_rows: usize,
) -> Result<EmbeddingResult, Error> {
    let rows = usize::try_from(raw.n_embeddings)
        .map_err(|_| invalid_native_output("embedding row count", "count is negative"))?;
    if rows == 0 {
        return Err(invalid_native_output(
            "embedding row count",
            "count is zero",
        ));
    }
    if rows != expected_rows {
        return Err(invalid_native_output(
            "embedding row count",
            "count does not match the input batch",
        ));
    }
    let dimension = usize::try_from(raw.dim)
        .map_err(|_| invalid_native_output("embedding dimension", "dimension is negative"))?;
    if dimension == 0 {
        return Err(invalid_native_output(
            "embedding dimension",
            "dimension is zero",
        ));
    }
    let prompt_tokens = native_count_to_u32(raw.prompt_tokens, "embedding prompt token count")?;
    let value_count = checked_product(rows, dimension, "embedding values")?;
    let values = checked_copy_slice(raw.values, value_count, "embedding values")?;
    Ok(EmbeddingResult {
        values,
        dimension,
        prompt_tokens,
    })
}

fn checked_product(left: usize, right: usize, field: &'static str) -> Result<usize, Error> {
    left.checked_mul(right)
        .ok_or_else(|| invalid_native_output(field, "element count overflows usize"))
}

fn validate_pointer_count<T>(
    pointer: *const T,
    length: usize,
    field: &'static str,
) -> Result<(), Error> {
    if length == 0 {
        if pointer.is_null() {
            return Ok(());
        }
        return Err(invalid_native_output(
            field,
            "pointer is non-null for an empty result",
        ));
    }
    if pointer.is_null() {
        return Err(invalid_native_output(
            field,
            "pointer is null for a non-empty result",
        ));
    }
    if (pointer as usize) % align_of::<T>() != 0 {
        return Err(invalid_native_output(field, "pointer is not aligned"));
    }
    if length > isize::MAX as usize / size_of::<T>() {
        return Err(invalid_native_output(
            field,
            "element count exceeds addressable slice size",
        ));
    }
    let byte_len = length
        .checked_mul(size_of::<T>())
        .ok_or_else(|| invalid_native_output(field, "byte count overflows usize"))?;
    (pointer as usize)
        .checked_add(byte_len)
        .ok_or_else(|| invalid_native_output(field, "pointer range wraps address space"))?;
    Ok(())
}

fn checked_copy_slice<T: Copy>(
    pointer: *const T,
    length: usize,
    field: &'static str,
) -> Result<Vec<T>, Error> {
    validate_pointer_count(pointer, length, field)?;
    if length == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: validation established a non-null, aligned, addressable range and
    // native keeps it live until the result guard is dropped.
    Ok(unsafe { std::slice::from_raw_parts(pointer, length) }.to_vec())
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
    if pointer.is_null() {
        return Err(Error::InvalidUtf8 { field });
    }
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
    if value.to_bytes().is_empty() {
        return Err(invalid_native_output(field, "path is empty"));
    }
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
mod tests {
    use super::*;

    #[test]
    fn tokens_respect_capacity_and_metadata() {
        let raw = ffi::vllm_completion {
            text: c"ok".as_ptr().cast_mut(),
            finish_reason: c"length".as_ptr(),
            prompt_tokens: 1,
            completion_tokens: 2,
        };
        let convert = |capacity, written| {
            token_completion_from_raw(vec![7; capacity], written, 1, true, &raw)
        };
        for capacity in 0..=3 {
            let output = convert(capacity, capacity.min(2) as i32).unwrap();
            assert_eq!(output.token_ids.len(), capacity.min(2));
            assert_eq!(output.truncated, capacity < 2);
            assert_eq!(output.completion.unwrap().text, "ok");
        }
        for (capacity, written) in [(1, -1), (1, 2), (3, 1), (3, 3)] {
            assert!(convert(capacity, written).is_err());
        }
    }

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
            // ABI 17 free also clears both counters, observable after Drop.
            let guard = NativeCompletion(&mut raw);
            assert!(completion_from_raw(guard.0).is_err());
        }
        assert_eq!((raw.prompt_tokens, raw.completion_tokens), (0, 0));
    }

    #[test]
    fn transcription_text_is_optional_but_must_match_flag() {
        let mut tokens = [4, 8];
        let mut raw = ffi::vllm_transcription {
            text: ptr::null_mut(),
            has_text: 0,
            token_ids: tokens.as_mut_ptr(),
            n_token_ids: 2,
        };
        let result = transcription_from_raw(&raw).unwrap();
        assert_eq!(result.token_ids, tokens);
        assert_eq!(result.text, None);
        raw.has_text = 1;
        assert!(transcription_from_raw(&raw).is_err());
        raw.text = c"text".as_ptr().cast_mut();
        assert_eq!(
            transcription_from_raw(&raw).unwrap().text.as_deref(),
            Some("text")
        );
        raw.has_text = 0;
        assert!(transcription_from_raw(&raw).is_err());
    }

    #[test]
    fn embeddings_require_addressable_whole_rows() {
        let mut values = [1., 2., 3., 4.];
        let mut raw = ffi::vllm_embedding_result {
            values: values.as_mut_ptr(),
            n_embeddings: 2,
            dim: 2,
            prompt_tokens: 1,
        };
        let result = embedding_from_raw(&raw, 2).unwrap();
        assert_eq!(result.row(1), Some(&values[2..]));
        assert!(embedding_from_raw(&raw, 1).is_err());
        raw.dim = 0;
        assert!(embedding_from_raw(&raw, 2).is_err());
        assert!(checked_product(usize::MAX, 2, "values").is_err());
        assert!(validate_pointer_count(values.as_ptr(), isize::MAX as usize, "values").is_err());
    }

    #[test]
    fn mux_checks_entries_and_terminator() {
        let arg = c"ffmpeg".as_ptr().cast_mut();
        let mut argv = [arg, ptr::null_mut()];
        let convert = |p| video_mux_argv_from_raw(p, 1, "argv");
        assert_eq!(convert(argv.as_mut_ptr()).unwrap(), ["ffmpeg"]);
        assert!(convert(ptr::null_mut()).is_err());
        argv[1] = arg;
        assert!(convert(argv.as_mut_ptr()).is_err());
        argv.fill(ptr::null_mut());
        assert!(convert(argv.as_mut_ptr()).is_err());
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
