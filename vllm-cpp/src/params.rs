use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::CString;
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use vllm_cpp_sys as ffi;

use crate::abi::check_abi;
use crate::error::{invalid_configuration, Error};
use std::path::Path;

/// Device selection for a text, transcription, or embedding engine.
///
/// [`Auto`](Self::Auto) preserves native platform selection. [`Cuda`](Self::Cuda)
/// requires the CUDA platform; native loading fails rather than falling back to
/// another device when CUDA is unavailable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Device {
    /// Let vllm.cpp select the available platform. Use this for Vulkan in a
    /// Vulkan-enabled build; the C API has no explicit Vulkan device selector.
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
    pub(crate) const fn as_cstr(self) -> &'static std::ffi::CStr {
        match self {
            Self::Fcfs => c"fcfs",
            Self::Priority => c"priority",
            Self::LongestPrefixMatch => c"lpm",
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

/// Device selection for the separate native video engine.
///
/// Video numbering is independent of [`Device`]: CPU is `0`, CUDA is `1`, and
/// there is no automatic selection. Explicit CUDA never falls back to CPU.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum VideoDevice {
    /// Use the CPU video backend.
    #[default]
    Cpu,
    /// Legacy name for the native accelerator request (not a CUDA guarantee).
    Cuda,
}

impl VideoDevice {
    /// Request the accelerator resolved by the linked library.
    #[allow(non_upper_case_globals, reason = "matches the device variant naming")]
    pub const Accelerator: Self = Self::Cuda;

    fn as_native(self) -> i32 {
        match self {
            Self::Cpu => 0,
            Self::Cuda => 1,
        }
    }
}

/// Declared MiniMax-H3 `DiT` partition.
///
/// Leaving the partition unset on [`VideoModelParams`] preserves native
/// validation and its guidance for checkpoints whose partition cannot be
/// inferred safely.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VideoPartition {
    /// First/last-frame-to-video-and-audio partition.
    Fl2va,
    /// Reference-to-video-and-audio partition.
    Ref2va,
}

impl VideoPartition {
    fn as_cstr(self) -> &'static std::ffi::CStr {
        match self {
            Self::Fl2va => c"fl2va",
            Self::Ref2va => c"ref2va",
        }
    }
}

/// Borrowed audio for one blocking transcription call.
///
/// PCM samples are borrowed by [`TranscriptionParams`].
/// Rust does not inspect, decode, or resample either input form. WAV decoding and
/// the requirement for 16 kHz mono audio remain native behavior.
#[derive(Debug, Clone, Copy)]
pub enum TranscriptionInput<'a> {
    /// Path to a native-supported WAV file.
    WavFile(&'a Path),
    /// Borrowed mono floating-point PCM.
    Pcm {
        /// Audio samples, in playback order.
        samples: &'a [f32],
        /// Sample rate in hertz; native transcription expects 16 kHz.
        sample_rate: u32,
    },
}
#[cfg(unix)]
pub(crate) fn path_to_cstring(path: &Path, field: &'static str) -> Result<CString, Error> {
    use std::os::unix::ffi::OsStrExt;

    CString::new(path.as_os_str().as_bytes()).map_err(|_| Error::InteriorNul { field })
}

#[cfg(not(unix))]
pub(crate) fn path_to_cstring(path: &Path, field: &'static str) -> Result<CString, Error> {
    path.to_str()
        .ok_or(Error::PathEncoding)
        .and_then(|value| to_cstring(value, field))
}

fn frame_directory(path: &Path, field: &'static str) -> Result<CString, Error> {
    // Both loops in minimax_h3_video.cpp use "%s/frame_%06lld.ppm".
    // 06 is a MINIMUM width: the nonnegative int64_t reference index can
    // use 19 digits. 512 - 7 ("/frame_") - 19 - 4 (".ppm") - 1 (NUL) = 481.
    const MAX: usize = 512 - b"/frame_".len() - 19 - b".ppm".len() - 1;
    let path = path_to_cstring(path, field)?;
    if path.as_bytes().len() > MAX {
        return Err(invalid_configuration(format!(
            "{field} exceeds {MAX} bytes"
        )));
    }
    Ok(path)
}

fn owned_text(value: &CString) -> &str {
    value.to_str().expect("stored Rust string is UTF-8")
}

fn owned_path(value: &CString) -> &Path {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Path::new(std::ffi::OsStr::from_bytes(value.as_bytes()))
    }
    #[cfg(not(unix))]
    Path::new(owned_text(value))
}

// Only used for native default literals and the static strings in our setters.
fn static_text(value: *const c_char) -> Option<&'static str> {
    if value.is_null() {
        return None;
    }
    // SAFETY: both sources are process-lifetime C strings.
    unsafe { std::ffi::CStr::from_ptr(value) }.to_str().ok()
}

// Clones share immutable C allocations. Each setter replaces both the
// owner and its raw pointer in that copy of the parameter struct.
fn store(slot: &mut Option<Arc<CString>>, text: CString) -> *const c_char {
    slot.insert(Arc::new(text)).as_ptr()
}

/// Load options shared by the text, transcription and embedding engines.
///
/// # Panics
/// `Default::default()` panics if the linked library uses a different ABI.
#[derive(Clone)]
#[must_use]
pub struct ModelParams {
    pub(crate) raw: ffi::vllm_model_params,
    model_path: Option<Arc<CString>>,
    tokenizer_config_path: Option<Arc<CString>>,
    tool_parser: Option<Arc<CString>>,
    reasoning_parser: Option<Arc<CString>>,
    speculative_config: Option<Arc<CString>>,
    kv_transfer_config: Option<Arc<CString>>,
    offload_config: Option<Arc<CString>>,
    kv_cache_dtype: Option<Arc<CString>>,
    limit_mm_per_prompt: Option<Arc<CString>>,
    mmproj_path: Option<Arc<CString>>,
}

// SAFETY: all pointers refer to immutable shared allocations, static
// data or lifetime-bound samples. Native reads them only during a call.
unsafe impl Send for ModelParams {}
// SAFETY: shared access never mutates the raw struct or its pointees.
unsafe impl Sync for ModelParams {}

impl Default for ModelParams {
    fn default() -> Self {
        check_abi().expect("incompatible vllm.cpp ABI");
        // SAFETY: the ABI check establishes the by-value return layout.
        // Keep the entire default, including ABI 30 fields without safe setters.
        let raw = unsafe { ffi::vllm_model_params_default() };
        Self {
            raw,
            model_path: None,
            tokenizer_config_path: None,
            tool_parser: None,
            reasoning_parser: None,
            speculative_config: None,
            kv_transfer_config: None,
            offload_config: None,
            kv_cache_dtype: None,
            limit_mm_per_prompt: None,
            mmproj_path: None,
        }
    }
}

impl ModelParams {
    /// Sets the model path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_model_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.model_path = store(
            &mut self.model_path,
            path_to_cstring(value.as_ref(), "model_path")?,
        );
        Ok(self)
    }

    /// Returns the configured model path.
    #[must_use]
    pub fn model_path(&self) -> Option<&Path> {
        self.model_path.as_deref().map(owned_path)
    }

    /// Sets the tokenizer config path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_tokenizer_config_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.tokenizer_config_path = store(
            &mut self.tokenizer_config_path,
            path_to_cstring(value.as_ref(), "tokenizer_config_path")?,
        );
        Ok(self)
    }

    /// Returns the configured tokenizer config path.
    #[must_use]
    pub fn tokenizer_config_path(&self) -> Option<&Path> {
        self.tokenizer_config_path.as_deref().map(owned_path)
    }

    /// Sets the tool-call parser name.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_tool_parser(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.tool_parser = store(
            &mut self.tool_parser,
            to_cstring(value.as_ref(), "tool_parser")?,
        );
        Ok(self)
    }

    /// Returns the configured tool parser.
    #[must_use]
    pub fn tool_parser(&self) -> Option<&str> {
        self.tool_parser.as_deref().map(owned_text)
    }

    /// Sets the reasoning parser name.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_reasoning_parser(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.reasoning_parser = store(
            &mut self.reasoning_parser,
            to_cstring(value.as_ref(), "reasoning_parser")?,
        );
        Ok(self)
    }

    /// Returns the configured reasoning parser.
    #[must_use]
    pub fn reasoning_parser(&self) -> Option<&str> {
        self.reasoning_parser.as_deref().map(owned_text)
    }

    /// Sets the native speculative-decoding JSON configuration.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_speculative_config(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.speculative_config = store(
            &mut self.speculative_config,
            to_cstring(value.as_ref(), "speculative_config")?,
        );
        Ok(self)
    }

    /// Returns the configured speculative config.
    #[must_use]
    pub fn speculative_config(&self) -> Option<&str> {
        self.speculative_config.as_deref().map(owned_text)
    }

    /// Sets the native KV-transfer JSON configuration.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_kv_transfer_config(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.kv_transfer_config = store(
            &mut self.kv_transfer_config,
            to_cstring(value.as_ref(), "kv_transfer_config")?,
        );
        Ok(self)
    }

    /// Returns the configured kv transfer config.
    #[must_use]
    pub fn kv_transfer_config(&self) -> Option<&str> {
        self.kv_transfer_config.as_deref().map(owned_text)
    }

    /// Sets native weight offload JSON, separate from KV transfer.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_offload_config(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.offload_config = store(
            &mut self.offload_config,
            to_cstring(value.as_ref(), "offload_config")?,
        );
        Ok(self)
    }

    /// Returns the supplied weight offload JSON, if any.
    #[must_use]
    pub fn offload_config(&self) -> Option<&str> {
        self.offload_config.as_deref().map(owned_text)
    }

    /// Sets the native KV-cache storage dtype. Omission or an empty string uses auto.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_kv_cache_dtype(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.kv_cache_dtype = store(
            &mut self.kv_cache_dtype,
            to_cstring(value.as_ref(), "kv_cache_dtype")?,
        );
        Ok(self)
    }

    /// Returns the supplied KV-cache storage dtype, if any.
    #[must_use]
    pub fn kv_cache_dtype(&self) -> Option<&str> {
        self.kv_cache_dtype.as_deref().map(owned_text)
    }

    /// Selects sliding-window attention on models that support it.
    pub fn with_sliding_window(mut self, value: Toggle) -> Self {
        self.raw.disable_sliding_window = match value {
            Toggle::Default => 0,
            Toggle::Off => 1,
            Toggle::On => 2,
        };
        self
    }

    /// Returns the configured sliding-window setting.
    #[must_use]
    pub fn sliding_window(&self) -> Toggle {
        match self.raw.disable_sliding_window {
            1 => Toggle::Off,
            2 => Toggle::On,
            _ => Toggle::Default,
        }
    }

    /// Sets language-only mode, which overrides per-modality limits with zero.
    pub fn with_language_model_only(mut self, value: bool) -> Self {
        self.raw.language_model_only = i32::from(value);
        self
    }

    /// Returns whether language-only mode is configured.
    #[must_use]
    pub fn language_model_only(&self) -> bool {
        self.raw.language_model_only != 0
    }

    /// Sets native per-modality input limits JSON, for example `{"image": 1}`.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_limit_mm_per_prompt(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.limit_mm_per_prompt = store(
            &mut self.limit_mm_per_prompt,
            to_cstring(value.as_ref(), "limit_mm_per_prompt")?,
        );
        Ok(self)
    }

    /// Returns the supplied per-modality limits JSON, if any.
    #[must_use]
    pub fn limit_mm_per_prompt(&self) -> Option<&str> {
        self.limit_mm_per_prompt.as_deref().map(owned_text)
    }

    /// Sets the path to the separate GGUF multimodal projector.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_mmproj_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.mmproj_path = store(
            &mut self.mmproj_path,
            path_to_cstring(value.as_ref(), "mmproj_path")?,
        );
        Ok(self)
    }

    /// Returns the supplied GGUF projector path, if any.
    #[must_use]
    pub fn mmproj_path(&self) -> Option<&Path> {
        self.mmproj_path.as_deref().map(owned_path)
    }

    /// Sets the KV-cache block size in tokens.
    pub fn with_block_size(mut self, value: i32) -> Self {
        self.raw.block_size = value;
        self
    }

    /// Returns the configured block size.
    #[must_use]
    pub fn block_size(&self) -> i32 {
        self.raw.block_size
    }

    /// Sets the KV-cache block count.
    pub fn with_num_blocks(mut self, value: i32) -> Self {
        self.raw.num_blocks = value;
        self
    }

    /// Returns the configured num blocks.
    #[must_use]
    pub fn num_blocks(&self) -> i32 {
        self.raw.num_blocks
    }

    /// Sets the model context limit in tokens.
    ///
    /// Keep tokenized prompts within the effective context length.
    ///
    /// ```
    /// use vllm_cpp::ModelParams;
    /// let params = ModelParams::default().with_max_model_len(512);
    /// assert_eq!(params.max_model_len(), 512);
    /// ```
    pub fn with_max_model_len(mut self, value: i32) -> Self {
        self.raw.max_model_len = value;
        self
    }

    /// Returns the configured max model len.
    #[must_use]
    pub fn max_model_len(&self) -> i32 {
        self.raw.max_model_len
    }

    /// Sets the scheduler concurrency limit.
    pub fn with_max_num_seqs(mut self, value: i32) -> Self {
        self.raw.max_num_seqs = value;
        self
    }

    /// Returns the configured max num seqs.
    #[must_use]
    pub fn max_num_seqs(&self) -> i32 {
        self.raw.max_num_seqs
    }

    /// Sets whether to reuse cached prompt prefixes.
    pub fn with_prefix_caching(mut self, value: Toggle) -> Self {
        self.raw.enable_prefix_caching = value.as_native();
        self
    }

    /// Returns the configured prefix caching.
    #[must_use]
    pub fn prefix_caching(&self) -> Toggle {
        match self.raw.enable_prefix_caching {
            1 => Toggle::On,
            2 => Toggle::Off,
            _ => Toggle::Default,
        }
    }

    /// Sets the scheduler token budget per batch.
    pub fn with_max_num_batched_tokens(mut self, value: i32) -> Self {
        self.raw.max_num_batched_tokens = value;
        self
    }

    /// Returns the configured max num batched tokens.
    #[must_use]
    pub fn max_num_batched_tokens(&self) -> i32 {
        self.raw.max_num_batched_tokens
    }

    /// Sets the scheduler admission policy.
    pub fn with_scheduler(mut self, value: SchedulerPolicy) -> Self {
        self.raw.scheduling_policy = value.as_cstr().as_ptr();
        self
    }

    /// Returns the configured scheduler.
    #[must_use]
    pub fn scheduler(&self) -> Option<SchedulerPolicy> {
        match static_text(self.raw.scheduling_policy) {
            Some("fcfs") => Some(SchedulerPolicy::Fcfs),
            Some("priority") => Some(SchedulerPolicy::Priority),
            Some("lpm") => Some(SchedulerPolicy::LongestPrefixMatch),
            _ => None,
        }
    }

    /// Sets whether constrained decoding may jump forward.
    pub fn with_jump_forward(mut self, value: Toggle) -> Self {
        self.raw.enable_jump_forward = value.as_native();
        self
    }

    /// Returns the configured jump forward.
    #[must_use]
    pub fn jump_forward(&self) -> Toggle {
        match self.raw.enable_jump_forward {
            1 => Toggle::On,
            2 => Toggle::Off,
            _ => Toggle::Default,
        }
    }

    /// Sets the native device selection.
    pub fn with_device(mut self, value: Device) -> Self {
        self.raw.device = value.as_native();
        self
    }

    /// Returns the configured device.
    #[must_use]
    pub fn device(&self) -> Device {
        match self.raw.device {
            1 => Device::Cpu,
            2 => Device::Cuda,
            _ => Device::Auto,
        }
    }

    /// Sets the fraction of accelerator memory available to the engine.
    pub fn with_gpu_memory_utilization(mut self, value: f64) -> Self {
        self.raw.gpu_memory_utilization = value;
        self
    }

    /// Returns the configured gpu memory utilization.
    #[must_use]
    pub fn gpu_memory_utilization(&self) -> f64 {
        self.raw.gpu_memory_utilization
    }

    /// Sets the explicit KV-cache memory budget in bytes.
    pub fn with_kv_cache_memory_bytes(mut self, value: i64) -> Self {
        self.raw.kv_cache_memory_bytes = value;
        self
    }

    /// Returns the configured kv cache memory bytes.
    #[must_use]
    pub fn kv_cache_memory_bytes(&self) -> i64 {
        self.raw.kv_cache_memory_bytes
    }
}
/// A WAV path or borrowed PCM samples for one transcription.
///
/// # Panics
/// `Default::default()` panics if the linked library uses a different ABI.
#[derive(Clone)]
#[must_use]
pub struct TranscriptionParams<'a> {
    pub(crate) raw: ffi::vllm_transcription_params,
    path: Option<Arc<CString>>,
    samples: PhantomData<&'a [f32]>,
}

// SAFETY: all pointers refer to immutable shared allocations, static
// data or lifetime-bound samples. Native reads them only during a call.
unsafe impl Send for TranscriptionParams<'_> {}
// SAFETY: shared access never mutates the raw struct or its pointees.
unsafe impl Sync for TranscriptionParams<'_> {}

impl Default for TranscriptionParams<'_> {
    fn default() -> Self {
        check_abi().expect("incompatible vllm.cpp ABI");
        // SAFETY: the ABI check establishes the by-value return layout.
        let raw = unsafe { ffi::vllm_transcription_params_default() };
        Self {
            raw,
            path: None,
            samples: PhantomData,
        }
    }
}

impl<'a> TranscriptionParams<'a> {
    /// Sets the WAV file or PCM input.
    ///
    /// # Errors
    /// Returns an error for an unrepresentable path, sample count, or sample rate.
    pub fn with_input(mut self, input: TranscriptionInput<'a>) -> Result<Self, Error> {
        match input {
            TranscriptionInput::WavFile(path) => {
                self.raw.audio_path = store(&mut self.path, path_to_cstring(path, "WAV path")?);
                self.raw.pcm = ptr::null();
                self.raw.sample_rate = 0;
                self.raw.n_samples = 0;
            }
            TranscriptionInput::Pcm {
                samples,
                sample_rate,
            } => {
                self.path = None;
                self.raw.audio_path = ptr::null();
                self.raw.pcm = samples.as_ptr();
                self.raw.n_samples = i64::try_from(samples.len())
                    .map_err(|_| invalid_configuration("too many PCM samples"))?;
                self.raw.sample_rate = i32::try_from(sample_rate)
                    .map_err(|_| invalid_configuration("sample rate exceeds i32"))?;
            }
        }
        Ok(self)
    }

    /// Returns the selected WAV or PCM input, if any.
    #[must_use]
    pub fn input(&self) -> Option<TranscriptionInput<'_>> {
        if let Some(path) = self.path.as_deref() {
            return Some(TranscriptionInput::WavFile(owned_path(path)));
        }
        if self.raw.pcm.is_null() {
            return None;
        }
        let len = usize::try_from(self.raw.n_samples).ok()?;
        let sample_rate = u32::try_from(self.raw.sample_rate).ok()?;
        // SAFETY: the setter supplies this length and PhantomData retains the PCM borrow.
        let samples = unsafe { slice::from_raw_parts(self.raw.pcm, len) };
        Some(TranscriptionInput::Pcm {
            samples,
            sample_rate,
        })
    }
}
#[derive(Clone, Debug, Default)]
struct VideoExtras(Vec<(CString, CString)>);

impl VideoExtras {
    fn push(&mut self, key: &str, value: &str) -> Result<(), Error> {
        length_to_i32(self.0.len() + 1, "video extras")?;
        self.0.push((
            to_cstring(key, "video extra key")?,
            to_cstring(value, "video extra value")?,
        ));
        Ok(())
    }

    fn arrays(&self) -> VideoExtraArrays {
        let (keys, values) = self
            .0
            .iter()
            .map(|(key, value)| (key.as_ptr(), value.as_ptr()))
            .unzip();
        VideoExtraArrays { keys, values }
    }
}

struct VideoExtraArrays {
    keys: Vec<*const c_char>,
    values: Vec<*const c_char>,
}

impl VideoExtraArrays {
    fn view(&self) -> (*const *const c_char, *const *const c_char, i32) {
        if self.keys.is_empty() {
            (ptr::null(), ptr::null(), 0)
        } else {
            (
                self.keys.as_ptr(),
                self.values.as_ptr(),
                i32::try_from(self.keys.len()).expect("video extra count was checked on insertion"),
            )
        }
    }
}

/// Checkpoint paths and device for a video engine.
///
/// # Panics
/// `Default::default()` panics if the linked library uses a different ABI.
#[derive(Clone)]
#[must_use]
pub struct VideoModelParams {
    pub(crate) raw: ffi::vllm_video_model_params,
    dit_path: Option<Arc<CString>>,
    encoder_path: Option<Arc<CString>>,
    tokenizer_path: Option<Arc<CString>>,
    video_vae_path: Option<Arc<CString>>,
    video_vae_config_path: Option<Arc<CString>>,
    audio_vae_path: Option<Arc<CString>>,
    audio_vae_config_path: Option<Arc<CString>>,
    prompt_embeds_path: Option<Arc<CString>>,
    family: Option<Arc<CString>>,
    extras: VideoExtras,
}

// SAFETY: all pointers refer to immutable shared allocations, static
// data or lifetime-bound samples. Native reads them only during a call.
unsafe impl Send for VideoModelParams {}
// SAFETY: shared access never mutates the raw struct or its pointees.
unsafe impl Sync for VideoModelParams {}

impl Default for VideoModelParams {
    fn default() -> Self {
        check_abi().expect("incompatible vllm.cpp ABI");
        // SAFETY: the ABI check establishes the by-value return layout.
        let raw = unsafe { ffi::vllm_video_model_params_default() };
        Self {
            raw,
            dit_path: None,
            encoder_path: None,
            tokenizer_path: None,
            video_vae_path: None,
            video_vae_config_path: None,
            audio_vae_path: None,
            audio_vae_config_path: None,
            prompt_embeds_path: None,
            family: None,
            extras: VideoExtras::default(),
        }
    }
}

impl VideoModelParams {
    /// Selects a registered native family. Omission or an empty name requests detection.
    ///
    /// # Errors
    /// Returns an error for an interior NUL.
    pub fn with_family(mut self, name: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.family = store(&mut self.family, to_cstring(name.as_ref(), "video family")?);
        Ok(self)
    }

    /// Returns the supplied family selector, not the resolved family.
    #[must_use]
    pub fn family(&self) -> Option<&str> {
        self.family.as_deref().map(owned_text)
    }

    /// Appends a family-specific load setting. Native uses the last occurrence
    /// of a repeated key, and rejects disagreement with the `partition` field.
    ///
    /// # Errors
    /// Returns an error for an interior NUL or too many extras.
    pub fn with_extra(
        mut self,
        key: impl AsRef<str>,
        value: impl AsRef<str>,
    ) -> Result<Self, Error> {
        self.extras.push(key.as_ref(), value.as_ref())?;
        Ok(self)
    }

    pub(crate) fn with_native<R>(
        &self,
        call: impl FnOnce(&ffi::vllm_video_model_params) -> R,
    ) -> R {
        let arrays = self.extras.arrays();
        let mut raw = self.raw;
        (raw.extra_keys, raw.extra_values, raw.n_extras) = arrays.view();
        call(&raw)
    }

    /// Sets the dit path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_dit_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.dit_path = store(
            &mut self.dit_path,
            path_to_cstring(value.as_ref(), "dit_path")?,
        );
        Ok(self)
    }

    /// Returns the configured dit path.
    #[must_use]
    pub fn dit_path(&self) -> Option<&Path> {
        self.dit_path.as_deref().map(owned_path)
    }

    /// Sets the encoder path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_encoder_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.encoder_path = store(
            &mut self.encoder_path,
            path_to_cstring(value.as_ref(), "encoder_path")?,
        );
        Ok(self)
    }

    /// Returns the configured encoder path.
    #[must_use]
    pub fn encoder_path(&self) -> Option<&Path> {
        self.encoder_path.as_deref().map(owned_path)
    }

    /// Sets the tokenizer path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_tokenizer_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.tokenizer_path = store(
            &mut self.tokenizer_path,
            path_to_cstring(value.as_ref(), "tokenizer_path")?,
        );
        Ok(self)
    }

    /// Returns the configured tokenizer path.
    #[must_use]
    pub fn tokenizer_path(&self) -> Option<&Path> {
        self.tokenizer_path.as_deref().map(owned_path)
    }

    /// Sets the video vae path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_video_vae_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.video_vae_path = store(
            &mut self.video_vae_path,
            path_to_cstring(value.as_ref(), "video_vae_path")?,
        );
        Ok(self)
    }

    /// Returns the configured video vae path.
    #[must_use]
    pub fn video_vae_path(&self) -> Option<&Path> {
        self.video_vae_path.as_deref().map(owned_path)
    }

    /// Sets the video vae config path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_video_vae_config_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.video_vae_config_path = store(
            &mut self.video_vae_config_path,
            path_to_cstring(value.as_ref(), "video_vae_config_path")?,
        );
        Ok(self)
    }

    /// Returns the configured video vae config path.
    #[must_use]
    pub fn video_vae_config_path(&self) -> Option<&Path> {
        self.video_vae_config_path.as_deref().map(owned_path)
    }

    /// Sets the audio vae path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_audio_vae_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.audio_vae_path = store(
            &mut self.audio_vae_path,
            path_to_cstring(value.as_ref(), "audio_vae_path")?,
        );
        Ok(self)
    }

    /// Returns the configured audio vae path.
    #[must_use]
    pub fn audio_vae_path(&self) -> Option<&Path> {
        self.audio_vae_path.as_deref().map(owned_path)
    }

    /// Sets the audio vae config path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_audio_vae_config_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.audio_vae_config_path = store(
            &mut self.audio_vae_config_path,
            path_to_cstring(value.as_ref(), "audio_vae_config_path")?,
        );
        Ok(self)
    }

    /// Returns the configured audio vae config path.
    #[must_use]
    pub fn audio_vae_config_path(&self) -> Option<&Path> {
        self.audio_vae_config_path.as_deref().map(owned_path)
    }

    /// Sets the prompt embeds path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_prompt_embeds_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.prompt_embeds_path = store(
            &mut self.prompt_embeds_path,
            path_to_cstring(value.as_ref(), "prompt_embeds_path")?,
        );
        Ok(self)
    }

    /// Returns the configured prompt embeds path.
    #[must_use]
    pub fn prompt_embeds_path(&self) -> Option<&Path> {
        self.prompt_embeds_path.as_deref().map(owned_path)
    }

    /// Sets the checkpoint partition.
    pub fn with_partition(mut self, value: VideoPartition) -> Self {
        self.raw.partition = value.as_cstr().as_ptr();
        self
    }

    /// Returns the configured partition.
    #[must_use]
    pub fn partition(&self) -> Option<VideoPartition> {
        match static_text(self.raw.partition) {
            Some("fl2va") => Some(VideoPartition::Fl2va),
            Some("ref2va") => Some(VideoPartition::Ref2va),
            _ => None,
        }
    }

    /// Sets the native device selection.
    pub fn with_device(mut self, value: VideoDevice) -> Self {
        self.raw.device = value.as_native();
        self
    }

    /// Returns the configured device.
    #[must_use]
    pub fn device(&self) -> VideoDevice {
        if self.raw.device == 1 {
            VideoDevice::Cuda
        } else {
            VideoDevice::Cpu
        }
    }

    /// Sets whether to dequantize weights to BF16.
    pub fn with_dequant_bf16(mut self, value: bool) -> Self {
        self.raw.dequant_bf16 = i32::from(value);
        self
    }

    /// Returns the configured dequant bf16.
    #[must_use]
    pub fn dequant_bf16(&self) -> bool {
        self.raw.dequant_bf16 != 0
    }

    /// Sets whether to keep FP4 weights resident.
    pub fn with_fp4_resident(mut self, value: bool) -> Self {
        self.raw.fp4_resident = i32::from(value);
        self
    }

    /// Returns the configured fp4 resident.
    #[must_use]
    pub fn fp4_resident(&self) -> bool {
        self.raw.fp4_resident != 0
    }
}
/// Options for generating frames and WAV audio.
///
/// # Panics
/// `Default::default()` panics if the linked library uses a different ABI.
#[derive(Clone)]
#[must_use]
pub struct VideoParams {
    pub(crate) raw: ffi::vllm_video_params,
    prompt: Option<Arc<CString>>,
    output_dir: Option<Arc<CString>>,
    first_frame: Option<Arc<CString>>,
    last_frame: Option<Arc<CString>>,
    reference_image: Option<Arc<CString>>,
    reference_video: Option<Arc<CString>>,
    reference_audio: Option<Arc<CString>>,
    extras: VideoExtras,
}

// SAFETY: all pointers refer to immutable shared allocations, static
// data or lifetime-bound samples. Native reads them only during a call.
unsafe impl Send for VideoParams {}
// SAFETY: shared access never mutates the raw struct or its pointees.
unsafe impl Sync for VideoParams {}

impl Default for VideoParams {
    fn default() -> Self {
        check_abi().expect("incompatible vllm.cpp ABI");
        // SAFETY: the ABI check establishes the by-value return layout.
        let raw = unsafe { ffi::vllm_video_params_default() };
        Self {
            raw,
            prompt: None,
            output_dir: None,
            first_frame: None,
            last_frame: None,
            reference_image: None,
            reference_video: None,
            reference_audio: None,
            extras: VideoExtras::default(),
        }
    }
}

impl VideoParams {
    /// Appends a family-specific setting for this render. Native uses the last
    /// occurrence of a repeated key and validates it for the loaded family.
    ///
    /// # Errors
    /// Returns an error for an interior NUL or too many extras.
    pub fn with_extra(
        mut self,
        key: impl AsRef<str>,
        value: impl AsRef<str>,
    ) -> Result<Self, Error> {
        self.extras.push(key.as_ref(), value.as_ref())?;
        Ok(self)
    }

    pub(crate) fn with_native<R>(&self, call: impl FnOnce(&ffi::vllm_video_params) -> R) -> R {
        let arrays = self.extras.arrays();
        let mut raw = self.raw;
        (raw.extra_keys, raw.extra_values, raw.n_extras) = arrays.view();
        call(&raw)
    }

    /// Sets the text conditioning prompt.
    ///
    /// # Errors
    /// Returns an error if the value contains an interior NUL.
    pub fn with_prompt(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.prompt = store(&mut self.prompt, to_cstring(value.as_ref(), "prompt")?);
        Ok(self)
    }

    /// Returns the configured prompt.
    #[must_use]
    pub fn prompt(&self) -> Option<&str> {
        self.prompt.as_deref().map(owned_text)
    }

    /// Sets the directory for generated files.
    ///
    /// # Errors
    /// Returns an error if the path cannot be encoded or exceeds the native frame-path limit.
    pub fn with_output_dir(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.output_dir = store(
            &mut self.output_dir,
            frame_directory(value.as_ref(), "output_dir")?,
        );
        Ok(self)
    }

    /// Returns the configured output dir.
    #[must_use]
    pub fn output_dir(&self) -> Option<&Path> {
        self.output_dir.as_deref().map(owned_path)
    }

    /// Sets the first keyframe path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_first_frame(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.first_frame = store(
            &mut self.first_frame,
            path_to_cstring(value.as_ref(), "first_frame")?,
        );
        Ok(self)
    }

    /// Returns the configured first frame.
    #[must_use]
    pub fn first_frame(&self) -> Option<&Path> {
        self.first_frame.as_deref().map(owned_path)
    }

    /// Sets the final keyframe path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_last_frame(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.last_frame = store(
            &mut self.last_frame,
            path_to_cstring(value.as_ref(), "last_frame")?,
        );
        Ok(self)
    }

    /// Returns the configured last frame.
    #[must_use]
    pub fn last_frame(&self) -> Option<&Path> {
        self.last_frame.as_deref().map(owned_path)
    }

    /// Sets the reference image path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_reference_image(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.ref_image = store(
            &mut self.reference_image,
            path_to_cstring(value.as_ref(), "reference_image")?,
        );
        Ok(self)
    }

    /// Returns the configured reference image.
    #[must_use]
    pub fn reference_image(&self) -> Option<&Path> {
        self.reference_image.as_deref().map(owned_path)
    }

    /// Sets the directory of reference frames.
    ///
    /// # Errors
    /// Returns an error if the path cannot be encoded or exceeds the native frame-path limit.
    pub fn with_reference_video(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.ref_video = store(
            &mut self.reference_video,
            frame_directory(value.as_ref(), "reference_video")?,
        );
        Ok(self)
    }

    /// Returns the configured reference video.
    #[must_use]
    pub fn reference_video(&self) -> Option<&Path> {
        self.reference_video.as_deref().map(owned_path)
    }

    /// Sets the reference audio path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_reference_audio(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.ref_audio = store(
            &mut self.reference_audio,
            path_to_cstring(value.as_ref(), "reference_audio")?,
        );
        Ok(self)
    }

    /// Returns the configured reference audio.
    #[must_use]
    pub fn reference_audio(&self) -> Option<&Path> {
        self.reference_audio.as_deref().map(owned_path)
    }

    /// Sets the number of output frames.
    pub fn with_num_frames(mut self, value: i32) -> Self {
        self.raw.num_frames = value;
        self
    }

    /// Returns the configured num frames.
    #[must_use]
    pub fn num_frames(&self) -> i32 {
        self.raw.num_frames
    }

    /// Sets the number of denoising steps.
    pub fn with_steps(mut self, value: i32) -> Self {
        self.raw.steps = value;
        self
    }

    /// Returns the configured steps.
    #[must_use]
    pub fn steps(&self) -> i32 {
        self.raw.steps
    }

    /// Sets the conditioning noise level.
    pub fn with_noise_augmentation(mut self, value: f32) -> Self {
        self.raw.noise_aug = value;
        self
    }

    /// Returns the configured noise augmentation.
    #[must_use]
    pub fn noise_augmentation(&self) -> f32 {
        self.raw.noise_aug
    }

    /// Sets the frame width and height in pixels.
    pub fn with_dimensions(mut self, width: i32, height: i32) -> Self {
        self.raw.width = width;
        self.raw.height = height;
        self
    }

    /// Returns the configured width and height in pixels.
    #[must_use]
    pub fn dimensions(&self) -> (i32, i32) {
        (self.raw.width, self.raw.height)
    }

    /// Sets the optional random seed.
    pub fn with_seed(mut self, value: Option<u64>) -> Self {
        self.raw.seed = value.unwrap_or_default();
        self.raw.has_seed = i32::from(value.is_some());
        self
    }

    /// Returns the configured seed.
    #[must_use]
    pub fn seed(&self) -> Option<u64> {
        (self.raw.has_seed != 0).then_some(self.raw.seed)
    }
}
/// Inputs to native ffmpeg argument composition.
///
/// # Panics
/// `Default::default()` panics if the linked library uses a different ABI.
#[derive(Clone)]
#[must_use]
pub struct VideoMuxParams {
    pub(crate) raw: ffi::vllm_video_mux_params,
    frame_pattern: Option<Arc<CString>>,
    output_path: Option<Arc<CString>>,
    audio_path: Option<Arc<CString>>,
}

// SAFETY: all pointers refer to immutable shared allocations, static
// data or lifetime-bound samples. Native reads them only during a call.
unsafe impl Send for VideoMuxParams {}
// SAFETY: shared access never mutates the raw struct or its pointees.
unsafe impl Sync for VideoMuxParams {}

impl Default for VideoMuxParams {
    fn default() -> Self {
        check_abi().expect("incompatible vllm.cpp ABI");
        // SAFETY: the ABI check establishes the by-value return layout.
        let raw = unsafe { ffi::vllm_video_mux_params_default() };
        Self {
            raw,
            frame_pattern: None,
            output_path: None,
            audio_path: None,
        }
    }
}

impl VideoMuxParams {
    /// Sets the printf-style input frame pattern.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_frame_pattern(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.frames = store(
            &mut self.frame_pattern,
            path_to_cstring(value.as_ref(), "frame_pattern")?,
        );
        Ok(self)
    }

    /// Returns the configured frame pattern.
    #[must_use]
    pub fn frame_pattern(&self) -> Option<&Path> {
        self.frame_pattern.as_deref().map(owned_path)
    }

    /// Sets the muxed video output path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_output_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.output_path = store(
            &mut self.output_path,
            path_to_cstring(value.as_ref(), "output_path")?,
        );
        Ok(self)
    }

    /// Returns the configured output path.
    #[must_use]
    pub fn output_path(&self) -> Option<&Path> {
        self.output_path.as_deref().map(owned_path)
    }

    /// Sets the optional WAV input path.
    ///
    /// # Errors
    /// Returns an error if the path contains NUL or cannot be encoded for the platform.
    pub fn with_audio_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.audio_path = store(
            &mut self.audio_path,
            path_to_cstring(value.as_ref(), "audio_path")?,
        );
        Ok(self)
    }

    /// Returns the configured audio path.
    #[must_use]
    pub fn audio_path(&self) -> Option<&Path> {
        self.audio_path.as_deref().map(owned_path)
    }

    /// Sets the output frame rate.
    pub fn with_fps(mut self, value: i32) -> Self {
        self.raw.fps = value;
        self
    }

    /// Returns the configured fps.
    #[must_use]
    pub fn fps(&self) -> i32 {
        self.raw.fps
    }

    /// Sets the ffmpeg constant rate factor.
    pub fn with_crf(mut self, value: i32) -> Self {
        self.raw.crf = value;
        self
    }

    /// Returns the configured crf.
    #[must_use]
    pub fn crf(&self) -> i32 {
        self.raw.crf
    }
}

type DynLogitsProcessor = dyn Fn(&[i32], &mut [f32]) + Send + Sync + 'static;

struct LogitsProcessor(Option<Box<DynLogitsProcessor>>);

impl Drop for LogitsProcessor {
    fn drop(&mut self) {
        // Request free joins delivery, not sampling. An in-flight invocation
        // can release the last Arc and its captures may own the engine itself.
        if inside_processor() {
            crate::request::defer_drop(self.0.take());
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
    /// JSON Schema serialized as text.
    JsonSchema(String),
    /// Regular-expression constraint.
    Regex(String),
    /// Allowed literal outputs.
    Choice(Vec<String>),
    /// Grammar constraint in native syntax.
    Grammar(String),
    /// Any JSON object.
    JsonObject,
}

#[derive(Clone, Debug, Default)]
struct StringList {
    values: Vec<Arc<CString>>,
    pointers: Arc<[*const c_char]>,
}

impl StringList {
    fn refresh(&mut self) -> *const *const c_char {
        self.pointers = self.values.iter().map(|value| value.as_ptr()).collect();
        self.pointers.as_ptr()
    }
}

/// Sampling options reusable across requests.
///
/// # Panics
/// `Default::default()` panics if the linked library uses a different ABI.
#[derive(Clone)]
#[must_use]
pub struct SamplingParams {
    raw: ffi::vllm_sampling_params,
    stop: StringList,
    constraint: Option<Arc<CString>>,
    choices: StringList,
    processor: Option<Arc<LogitsProcessor>>,
}

// SAFETY: the string buffers and pointer arrays are immutable and Arc-owned;
// the shared processor is Send + Sync and has no user_data until submission.
unsafe impl Send for SamplingParams {}
// SAFETY: each request gets its own raw copy and processor registration.
unsafe impl Sync for SamplingParams {}

impl Default for SamplingParams {
    fn default() -> Self {
        check_abi().expect("incompatible vllm.cpp ABI");
        // SAFETY: the ABI check establishes the by-value return layout.
        let raw = unsafe { ffi::vllm_sampling_params_default() };
        Self {
            raw,
            stop: StringList::default(),
            constraint: None,
            choices: StringList::default(),
            processor: None,
        }
    }
}

impl SamplingParams {
    /// Sets the sampling temperature (zero selects greedy decoding).
    pub fn with_temperature(mut self, value: f32) -> Self {
        self.raw.temperature = value;
        self
    }

    /// Returns the configured temperature.
    #[must_use]
    pub fn temperature(&self) -> f32 {
        self.raw.temperature
    }

    /// Sets the cumulative probability cutoff.
    pub fn with_top_p(mut self, value: f32) -> Self {
        self.raw.top_p = value;
        self
    }

    /// Returns the configured top p.
    #[must_use]
    pub fn top_p(&self) -> f32 {
        self.raw.top_p
    }

    /// Sets the limit on candidate tokens.
    pub fn with_top_k(mut self, value: i32) -> Self {
        self.raw.top_k = value;
        self
    }

    /// Returns the configured top k.
    #[must_use]
    pub fn top_k(&self) -> i32 {
        self.raw.top_k
    }

    /// Sets the probability cutoff relative to the most likely token.
    pub fn with_min_p(mut self, value: f32) -> Self {
        self.raw.min_p = value;
        self
    }

    /// Returns the configured min p.
    #[must_use]
    pub fn min_p(&self) -> f32 {
        self.raw.min_p
    }

    /// Nonpositive values request unbounded generation.
    pub fn with_max_tokens(mut self, value: i32) -> Self {
        self.raw.max_tokens = value;
        self
    }

    /// Returns the configured max tokens.
    #[must_use]
    pub fn max_tokens(&self) -> i32 {
        self.raw.max_tokens
    }

    /// Sets the penalty for already-present tokens.
    pub fn with_presence_penalty(mut self, value: f32) -> Self {
        self.raw.presence_penalty = value;
        self
    }

    /// Returns the configured presence penalty.
    #[must_use]
    pub fn presence_penalty(&self) -> f32 {
        self.raw.presence_penalty
    }

    /// Sets the penalty proportional to token count.
    pub fn with_frequency_penalty(mut self, value: f32) -> Self {
        self.raw.frequency_penalty = value;
        self
    }

    /// Returns the configured frequency penalty.
    #[must_use]
    pub fn frequency_penalty(&self) -> f32 {
        self.raw.frequency_penalty
    }

    /// Sets the repetition multiplier.
    pub fn with_repetition_penalty(mut self, value: f32) -> Self {
        self.raw.repetition_penalty = value;
        self
    }

    /// Returns the configured repetition penalty.
    #[must_use]
    pub fn repetition_penalty(&self) -> f32 {
        self.raw.repetition_penalty
    }

    /// Sets the minimum generation length.
    pub fn with_min_tokens(mut self, value: i32) -> Self {
        self.raw.min_tokens = value;
        self
    }

    /// Returns the configured min tokens.
    #[must_use]
    pub fn min_tokens(&self) -> i32 {
        self.raw.min_tokens
    }

    /// Sets whether to ignore end-of-sequence tokens.
    pub fn with_ignore_eos(mut self, value: bool) -> Self {
        self.raw.ignore_eos = i32::from(value);
        self
    }

    /// Returns the configured ignore eos.
    #[must_use]
    pub fn ignore_eos(&self) -> bool {
        self.raw.ignore_eos != 0
    }

    /// Native casts `Some(u64::MAX)` to -1, meaning unseeded.
    pub fn with_seed(mut self, value: Option<u64>) -> Self {
        self.raw.seed = value.unwrap_or_default();
        self.raw.has_seed = i32::from(value.is_some());
        self
    }

    /// Returns the configured seed.
    #[must_use]
    pub fn seed(&self) -> Option<u64> {
        (self.raw.has_seed != 0).then_some(self.raw.seed)
    }

    /// Creates native sampling defaults with temperature set to zero.
    ///
    /// # Panics
    /// Panics if the linked native library uses a different ABI.
    pub fn greedy() -> Self {
        Self::default().with_temperature(0.0)
    }

    /// Appends one owned stop string.
    ///
    /// # Errors
    /// Returns an error if the stop string contains NUL or the list is too long.
    pub fn with_stop(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.stop
            .values
            .push(Arc::new(to_cstring(value.as_ref(), "stop string")?));
        self.raw.n_stop = length_to_i32(self.stop.values.len(), "stop strings")?;
        self.raw.stop = self.stop.refresh();
        Ok(self)
    }

    /// Iterates over the stop strings in insertion order.
    #[must_use = "iterate or collect to read the stop strings"]
    pub fn stop(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.stop.values.iter().map(|value| owned_text(value))
    }

    /// Replaces any previous constraint.
    ///
    /// # Errors
    /// Returns an error for an empty choice list, interior NUL, or too many choices.
    pub fn with_structured_output(mut self, output: StructuredOutput) -> Result<Self, Error> {
        self.raw.structured_json = ptr::null();
        self.raw.structured_regex = ptr::null();
        self.raw.structured_grammar = ptr::null();
        self.raw.structured_choice = ptr::null();
        self.raw.n_structured_choice = 0;
        self.raw.structured_json_object = 0;
        self.constraint = None;
        self.choices = StringList::default();
        match output {
            StructuredOutput::JsonSchema(value) => {
                self.raw.structured_json =
                    store(&mut self.constraint, to_cstring(&value, "JSON schema")?);
            }
            StructuredOutput::Regex(value) => {
                self.raw.structured_regex = store(
                    &mut self.constraint,
                    to_cstring(&value, "structured regex")?,
                );
            }
            StructuredOutput::Grammar(value) => {
                self.raw.structured_grammar = store(
                    &mut self.constraint,
                    to_cstring(&value, "structured grammar")?,
                );
            }
            StructuredOutput::JsonObject => self.raw.structured_json_object = 1,
            StructuredOutput::Choice(values) => {
                if values.is_empty() {
                    return Err(invalid_configuration("structured choices cannot be empty"));
                }
                self.raw.n_structured_choice = length_to_i32(values.len(), "structured choices")?;
                self.choices.values = values
                    .iter()
                    .map(|v| to_cstring(v, "structured choice").map(Arc::new))
                    .collect::<Result<_, _>>()?;
                self.raw.structured_choice = self.choices.refresh();
            }
        }
        Ok(self)
    }

    /// Returns a copy of the active output constraint, if one is set.
    #[must_use]
    pub fn structured_output(&self) -> Option<StructuredOutput> {
        if self.raw.structured_json_object != 0 {
            return Some(StructuredOutput::JsonObject);
        }
        if !self.choices.values.is_empty() {
            return Some(StructuredOutput::Choice(
                self.choices
                    .values
                    .iter()
                    .map(|v| owned_text(v).to_owned())
                    .collect(),
            ));
        }
        let text = owned_text(self.constraint.as_deref()?).to_owned();
        if !self.raw.structured_json.is_null() {
            Some(StructuredOutput::JsonSchema(text))
        } else if !self.raw.structured_regex.is_null() {
            Some(StructuredOutput::Regex(text))
        } else {
            Some(StructuredOutput::Grammar(text))
        }
    }

    /// Runs on the sampling worker. Do not block on this engine. NaNs are
    /// masked with negative infinity, including on panic. A panic disables
    /// the processor for this request but does not stop native generation.
    ///
    /// Native v0.0.2 supplies empty token history under async scheduling.
    /// The C model parameters do not expose an async-scheduling switch;
    /// processors should not depend on history being available.
    ///
    /// Forcing a token with `+inf` works only with greedy sampling in v0.0.2.
    /// Under non-greedy sampling, the native CPU and CUDA softmax computes
    /// `+inf - +inf`, producing `NaN`; the sampler then emits token ID 0.
    pub fn with_logits_processor<F>(mut self, processor: F) -> Self
    where
        F: Fn(&[i32], &mut [f32]) + Send + Sync + 'static,
    {
        self.processor = Some(Arc::new(LogitsProcessor(Some(Box::new(processor)))));
        self
    }

    /// Returns the registered processor, without its native request state.
    #[must_use]
    pub fn logits_processor(&self) -> Option<&DynLogitsProcessor> {
        self.processor
            .as_deref()
            .and_then(|processor| processor.0.as_deref())
    }

    // Only the registration must survive submission; the strings are
    // borrowed from self until native has copied them.
    pub(crate) fn for_request(
        &self,
        engine: usize,
    ) -> Result<
        (
            ffi::vllm_sampling_params,
            Option<LogitsProcessorRegistration>,
        ),
        Error,
    > {
        let mut raw = self.raw;
        let Some(callback) = &self.processor else {
            return Ok((raw, None));
        };
        let registration = LogitsProcessorRegistration::new(callback.clone(), engine)?;
        raw.logits_processor = Some(logits_processor_trampoline);
        raw.logits_processor_user_data = registration.user_data();
        Ok((raw, Some(registration)))
    }
}
impl fmt::Debug for ModelParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelParams")
            .field("model_path", &self.model_path())
            .field("tokenizer_config_path", &self.tokenizer_config_path())
            .field("tool_parser", &self.tool_parser())
            .field("reasoning_parser", &self.reasoning_parser())
            .field("speculative_config", &self.speculative_config())
            .field("kv_transfer_config", &self.kv_transfer_config())
            .field("offload_config", &self.offload_config())
            .field("kv_cache_dtype", &self.kv_cache_dtype())
            .field("sliding_window", &self.sliding_window())
            .field("language_model_only", &self.language_model_only())
            .field("limit_mm_per_prompt", &self.limit_mm_per_prompt())
            .field("mmproj_path", &self.mmproj_path())
            .field("block_size", &self.block_size())
            .field("num_blocks", &self.num_blocks())
            .field("max_model_len", &self.max_model_len())
            .field("max_num_seqs", &self.max_num_seqs())
            .field("prefix_caching", &self.prefix_caching())
            .field("max_num_batched_tokens", &self.max_num_batched_tokens())
            .field("scheduler", &self.scheduler())
            .field("jump_forward", &self.jump_forward())
            .field("device", &self.device())
            .field("gpu_memory_utilization", &self.gpu_memory_utilization())
            .field("kv_cache_memory_bytes", &self.kv_cache_memory_bytes())
            .finish()
    }
}

impl fmt::Debug for VideoModelParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoModelParams")
            .field("family", &self.family())
            .field("extras", &self.extras)
            .field("dit_path", &self.dit_path())
            .field("encoder_path", &self.encoder_path())
            .field("tokenizer_path", &self.tokenizer_path())
            .field("video_vae_path", &self.video_vae_path())
            .field("video_vae_config_path", &self.video_vae_config_path())
            .field("audio_vae_path", &self.audio_vae_path())
            .field("audio_vae_config_path", &self.audio_vae_config_path())
            .field("prompt_embeds_path", &self.prompt_embeds_path())
            .field("partition", &self.partition())
            .field("device", &self.device())
            .field("dequant_bf16", &self.dequant_bf16())
            .field("fp4_resident", &self.fp4_resident())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for VideoParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoParams")
            .field("extras", &self.extras)
            .field("prompt", &self.prompt())
            .field("output_dir", &self.output_dir())
            .field("first_frame", &self.first_frame())
            .field("last_frame", &self.last_frame())
            .field("reference_image", &self.reference_image())
            .field("reference_video", &self.reference_video())
            .field("reference_audio", &self.reference_audio())
            .field("num_frames", &self.num_frames())
            .field("steps", &self.steps())
            .field("noise_augmentation", &self.noise_augmentation())
            .field("seed", &self.seed())
            .field("dimensions", &self.dimensions())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for VideoMuxParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoMuxParams")
            .field("frame_pattern", &self.frame_pattern())
            .field("output_path", &self.output_path())
            .field("audio_path", &self.audio_path())
            .field("fps", &self.fps())
            .field("crf", &self.crf())
            .finish()
    }
}

impl fmt::Debug for SamplingParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SamplingParams")
            .field("temperature", &self.temperature())
            .field("top_p", &self.top_p())
            .field("top_k", &self.top_k())
            .field("min_p", &self.min_p())
            .field("max_tokens", &self.max_tokens())
            .field("presence_penalty", &self.presence_penalty())
            .field("frequency_penalty", &self.frequency_penalty())
            .field("repetition_penalty", &self.repetition_penalty())
            .field("min_tokens", &self.min_tokens())
            .field("ignore_eos", &self.ignore_eos())
            .field("seed", &self.seed())
            .field("stop", &self.stop().collect::<Vec<_>>())
            .field("structured_output", &self.structured_output())
            .field("logits_processor", &self.logits_processor().is_some())
            .finish()
    }
}

impl fmt::Debug for TranscriptionParams<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscriptionParams")
            .field("wav_path", &self.path.as_deref().map(owned_path))
            .field("sample_rate", &self.raw.sample_rate)
            .field("sample_count", &self.raw.n_samples)
            .finish()
    }
}

#[derive(Clone, Copy)]
enum ProcessorFailure {
    Panicked,
    InvalidInput,
}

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
        #[allow(deprecated, reason = "try_update is newer than the MSRV")]
        let id = NEXT_PROCESSOR_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| invalid_configuration("processor IDs exhausted"))?;
        let state = Arc::new(LogitsProcessorState {
            callback,
            engine,
            failure: Mutex::new(None),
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
    failure: Mutex<Option<ProcessorFailure>>,
}

impl LogitsProcessorState {
    pub(crate) fn error(&self) -> Option<Error> {
        match *lock_unpoisoned(&self.failure) {
            None => None,
            Some(ProcessorFailure::Panicked) => Some(Error::LogitsProcessorPanicked),
            Some(ProcessorFailure::InvalidInput) => Some(Error::Runtime {
                message: "native logits processor callback received invalid pointers or lengths"
                    .to_owned(),
            }),
        }
    }

    fn record_failure(&self, failure: ProcessorFailure) {
        lock_unpoisoned(&self.failure).get_or_insert(failure);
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
        if lock_unpoisoned(&state.failure).is_some() {
            return;
        }
        let (Ok(history_len), Ok(vocab_len)) =
            (usize::try_from(n_token_ids), usize::try_from(vocab_size))
        else {
            state.record_failure(ProcessorFailure::InvalidInput);
            return;
        };
        if (history_len != 0 && token_ids.is_null()) || (vocab_len != 0 && logits.is_null()) {
            state.record_failure(ProcessorFailure::InvalidInput);
            return;
        }
        let tokens = if history_len == 0 {
            &[]
        } else {
            // SAFETY: native lends this history for the invocation.
            unsafe { slice::from_raw_parts(token_ids, history_len) }
        };
        let logits = if vocab_len == 0 {
            &mut []
        } else {
            // SAFETY: native lends a uniquely mutable logits row for the invocation.
            unsafe { slice::from_raw_parts_mut(logits, vocab_len) }
        };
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
            state.record_failure(ProcessorFailure::Panicked);
            crate::request::defer_drop(payload);
        }
    })) {
        crate::request::defer_drop(payload);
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

fn length_to_i32(value: usize, field: &'static str) -> Result<i32, Error> {
    i32::try_from(value).map_err(|_| invalid_configuration(format!("too many {field}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn expanded_parameter_blocks_keep_native_defaults() {
        let model = ModelParams::default();
        let raw = model.raw;
        assert_eq!(raw.block_size, 32);
        assert_eq!(raw.max_num_seqs, 32);
        assert!(raw.offload_config.is_null());
        assert_eq!(raw.enable_jump_forward, 0);
        assert_eq!(raw.disable_sliding_window, 0);
        assert_eq!(raw.device, 0);
        assert_eq!(raw.gpu_memory_utilization.to_bits(), 0.92_f64.to_bits());
        assert_eq!(raw.kv_cache_memory_bytes, 0);
        assert_eq!(raw.language_model_only, 0);
        assert!(raw.limit_mm_per_prompt.is_null());
        assert!(raw.mmproj_path.is_null());
        assert!(raw.kv_cache_dtype.is_null());

        let video = VideoModelParams::default().raw;
        assert!(video.family.is_null());
        assert!(video.extra_keys.is_null());
        assert!(video.extra_values.is_null());
        assert_eq!(video.n_extras, 0);
        let video = VideoParams::default().raw;
        assert!(video.extra_keys.is_null());
        assert!(video.extra_values.is_null());
        assert_eq!(video.n_extras, 0);
        assert_eq!(video.noise_aug.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn model_controls_keep_native_polarity_and_owned_values() {
        use std::ffi::CStr;

        let default = ModelParams::default();
        assert_eq!(default.sliding_window(), Toggle::Default);
        assert!(!default.language_model_only());
        assert_eq!(default.offload_config(), None);
        assert_eq!(default.kv_cache_dtype(), None);
        assert_eq!(default.limit_mm_per_prompt(), None);
        assert_eq!(default.mmproj_path(), None);
        for (toggle, encoding) in [(Toggle::Default, 0), (Toggle::Off, 1), (Toggle::On, 2)] {
            let params = default.clone().with_sliding_window(toggle);
            assert_eq!(params.sliding_window(), toggle);
            assert_eq!(params.raw.disable_sliding_window, encoding);
        }
        let original = default
            .with_offload_config(r#"{"cpu_offload_gb":0}"#)
            .unwrap()
            .with_kv_transfer_config("{}")
            .unwrap()
            .with_limit_mm_per_prompt(r#"{"image":1}"#)
            .unwrap()
            .with_mmproj_path("projector.gguf")
            .unwrap()
            .with_kv_cache_dtype("auto")
            .unwrap()
            .with_language_model_only(true);
        let params = original.clone().with_kv_cache_dtype("").unwrap();
        assert_eq!(original.kv_cache_dtype(), Some("auto"));
        drop(original);
        assert_eq!(params.kv_cache_dtype(), Some(""));
        assert_eq!(params.offload_config(), Some(r#"{"cpu_offload_gb":0}"#));
        assert_eq!(params.kv_transfer_config(), Some("{}"));
        assert_eq!(params.limit_mm_per_prompt(), Some(r#"{"image":1}"#));
        assert_eq!(params.mmproj_path(), Some(Path::new("projector.gguf")));
        assert!(params.language_model_only());
        assert_eq!(params.raw.language_model_only, 1);
        assert_eq!(
            params
                .clone()
                .with_language_model_only(false)
                .raw
                .language_model_only,
            0
        );
        assert!(params.clone().with_offload_config("\0").is_err());
        for (ptr, text) in [
            (params.raw.offload_config, c"{\"cpu_offload_gb\":0}"),
            (params.raw.kv_transfer_config, c"{}"),
            (params.raw.limit_mm_per_prompt, c"{\"image\":1}"),
            (params.raw.mmproj_path, c"projector.gguf"),
            (params.raw.kv_cache_dtype, c""),
        ] {
            // SAFETY: params retains the terminated immutable allocation for each field.
            assert_eq!(unsafe { CStr::from_ptr(ptr) }, text);
        }
    }

    #[test]
    fn model_and_video_strings_survive_clones_moves_and_replacements() {
        use std::ffi::CStr;

        let model = ModelParams::default().with_model_path("original").unwrap();
        let model_copy = model.clone().with_model_path("replacement").unwrap();
        let video = VideoModelParams::default()
            .with_dit_path("original")
            .unwrap();
        let video_copy = video.clone().with_dit_path("replacement").unwrap();
        let render = VideoParams::default().with_prompt("original").unwrap();
        let render_copy = render.clone().with_prompt("replacement").unwrap();
        let originals = Box::new((model, video, render));
        // SAFETY: the moved wrappers and their clones own these terminated strings.
        unsafe {
            for field in [
                originals.0.raw.model_path,
                originals.1.raw.dit_path,
                originals.2.raw.prompt,
            ] {
                assert_eq!(CStr::from_ptr(field), c"original");
            }
        }
        drop(originals);
        assert!(render_copy.clone().with_prompt("interior\0nul").is_err());
        // SAFETY: the remaining wrappers still own all three terminated strings.
        unsafe {
            for field in [
                model_copy.raw.model_path,
                video_copy.raw.dit_path,
                render_copy.raw.prompt,
            ] {
                assert_eq!(CStr::from_ptr(field), c"replacement");
            }
        }
    }

    #[test]
    fn clones_keep_string_arrays_alive_and_constraints_exclusive() {
        let params = SamplingParams::default()
            .with_stop("end")
            .unwrap()
            .with_structured_output(StructuredOutput::Choice(vec!["a".into(), "b".into()]))
            .unwrap();
        let copy = params.clone();
        assert!(copy.clone().with_stop("interior\0nul").is_err());
        let changed = params
            .with_stop("done")
            .unwrap()
            .with_structured_output(StructuredOutput::JsonObject)
            .unwrap();
        assert_eq!(changed.raw.n_stop, 2);
        assert!(changed.raw.structured_choice.is_null());
        drop(changed);
        assert_eq!(copy.raw.n_stop, 1);
        assert_eq!(copy.raw.n_structured_choice, 2);
        // SAFETY: copy owns the one stop and two choice pointers and all
        // three terminated strings. Read through the same arrays C receives.
        unsafe {
            assert_eq!(std::ffi::CStr::from_ptr(*copy.raw.stop), c"end");
            assert_eq!(
                std::ffi::CStr::from_ptr(*copy.raw.structured_choice.add(1)),
                c"b"
            );
        }
    }

    fn register(
        callback: impl Fn(&[i32], &mut [f32]) + Send + Sync + 'static,
    ) -> LogitsProcessorRegistration {
        let params = SamplingParams::default()
            .with_max_tokens(0)
            .with_logits_processor(callback);
        let (_, registration) = params.for_request(1).unwrap();
        registration.unwrap()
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
            );
        };
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the trampoline must preserve exact logits and write negative infinity"
    )]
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
    #[allow(
        clippy::float_cmp,
        reason = "the trampoline must preserve exact logits and write negative infinity"
    )]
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
