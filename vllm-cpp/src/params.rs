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
    #[default]
    Cpu,
    Cuda,
}

impl VideoDevice {
    fn as_native(self) -> i32 {
        match self {
            Self::Cpu => 0,
            Self::Cuda => 1,
        }
    }
}

/// Declared MiniMax-H3 DiT partition.
///
/// Leaving the partition unset on [`VideoModelParams`] preserves native
/// validation and its guidance for checkpoints whose partition cannot be
/// inferred safely.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VideoPartition {
    Fl2va,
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
    WavFile(&'a Path),
    Pcm {
        samples: &'a [f32],
        sample_rate: u32,
    },
}
#[cfg(unix)]
fn path_to_cstring(path: &Path, field: &'static str) -> Result<CString, Error> {
    use std::os::unix::ffi::OsStrExt;

    CString::new(path.as_os_str().as_bytes()).map_err(|_| Error::InteriorNul { field })
}

#[cfg(not(unix))]
fn path_to_cstring(path: &Path, field: &'static str) -> Result<CString, Error> {
    path.to_str()
        .ok_or(Error::PathEncoding)
        .and_then(|value| to_cstring(value, field))
}

fn frame_directory(path: &Path, field: &'static str) -> Result<CString, Error> {
    let path = path_to_cstring(path, field)?;
    // Both loops in minimax_h3_video.cpp use "%s/frame_%06lld.ppm".
    // 06 is a MINIMUM width: the nonnegative int64_t reference index can
    // use 19 digits. 512 - 7 ("/frame_") - 19 - 4 (".ppm") - 1 (NUL) = 481.
    const MAX: usize = 512 - b"/frame_".len() - 19 - b".ppm".len() - 1;
    if path.as_bytes().len() > MAX {
        return Err(invalid_configuration(format!(
            "{field} exceeds {MAX} bytes"
        )));
    }
    Ok(path)
}

// Clones share immutable C allocations. Each setter replaces both the
// owner and its raw pointer in that copy of the parameter struct.
fn store(slot: &mut Option<Arc<CString>>, text: CString) -> *const c_char {
    slot.insert(Arc::new(text)).as_ptr()
}

/// Load options shared by the text, transcription and embedding engines.
#[derive(Clone, Debug)]
#[must_use]
pub struct ModelParams {
    pub(crate) raw: ffi::vllm_model_params,
    model_path: Option<Arc<CString>>,
    tokenizer_config_path: Option<Arc<CString>>,
    tool_parser: Option<Arc<CString>>,
    reasoning_parser: Option<Arc<CString>>,
    speculative_config: Option<Arc<CString>>,
    kv_transfer_config: Option<Arc<CString>>,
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
        let raw = unsafe { ffi::vllm_model_params_default() };
        Self {
            raw,
            model_path: Default::default(),
            tokenizer_config_path: Default::default(),
            tool_parser: Default::default(),
            reasoning_parser: Default::default(),
            speculative_config: Default::default(),
            kv_transfer_config: Default::default(),
        }
    }
}

impl ModelParams {
    pub fn with_model_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.model_path = store(
            &mut self.model_path,
            path_to_cstring(value.as_ref(), "model_path")?,
        );
        Ok(self)
    }

    pub fn with_tokenizer_config_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.tokenizer_config_path = store(
            &mut self.tokenizer_config_path,
            path_to_cstring(value.as_ref(), "tokenizer_config_path")?,
        );
        Ok(self)
    }

    pub fn with_tool_parser(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.tool_parser = store(
            &mut self.tool_parser,
            to_cstring(value.as_ref(), "tool_parser")?,
        );
        Ok(self)
    }

    pub fn with_reasoning_parser(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.reasoning_parser = store(
            &mut self.reasoning_parser,
            to_cstring(value.as_ref(), "reasoning_parser")?,
        );
        Ok(self)
    }

    pub fn with_speculative_config(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.speculative_config = store(
            &mut self.speculative_config,
            to_cstring(value.as_ref(), "speculative_config")?,
        );
        Ok(self)
    }

    pub fn with_kv_transfer_config(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.kv_transfer_config = store(
            &mut self.kv_transfer_config,
            to_cstring(value.as_ref(), "kv_transfer_config")?,
        );
        Ok(self)
    }

    pub fn with_block_size(mut self, value: i32) -> Self {
        self.raw.block_size = value;
        self
    }

    pub fn with_num_blocks(mut self, value: i32) -> Self {
        self.raw.num_blocks = value;
        self
    }

    pub fn with_max_model_len(mut self, value: i32) -> Self {
        self.raw.max_model_len = value;
        self
    }

    pub fn with_max_num_seqs(mut self, value: i32) -> Self {
        self.raw.max_num_seqs = value;
        self
    }

    pub fn with_prefix_caching(mut self, value: Toggle) -> Self {
        self.raw.enable_prefix_caching = value.as_native();
        self
    }

    pub fn with_max_num_batched_tokens(mut self, value: i32) -> Self {
        self.raw.max_num_batched_tokens = value;
        self
    }

    pub fn with_scheduler(mut self, value: SchedulerPolicy) -> Self {
        self.raw.scheduling_policy = value.as_cstr().as_ptr();
        self
    }

    pub fn with_jump_forward(mut self, value: Toggle) -> Self {
        self.raw.enable_jump_forward = value.as_native();
        self
    }

    pub fn with_device(mut self, value: Device) -> Self {
        self.raw.device = value.as_native();
        self
    }

    pub fn with_gpu_memory_utilization(mut self, value: f64) -> Self {
        self.raw.gpu_memory_utilization = value;
        self
    }

    pub fn with_kv_cache_memory_bytes(mut self, value: i64) -> Self {
        self.raw.kv_cache_memory_bytes = value;
        self
    }
}
/// A WAV path or borrowed PCM samples for one transcription.
#[derive(Clone, Debug)]
#[must_use]
pub struct TranscriptionParams<'a> {
    pub(crate) raw: ffi::vllm_transcription_params,
    path: Option<Arc<CString>>,
    samples: Option<&'a [f32]>,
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
            path: Default::default(),
            samples: Default::default(),
        }
    }
}

impl<'a> TranscriptionParams<'a> {
    pub fn with_input(mut self, input: TranscriptionInput<'a>) -> Result<Self, Error> {
        match input {
            TranscriptionInput::WavFile(path) => {
                self.raw.audio_path = store(&mut self.path, path_to_cstring(path, "WAV path")?);
                self.samples = None;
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
                self.samples = Some(samples);
                self.raw.pcm = samples.as_ptr();
                self.raw.n_samples = i64::try_from(samples.len())
                    .map_err(|_| invalid_configuration("too many PCM samples"))?;
                self.raw.sample_rate = i32::try_from(sample_rate)
                    .map_err(|_| invalid_configuration("sample rate exceeds i32"))?;
            }
        }
        Ok(self)
    }
}
/// Checkpoint paths and device for a video engine.
#[derive(Clone, Debug)]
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
            dit_path: Default::default(),
            encoder_path: Default::default(),
            tokenizer_path: Default::default(),
            video_vae_path: Default::default(),
            video_vae_config_path: Default::default(),
            audio_vae_path: Default::default(),
            audio_vae_config_path: Default::default(),
            prompt_embeds_path: Default::default(),
        }
    }
}

impl VideoModelParams {
    pub fn with_dit_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.dit_path = store(
            &mut self.dit_path,
            path_to_cstring(value.as_ref(), "dit_path")?,
        );
        Ok(self)
    }

    pub fn with_encoder_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.encoder_path = store(
            &mut self.encoder_path,
            path_to_cstring(value.as_ref(), "encoder_path")?,
        );
        Ok(self)
    }

    pub fn with_tokenizer_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.tokenizer_path = store(
            &mut self.tokenizer_path,
            path_to_cstring(value.as_ref(), "tokenizer_path")?,
        );
        Ok(self)
    }

    pub fn with_video_vae_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.video_vae_path = store(
            &mut self.video_vae_path,
            path_to_cstring(value.as_ref(), "video_vae_path")?,
        );
        Ok(self)
    }

    pub fn with_video_vae_config_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.video_vae_config_path = store(
            &mut self.video_vae_config_path,
            path_to_cstring(value.as_ref(), "video_vae_config_path")?,
        );
        Ok(self)
    }

    pub fn with_audio_vae_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.audio_vae_path = store(
            &mut self.audio_vae_path,
            path_to_cstring(value.as_ref(), "audio_vae_path")?,
        );
        Ok(self)
    }

    pub fn with_audio_vae_config_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.audio_vae_config_path = store(
            &mut self.audio_vae_config_path,
            path_to_cstring(value.as_ref(), "audio_vae_config_path")?,
        );
        Ok(self)
    }

    pub fn with_prompt_embeds_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.prompt_embeds_path = store(
            &mut self.prompt_embeds_path,
            path_to_cstring(value.as_ref(), "prompt_embeds_path")?,
        );
        Ok(self)
    }

    pub fn with_partition(mut self, value: VideoPartition) -> Self {
        self.raw.partition = value.as_cstr().as_ptr();
        self
    }

    pub fn with_device(mut self, value: VideoDevice) -> Self {
        self.raw.device = value.as_native();
        self
    }

    pub fn with_dequant_bf16(mut self, value: bool) -> Self {
        self.raw.dequant_bf16 = i32::from(value);
        self
    }

    pub fn with_fp4_resident(mut self, value: bool) -> Self {
        self.raw.fp4_resident = i32::from(value);
        self
    }
}
/// Options for generating frames and WAV audio.
#[derive(Clone, Debug)]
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
            prompt: Default::default(),
            output_dir: Default::default(),
            first_frame: Default::default(),
            last_frame: Default::default(),
            reference_image: Default::default(),
            reference_video: Default::default(),
            reference_audio: Default::default(),
        }
    }
}

impl VideoParams {
    pub fn with_prompt(mut self, value: impl AsRef<str>) -> Result<Self, Error> {
        self.raw.prompt = store(&mut self.prompt, to_cstring(value.as_ref(), "prompt")?);
        Ok(self)
    }

    pub fn with_output_dir(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.output_dir = store(
            &mut self.output_dir,
            frame_directory(value.as_ref(), "output_dir")?,
        );
        Ok(self)
    }

    pub fn with_first_frame(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.first_frame = store(
            &mut self.first_frame,
            path_to_cstring(value.as_ref(), "first_frame")?,
        );
        Ok(self)
    }

    pub fn with_last_frame(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.last_frame = store(
            &mut self.last_frame,
            path_to_cstring(value.as_ref(), "last_frame")?,
        );
        Ok(self)
    }

    pub fn with_reference_image(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.ref_image = store(
            &mut self.reference_image,
            path_to_cstring(value.as_ref(), "reference_image")?,
        );
        Ok(self)
    }

    pub fn with_reference_video(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.ref_video = store(
            &mut self.reference_video,
            frame_directory(value.as_ref(), "reference_video")?,
        );
        Ok(self)
    }

    pub fn with_reference_audio(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.ref_audio = store(
            &mut self.reference_audio,
            path_to_cstring(value.as_ref(), "reference_audio")?,
        );
        Ok(self)
    }

    pub fn with_num_frames(mut self, value: i32) -> Self {
        self.raw.num_frames = value;
        self
    }

    pub fn with_steps(mut self, value: i32) -> Self {
        self.raw.steps = value;
        self
    }

    pub fn with_noise_augmentation(mut self, value: f32) -> Self {
        self.raw.noise_aug = value;
        self
    }

    pub fn with_dimensions(mut self, width: i32, height: i32) -> Self {
        self.raw.width = width;
        self.raw.height = height;
        self
    }

    pub fn with_seed(mut self, value: Option<u64>) -> Self {
        self.raw.seed = value.unwrap_or_default();
        self.raw.has_seed = i32::from(value.is_some());
        self
    }
}
/// Inputs to native ffmpeg argument composition.
#[derive(Clone, Debug)]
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
            frame_pattern: Default::default(),
            output_path: Default::default(),
            audio_path: Default::default(),
        }
    }
}

impl VideoMuxParams {
    pub fn with_frame_pattern(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.frames = store(
            &mut self.frame_pattern,
            path_to_cstring(value.as_ref(), "frame_pattern")?,
        );
        Ok(self)
    }

    pub fn with_output_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.output_path = store(
            &mut self.output_path,
            path_to_cstring(value.as_ref(), "output_path")?,
        );
        Ok(self)
    }

    pub fn with_audio_path(mut self, value: impl AsRef<Path>) -> Result<Self, Error> {
        self.raw.audio_path = store(
            &mut self.audio_path,
            path_to_cstring(value.as_ref(), "audio_path")?,
        );
        Ok(self)
    }

    pub fn with_fps(mut self, value: i32) -> Self {
        self.raw.fps = value;
        self
    }

    pub fn with_crf(mut self, value: i32) -> Self {
        self.raw.crf = value;
        self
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
    JsonSchema(String),
    Regex(String),
    Choice(Vec<String>),
    Grammar(String),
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
#[derive(Clone, Debug)]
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
            stop: Default::default(),
            constraint: Default::default(),
            choices: Default::default(),
            processor: Default::default(),
        }
    }
}

impl SamplingParams {
    pub fn with_temperature(mut self, value: f32) -> Self {
        self.raw.temperature = value;
        self
    }

    pub fn with_top_p(mut self, value: f32) -> Self {
        self.raw.top_p = value;
        self
    }

    pub fn with_top_k(mut self, value: i32) -> Self {
        self.raw.top_k = value;
        self
    }

    pub fn with_min_p(mut self, value: f32) -> Self {
        self.raw.min_p = value;
        self
    }

    /// Nonpositive values request unbounded generation.
    pub fn with_max_tokens(mut self, value: i32) -> Self {
        self.raw.max_tokens = value;
        self
    }

    pub fn with_presence_penalty(mut self, value: f32) -> Self {
        self.raw.presence_penalty = value;
        self
    }

    pub fn with_frequency_penalty(mut self, value: f32) -> Self {
        self.raw.frequency_penalty = value;
        self
    }

    pub fn with_repetition_penalty(mut self, value: f32) -> Self {
        self.raw.repetition_penalty = value;
        self
    }

    pub fn with_min_tokens(mut self, value: i32) -> Self {
        self.raw.min_tokens = value;
        self
    }

    pub fn with_ignore_eos(mut self, value: bool) -> Self {
        self.raw.ignore_eos = i32::from(value);
        self
    }

    /// Native casts `Some(u64::MAX)` to -1, meaning unseeded.
    pub fn with_seed(mut self, value: Option<u64>) -> Self {
        self.raw.seed = value.unwrap_or_default();
        self.raw.has_seed = i32::from(value.is_some());
        self
    }

    pub fn greedy() -> Self {
        Self::default().with_temperature(0.0)
    }

    /// Appends one owned stop string.
    pub fn with_stop(mut self, value: &str) -> Result<Self, Error> {
        self.stop
            .values
            .push(Arc::new(to_cstring(value, "stop string")?));
        self.raw.n_stop = length_to_i32(self.stop.values.len(), "stop strings")?;
        self.raw.stop = self.stop.refresh();
        Ok(self)
    }

    /// Replaces any previous constraint.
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
                    store(&mut self.constraint, to_cstring(&value, "JSON schema")?)
            }
            StructuredOutput::Regex(value) => {
                self.raw.structured_regex = store(
                    &mut self.constraint,
                    to_cstring(&value, "structured regex")?,
                )
            }
            StructuredOutput::Grammar(value) => {
                self.raw.structured_grammar = store(
                    &mut self.constraint,
                    to_cstring(&value, "structured grammar")?,
                )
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

    /// Runs on the sampling worker. Do not block on this engine. NaNs are
    /// masked with negative infinity, including on panic. A panic disables
    /// the processor for this request but does not stop native generation.
    ///
    /// Native v0.0.2 supplies empty token history under async scheduling.
    /// The C model parameters do not expose an async-scheduling switch;
    /// processors should not depend on history being available.
    pub fn with_logits_processor<F>(mut self, processor: F) -> Self
    where
        F: Fn(&[i32], &mut [f32]) + Send + Sync + 'static,
    {
        self.processor = Some(Arc::new(LogitsProcessor(Some(Box::new(processor)))));
        self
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
        #[allow(deprecated, reason = "try_update is newer than the MSRV")]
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
            crate::request::defer_drop(payload);
        }
    })) {
        crate::request::defer_drop(payload);
    }
}

fn valid_slice_layout<T>(pointer: *const T, length: usize) -> bool {
    !pointer.is_null()
        && (pointer as usize) % align_of::<T>() == 0
        && length <= (isize::MAX as usize) / size_of::<T>()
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
    fn clones_keep_string_arrays_alive_and_constraints_exclusive() {
        let params = SamplingParams::default()
            .with_stop("end")
            .unwrap()
            .with_structured_output(StructuredOutput::Choice(vec!["a".into(), "b".into()]))
            .unwrap();
        let copy = params.clone();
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
