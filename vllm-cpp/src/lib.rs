//! Safe Rust bindings to vllm.cpp. Load a model with [`Engine::load`] or
//! [`Engine::load_with_params`], then complete, stream, chat or submit a [`Request`].
//! Clones share a thread-safe engine. Each request retains it through callback
//! teardown and may move between threads, but cannot be shared concurrently.
//!
//! [`EmbeddingEngine`] and [`VideoEngine`] can be shared across threads. Video
//! generation is serialized per handle. A [`TranscriptionEngine`] can move
//! between threads but requires exclusive access.
//! Video generation can create directories and overwrite PPM frames and WAV audio,
//! leaving partial or stale files. It returns ffmpeg arguments, not an MP4.
//!
//! # Known limitations
//!
//! The accelerator observations are from v0.0.2 and have not been requalified
//! on the ABI 30 pin.
//!
//! - Concurrent native `vllm_engine_load` calls can crash with a double free in
//!   `init_none_hash`. The safe crate serializes its loads. Raw callers must
//!   serialize their loads and keep them from overlapping safe loads.
//! - Use only the model's tokenizer IDs with [`Engine::complete_tokens`]. CPU
//!   and CUDA reject out-of-range IDs; Vulkan's embedding gather can read out
//!   of bounds. The bindings do not check token IDs.
//! - Forcing a token with `+inf` works only with greedy sampling. Non-greedy
//!   CPU and CUDA sampling produces `NaN` in native softmax and emits token ID 0.
//! - Keep prompts within the effective `max_model_len`. In native v0.0.2 an
//!   overlong prompt can cause a heap buffer overflow, for both text and
//!   pre-tokenized input and even when using the default context. Upstream
//!   fixed this after v0.0.2; these bindings do not check prompt length.
//! - Vulkan embeddings fail. `cuda-cutlass` may give different results when
//!   batching; native CUDA BF16 cuBLASLt tests miss tolerance and greedy output
//!   can differ from CPU.
//! - Native async scheduling supplies empty token history to
//!   [`SamplingParams::with_logits_processor`].
//! - Native parameter defaults panic on an ABI mismatch. Path-based loaders
//!   return an error before constructing defaults. Compare [`abi_version`] and
//!   [`expected_abi_version`] before creating parameters for a system library.
//! - Native Metal ran Qwen3-0.6B on an M2 Pro at about 92 tok/s versus 11 on
//!   two CPU threads, including prefill, with matching measured text. Across
//!   both checks, 13 of 14 four-request Metal batches matched serial results;
//!   one differed in later tokens but remained coherent. Only OPT and Qwen3 use
//!   Metal in v0.0.2; [`Device::Auto`] silently falls back to CPU for other models
//!   (including Gemma 3). Neither the C API nor [`Device`] can require Metal.
//! - Native MLX is not ready for use: repeat and concurrent requests can return
//!   corrupted text with status 0. `VT_OP_PROVIDER_DISABLE=mlx` avoids the
//!   corruption by using native Metal. `VT_METAL_SYNC_DISPATCH=1` is a slow
//!   diagnostic that avoided the corruption in these tests, not a fix.
//!
//! # `mlx` feature
//!
//! Shipping an application with bundled `mlx` requires packaging
//! `libmlx.dylib`, its dependencies, and `mlx.metallib` together, and adding an
//! rpath to their directory to the final executable. With `system`, follow
//! the external vllm.cpp install's runtime requirements.

mod abi;
mod analysis;
mod audio;
mod callback;
mod engine;
mod error;
#[cfg(feature = "hf")]
mod hf;
mod params;
mod request;
#[cfg(feature = "bundled")]
mod settings;

#[cfg(feature = "bundled")]
pub use settings::{
    detect_tool_parser, device_memory_info, init_native_settings, read_gguf_text_metadata,
    resolve_model_device, DeviceMemoryInfo, GgufTextMetadata, NativeSettingsError,
};

pub use analysis::{NerEngine, NerEntity};
pub use audio::{
    DiarizationEngine, SpeakerSegment, SpeakerUtterance, SpeechDevice, SpeechEngine,
    SpeechModelParams, SpeechParams, SpeechResult,
};
pub use callback::{StreamControl, StreamEvent, StreamOutcome};
pub use engine::{
    compose_video_mux_argv, Completion, EmbeddingEngine, EmbeddingResult, Engine, FinishReason,
    SpeculativeAcceptance, TokenCompletion, Transcription, TranscriptionEngine, VideoEngine,
    VideoResult,
};
pub use error::Error;
#[cfg(feature = "hf")]
pub use error::HuggingFaceError;
#[cfg(feature = "hf")]
pub use hf::HuggingFaceModel;
pub use params::{
    Device, ModelParams, SamplingParams, SchedulerPolicy, StructuredOutput, Toggle,
    TranscriptionInput, TranscriptionParams, VideoDevice, VideoModelParams, VideoMuxParams,
    VideoParams, VideoPartition,
};
pub use request::{Request, RequestOutcome};

/// Returns the compile-time C ABI expected by this crate.
#[must_use]
#[allow(
    clippy::cast_possible_wrap,
    reason = "the generated C ABI constant is 30"
)]
pub const fn expected_abi_version() -> i32 {
    vllm_cpp_sys::VLLM_ABI_VERSION as i32
}

/// Returns the C ABI reported by the linked vllm.cpp library.
///
/// Engine loading compares this value for exact equality before passing any
/// versioned native struct.
#[must_use]
pub fn abi_version() -> i32 {
    // SAFETY: this base ABI function takes no pointers and returns a plain i32.
    unsafe { vllm_cpp_sys::vllm_abi_version() }
}

/// Copies the version string reported by the linked vllm.cpp library.
///
/// This diagnostic does not replace [`abi_version`]: callers must still use the
/// numeric ABI for compatibility decisions.
///
/// # Errors
/// Returns an error if the library version cannot be read as UTF-8.
pub fn version() -> Result<String, Error> {
    // SAFETY: the base ABI returns a borrowed, process-lifetime C string.
    let pointer = unsafe { vllm_cpp_sys::vllm_version() };
    // SAFETY: the native contract returns a live NUL-terminated string.
    unsafe { std::ffi::CStr::from_ptr(pointer) }
        .to_str()
        .map(str::to_owned)
        .map_err(|_| Error::InvalidUtf8 {
            field: "native version",
        })
}
