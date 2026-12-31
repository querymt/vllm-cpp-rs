use std::ffi::CStr;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::Path;
use std::ptr::NonNull;

use vllm_cpp_sys as ffi;

use crate::{engine::NativeStringGuard, params::path_to_cstring, Device, Error};

/// Why the bundled native settings could not be initialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NativeSettingsError {
    /// A successful call already set a different explicit CPU thread count.
    Conflict {
        /// The explicit count already in effect.
        active: NonZeroU32,
    },
    /// Chat or a CPU pool already read a setting that this call would override.
    AlreadyRead,
    /// The CPU thread count exceeds the supported maximum of 512.
    InvalidThreadCount,
    /// The native library could not store the settings.
    StorageFailed,
}

impl fmt::Display for NativeSettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Conflict { active } => {
                return write!(f, "native CPU thread count is already set to {active}");
            }
            Self::AlreadyRead => {
                "native code already read a cached setting this call would override"
            }
            Self::InvalidThreadCount => "native CPU thread count must be between 1 and 512",
            Self::StorageFailed => "native settings could not be stored",
        })
    }
}

impl std::error::Error for NativeSettingsError {}

/// Configures defaults for the bundled native library without changing the environment.
///
/// A nonempty `VT_SERVER_MAX_NEW_TOKENS` or `VT_SERVER_SSE_PING_S` takes precedence;
/// otherwise chat has no operator output cap and SSE sends one-second keepalives.
/// Model context and request-level sampling limits still apply. Callers who never
/// initialize retain the native behavior.
///
/// An explicit CPU thread count overrides `VLLM_CPP_CPU_THREADS` (the pools may
/// clamp it further). `None` inherits an existing explicit count or leaves the
/// count to the environment and native defaults. You can set the first explicit
/// count on a later call, provided no CPU pool has read its setting.
///
/// Call before using any engine. Settings are shared by all engines in the same
/// linked copy of the library. Repeating an explicit count is harmless. An SSE
/// wait already in progress keeps its original timeout.
///
/// # Errors
///
/// Returns an error without changing settings if a different explicit count is
/// already active, if chat cached its pre-initialization cap without a nonempty
/// environment value, if a CPU pool already read its setting before an explicit
/// count was supplied, if the count exceeds 512, or if native allocation failed.
pub fn init_native_settings(cpu_threads: Option<NonZeroU32>) -> Result<(), NativeSettingsError> {
    // SAFETY: the bundled feature links the matching native initializer. It only
    // takes an integer and synchronizes its state with other calls and readers.
    match unsafe { ffi::vllm_cpp_bindings_init_settings(cpu_threads.map_or(0, NonZeroU32::get)) } {
        0 => Ok(()),
        -1 => Err(NativeSettingsError::AlreadyRead),
        -2 => Err(NativeSettingsError::InvalidThreadCount),
        status => Err(u32::try_from(status)
            .ok()
            .and_then(NonZeroU32::new)
            .map_or(NativeSettingsError::StorageFailed, |active| {
                NativeSettingsError::Conflict { active }
            })),
    }
}

/// Returns the name selected by the bundled library's tool parser detector.
///
/// This does not load a model or require [`init_native_settings`]. The template
/// is passed verbatim, including interior NUL characters.
///
/// # Errors
///
/// Returns an error if native detection or allocation fails, or the returned
/// parser name is not valid UTF-8.
pub fn detect_tool_parser(template: &str) -> Result<String, Error> {
    // SAFETY: the template bytes are valid for the duration of the call. A
    // non-null return is an owned NUL-terminated string freed by the guard.
    let name = unsafe {
        ffi::vllm_cpp_bindings_detect_tool_parser(template.as_ptr().cast(), template.len())
    };
    let name = NonNull::new(name).ok_or_else(|| Error::NativeUnknown {
        message: "native tool parser detection failed".into(),
    })?;
    NativeStringGuard(name).copy_to_string("tool parser name")
}

/// Text metadata read directly from a GGUF file by the bundled library.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GgufTextMetadata {
    /// GGUF architecture prefix from `general.architecture`.
    pub architecture: Option<String>,
    /// Trained context length from `<arch>.context_length`.
    pub context_length: Option<NonZeroU64>,
    /// Raw, unrendered value of `tokenizer.chat_template`.
    pub chat_template: Option<String>,
    /// Number of layers from `<arch>.block_count`.
    pub layer_count: Option<NonZeroU64>,
    /// Number of key/value heads from `<arch>.attention.head_count_kv`.
    pub kv_head_count: Option<NonZeroU64>,
    /// Attention key width from `<arch>.attention.key_length`.
    pub head_width: Option<NonZeroU64>,
    /// Embedding width from `<arch>.embedding_length`.
    pub embedding_width: Option<NonZeroU64>,
    /// Number of attention heads from `<arch>.attention.head_count`.
    pub attention_head_count: Option<NonZeroU64>,
    /// Sum of on-disk tensor payloads, excluding metadata and alignment padding.
    /// The native reader provides this even for an empty tensor table (`Some(0)`).
    pub tensor_bytes: Option<u64>,
    /// Model architecture name used by the native registry, if recognized.
    pub registered_architecture: Option<String>,
    /// Whether this architecture has an ordinary key/value attention cache.
    /// Unknown architectures return `None`.
    pub ordinary_kv_cache: Option<bool>,
    resident_bytes: [u64; 5],
    qwen3_nk_head_devices: u8,
    cuda_check_types: u64,
}

impl GgufTextMetadata {
    /// Returns a GGUF type lacking a CUDA quantized matmul kernel, if present.
    /// Only `cuda` is checked. An untied token table is ignored; the check can
    /// flag a file whose loader would expand the tensor before inference.
    #[must_use]
    pub fn unsupported_quantization(&self, device: &str) -> Option<&'static str> {
        const MISSING: [(u32, &str); 3] = [(21, "IQ3_S"), (29, "IQ1_M"), (39, "MXFP4")];
        MISSING.into_iter().find_map(|(id, name)| {
            (device == "cuda" && self.cuda_check_types & (1 << id) != 0).then_some(name)
        })
    }

    /// Whether a separate Qwen3 output head keeps its `[N, K]` layout on this
    /// device under the native load policy, rather than being transposed.
    #[must_use]
    pub fn qwen3_has_nk_output_head(&self, device: &str) -> bool {
        gguf_device_index(device)
            .is_some_and(|index| self.qwen3_nk_head_devices & (1 << index) != 0)
    }

    /// Estimates resident checkpoint weight bytes for a named device without loading weights.
    ///
    /// Accepts `cpu`, `cuda`, `rocm`, `metal`, and `vulkan`, including backends
    /// not present in the current build. Returns `None` for an unsupported
    /// device, architecture, tensor encoding, or layout. Uses the keep-quant
    /// environment settings at metadata read time. This is a weight budget,
    /// not peak load memory, backend repacking, or cache allocation.
    #[must_use]
    pub fn resident_weight_bytes(&self, device: &str) -> Option<u64> {
        let index = gguf_device_index(device)?;
        NonZeroU64::new(self.resident_bytes[index]).map(NonZeroU64::get)
    }
}

fn gguf_device_index(device: &str) -> Option<usize> {
    ["cpu", "cuda", "rocm", "metal", "vulkan"]
        .iter()
        .position(|name| *name == device)
}

/// Reads text metadata with the bundled GGUF reader, without loading weights.
///
/// Missing keys and non-scalar numeric values (including per-layer arrays)
/// are `None`; no head width or count is inferred. The template is returned
/// verbatim as UTF-8, including interior NULs. Split files follow the native
/// reader's shard rules.
///
/// # Errors
/// Returns an error if the reader cannot open or parse the file, the tensor
/// size sum overflows, or the architecture or template is malformed.
pub fn read_gguf_text_metadata(path: &Path) -> Result<GgufTextMetadata, Error> {
    let path = path_to_cstring(path, "GGUF path")?;
    let mut estimate = ffi::GgufTextEstimateRaw::default();
    // SAFETY: path is a C string and the output is valid and writable.
    if !unsafe { ffi::vllm_cpp_bindings_gguf_text_estimate(path.as_ptr(), &raw mut estimate) } {
        return Err(Error::NativeUnknown {
            message: "could not read native GGUF text metadata".into(),
        });
    }
    let raw = estimate.metadata;
    // Take ownership of both strings before either UTF-8 check can fail.
    let architecture = NonNull::new(raw.architecture).map(NativeStringGuard);
    let chat = NonNull::new(raw.chat).map(NativeStringGuard);
    // SAFETY: the successful native call returned the allocation lengths of
    // both strings, excluding their trailing NUL.
    let (architecture, chat_template) = unsafe {
        (
            copy_gguf_string(
                architecture.as_ref(),
                raw.architecture_len,
                "GGUF architecture",
            )?,
            copy_gguf_string(chat.as_ref(), raw.chat_len, "GGUF chat template")?,
        )
    };
    let registered_architecture = if estimate.registered_architecture.is_null() {
        None
    } else {
        // SAFETY: a non-null registry name points to a static C string.
        let name = unsafe { CStr::from_ptr(estimate.registered_architecture) };
        Some(
            name.to_str()
                .map_err(|_| Error::InvalidUtf8 {
                    field: "GGUF registry name",
                })?
                .to_owned(),
        )
    };
    let ordinary_kv_cache = registered_architecture
        .as_ref()
        .map(|_| estimate.ordinary_kv);
    Ok(GgufTextMetadata {
        architecture,
        context_length: NonZeroU64::new(raw.context_length),
        chat_template,
        layer_count: NonZeroU64::new(raw.layer_count),
        kv_head_count: NonZeroU64::new(raw.kv_head_count),
        head_width: NonZeroU64::new(raw.head_width),
        embedding_width: NonZeroU64::new(raw.embedding_width),
        attention_head_count: NonZeroU64::new(raw.attention_head_count),
        tensor_bytes: Some(raw.tensor_bytes),
        registered_architecture,
        ordinary_kv_cache,
        resident_bytes: estimate.resident_bytes,
        qwen3_nk_head_devices: estimate.qwen3_nk_head_devices,
        cuda_check_types: estimate.cuda_check_types,
    })
}

// SAFETY: a present guard must own at least `len` readable bytes.
unsafe fn copy_gguf_string(
    guard: Option<&NativeStringGuard>,
    len: usize,
    field: &'static str,
) -> Result<Option<String>, Error> {
    guard
        .map(|guard| {
            // SAFETY: the caller provided the native length; the guard keeps it live.
            let bytes = unsafe { std::slice::from_raw_parts(guard.0.as_ptr().cast(), len) };
            std::str::from_utf8(bytes)
                .map(str::to_owned)
                .map_err(|_| Error::InvalidUtf8 { field })
        })
        .transpose()
}

/// Reports the bundled library's resolved device name for a registered model architecture.
///
/// No model is loaded. On [`Device::Auto`], native code may create, synchronize,
/// and destroy a temporary accelerator queue to check that the device is usable.
/// Supply the architecture name used by the model registry, not a GGUF key prefix.
///
/// # Errors
/// Returns an error if native resolution fails, for example when explicitly
/// requesting CUDA in a CPU-only build.
pub fn resolve_model_device(architecture: &str, requested: Device) -> Result<String, Error> {
    // SAFETY: architecture bytes are valid for the duration of the call and
    // Device maps to the native selector. A non-null name has static storage.
    let name = unsafe {
        ffi::vllm_cpp_bindings_resolve_model_device(
            architecture.as_ptr().cast(),
            architecture.len(),
            requested.as_native(),
        )
    };
    if name.is_null() {
        return Err(Error::NativeUnknown {
            message: "native model device resolution failed".into(),
        });
    }
    // SAFETY: a non-null device name is a static C string.
    unsafe { CStr::from_ptr(name) }
        .to_str()
        .map(str::to_owned)
        .map_err(|_| Error::InvalidUtf8 {
            field: "device name",
        })
}

/// Live memory availability reported by a CUDA or `ROCm` device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceMemoryInfo {
    /// Free bytes reported by the selected backend, not total capacity.
    pub free_bytes: u64,
    /// Whether the native hardware probe reports an integrated GPU.
    /// The native `ROCm` probe also reports `false` if its attribute probe fails.
    pub integrated: bool,
}

/// Queries free memory for the exact backend named by [`resolve_model_device`].
///
/// Uses ordinal zero, like the text model resolver. Returns `None` when the
/// backend is absent or does not provide this probe (including CPU, Metal,
/// and Vulkan). Never falls back to another device. CUDA and `ROCm` may select
/// the device on the calling thread as part of the probe.
///
/// # Errors
/// Returns an error for an invalid device name or a failed memory probe.
pub fn device_memory_info(device: &str) -> Result<Option<DeviceMemoryInfo>, Error> {
    let device = crate::params::to_cstring(device, "device name")?;
    let (mut free_bytes, mut integrated) = (0, false);
    // SAFETY: the name is a live C string and the outputs are disjoint and writable.
    match unsafe {
        ffi::vllm_cpp_bindings_device_memory_info(
            device.as_ptr(),
            &raw mut free_bytes,
            &raw mut integrated,
        )
    } {
        1 => Ok(Some(DeviceMemoryInfo {
            free_bytes,
            integrated,
        })),
        0 => Ok(None),
        -2 => Err(Error::InvalidArgument {
            message: format!("unknown native device {device:?}"),
        }),
        _ => Err(Error::NativeUnknown {
            message: "native device memory probe failed".into(),
        }),
    }
}
