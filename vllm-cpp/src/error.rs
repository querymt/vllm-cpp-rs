use std::ffi::CStr;
use std::fmt;

use vllm_cpp_sys as ffi;

/// An error returned while resolving a model from the Hugging Face Hub.
///
/// External transport errors are converted to contextual strings so this type
/// remains stable, cloneable, and comparable.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
#[cfg(feature = "hf")]
pub enum HuggingFaceError {
    /// A repository, revision, or filename is invalid.
    InvalidInput {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// The requested revision is not present in the selected local cache.
    CacheMiss {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// A repository snapshot lacks required runtime files or metadata.
    Incomplete {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// A Hugging Face API or download operation failed.
    Hub {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// A local cache operation failed.
    Io {
        /// Diagnostic from the failing operation.
        message: String,
    },
}

#[cfg(feature = "hf")]
impl fmt::Display for HuggingFaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { message } => write!(f, "invalid Hugging Face model: {message}"),
            Self::CacheMiss { message } => write!(f, "Hugging Face cache miss: {message}"),
            Self::Incomplete { message } => {
                write!(f, "incomplete Hugging Face snapshot: {message}")
            }
            Self::Hub { message } => write!(f, "Hugging Face Hub failure: {message}"),
            Self::Io { message } => write!(f, "Hugging Face cache I/O failure: {message}"),
        }
    }
}

#[cfg(feature = "hf")]
impl std::error::Error for HuggingFaceError {}

/// An error returned by the safe vllm.cpp wrapper.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The loaded native library does not match the generated C ABI.
    AbiMismatch {
        /// ABI version required by the bindings.
        expected: i32,
        /// ABI version reported by the library.
        actual: i32,
    },
    /// Native code rejected caller input.
    InvalidArgument {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// The model, tokenizer, configuration, or weights could not be loaded.
    ModelLoad {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// Native generation failed at runtime.
    Runtime {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// Native code reported an unclassified failure.
    NativeUnknown {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// Native code returned a status unknown to these bindings.
    UnknownStatus {
        /// Unrecognized native status code.
        status: u32,
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// A value cannot cross the C boundary because it contains a NUL byte.
    InteriorNul {
        /// Name of the affected value.
        field: &'static str,
    },
    /// A platform path cannot be represented by the native UTF-8 API.
    PathEncoding,
    /// Native code returned bytes that are not valid UTF-8.
    InvalidUtf8 {
        /// Name of the affected value.
        field: &'static str,
    },
    /// Native code returned malformed count, pointer, shape, or overflow metadata.
    InvalidNativeOutput {
        /// Name of the affected value.
        field: &'static str,
        /// Diagnostic from the failing operation.
        message: &'static str,
    },
    /// An asynchronous output callback panicked.
    CallbackPanicked,
    /// A custom logits processor panicked.
    LogitsProcessorPanicked,
    /// Blocking from a request's own callback or its engine's logits processor.
    RequestCallbackThread {
        /// Blocking operation that was rejected.
        operation: &'static str,
    },
    /// A Rust-side parameter cannot be represented by the native API.
    InvalidConfiguration {
        /// Diagnostic from the failing operation.
        message: String,
    },
    /// Resolving a Hugging Face model failed.
    #[cfg(feature = "hf")]
    HuggingFace(HuggingFaceError),
    /// JSON serialization or parsing failed.
    #[cfg(feature = "serde")]
    Json {
        /// JSON operation that failed.
        context: &'static str,
        /// Diagnostic from the failing operation.
        message: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbiMismatch { expected, actual } => {
                write!(
                    f,
                    "vllm.cpp ABI mismatch: expected {expected}, found {actual}"
                )
            }
            Self::InvalidArgument { message } => write!(f, "invalid argument: {message}"),
            Self::ModelLoad { message } => write!(f, "model load failed: {message}"),
            Self::Runtime { message } => write!(f, "vllm.cpp runtime failure: {message}"),
            Self::NativeUnknown { message } => write!(f, "unknown native failure: {message}"),
            Self::UnknownStatus { status, message } => {
                write!(f, "unknown native status {status}: {message}")
            }
            Self::InteriorNul { field } => write!(f, "{field} contains an interior NUL byte"),
            Self::PathEncoding => write!(f, "path cannot be represented by the native API"),
            Self::InvalidUtf8 { field } => write!(f, "native {field} is not valid UTF-8"),
            Self::InvalidNativeOutput { field, message } => {
                write!(f, "invalid native output for {field}: {message}")
            }
            Self::CallbackPanicked => write!(f, "asynchronous request callback panicked"),
            Self::LogitsProcessorPanicked => write!(f, "custom logits processor panicked"),
            Self::RequestCallbackThread { operation } => {
                write!(f, "cannot block in {operation} from this callback thread")
            }
            Self::InvalidConfiguration { message } => {
                write!(f, "invalid configuration: {message}")
            }
            #[cfg(feature = "hf")]
            Self::HuggingFace(error) => error.fmt(f),
            #[cfg(feature = "serde")]
            Self::Json { context, message } => write!(f, "{context}: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        #[cfg(feature = "hf")]
        if let Self::HuggingFace(error) = self {
            return Some(error);
        }
        None
    }
}

#[cfg(feature = "hf")]
impl From<HuggingFaceError> for Error {
    fn from(error: HuggingFaceError) -> Self {
        Self::HuggingFace(error)
    }
}

pub(crate) fn status_result(status: ffi::vllm_status) -> Result<(), Error> {
    if status == ffi::vllm_status_VLLM_OK {
        return Ok(());
    }

    // SAFETY: the diagnostic is a thread-local C string valid until the next API
    // call on this thread, so copy it before doing any other FFI work.
    let message = unsafe { CStr::from_ptr(ffi::vllm_last_error()) }
        .to_string_lossy()
        .into_owned();
    let error = match status {
        ffi::vllm_status_VLLM_ERR_INVALID_ARGUMENT => Error::InvalidArgument { message },
        ffi::vllm_status_VLLM_ERR_MODEL_LOAD => Error::ModelLoad { message },
        ffi::vllm_status_VLLM_ERR_RUNTIME => Error::Runtime { message },
        ffi::vllm_status_VLLM_ERR_UNKNOWN => Error::NativeUnknown { message },
        status => Error::UnknownStatus { status, message },
    };
    Err(error)
}

pub(crate) fn invalid_configuration(message: impl Into<String>) -> Error {
    Error::InvalidConfiguration {
        message: message.into(),
    }
}
