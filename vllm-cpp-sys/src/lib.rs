//! Raw FFI declarations for the stable vllm.cpp C API.
//!
//! The checked-in bindings are generated from `vllm.cpp/include/vllm.h` and
//! expose that header's 59-symbol C boundary, versioned structs, constants, and
//! callback signatures. They target ABI 30 from pinned vllm.cpp commit
//! `362df8624f63f07a78c48b93efdb6a4a723a9b54`. This exported ABI is narrower than
//! the broader native C++ implementation and does not expose undocumented
//! vllm.cpp internals.
//!
//! # Safety
//!
//! The declarations are intentionally raw. Callers must uphold every pointer,
//! lifetime, aliasing, thread, callback, and NUL-termination contract from the C
//! header. They must check returned status values, copy thread-local error text
//! before another API call on that thread, and release engines, requests,
//! completions, and allocated strings with their matching `vllm_*_free`
//! functions. In particular, the native API prohibits waiting for or freeing a
//! request from that request's callback thread. Prefer the safe `vllm-cpp` crate
//! unless direct ABI access is required.
//!
//! Raw callers must serialize [`vllm_engine_load`] calls across threads.
//! Concurrent loads can crash in native vllm.cpp v0.0.2 with a double free in
//! `init_none_hash`. The safe crate serializes its own loads; raw calls do not
//! acquire that lock.
//!
//! # Build and link modes
//!
//! The default `bundled` feature compiles and statically links the packaged
//! pinned source. `system` links a caller-provided compatible installation, and
//! `dynamic-link` selects the platform `libvllm` shared library in either source
//! mode. Dynamic consumers must deploy that library and its dependencies through
//! the platform loader. CUDA, external CUTLASS, Triton AOT, Vulkan, Metal, and
//! external MLX features are experimental bundled build configuration and require
//! their documented targets and native inputs.
//!
//! With bundled `mlx`, Cargo stages `libmlx.dylib`, its dependencies, and
//! `mlx.metallib` together for tests and examples. A shipped application must
//! package them together and give the final executable an rpath to that
//! directory. In `system` mode, follow the external install's runtime setup.
//!
//! Native Linux `x86_64` CPU is the supported runtime tier. Building the bundled
//! source requires `CMake` 3.24 or newer, a build tool, C11 and C++20 compilers,
//! and a linker/C++ standard library. Documentation builds skip native
//! compilation; that does not validate a runtime library or accelerator.

#[allow(non_camel_case_types, non_upper_case_globals)]
#[allow(
    missing_docs,
    missing_debug_implementations,
    clippy::pedantic,
    reason = "bindgen emits raw C declarations"
)]
mod bindings;
pub use bindings::*;

/// Bindings-owned output from [`vllm_cpp_bindings_gguf_text_metadata`].
#[cfg(feature = "bundled")]
#[repr(C)]
#[derive(Debug, Default)]
pub struct GgufTextMetadataRaw {
    /// Owned architecture bytes, or null if absent.
    pub architecture: *mut std::ffi::c_char,
    /// Architecture length in bytes, excluding the terminator.
    pub architecture_len: usize,
    /// Owned chat template bytes, or null if absent.
    pub chat: *mut std::ffi::c_char,
    /// Chat template length in bytes, excluding the terminator.
    pub chat_len: usize,
    /// Trained context length, or zero when absent.
    pub context_length: u64,
    /// Number of layers, or zero when absent.
    pub layer_count: u64,
    /// Number of KV heads, or zero when absent.
    pub kv_head_count: u64,
    /// Attention key width, or zero when absent.
    pub head_width: u64,
    /// Embedding width, or zero when absent.
    pub embedding_width: u64,
    /// Number of attention heads, or zero when absent.
    pub attention_head_count: u64,
    /// Sum of the stored tensor payload sizes.
    pub tensor_bytes: u64,
}

/// Bindings-owned metadata and weight budget from one GGUF read.
#[cfg(feature = "bundled")]
#[repr(C)]
#[derive(Debug, Default)]
pub struct GgufTextEstimateRaw {
    /// Original text metadata, with the same string ownership rules.
    pub metadata: GgufTextMetadataRaw,
    /// Static native registry name, or null if the architecture is unknown.
    pub registered_architecture: *const std::ffi::c_char,
    /// Whether this architecture has an ordinary key/value attention cache.
    pub ordinary_kv: bool,
    /// Resident weight estimates for CPU, CUDA, `ROCm`, Metal, and Vulkan, in order.
    /// Zero means no estimate.
    pub resident_bytes: [u64; 5],
    /// Devices on which a separate Qwen3 output head uses `[N, K]` layout.
    pub qwen3_nk_head_devices: u8,
    /// Bitset of GGML type IDs below 64, excluding a gather-only token table.
    pub cuda_check_types: u64,
}

#[cfg(feature = "bundled")]
extern "C" {
    /// Bindings-only initializer for the bundled native library.
    ///
    /// Pass zero to inherit the active CPU thread setting, or `1..=512` to
    /// set an explicit count. Returns 0 on success, the active count on conflict,
    /// -1 if a cached setting was already read, -2 for an invalid count, and
    /// -3 if allocation failed.
    ///
    /// # Safety
    /// Link to the bundled library built by this crate, not a system libvllm.
    pub fn vllm_cpp_bindings_init_settings(threads: u32) -> i32;

    /// Runs the bundled tool parser detector on `len` template bytes.
    ///
    /// Returns null on failure. Free a successful result with [`vllm_string_free`].
    ///
    /// # Safety
    /// `data` must point to `len` readable bytes for the duration of the call
    /// and must be non-null even when `len` is zero. Link to the matching bundled library.
    pub fn vllm_cpp_bindings_detect_tool_parser(
        data: *const std::ffi::c_char,
        len: usize,
    ) -> *mut std::ffi::c_char;

    /// Reads the text metadata from a GGUF file without loading a model.
    /// Free both non-null output strings with [`vllm_string_free`] on success.
    /// The output is not written on failure.
    ///
    /// # Safety
    /// Pass a valid C path, a valid writable output pointer, and link to the bundled library.
    pub fn vllm_cpp_bindings_gguf_text_metadata(
        path: *const std::ffi::c_char,
        out: *mut GgufTextMetadataRaw,
    ) -> bool;

    /// Reads the text metadata and estimates resident weight bytes in one pass.
    /// Free both non-null metadata strings with [`vllm_string_free`] on success.
    /// The output is not written on failure.
    ///
    /// # Safety
    /// Pass a valid C path, a valid writable output pointer, and link to the bundled library.
    pub fn vllm_cpp_bindings_gguf_text_estimate(
        path: *const std::ffi::c_char,
        out: *mut GgufTextEstimateRaw,
    ) -> bool;

    /// Returns the static native device name or null on error. Auto can probe a queue.
    ///
    /// # Safety
    /// `arch` must be non-null and valid for `len` readable bytes; `requested`
    /// must be the ABI device selector (0, 1, or 2). Link to the bundled library.
    pub fn vllm_cpp_bindings_resolve_model_device(
        arch: *const std::ffi::c_char,
        len: usize,
        requested: i32,
    ) -> *const std::ffi::c_char;

    /// Queries memory on ordinal zero of the named bundled backend.
    /// Returns 1 on success, 0 when unavailable, -1 on probe failure, or -2 for
    /// an unknown device name. The outputs are written only on success.
    ///
    /// # Safety
    /// `name` must be a live C string, both outputs must be writable and not
    /// overlap, and the linked library must be the matching bundled build.
    pub fn vllm_cpp_bindings_device_memory_info(
        name: *const std::ffi::c_char,
        free_bytes: *mut u64,
        integrated: *mut bool,
    ) -> i32;
}
