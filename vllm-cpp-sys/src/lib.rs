//! Raw FFI declarations for the stable vllm.cpp C API.
//!
//! The checked-in bindings are generated from `vllm.cpp/include/vllm.h` and
//! expose that header's 35-symbol C boundary, versioned structs, constants, and
//! callback signatures. They target ABI version 17 from pinned vllm.cpp commit
//! `7020de93652ca920424a10ac5255b34810dd2f24` (`v0.0.2`). This exported ABI is narrower than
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
//! functions. In particular, ABI version 17 prohibits waiting for or freeing a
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
