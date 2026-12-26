# vllm-cpp-sys

Raw Rust FFI bindings to [vllm.cpp](https://github.com/localai-org/vllm.cpp) at
commit `362df8624f63f07a78c48b93efdb6a4a723a9b54`: C ABI 30, 59 functions. Use [`vllm-cpp`](https://docs.rs/vllm-cpp)
for a safe API. Bindings are checked in; only maintainers regenerating them
(`just bindings`) need bindgen.

## Backends

Bundled builds need CMake 3.24 or newer and a C++20 toolchain. Initialize the submodule
(`git submodule update --init --recursive`) when building from Git; crates.io
packages include the native sources.

| Feature | Backend | Requirements |
| --- | --- | --- |
| none beyond `bundled` (default) | CPU | Linux x86_64/aarch64 or macOS arm64 |
| `cuda` | CUDA | Linux, CUDA toolkit, and `VLLM_CPP_CUDA_ARCHITECTURES` (e.g. `86` for an RTX 3090) |
| `cuda-cutlass` | CUDA with CUTLASS | Enables `cuda`; set `VLLM_CPP_CUTLASS_DIR` to a CUTLASS >=4.5.0 checkout |
| `triton-aot` | CUDA with vendored Triton kernels | Enables `cuda`; no Python or Triton needed to build |
| `vulkan` | Vulkan | Linux; headers and SPIR-V are included; a Vulkan loader and driver are needed at runtime |
| `metal` | Metal | macOS arm64 and the Xcode Command Line Tools |
| `mlx` | Metal with MLX | Enables `metal`; set `MLX_ROOT` to the SDK from the tested `mlx-metal` 0.31.2 pip wheel. Homebrew MLX 0.32 is incompatible with vllm.cpp v0.0.2. See [runtime setup](#mlx-runtime). |

Backend features configure only bundled builds. The bundled build does not
fetch CUTLASS or regenerate Triton kernels. It builds without the native HTTP
server, native Hub downloader, examples, or tests. The safe crate's separate
Hugging Face resolver is unaffected. `vllm_server_main` is a stub, as are the
speaker operations by default. Standalone transcription is not disabled.
For non-CUDA bundled builds with GCC on Linux,
`VLLM_CPP_SANITIZE` selects `address`, `undefined`, `address,undefined`, or `thread`.

### Bundled ROCm/HIP

Enable `rocm` in either crate on Linux. Set `ROCM_PATH` to an existing ROCm SDK
prefix and `HIPCXX` to its HIP-capable `clang++` executable, not `hipcc`. Set
`VLLM_CPP_HIP_ARCHITECTURES` to the GPU target reported by `rocminfo` (for
example, `gfx1152`, or a quoted semicolon-separated list). For example:

```sh
export ROCM_PATH=/path/to/rocm
export HIPCXX="$ROCM_PATH/llvm/bin/clang++"
export VLLM_CPP_HIP_ARCHITECTURES=gfx1152
cargo build --release -p vllm-cpp --features rocm
```

The SDK must provide the HIP headers, device libraries, `hip-lang` CMake
package, and shared `amdhip64` and hipBLAS libraries with development headers.
HipBLASLt is optional; when CMake finds both its headers and library it is
linked as well. If the math libraries are installed separately, expose their
prefixes through `CMAKE_PREFIX_PATH`. For split device-library installs, set
`HIPFLAGS` with `--rocm-path` and `--rocm-device-lib-path`. Some targets also
require rocWMMA headers. Use a fresh Cargo target directory when switching
SDKs or compilers. Add `dynamic-link` for a bundled shared library. Deployed
applications need the ROCm runtime and math libraries discoverable by the
system loader in either link mode.

**Build/link qualification only.** Release C and Rust consumers built, linked,
and launched with ROCm 7.2.3 in both bundled link modes. Qwen3-0.6B inference on
`gfx1152` aborted before emitting tokens in both APIs: the tested rocBLAS 7.2.3
package lacks matching Tensile data. This is a native runtime failure, not a
Rust divergence. Successful GPU kernel execution, repeated generation results,
and CPU fallback behavior remain unverified.

Use `Device::Auto` (C `device = 0`) for native accelerator selection. It does
not require ROCm and may choose CPU. `VT_OP_PROVIDER_STATS=1` reports native
operation selection; a successful model load is not dispatch proof. Run this
opt-in repeatability test only with a ROCm stack that supports your GPU and a
local Qwen3-0.6B safetensors snapshot:

```sh
VLLM_CPP_TEST_MODEL=/path/to/qwen3-snapshot VT_OP_PROVIDER_STATS=1 \
  cargo test --release -p vllm-cpp --features rocm --test models \
  qwen_rocm_auto_repeats_greedy_tokens -- --ignored --nocapture
```

With `system`, omit `rocm` and use an installation built with HIP instead.

### Optional speaker diarization

Enable `diarization` with `bundled` in either Rust crate. Set
`VLLM_CPP_PARAKEET_CPP_DIR` to a local [Parakeet checkout at
`394d270fabb1d6125f05c772aa3ca078a574b19d`](https://github.com/mudler/parakeet.cpp/tree/394d270fabb1d6125f05c772aa3ca078a574b19d)
with its `third_party/ggml` submodule initialized at
`e705c5fed490514458bdd2eaddc43bd098fcce9b`. Provision both before the build;
Cargo does not fetch them. This builds the Parakeet/ggml CPU archives without
optional OpenMP, Accelerate or BLAS dependencies, and links them into `libvllm`
in shared mode. Parakeet and ggml are not included in the Rust source package.

## Linking

| Features | Library |
| --- | --- |
| `bundled` (default) | Build and link `libvllm.a` and `libblake3_vendored.a` |
| `bundled,dynamic-link` | Build and link `libvllm.so` or `libvllm.dylib` |
| `system` | Link installed `libvllm.a` and a matching `libblake3_vendored.a` |
| `system,dynamic-link` | Link installed `libvllm.so` or `libvllm.dylib` |

For `system`, disable default features and set `VLLM_CPP_ROOT` to an installation
of the pinned commit containing its ABI 30 `include/vllm.h`. Rebuild both the
native installation and Rust application when migrating from 0.0.2; ABI 17 is
not a fallback. The build checks the header's ABI definition; the safe crate
also checks the loaded library's ABI before creating parameters or loading an
engine. An ABI number alone does not establish that the exact pin is installed.
The library is selected from `lib` or
`lib64` under that root, or from `VLLM_CPP_LIB_DIR` if set. For static linking,
provide the matching BLAKE3 archive in the selected library directory or set
`VLLM_CPP_BLAKE3_LIB_DIR` to its directory; upstream CMake does not install it.
For a system static archive with diarization, set `VLLM_CPP_PARAKEET_LIB_DIR`
to the directory containing the matching `libparakeet.a`, `libggml.a`,
`libggml-cpu.a` and `libggml-base.a`. For external builds using additional SDKs
or runtimes (for example OpenMP or CUDA), the application must also link those
dependencies. Do not select the bundled-only `diarization` feature for `system`.

For either dynamic mode, deploy `libvllm` under its install name (e.g.
`libvllm.so.0`) along with its dependencies. Use your application's rpath or
an appropriate loader path (`LD_LIBRARY_PATH` on Linux). `VLLM_CPP_LIB_DIR`
selects the link-time directory; it cannot select a library at runtime.

### MLX runtime

For bundled `mlx`, set `MLX_ROOT` to the `mlx` directory from the tested
`mlx-metal` 0.31.2 pip wheel. Homebrew's MLX 0.32 changed the buffer API and does
not work with vllm.cpp v0.0.2. The SDK needs headers in `MLX_ROOT/include`, with
`libmlx.dylib` and its non-system dependencies (such as `libjaccl.dylib`) together
in `MLX_ROOT/lib`. The build stages those dylibs and `mlx.metallib` (from `lib`
or the SDK root) under Cargo's output directory for `cargo test` and `cargo run`.
This works with both bundled link modes; no `DYLD_LIBRARY_PATH` is needed.

To ship an application, package `libmlx.dylib`, its dependencies, and
`mlx.metallib` together. Give the final executable an rpath to that directory,
for example `-Wl,-rpath,@executable_path/../lib` for adjacent `bin/` and `lib/`
directories. In bundled-dynamic mode, also ship `libvllm` under its install name.
With `system`, the external vllm.cpp installation and the application are
responsible for linking and locating the MLX runtime; the crate does not stage it.

## Known limitations

On ABI 30, an extracted package built with `vulkan,dynamic-link` ran
Qwen3-0.6B generation and synthetic Llama pooling on an RTX 3090. The backend
loaded `libvulkan.so.1` at runtime and dispatched shaders. Both results
matched the safe Rust wrappers on that build, not a general model guarantee.

Raw callers must serialize `vllm_engine_load` calls, including against any
loads through the safe crate. Concurrent native loads can crash with a double
free in `init_none_hash`; the safe crate's lock covers only its own calls.

Use in-range IDs from the loaded model's tokenizer with `vllm_complete_tokens`.
Do not rely on Vulkan to reject invalid IDs; its embedding gather can read out
of bounds. Forcing a token with `+inf` works only with greedy sampling; non-greedy
CPU and CUDA sampling produces `NaN` in native softmax and emits token ID 0.

Keep text and pre-tokenized prompts within the effective `max_model_len`, even
with the native default context. Overlong prompts can cause a heap buffer
overflow, fixed upstream after v0.0.2. Native async scheduling passes empty token
history to logits processors.

On ABI 30, release builds with `cuda`, `triton-aot`, and `cuda-cutlass` ran
Qwen3-0.6B on SM 86 with CUDA 12.9.86 and CUTLASS 4.6.1 (for `cuda-cutlass`).
Serial, repeated, and batched output matched Rust within each build. One
CUTLASS prompt differed in later tokens between serial and batched execution.
Separate native BF16 cuBLASLt matrix tests exceeded their tolerance against
CPU (`atol=0.004`, `rtol=0.008` for BF16 output). Qwen3 did not use Triton GDN
kernels; an upstream native test verified that path separately.

The Metal and MLX results below are also from v0.0.2.

Native Metal ran Qwen3-0.6B on an M2 Pro at about 92 tok/s versus 11 on two CPU
threads, including prefill, with identical measured text. Across both checks,
13 of 14 four-request Metal batches matched serial results; one differed in
later tokens but remained coherent. v0.0.2 supports only OPT and Qwen3 on Metal.
Auto silently falls back to CPU for other architectures, including Gemma 3.
The C API cannot require Metal.

Native MLX can return corrupted text with status 0 from the second request on
an engine and in concurrent batches. MLX is not ready for use.
`VT_OP_PROVIDER_DISABLE=mlx` avoids the corruption by using native Metal.
`VT_METAL_SYNC_DISPATCH=1` is a slow diagnostic that avoided the corruption
in these tests, not a fix.

## License

The Rust bindings are MIT OR Apache-2.0. The bundled vllm.cpp source is
Apache-2.0; see [third-party notices](THIRD_PARTY.md) for vendored components.
