# vllm-cpp-sys

Raw Rust FFI bindings to [vllm.cpp](https://github.com/localai-org/vllm.cpp) at
commit `d2fae6120a75e23261547eb1fb593f5bc5f1b46d`: C ABI 30, 59 functions. Use [`vllm-cpp`](https://docs.rs/vllm-cpp)
for a safe API. Bindings are checked in; only maintainers regenerating them
(`just bindings`) need bindgen.

Once the release candidate is available on crates.io, add it with:

```sh
cargo add 'vllm-cpp-sys@=0.0.3-pre.2'
```

## Backends

Bundled builds need CMake 3.24 or newer and a C++20 toolchain. Initialize the submodule
(`git submodule update --init --recursive`) when building from Git; crates.io
packages include the native sources. The pre-generated kernels ship in
`vllm-cpp-triton-aot`, a build dependency enabled only by `triton-aot`.

| Feature | Backend | Requirements |
| --- | --- | --- |
| none beyond `bundled` (default) | CPU | Linux x86_64/aarch64 or macOS arm64 |
| `cuda` | CUDA | Linux, CUDA toolkit, and `VLLM_CPP_CUDA_ARCHITECTURES` (e.g. `86` for an RTX 3090) |
| `cuda-cutlass` | CUDA with CUTLASS | Enables `cuda`; set `VLLM_CPP_CUTLASS_DIR` to a CUTLASS >=4.5.0 checkout |
| `triton-aot` | CUDA with vendored Triton kernels | Enables `cuda`; no Python or Triton needed to build |
| `vulkan` | Vulkan | Linux; headers and SPIR-V are included; a Vulkan loader and driver are needed at runtime |
| `metal` | Metal | macOS arm64 and the Xcode Command Line Tools |
| `mlx` | Metal with MLX | Enables `metal`; tested SDK is `mlx-metal` 0.31.2. See [runtime setup](#mlx-runtime). |
| `rocm` | HIP (experimental) | Linux, local ROCm SDK and explicit GPU target. See [ROCm/HIP](#bundled-rocmhip). |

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

On NixOS, a vendor SDK's unwrapped `clang++` cannot find the host C++ standard
library or glibc by itself. Pass the host toolchain paths in the build
environment; no system-wide changes are needed. Read the paths from the host
`c++`, for example with `c++ -xc++ -E -v /dev/null` and
`c++ -print-file-name=crt1.o`:

- `HIPFLAGS`: add `-idirafter` for the libstdc++ include directory, its target
  and `backward` subdirectories, and the glibc headers. Add `-B` and `-L` for the
  glibc and GCC library directories. Do not put `-Wl,...` flags here: native HIP
  sources build with `-Werror`, which rejects unused linker flags.
- `LDFLAGS`: the same `-B` and `-L` flags, plus `-Wl,-dynamic-linker=` with the
  host glibc loader and an rpath to the libstdc++ directory. CMake's HIP
  compiler check needs these to link. If that check cannot identify the
  compiler, HIP sources are built without C++20 and fail to compile.
- At run time, put the SDK `lib` directory and the libstdc++ directory on
  `LD_LIBRARY_PATH`.

**Tested SDKs.** These are tested prerequisites, not pins. The crates neither
select nor download an SDK. Both SDKs were tested on a Radeon 840M (`gfx1152`):

- **ROCm 7.2.3 from Nixpkgs:** build, link and launch only. Release C and Rust
  consumers built, linked and launched in both bundled link modes. Qwen3-0.6B
  inference then aborted before emitting tokens in both APIs, because that
  rocBLAS package has no `gfx1152` Tensile data. This is a native runtime
  failure, not a Rust divergence. The later Nixpkgs rocBLAS 7.2.4 package
  listing also has no `gfx1152` Tensile data; it was not run.
- **AMD TheRock 7.14.1 `gfx1152` Linux tarball from AMD's tarball index:** its
  manifest reports package version `7.14.1rc0`. AMD publishes no checksum or
  signature for these tarballs; integrity rests on the HTTPS download from AMD.
  The compiler, runtime and math libraries all came from that tarball. Release C
  and Rust Qwen3-0.6B runs used `Device::Auto`, greedy decoding, four tokens
  from prompt token 9707, and three calls on one engine. Both returned `[21806, 0, 358, 2776]` on every call in
  both bundled link modes, matching a forced-CPU run.
  - A `rocprofv3 --kernel-trace` run showed identical GPU kernel names and call
    counts on the `gfx1152` agent for C and Rust in both modes, including rocBLAS
    Tensile GEMM kernels.
  - Every native operation selection reported the ROCm device, not CPU.
  - The traced Tensile GEMM came from rocBLAS's `gfx1152` "fallback" Tensile
    library, which holds generic, untuned GPU solutions. It ran on the GPU and is
    unrelated to CPU fallback.
  - Performance was not evaluated, including that of the fallback Tensile
    kernels. Other models, longer or concurrent generation, and other GPUs are
    untested.

Use `Device::Auto` (C `device = 0`) for native accelerator selection. It does
not require ROCm and may choose CPU. `VT_OP_PROVIDER_STATS=1` reports native
operation selection; a successful model load is not dispatch proof. The SDK's
`rocprofv3 --kernel-trace` lists actual GPU kernel dispatches. Run this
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
`mlx-metal` 0.31.2 pip wheel. The SDK needs headers in `MLX_ROOT/include`, with
`libmlx.dylib` and its non-system dependencies (such as `libjaccl.dylib`) together
in `MLX_ROOT/lib`. The build stages those dylibs and `mlx.metallib` (from `lib`
or the SDK root) under Cargo's output directory for `cargo test` and `cargo run`.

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

ABI 30 rejects prompts that fill or exceed the effective `max_model_len`;
v0.0.2 could overflow on overlong prompts. Native async scheduling passes
empty token history to logits processors.

On ABI 30, release builds with `cuda`, `triton-aot`, and `cuda-cutlass` ran
Qwen3-0.6B on SM 86 with CUDA 12.9.86 and CUTLASS 4.6.1 (for `cuda-cutlass`).
Serial, repeated, and batched output matched Rust within each build. One
CUTLASS prompt differed in later tokens between serial and batched execution.
Separate native BF16 cuBLASLt matrix tests exceeded their tolerance against
CPU (`atol=0.004`, `rtol=0.008` for BF16 output). Qwen3 did not use Triton GDN
kernels; an upstream native test verified that path separately.

On ABI 30, profiling confirmed Metal dispatch for Qwen3-0.6B on an M2 Pro
(Xcode 26.6, macOS SDK 26.5). Direct C and Rust agreed on all four serial outputs
and all four repeat outputs. Concurrent output stayed coherent but sometimes
varied. The C API cannot require Metal; `Auto` may fall back to CPU.

With MLX 0.31.2, both bundled modes passed offline tests and launched a
standalone packaged consumer from outside the build tree without `DYLD`
overrides. The static probe counted 112 MLX accepts per request; the shared
build showed MLX provider selection and a matching change in Metal profiles
when MLX was disabled, without private counters. This was mixed MLX/Metal.

With MLX selected, Qwen3-0.6B returned corrupt output starting at the second
request in both C and Rust despite status 0. In each mode and API, all 16
requests from concurrent callers differed from their serial baselines. Four
threads shared one engine; this is not evidence of simultaneous GPU batches.
Disabling MLX was diagnostic only. Separately, an upstream-style build with
MLX 0.32.0 stopped on an unused lambda capture in `olala_ops.cpp:81`; all four
targeted Metal/MLX translation units compiled.

## License

The Rust bindings are MIT OR Apache-2.0. The bundled vllm.cpp source is
Apache-2.0; see [third-party notices](THIRD_PARTY.md) for vendored components.
