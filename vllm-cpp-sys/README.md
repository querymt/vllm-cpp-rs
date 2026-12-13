# vllm-cpp-sys

Raw Rust FFI bindings to [vllm.cpp](https://github.com/mudler/vllm.cpp) v0.0.2
(`7020de9`): C ABI 17, 35 functions. Use [`vllm-cpp`](https://docs.rs/vllm-cpp)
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
| `mlx` | Metal with MLX | Enables `metal`; set `MLX_ROOT` to an MLX installation providing headers, the library, and `mlx.metallib` |

Backend features configure only bundled builds. The bundled build does not
fetch CUTLASS or regenerate Triton kernels. It builds without the native HTTP
server, examples, or tests. For non-CUDA bundled builds with GCC on Linux,
`VLLM_CPP_SANITIZE` selects `address`, `undefined`, `address,undefined`, or `thread`.

## Linking

| Features | Library |
| --- | --- |
| `bundled` (default) | Build and link `libvllm.a` and `libblake3_vendored.a` |
| `bundled,dynamic-link` | Build and link `libvllm.so` or `libvllm.dylib` |
| `system` | Link installed `libvllm.a` and a matching `libblake3_vendored.a` |
| `system,dynamic-link` | Link installed `libvllm.so` or `libvllm.dylib` |

For `system`, disable default features and set `VLLM_CPP_ROOT` to an ABI-17
installation containing `include/vllm.h`. The library is selected from `lib` or
`lib64` under that root, or from `VLLM_CPP_LIB_DIR` if set. For static linking,
provide the matching BLAKE3 archive in the selected library directory or set
`VLLM_CPP_BLAKE3_LIB_DIR` to its directory; upstream CMake does not install it.
If the system static archive was built with accelerators, the application must
also link their native dependencies.

For either dynamic mode, make the shared library and its dependencies visible
to the loader when running your application.

## Known limitations (0.0.2)

Raw callers must serialize `vllm_engine_load` calls, including against any
loads through the safe crate. Concurrent native loads can crash with a double
free in `init_none_hash`; the safe crate's lock covers only its own calls.

Use IDs from the loaded model's tokenizer with `vllm_complete_tokens`: CPU and
CUDA reject out-of-range IDs, but Vulkan's embedding gather can read out of
bounds. Forcing a token with `+inf` works only with greedy sampling; non-greedy
CPU and CUDA sampling produces `NaN` in native softmax and emits token ID 0.

Keep text and pre-tokenized prompts within the effective `max_model_len`, even
with the native default context. Overlong prompts can cause a heap buffer
overflow, fixed upstream after v0.0.2. Native async scheduling passes empty token
history to logits processors. Vulkan embeddings fail; CUTLASS batching can
change output, and CUDA BF16 cuBLASLt tests miss their tolerance.

## License

The Rust bindings are MIT OR Apache-2.0. The bundled vllm.cpp source is
Apache-2.0; see [third-party notices](THIRD_PARTY.md) for vendored components.
