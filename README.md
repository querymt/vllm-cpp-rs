# vllm-cpp-rs

Rust bindings for [vllm.cpp](https://github.com/localai-org/vllm.cpp), a C++ inference engine.
[`vllm-cpp`](vllm-cpp/README.md) provides the safe API; [`vllm-cpp-sys`](vllm-cpp-sys/README.md)
exposes the C API and builds the pinned native source: vllm.cpp `d2fae6120a75` (ABI 30).

## Try it

Install Rust, CMake 3.24+, a C/C++20 toolchain and a build tool such as Ninja, or use `nix develop`.

```sh
git clone --recursive https://github.com/querymt/vllm-cpp-rs.git
cd vllm-cpp-rs
cargo run --release -p vllm-cpp --example usage -- --hf-repo unsloth/gemma-3-270m-it
cargo run --release -p vllm-cpp --example cli -- --hf-repo unsloth/gemma-3-270m-it --chat --interactive --stream
```

The first run downloads the model. Use `--model PATH` for an existing model directory
or standalone GGUF. The [crate's examples](vllm-cpp/README.md#examples) give commands for
`usage`, `cli`, `concurrent`, `embeddings`, `transcribe`, `video_generate` and `video_mux`.

## Backends

| Backend | Cargo features (both crates) | Build targets | ABI 30 evidence |
| --- | --- | --- | --- |
| CPU | Default (`bundled`) | Linux x86_64/aarch64, macOS arm64 | Default offline suite passed on all three targets |
| CUDA | `cuda`, `cuda-cutlass`, `triton-aot` | Linux x86_64/aarch64 | Qwen3-0.6B generation on SM 86 for all three; native CUTLASS batch variation and BF16 tolerance misses |
| Vulkan | `vulkan` | Linux x86_64/aarch64 | Shipped shaders and runtime loader verified; Qwen3-0.6B generation and synthetic Llama pooling on RTX 3090 |
| Metal | `metal` | macOS arm64 | Profiled Qwen3-0.6B dispatch on M2 Pro; C/Rust serial agreement, occasional coherent concurrent differences |
| MLX | `mlx` (enables `metal`) | macOS arm64 | MLX 0.31.2 loads in both bundled link modes; repeated and concurrent requests return corrupt output in C and Rust |
| ROCm (experimental) | `rocm` | Linux x86_64/aarch64 | Qwen3-0.6B on Radeon 840M (`gfx1152`): GPU dispatch and C/Rust agreement in both bundled modes with AMD TheRock 7.14.1; Nixpkgs ROCm 7.2.3 aborts (no `gfx1152` Tensile data) |

See the [sys crate guide](vllm-cpp-sys/README.md#backends) for SDK requirements,
[MLX deployment](vllm-cpp-sys/README.md#mlx-runtime) and [ROCm setup](vllm-cpp-sys/README.md#bundled-rocmhip).
These device results apply only to the configurations tested. `Device::Auto` lets
native code select an accelerator or fall back to CPU; it does not prove dispatch.

On an RTX 3090 (sm_86) with native v0.0.2 and bindings at `1179fb3`, `cuda`, `triton-aot`
and `vulkan` ran Qwen3-0.6B: load, greedy generation, streaming, four concurrent requests,
cancel and clean exit. `cuda` also ran Gemma 3 270M. Warm decode was about 300 tok/s on
CUDA versus 23 tok/s on CPU. The previously reported CUDA teardown crash did not reproduce.

### Known limitations (0.0.2)

- Concurrent native `vllm_engine_load` calls can crash with a double free in `init_none_hash`.
  The safe crate serializes its loads; raw callers must serialize their own and avoid
  overlapping safe loads.
- `complete_tokens` requires IDs from the model's tokenizer. CPU and CUDA reject
  out-of-range IDs; Vulkan's embedding gather can read out of bounds.
- Forcing a token with `+inf` works only with greedy sampling. Non-greedy CPU and CUDA
  sampling produces `NaN` in native softmax and emits token ID 0.
- Keep text and pre-tokenized prompts within the effective `max_model_len`, including the
  default context. An overlong prompt can cause a native heap buffer overflow in v0.0.2;
  upstream fixed it after v0.0.2. The bindings do not add a prompt-length check.
- Native async scheduling supplies empty token history to logits processors.
- Vulkan embeddings fail with `ids points outside every Vulkan allocation`.
- `cuda-cutlass` can produce a different output for one request when batched versus serial.
- Native CUDA BF16 cuBLASLt matmul tests miss their tolerance; greedy text can differ across
  backends (CPU: `... capital of France`, CUDA: `... capital of Italy`).
- Native v0.0.2 Metal supported only OPT and Qwen3 and fell back to CPU on
  Gemma 3. Neither the C API nor `Device` can require Metal. See the matrix
  for the ABI 30 evidence.

## Linking

| Mode | Cargo flags |
| --- | --- |
| Bundled static | Default |
| Bundled shared | `--features dynamic-link` |
| System static | `--no-default-features --features system` |
| System shared | `--no-default-features --features system,dynamic-link` |

System users upgrading from 0.0.2 must rebuild the native library at
`d2fae6120a75e23261547eb1fb593f5bc5f1b46d` and rebuild their Rust application against it.
Point `VLLM_CPP_ROOT` at that installation. ABI 17 is not supported by these bindings. Static system
linking also needs the matching `libblake3_vendored.a`; use `VLLM_CPP_BLAKE3_LIB_DIR` if it is
not beside `libvllm.a`. Shared builds need `libvllm` and its dependencies on the runtime loader path.

With bundled builds, call `vllm_cpp::init_native_settings` before using an engine to default
to no chat output cap and one-second SSE keepalives without editing the process environment.
Nonempty `VT_SERVER_MAX_NEW_TOKENS` and `VT_SERVER_SSE_PING_S` values still win, while an
explicit CPU thread count overrides `VLLM_CPP_CPU_THREADS`. Without loading a model, use
`detect_tool_parser` for the native parser name, `read_gguf_text_metadata` for the chat template,
architecture dimensions, and stored tensor bytes, or `resolve_model_device` and
`device_memory_info` to see the selected backend and its available memory where supported.

## Hugging Face

The safe crate enables `hf` by default. It uses `hf-hub` to resolve GGUF files and
Safetensors snapshots through the Hugging Face cache. Use `--hf-repo OWNER/REPO`, add
`--hf-revision REV` to select a branch, tag or commit instead of `main`, and specify
`--hf-file MODEL.gguf` for a standalone GGUF. To retain Hub support when linking a system
library, use `--no-default-features --features system,hf` (add `dynamic-link` for shared).

## Hacking

Initialize missing submodules with `git submodule update --init --recursive`.
Run `just fmt`, `just lint` and `just test` for local checks. The ordinary tests do not
need a downloaded model. Run `just test-models` for the manual CPU tier (pinned Gemma 3
270M by default, pinned Qwen3-0.6B for the tokenizer-specific check).

`just bindings` regenerates the checked-in FFI with bindgen 0.72.1 and libclang;
see [CONTRIBUTING.md](CONTRIBUTING.md) to update the native pin.

## License

MIT ([LICENSE](LICENSE)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)).
Bundled native code retains its [own licenses and notices](vllm-cpp-sys/THIRD_PARTY.md).
