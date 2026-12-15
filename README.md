# vllm-cpp-rs

Rust bindings for [vllm.cpp](https://github.com/localai-org/vllm.cpp), a C++ inference engine.
[`vllm-cpp`](vllm-cpp/README.md) provides the safe API; [`vllm-cpp-sys`](vllm-cpp-sys/README.md)
exposes the C API and builds the pinned native source: vllm.cpp `362df8624f63` (ABI 30).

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

| Backend | Cargo features | Platforms |
| --- | --- | --- |
| CPU | Default (`bundled`) | Linux x86_64/aarch64, macOS arm64 |
| CUDA | `cuda`, optional `cuda-cutlass` and `triton-aot` | Linux x86_64/aarch64 |
| Vulkan | `vulkan` | Linux x86_64/aarch64 |
| Metal | `metal`, optional `mlx` | macOS arm64 |

CUDA needs a toolkit and `VLLM_CPP_CUDA_ARCHITECTURES` (for example `86` for an RTX 3090).
`cuda-cutlass` needs a CUTLASS checkout (`VLLM_CPP_CUTLASS_DIR`); `triton-aot` uses vendored kernels.
The experimental `rocm` feature in both crates requires a local ROCm SDK and an
explicit GPU target; see [bundled ROCm/HIP](vllm-cpp-sys/README.md#bundled-rocmhip).
Vulkan needs a Vulkan driver at runtime. `mlx` needs an external MLX install (`MLX_ROOT`);
see [MLX deployment](vllm-cpp-sys/README.md#mlx-runtime) before shipping an application.
See the [sys crate guide](vllm-cpp-sys/README.md) for prerequisites. The C API exposes
`Device::Auto`, `Device::Cpu` and `Device::Cuda`; use `Auto` in a Vulkan build.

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
- On an Apple M2 Pro, `Auto` ran Qwen3-0.6B on Metal at about 92 tok/s versus 11
  on two CPU threads, including prefill, with matching measured text. Across
  both checks, 13 of 14 four-request Metal batches matched their serial results;
  one differed in later tokens but remained coherent. Native v0.0.2 Metal
  supports only OPT and Qwen3; `Auto` silently falls back to CPU for other
  architectures, including Gemma 3. Neither the C API nor `Device` can require Metal.
- Native v0.0.2 MLX can return corrupted text with status 0 from the second request
  on an engine and in concurrent batches; this reproduces in the C API. MLX is
  not ready for use. `VT_OP_PROVIDER_DISABLE=mlx` avoids the corruption by using
  native Metal. `VT_METAL_SYNC_DISPATCH=1` is a slow diagnostic that avoided the
  corruption in these tests, not a fix.

## Linking

| Mode | Cargo flags |
| --- | --- |
| Bundled static | Default |
| Bundled shared | `--features dynamic-link` |
| System static | `--no-default-features --features system` |
| System shared | `--no-default-features --features system,dynamic-link` |

System users upgrading from 0.0.2 must rebuild the native library at
`362df8624f63f07a78c48b93efdb6a4a723a9b54` and rebuild their Rust application against it.
Point `VLLM_CPP_ROOT` at that installation. ABI 17 is not supported by these bindings. Static system
linking also needs the matching `libblake3_vendored.a`; use `VLLM_CPP_BLAKE3_LIB_DIR` if it is
not beside `libvllm.a`. Shared builds need `libvllm` and its dependencies on the runtime loader path.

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
