# vllm-cpp-rs

Rust bindings for [vllm.cpp](https://github.com/mudler/vllm.cpp), a C++ inference engine.
[`vllm-cpp`](vllm-cpp/README.md) provides the safe API; [`vllm-cpp-sys`](vllm-cpp-sys/README.md)
exposes the C API and builds the pinned native source: vllm.cpp `v0.0.2` (`7020de9`, ABI 17).

## Try it

Install Rust, CMake 3.24+, a C/C++20 toolchain and a build tool such as Ninja, or use `nix develop`.

```sh
git clone --recursive https://github.com/querymt/vllm-cpp-rs.git
cd vllm-cpp-rs
cargo run --release -p vllm-cpp --example complete -- hf-safetensors Qwen/Qwen3-0.6B
cargo run --release -p vllm-cpp --example chat -- --prompt 'Hello!' hf-safetensors Qwen/Qwen3-0.6B
```

The first run downloads the model. Use `local /path/to/model` for an existing model directory
or GGUF file. See [the examples](vllm-cpp/examples/README.md) for streaming, concurrent requests,
structured output and other model-source options.

## Backends

| Backend | Cargo features | Platforms |
| --- | --- | --- |
| CPU | Default (`bundled`) | Linux x86_64/aarch64, macOS arm64 |
| CUDA | `cuda`, optional `cuda-cutlass` and `triton-aot` | Linux x86_64/aarch64 |
| Vulkan | `vulkan` | Linux x86_64/aarch64 |
| Metal | `metal`, optional `mlx` | macOS arm64 |

CUDA needs a toolkit and `VLLM_CPP_CUDA_ARCHITECTURES` (for example `86` for an RTX 3090).
`cuda-cutlass` needs a CUTLASS checkout (`VLLM_CPP_CUTLASS_DIR`); `triton-aot` uses vendored kernels.
Vulkan needs a Vulkan driver at runtime. `mlx` needs an external MLX install (`MLX_ROOT`).
See the [sys crate guide](vllm-cpp-sys/README.md) for prerequisites. Build checks do not test accelerator inference.

## Linking

| Mode | Cargo flags |
| --- | --- |
| Bundled static | Default |
| Bundled shared | `--features dynamic-link` |
| System static | `--no-default-features --features system` |
| System shared | `--no-default-features --features system,dynamic-link` |

For system modes, point `VLLM_CPP_ROOT` at an ABI-compatible vllm.cpp install. Static system
linking also needs the matching `libblake3_vendored.a`; use `VLLM_CPP_BLAKE3_LIB_DIR` if it is
not beside `libvllm.a`. Shared builds need `libvllm` and its dependencies on the runtime loader path.

## Hugging Face

The safe crate uses `hf-hub` to resolve GGUF files and Safetensors snapshots through the
Hugging Face cache. Use `hf-gguf <repo> <filename>` or `hf-safetensors <repo>` in the text
examples; add `--revision` to select a branch, tag or commit instead of `main`.

## Hacking

Initialize missing submodules with `git submodule update --init --recursive`.
Run `just fmt`, `just lint` and `just test` for local checks. The ordinary tests do not
need a downloaded model. To run the Qwen3 inference tests manually:

```sh
model=$(cargo run --quiet --release -p vllm-cpp --example setup_test_model)
just test-models "$model"
```

`just bindings` regenerates the checked-in FFI with bindgen 0.72.1 and libclang;
see [CONTRIBUTING.md](CONTRIBUTING.md) to update the native pin.

## License

MIT ([LICENSE](LICENSE)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)).
Bundled native code retains its [own licenses and notices](vllm-cpp-sys/THIRD_PARTY.md).
