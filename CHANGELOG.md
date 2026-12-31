# Changelog

## [Unreleased]

- Bundled builds can configure chat, SSE, and CPU thread settings in process without changing the environment; nonempty chat and SSE environment values take precedence.
- Bundled builds can detect the tool parser for a chat template, inspect GGUF text metadata, and query the resolved device and its available memory without loading a model.
- Hugging Face `resolve()` now honors `HF_ENDPOINT`, and empty cached files count as missing. `resolve_with_cache_fallback()` adds opt-in fallback on transport failure.

## [0.0.3-pre.2] - 2026-12-29

- Update the bundled vllm.cpp pin to `d2fae6120` without changing ABI 30.
- Move pre-generated Triton AOT kernels into `vllm-cpp-triton-aot`, an optional build dependency used only by `triton-aot`. CPU and ordinary CUDA builds do not need the assets.

## [0.0.3-pre.1] - 2026-12-26

- First release candidate for 0.0.3, targeting vllm.cpp `c68008bfb` (ABI 30).

## [0.0.2] - 2026-12-15

- Track vllm.cpp v0.0.2 (ABI 17), with bindings for all 35 C functions; ABI-10 system libraries are incompatible.
- Add pre-tokenized completion, transcription, embeddings, video generation, and video mux argument construction.
- Replace engine builders with parameter types and expose native defaults, device selection, and KV-cache sizing.
- Support CPU, CUDA (with optional CUTLASS and Triton AOT), Vulkan, and Metal (with optional MLX).
- Support bundled and system libraries with static or shared linking; bundled MLX runs under Cargo without manual loader setup (see [deployment](vllm-cpp-sys/README.md#mlx-runtime)).
- Enable Hugging Face loading by default, with revision selection for GGUF files and Safetensors snapshots.
- Refresh the [examples](vllm-cpp/README.md#examples) for completion, chat, concurrent requests, embeddings, transcription, and video.
- See [Known limitations](README.md#known-limitations-002) for backend and input constraints.

## [0.0.1] - 2026-08-22

- Initial release: vllm.cpp ABI 10 bindings, safe text completion, streaming, chat and concurrent requests,
  plus Hugging Face model loading. Bundled and system linking support static and shared libraries.
