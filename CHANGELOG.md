# Changelog

## [0.0.2] - Unreleased

- Track vllm.cpp `v0.0.2` (`7020de9`): ABI 17 and 35 C functions. ABI-10 system libraries are incompatible.
- Add pre-tokenized completion, transcription, embeddings, video generation and video mux argument construction.
- Start from native model defaults and expose device selection and KV-cache sizing controls.
- Use vendored Triton AOT kernels on matching CUDA architectures, with native fallback on other targets.
- Pin Hugging Face downloads to a resolved commit and reject snapshots that disagree with an explicit commit request.

<!-- Add the safe API and sys API changes from the 0.0.2 cleanup here before release. -->

## [0.0.1] - 2026-08-22

- Initial release: vllm.cpp ABI 10 bindings, safe text completion, streaming, chat and concurrent requests,
  plus Hugging Face model loading. Bundled and system linking support static and shared libraries.
