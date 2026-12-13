# Changelog

## [0.0.2] - Unreleased

- Track vllm.cpp `v0.0.2` (`7020de9`): ABI 17 and 35 C functions. ABI-10 system libraries are incompatible.
- Add pre-tokenized completion, transcription, embeddings, video generation and video mux argument construction.
- Start from native model defaults and expose device selection and KV-cache sizing controls.
- Use vendored Triton AOT kernels on matching CUDA architectures, with native fallback on other targets.
- Resolve Hugging Face snapshots at one commit, fetch optional generation and chat files,
  and download only the shards listed by a Safetensors index.
- Bundled `mlx` builds stage the runtime so `cargo test` and `cargo run` work without `DYLD_LIBRARY_PATH`; applications [package the runtime themselves](vllm-cpp-sys/README.md#mlx-runtime).

### API changes

- `EngineBuilder`, `TranscriptionEngineBuilder` and `EmbeddingEngineBuilder` -> shared
  `ModelParams::default().with_model_path(path)?` and the respective `load_with_params(&params)`.
  The path-only loaders accept `AsRef<Path>` instead of `Into<PathBuf>`.
- Model and sampling builder setters -> `with_*` methods. Paths and C strings are checked by
  fallible setters; native numeric fields use signed widths and native defaults/sentinels.
  Sampling `unbounded()` -> `with_max_tokens(0)`; seed set/clear -> `with_seed(Some(seed)/None)`;
  `stop_all` -> repeated `with_stop`; `logits_processor` -> `with_logits_processor`.
  `SamplingParams` no longer implements `PartialEq`; omit the processor to clear it.
- `TranscriptionEngine::transcribe(input)` -> `transcribe(&TranscriptionParams)`, populated
  with `with_input` from a WAV path or PCM samples.
- `VideoEngineBuilder` -> `VideoModelParams` and `VideoEngine::load(&params)`;
  `VideoGenerationParams` -> `VideoParams` with native defaults and `with_*` setters.
  Generation validates natively. `VideoResult` getters -> public fields;
  `VideoMuxParams::new` -> default plus `with_frame_pattern` and `with_output_path`;
  `VideoMuxArgv` -> `Vec<OsString>`.
- Always-on Hub API -> feature `hf`, on by default alongside `bundled`. `serde` enables
  typed `Engine::chat` and `Error::Json`; raw `chat_json` is always available.
- `Error::RequestCallbackThread` now also covers blocking same-engine re-entry from a
  logits processor. Panics are contained at the C callback boundary.

- Asynchronous terminal `Stop` -> `Completed`, matching blocking streams.
- `TokenCompletion::truncated: bool` -> `Option<bool>`; native cannot report the
  total count when `include_completion` is false.
- Embedding and video engines -> `Send + Sync`, with shared `embed`/`generate`;
  transcription -> `Send` but not `Sync`.
- Parameter wrappers now expose getters. Hub errors convert into `Error` with
  the original `HuggingFaceError` as the source.

### Known limitations

- Concurrent native `vllm_engine_load` calls can crash with a double free in
  `init_none_hash`. Safe text, embedding and transcription loads take turns;
  raw callers must serialize their loads and avoid overlapping safe loads.
- Pre-tokenized input must use IDs from the model's tokenizer. CPU and CUDA
  reject out-of-range IDs; Vulkan's embedding gather can read out of bounds.
- Forcing a token with `+inf` works only with greedy sampling. Non-greedy CPU
  and CUDA sampling produces `NaN` in native softmax and emits token ID 0.
- Prompts exceeding the effective `max_model_len` can cause a native heap buffer
  overflow with text, pre-tokenized input, or the default context. Callers must
  stay within the context limit; upstream fixed this after v0.0.2.
- Async scheduling supplies empty token history to logits processors. The C model
  parameters have no async-scheduling switch.
- Native parameter `Default` panics on ABI mismatch; path-only loaders return an error first.
- Vulkan embeddings fail with `ids points outside every Vulkan allocation`.
- `cuda-cutlass` can change one request's output when batched versus serial. Native CUDA BF16
  cuBLASLt matmul tests miss tolerance and greedy output can differ from CPU.
- The previously reported CUDA teardown crash did not reproduce on the RTX 3090.
- Metal verified with Qwen3-0.6B on an Apple M2 Pro: `Auto` reached about 92
  tok/s versus 11 on two CPU threads, including prefill, with identical measured
  text. Across both checks, 13 of 14 four-request Metal batches matched serial
  results; one differed in later tokens but remained coherent. Native Metal
  only supports OPT and Qwen3; `Auto` silently falls back to CPU for other models
  (including Gemma 3). Neither the C API nor `Device` can require Metal.
- Native MLX corrupts repeat and concurrent outputs with status 0, including
  through the C API. `VT_OP_PROVIDER_DISABLE=mlx` avoids the corruption by using
  native Metal. `VT_METAL_SYNC_DISPATCH=1` is a slow diagnostic that avoided the
  corruption in these tests, not a fix. MLX is not ready for use.

## [0.0.1] - 2026-08-22

- Initial release: vllm.cpp ABI 10 bindings, safe text completion, streaming, chat and concurrent requests,
  plus Hugging Face model loading. Bundled and system linking support static and shared libraries.
