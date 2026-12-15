# Design

## Context

| Reference | Revision | Use |
| --- | --- | --- |
| Rust baseline | `ad83fd7d88b29b4968987a852878e165092fd487` (tag `v0.0.2`) | Public workflows and four link modes to preserve |
| Old native | `7020de93652ca920424a10ac5255b34810dd2f24` | ABI 17 negative control, never a fallback |
| Selected native | [362df8624f63f07a78c48b93efdb6a4a723a9b54](https://github.com/localai-org/vllm.cpp/tree/362df8624f63f07a78c48b93efdb6a4a723a9b54) | Upstream main observed 2026-12-15. An exact snapshot, not an upstream release. |

Use the selected revision's [installed header](https://github.com/localai-org/vllm.cpp/blob/362df8624f63f07a78c48b93efdb6a4a723a9b54/include/vllm.h), [CMake configuration](https://github.com/localai-org/vllm.cpp/blob/362df8624f63f07a78c48b93efdb6a4a723a9b54/CMakeLists.txt) and [C API tests](https://github.com/localai-org/vllm.cpp/tree/362df8624f63f07a78c48b93efdb6a4a723a9b54/tests/capi). Private C++ headers are not additional Rust surfaces. Where comments conflict with behavior, compare a direct C call and the Rust call on the same input and build. Escalate an unsafe or ambiguous contract rather than invent a workaround.

The earlier CPU experiment was on native `3924575ed`, nine commits before the selection, with Rust `2a1a0e4`. The public header and top-level CMake file are byte-identical across those native revisions; only docs changed on the Rust side. These are leads, not a passing build on the selected pair:

- A static sys archive built, yet the Rust consumer failed to link `parakeet_capi_load` and `parakeet_capi_free`. Turning diarization off exposed a correctly rejected 17/30 mismatch. Never bypass it.
- On x86_64 Linux the model parameter block grew 104 to 152 bytes, video model 88 to 120 and video request 96 to 120. Four old model fields moved. Treating the old struct as a prefix is invalid.
- Extracting the sys package left out seven unconditional `tools/bench` source inputs. CMake failed at generation, even for the library alone. The incomplete archive measured 9.43 MiB. Neither that size nor a checkout build proves publishability.

## Goals / Non-Goals

**Goals:** keep the current two-crate split and safe workflows; give each public operation a raw declaration, deliberate safe disposition and observable test. Preserve the existing style of thin parameter wrappers, owned outputs, optional serde and default-on `hf-hub`. Prefer one small example mode over a new program per model.

**Non-goals:** no native patches, fork, private kernel bindings, hand-maintained architecture catalog, second server, studio UI, QueryMT integration, release actions or parallel ABI versions. Upstream's model registry gained keys, not 27 new Rust model implementations. Do not copy upstream's benchmark suite into Rust.

## Decisions

### 1. Pin once; prove the actual boundary

Use one unmodified gitlink in `vllm-cpp-sys/vllm.cpp`. Regenerate `src/bindings.rs` there with `just bindings` (bindgen 0.72.1, Rust 1.85). Compare against an independently reviewed inventory in `tests/symbols.rs`, not names generated from the same output. Extend `tests/layout.c` and `tests/layout.rs` to compare C against Rust on the target, including every field offset, signedness/type checks and callback types. A shared-library probe should check all required exports, not just upstream's dlopen subset. Do not require the absence of arbitrary extra platform symbols.

The retained functions that need a layout audit are `vllm_model_params_default`, `vllm_engine_load`, `vllm_video_model_params_default`, `vllm_video_engine_load`, `vllm_video_params_default` and `vllm_video_generate`. No old entry point disappeared. Keep the 35 existing calls including the raw `vllm_server_main` stub. Do not bind names removed between snapshots.

**Added inventory** (names below omit the `vllm_` prefix):

| Surface | Count | Functions | Safe disposition |
| --- | ---: | --- | --- |
| Generation | 1 | `engine_spec_acceptance` | Snapshot the three counters on `Engine` |
| Analysis | 4 | `gliner_ner`, `ner_result_free`, `decide`, `decide_free` | Owned entities and raw JSON decisions, destructors internal |
| Speaker audio | 7 | `diarization_load`, `diarize_path`, `diarize_pcm`, `diarization_free`, `transcribe_and_diarize`, `transcribe_and_diarize_pcm`, `sas_result_free` | Separate diarizer, exclusive ASR pairing, two result guards |
| Synthesis | 10 | `speech_model_params_default`, `speech_params_default`, `speech_engine_load`, `speech_engine_free`, `speech_engine_family`, `speech_engine_sample_rate`, `speech_engine_requires_reference_audio`, `speech_engine_device`, `synthesize`, `speech_result_free` | Separate engine, parameter wrappers, metadata and owned audio |
| Video | 2 | `video_engine_family`, `video_last_phase_log` | Copy family and optional path |

For `system`, require the documented matching installation. Check the installed header against the selected contract before compile/link and use the existing `vllm-cpp/src/abi.rs` runtime check before by-value defaults or loads. Preserve the distinction between fallible loaders and documented infallible defaults. An ABI number is necessary but does not prove a specific commit. Verify the header, signatures, layouts and loaded symbols; a substituted library with the same version but incompatible internals cannot be guaranteed detectable. Test wrong runtimes in separate processes because the version check is cached and the loader may reject symbols before Rust starts.

### 2. Make dependency choices explicit

Keep default `bundled` CPU and `hf` for the safe crate. Retain `system`, `dynamic-link` and existing feature names. Add forwarded `diarization` and `rocm` opt-ins for bundled builds. `system` selects an already-configured installation; safe task APIs remain callable there without trying to configure it. Keep native server, standalone examples and native tests off in the bundled library. Retain the C server entry point for system users, but no new TLS, Hub server stack or server CLI. This is inference API parity, not distribution of upstream applications.

| Build | Implementation decision | Proof |
| --- | --- | --- |
| Bundled static | Extend the existing explicit link list with the selected target's actual transitive archives, runtimes and registration requirements; do not blindly link the whole build directory. | Consumer link and load including BLAKE3, then repeat with diarization enabled. |
| Bundled dynamic | Let CMake build `vllm_shared`; audit install names, exported functions and runtime paths. Keep MLX staging. | Launch a separate consumer outside the build tree. |
| System static | Respect `VLLM_CPP_ROOT`, library overrides, static selection and matching BLAKE3. Document companion archives and SDKs the external build requires. | Install a test prefix containing both library kinds. Prove the static consumer uses the intended archives. |
| System dynamic | Use the selected shared library and the application's documented loader setup. | Run with a matching prefix and separately with an incompatible one. |

Upstream turns diarization on by default and can fetch Parakeet at configure time. Instead default `VLLM_CPP_WITH_DIARIZATION` to OFF in bundled builds; keep the OFF entry points. ON requires `VLLM_CPP_PARAKEET_CPP_DIR` pointing at the documented local checkout matching upstream's `394d270fabb1d6125f05c772aa3ca078a574b19d` with its ggml inputs. Test the actual Rust final link with no network. Do not vendor a second dependency tree merely to evade the linker problem. The option affects speaker features, not existing standalone transcription.

Expand `vllm-cpp-sys/Cargo.toml` narrowly: include the unconditional CMake inputs, required HIP sources and any referenced headers, assets and licenses. Check paths from the unpacked tarball, not a checkout with the submodule available. Keep SDKs external. No package split, registry exception or size-driven code removal now; record the final compressed size and decide at release time.

### 3. Preserve platform coverage without overstating it

| Target | Build contract and evidence |
| --- | --- |
| Linux x86_64 and aarch64; macOS arm64 | CPU plus the supported platform-specific paths below. Keep parallel CI; do not multiply every target by every mode. |
| CUDA | Preserve explicit SM selection, CUTLASS and the vendored Triton AOT path. Verify selected artifacts and fallback behavior; no implicit SDK downloads. |
| Vulkan | Include generated shader inputs and loader dependencies. Check actual device dispatch; separate pooling behavior from generation. |
| Metal / MLX | Keep the external SDK and staged runtime libraries plus `mlx.metallib`. Check the SDK version, repeated and concurrent output, and CPU fallback. A successful launch does not prove correct inference. |
| ROCm | Forward HIP selection, toolchain, ROCm path and target architectures. Validate the selected HIP runtime and optional BLAS link dependencies. |

**Review assumption:** Windows is upstream preview, not a new supported release platform in this change. Tenstorrent is deferred; its SDK, feature and qualification are not required. For ROCm, target the Radeon 840M (`gfx1152`) in a release build. A working HIP kernel proves device access, not inference. Compare the same small model through the native C and Rust paths, verify GPU dispatch and report any fallback or unsupported operation. Do not fabricate a new strict device selector where the C API has none.

### 4. Make ownership the common boundary

Keep `engine.rs`, `params.rs`, `callback.rs` and `request.rs` as the baseline. Add focused task modules where needed, not a generic plugin framework. Construct borrowed C views from live Rust storage at the call boundary; keep model inputs for as long as native code retains them. Cloning parameters must rebuild any pointer views. Guard successful allocations immediately and capture thread-local error text before cleanup. Never use a Rust allocator for native output. Check signed counts, multiplication, pointer validity required by the contract, zero-length buffers and slice length limits before copying. Release the outer result with its exact free routine even on conversion errors. Do not separately free nested storage owned by the result.

| New data (omit `vllm_`) | Treatment |
| --- | --- |
| `spec_acceptance` | Copy proposed, accepted and drafted-step totals. No division in the binding and no implied per-request attribution. |
| `ner_entity`, `ner_result` | Own labels/text; preserve both span coordinate systems and confidence. Confirm non-ASCII units before offering any slicing convenience. |
| `speaker_segment`, `diarization`, `speaker_utterance`, `sas_result` | Own segment/utterance collections, speaker IDs, times, confidence and text; free with the corresponding result destructor. The diarizer itself uses `engine_free`. |
| `speech_model_params`, `speech_params`, `speech_result` | Borrow reference PCM and strings correctly; preserve default-versus-zero guidance. Copy checked channel-major samples and length-delimited WAV. New opaque `speech_engine` has its own destructor. |

Preserve load serialization until native safety is demonstrated. Do not infer `Send` or `Sync` for new handles; start with exclusive operations. Require exclusive access to both participants in joint ASR and keep them alive through conversion. Preserve `VideoEngine` sharing by serializing native mutation and copying of the borrowed log under the same per-handle guard. A copied path is not a copy of the file. Check telemetry concurrency against the selected implementation before allowing reads during generation. No changes to native behavior to mask defects; if a safe contract cannot be upheld, block that path and raise it for review.

### 5. Extend existing APIs where the native protocol already exists

- Map `offload_config`, `disable_sliding_window` (0 default, 1 disable, 2 enable), `language_model_only`, `limit_mm_per_prompt`, `mmproj_path` and `kv_cache_dtype` into `ModelParams`. Keep weight offload distinct from KV transfer. Preserve native strings/JSON, not a narrow Rust list of currently recognized models or algorithms.
- Preserve JSON/serde inputs, tools and template arguments. For supported media, call native blocking chat normally. For streaming, forward the unchanged request to `vllm_chat_stream`: the pinned `serving_chat.cpp:760` rejects processed media before callbacks. Propagate its status and diagnostic; do not strip media, retry, simulate events, patch native or change the pin. Test text-only streaming independently after refusal. Keep the existing speculative configuration path and add a counter snapshot.
- Expose NER and decision operations with task-appropriate owners or checked engine methods. Keep the model-specific decision protocol as JSON, including Tev1's generation path. Do not introduce a generic rerank method.
- Reuse the WAV/PCM input convention; separate diarization and speech synthesis from `TranscriptionEngine`. Avoid an implicit resampler or automatic model downloads. Retain existing HF resolution, including offline use.
- Extend video model parameters with family and load extras, generation parameters with per-call extras. Use owned key/value pairs and equal-length pointer arrays, with `n_extras` checked before conversion. Preserve partition alias validation. Preserve existing H3 calls; document that device 1 is an accelerator request rather than CUDA proof. No implicit encoder execution.

## Risks / Trade-offs

- **Joint transcription:** The ASR directory probe succeeded for standalone transcription but failed the GGUF context load. Source inspection at `src/capi/vllm_c.cpp:909`, `:1725` and `:1791` indicates both joint paths can return success with no utterances when the context is null. The C API cannot distinguish that result from legitimate emptiness. Preserve it; do not claim verified speaker attribution.
- **Native CI:** the selected upstream [run](https://github.com/localai-org/vllm.cpp/actions/runs/49350580969) failed its macOS Metal/MLX compilation step. Check that lane early. Do not assume a binding defect or silently disable it.
- **Native limitations:** recheck context admission, concurrent loads, async history, non-greedy `+inf`, Vulkan pooling and token bounds, CUTLASS batching, BF16 tolerance, Metal routing and repeat MLX output. Compare with direct C on the same build. Use isolated native checks for potentially unsafe cases. Keep limitations until disproved; do not demand identical floating-point tokens across backends.
- **Large fixtures and scarce devices:** prefer synthetic or small redistributable fixtures. Record unavailable models or SDKs as missing evidence, not a pass. A test double proves conversion or cleanup, not real inference.
- **Moving upstream:** no automatic repin. Any new target requires a reviewed header, implementation and dependency diff, updated test expectations and a fresh qualification run.

## Migration Plan

Land a coherent pin, native build and raw contract before stacking task wrappers. Keep the old tagged checkout usable independently. For system installations, rebuild the native library and both crates together, then verify the loaded library in a fresh consumer process. Roll back by restoring the entire previous bindings/native pair, never just one half. Do not move `v0.0.2`, publish crates, create a release or change downstream projects in this work.
