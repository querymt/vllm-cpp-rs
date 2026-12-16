# Tasks

Start only after owner review. Use the exact native revision in [design.md](design.md), never a floating branch. Keep 1-2 together as the compatibility baseline. After 2, groups 3-7 can proceed in parallel; coordinate shared exports, CI and Cargo manifests with one integrator. Group 6's enabled diarization tests require 3.2. Group 8 needs the build work in 3. Group 9 integrates all lanes. Report blocked checks explicitly; do not check off unexecuted tests.

## 1. Native build and raw contract

- [x] 1.1 Point the gitlink to the selected upstream snapshot without native edits. Confirm exact HEAD, clean nested tree and ABI 30 in the installed public header. Record both revisions in the update guide.
- [x] 1.2 Configure an offline bundled CPU baseline with server and diarization explicitly off. Verify the default Rust consumer links without Parakeet, not just that `vllm` archives successfully.
- [x] 1.3 Regenerate checked-in declarations with `just bindings`; regenerate a second time and confirm deterministic output. Compare the 35 retained and 24 added signatures against the pinned header, including the raw server entry point.
- [x] 1.4 Extend `vllm-cpp-sys/tests/layout.c` and `layout.rs` for all 20 structures, including the 13 new fields in existing types, and constants. Run the layout test with the selected header; check the displaced fields explicitly.
- [x] 1.5 Extend `tests/symbols.rs` for all 59 calls and the callback types; prove actual links in static mode and check required dynamic exports against the same inventory. Document which optional calls are stubs.

## 2. Safe compatibility baseline

- [x] 2.1 Update the ABI gate, task loaders and by-value parameter defaults. Verify successful native defaults and use isolated mismatched-library probes to demonstrate rejection before a versioned call, including an incompatible installed header.
- [x] 2.2 Adapt the existing model and video wrappers to the new layouts, preserving native defaults. Test moving, cloning and replacing owned strings and arrays, including a rejected interior NUL and independent copies.
- [x] 2.3 Preserve serialized native initialization and audit existing `Send`/`Sync` contracts. Run the tiny-model concurrent-load, request, wait, cancellation, drop and callback-panic regressions; document any remaining native preconditions.
- [x] 2.4 Run `just test` and doctests, then check local loading, default `hf`, no-`hf` and optional `serde` consumers. Verify offline cache misses stay offline and the previous examples still compile. Update the migration note for system users.

## 3. Optional dependencies, linking and packaging

- [x] 3.1 Add forwarded bundled `diarization` selection and explicit local Parakeet source configuration. Verify default OFF stub errors and a useful missing-source failure with network disabled; document the required revision and ggml inputs.
- [x] 3.2 Resolve the static and shared Parakeet/ggml dependencies in `build.rs`. With local sources supplied, link and launch enabled consumers in both bundled modes offline; require evidence that the enabled path is not a stub.
- [x] 3.3 Test external static and shared consumers against installed prefixes with both kinds present. Check selected artifacts, BLAKE3 and optional dependencies, overrides, absent prerequisites and loader diagnostics. Document external deployment.
- [x] 3.4 Correct the sys package allowlist for unconditional `tools/bench` files, enabled backend sources and licenses. Check the actual archive inventory, extract outside the repo, configure offline and build a downstream consumer without Git metadata. Record compressed size only.
- [x] 3.5 Add focused parallel CI checks for the four modes, invalid selections, packaged inputs and downstream smoke. Confirm no dependency on a home-directory SDK in the default job and no implicit source fetches.

## 4. Model controls and generation

- [x] 4.1 Add builder/getter coverage for weight offload JSON, cache dtype and sliding window. Compare default, disable and enable encodings with C; test separate KV-transfer settings and native refusals.
- [x] 4.2 Expose language-only, modality limits and projector path. Compare Rust with C on identical image-and-text input: blocking success, streaming native runtime error with its diagnostic and zero callbacks, then successful text-only streaming. Check rejected inputs, omitted versus explicit template kwargs, reserved names and tool behavior with raw and serde inputs.
- [x] 4.3 Add cumulative speculative counters and preserve native configuration JSON. Verify zero/idle reads, repeat reads, invalid task handling and one supported speculative run with meaningful deltas. Document concurrency guarantees.
- [x] 4.4 Extend tiny-model tests for text, token and rendered-chat admission at and beyond context limits. Check native refusal, recovery, structured output and streaming termination; refresh the prompt limitation note from measured behavior.
- [x] 4.5 Reuse `cli` and a compact token example for configuration, repeated requests, statistics and Kimi/Nemotron-style token input. Verify help and a deterministic input/output fixture; keep HF and local invocations documented.

## 5. Text analysis

- [x] 5.1 Add safe GLiNER recognition and matching result cleanup. Exercise the licensed tiny BoundaryExtractor fixture, empty results, multiple labels, threshold/width and non-ASCII offsets against C. Verify conversion errors release nested storage once.
- [x] 5.2 Add task-appropriate JSON decisions and `vllm_decide_free` cleanup. Compare SystemOne and score payloads, malformed input, unsupported tasks and Tev1 generation coexistence with C. Verify results outlive the engine.
- [x] 5.3 Provide short runnable NER and decision usage with explicit model requirements, verify the documented commands and identify any checkpoint-dependent cases as manual.

## 6. Speaker audio and synthesis

- [x] 6.1 Add the diarization owner, WAV and PCM input paths, and owned segments. Verify disabled and bad-model diagnostics, zero segments and enabled WAV/PCM success against the direct native result. Test `vllm_engine_free` ownership. Real single-speaker speech returned 17 ordered segments with exact WAV/PCM parity against C in both bundled link modes, including repeat after an invalid path. Verified engine destruction and disabled and bad-model diagnostics. Zero segments were verified only with the pinned parser fixture and Rust ownership test, not engine inference. Tested digital silence (0.1 to 7.435 seconds) returned nonempty native results (two or three segments); no thresholds were changed.
- [ ] 6.2 Add joint transcription with exclusive access to both distinct owners. Compare speaker order, timing, confidence and text for both input paths. Verify repeated calls and that an error does not consume either owner. Preserve native status and empty results. In both bundled link modes, direct C and Rust returned success with zero utterances for WAV and PCM, matched the missing-WAV error, and kept both owners usable afterward. The pinned loader leaves the joint ASR context null for the tested CTC directory; nonempty speaker attribution remains unverified.
- [x] 6.3 Add speech parameters, engine lifetime and capability queries. Verify family selection, resolved device, sample rate, reference requirement, missing-reference rejection and omitted versus explicit zero guidance.
- [x] 6.4 Implement owned sample and WAV conversion with matching cleanup. Test multichannel lengths, embedded zeroes, invalid counts, overflow and failure paths; verify real IndexTTS and Music3 results against native calls on suitable checkpoints. Offline tests verified lengths, embedded zeroes, invalid metadata, overflow and cleanup. Trained CPU IndexTTS-2.5 (22,050 Hz mono) and Music3 (44,100 Hz stereo) each produced byte-identical F32 samples and WAV bytes in C and Rust, usable after engine drop. IndexTTS also matched the missing-reference diagnostic. Its official `funasr/campplus@e4b6ede7ce16997aff4ae69fbca1f0175e2afede` `campplus_cn_common.bin` and `nvidia/bigvgan_v2_22khz_80band_256x@633ff708ed5b74903e86ff1298cf4a98e921c513` `bigvgan_generator.pt` companions were converted locally, parity only. Companion and IndexTTS checkpoint conversion ran offline with forced weights-only loading.
- [x] 6.5 Extend the transcription example and provide a small synthesis driver. Run representative commands, document model/assets, and keep heavyweight checks out of the default test run.

## 7. Video

- [x] 7.1 Add family selection/query and independent load/generation extras. Test retained arrays, duplicate or conflicting partition settings, defaults and accelerator semantics. Verify unchanged key forwarding against C: H3 ignores unknown load extras, LTX rejects them and both reject unknown render extras. Document the compatibility path for existing H3 callers.
- [x] 7.2 Serialize generation and phase-path copying per handle; verify absent logs, repeated renders, overlapping reads and retained snapshots after drop. Confirm output cleanup and mux argument ownership remain separate.
- [ ] 7.3 Extend video examples for H3 and LTX, including native recipe, reference and LoRA options. Compare output artifacts and diagnostics to C, test mux paths containing spaces, and document file effects and manual prerequisites without a studio UI. Trained pruned H3 FL2VA and REF2VA Q2_K rendered on a unified-memory CUDA 13 device at 32x32 with five requested frames, two steps and seed 7. Within each partition, direct C and Rust wrote byte-identical frames and WAVs; a repeated C FL2VA run was byte-identical, and a missing reference image gave matching diagnostics in both clients. The peak observed MemAvailable draw was 51.9 GiB; this is not a measured peak allocation. Earlier on CPU, both partitions loaded but C and Rust both refused with the native denoiser's `reference forward expects f32 weights` error. LTX-2.5 trained rendering was not attempted because weight storage alone exceeded the CPU and GPU budgets at preflight; only rejection diagnostics and fixture mux/file effects matched C. Q4_K, positive LoRA, larger canvases and LTX rendering remain unverified, and no output quality is claimed.

## 8. Backend qualification

- [x] 8.1 Retain explicit CUDA architectures, CUTLASS and Triton AOT selection. Verify build/link jobs for all three and compare actual CUDA serial and batched output to native on supported hardware. Record toolchain, device, tolerance and any differences.
- [x] 8.2 Verify Vulkan loader and shader inputs in the extracted crate. Run device-confirmed generation and pooling checks; distinguish native pooling failure from integration failure and document applicable token constraints.
- [x] 8.3 Recheck the upstream Metal/MLX compile failure on the chosen SDK, then test Metal and both bundled MLX modes. Verify standalone deployment, actual dispatch, repeated and concurrent requests; report native corruption separately from loader failures. Metal dispatch and both MLX loader modes are verified. Both MLX modes showed provider activity and native corruption on repeated and concurrent requests; no correct MLX inference claim.
- [ ] 8.4 Add opt-in ROCm forwarding, HIP target and SDK handling. Test missing SDK diagnostics, packaged HIP sources and the final link. On a Radeon 840M (`gfx1152`), compare release-mode Qwen3-0.6B inference through C and Rust. Record device dispatch, results and any fallback; a standalone HIP test is insufficient.
- [x] 8.5 Update the short backend matrix and parallel jobs. Check CPU builds on Linux x86_64/aarch64 and macOS arm64, feature forwarding in both crates, unsupported combinations and existing MSRV. Do not use a real all-features build as proof.

## 9. Integration evidence

- [x] 9.1 Run regeneration comparison, `cargo fmt --all --check`, `just lint`, `just test`, doctests, warning-denied rustdoc and applicable sanitizer checks. Verify the normal suite does not download model data.
- [x] 9.2 Run `just test-models` and the new opt-in task checks using pinned, authorized fixtures. Reconcile native versus Rust results for each known limitation. Report unavailable inputs and hardware explicitly; never count a skipped case as a pass.
- [x] 9.3 Repeat archive extraction, consumer verification and `just package` without uploading. Check that the release-size question remains recorded for finalization and that no tag or publication has been performed.
- [x] 9.4 Reconcile all 59 calls and seven capability specs against evidence. Confirm concise examples, docs and migration notes agree with the verified matrix. Hand off unresolved blockers, tested revisions and commands for owner review.
