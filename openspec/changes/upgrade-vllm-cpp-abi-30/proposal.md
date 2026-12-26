# Proposal

## Why

The 0.0.2 bindings target ABI 17. On [the selected upstream snapshot](https://github.com/localai-org/vllm.cpp/commit/362df8624f63f07a78c48b93efdb6a4a723a9b54), six existing calls depend on changed layouts and 24 new functions are missing from Rust. Updating only the submodule would neither link a default Rust application nor safely load a model.

## What Changes

- **BREAKING**: target one exact ABI 30 snapshot. System users need a matching native installation. Preserve existing safe Rust workflows; do not pretend ABI 17 and 30 can coexist in one build.
- Expose all 59 public C functions in `vllm-cpp-sys`. In `vllm-cpp`, cover the new inference operations, configuration, diagnostics and result ownership. Keep Hugging Face loading on by default.
- Restore offline bundled builds and all four link modes. Ship the native sources needed by the extracted crate. Make speaker diarization available without an implicit download during normal builds.
- Retain current accelerators and add ROCm. Defer Tenstorrent to a separate change. Distinguish build evidence from verified inference. Keep examples, tests and user docs concise.
- Preserve the 0.0.2 tag. This change neither selects a publication date nor upgrades to a moving branch. Reassess the registry size limit at release finalization, not as a prerequisite to development.

## Capabilities

### New Capabilities

- `native-abi`: exact pin, raw interface, layout and runtime compatibility.
- `native-build`: dependency selection, four link modes, distributable source package and hardware support.
- `generation`: model configuration, multimodal chat, speculative counters and existing request behavior.
- `text-analysis`: entity spans, decisions and scoring.
- `audio`: synthesis, speaker segments and speaker-attributed transcription.
- `video`: family selection, per-family options, outputs and phase diagnostics.
- `binding-verification`: evidence required for users to rely on the supported configurations and examples.

### Modified Capabilities

None. This is the first OpenSpec change here; existing crate behavior is the regression baseline.

## Impact

Both crates, checked-in bindings, native gitlink, Cargo features, build script, examples, CI and documentation. No native fork, reimplementation of private C++ features, separate server, video studio, QueryMT provider, or multi-ABI shim. Existing raw server entry point remains covered; the default build stays server-free.

Review [design decisions](design.md) first, especially the optional dependency and platform boundaries. [Tasks](tasks.md) split the implementation into independently verifiable pieces. This proposal is for review, not authorization to apply it.
