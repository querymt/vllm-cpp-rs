# Native build and distribution

## Purpose

Let downstream applications select a reproducible native build or an installed library and understand which accelerators they can actually use.

## ADDED Requirements

### Requirement: Four working link modes
Both crates SHALL support exactly one of `bundled` and `system`, each with static linking by default and shared linking via `dynamic-link`. A working mode means a consumer can link, launch and call the library, not just build a Rust archive.

#### Scenario: Bundled static or shared
- **WHEN** a clean consumer builds in either bundled mode with dependencies already available and network disabled
- **THEN** it starts on CPU without a preinstalled vllm.cpp, downloads no native dependency or model, and can query the ABI and load the tiny test model.

#### Scenario: Installed static or shared
- **WHEN** a consumer selects `system` without default features and provides a matching installed prefix and documented dependencies
- **THEN** it uses the requested library kind from that installation without compiling the bundled source, even if both kinds exist
- **AND** missing required companion libraries are diagnosed rather than silently selecting another installation.

#### Scenario: Contradictory inputs
- **WHEN** an actual native build selects both sources, neither source, or requests a bundled-only backend for an external installation
- **THEN** the build identifies the conflicting options and how to select a valid configuration.

### Requirement: Explicit optional dependencies
The default bundled build SHALL keep the native server and diarization dependency download off. Bundled speaker diarization SHALL be available by explicit opt-in with local pinned Parakeet and ggml sources. System users SHALL retain the capabilities of their installed library.

#### Scenario: Optional dependency absent
- **WHEN** bundled diarization is requested without the required local inputs
- **THEN** the build names the missing input and fails without fetching from the network or silently falling back to stubs.

#### Scenario: Diarization provisioned
- **WHEN** those inputs are supplied in either bundled mode
- **THEN** a consumer can invoke the enabled diarization API without unresolved Parakeet or ggml symbols or undeclared build-tree dependencies.

### Requirement: Accelerator selection
Bundled builds SHALL preserve CPU, CUDA, CUTLASS, Triton AOT, Vulkan, Metal and MLX support and expose opt-in ROCm/HIP through both crates. Supported combinations SHALL follow upstream platform and SDK constraints, not imply every feature combination works.

#### Scenario: Existing targets
- **WHEN** building on Linux x86_64 or aarch64, or macOS arm64, for a previously supported backend with its prerequisites
- **THEN** the selected backend is built rather than silently omitted, and CPU-only users need none of its SDKs
- **AND** unsupported combinations identify the incompatible target, feature or dependency.

#### Scenario: ROCm build
- **WHEN** a user requests ROCm with an explicit supported GPU target
- **THEN** the corresponding native backend, registrations and dependencies are included, or an actionable configuration error identifies the missing prerequisite.

#### Scenario: MLX runtime discovery
- **WHEN** a consumer runs the MLX example through Cargo or launches a packaged application from an unrelated directory in either bundled mode
- **THEN** the documented deployment supplies the runtime libraries and shader asset without manual loader overrides.

### Requirement: Extracted package completeness
The source distribution SHALL contain all redistributable native build inputs for the selected features, applicable notices and licenses. Non-redistributed SDKs SHALL be explicit prerequisites. The registry size limit is a release-finalization check only.

#### Scenario: Build outside the repository
- **WHEN** the packaged sources are extracted outside the workspace without Git metadata or access to the original submodule
- **THEN** native configuration finds all unconditional source files, including benchmark inputs required even for library-only builds
- **AND** a downstream build with documented dependencies succeeds without paths into the original checkout.

#### Scenario: Large but complete package
- **WHEN** the extracted package works but exceeds the registry allowance
- **THEN** its size is recorded for finalization without removing functionality or blocking compatibility work
- **AND** publication readiness is not claimed before the limit is resolved.
