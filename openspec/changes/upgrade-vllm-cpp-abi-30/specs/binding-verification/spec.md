# Binding verification

## Purpose

Make compatibility claims reproducible without requiring every contributor to download large models or own accelerator hardware.

## ADDED Requirements

### Requirement: Small offline regression suite
The default suite SHALL run without model downloads. It SHALL cover ABI and linking, task errors, ownership, and a tiny successful lifecycle. New fixtures MUST have documented provenance and redistribution rights.

#### Scenario: Clean CPU check
- **WHEN** a contributor runs the documented offline suite with build inputs already available and no model cache
- **THEN** the suite exercises construction, generation, streaming, cancellation and teardown, plus focused checks of each new API family
- **AND** heavyweight inference remains explicitly opt-in.

### Requirement: Distinguishable levels of support
Backend and task claims MUST distinguish unsupported, unverified, build-only, runtime-verified and known-failing configurations at the selected revision. A detected SDK, successful load, zero exit status or CPU fallback is not proof of correct accelerated output.

#### Scenario: Hardware is unavailable
- **WHEN** a backend compiles and links but no suitable device is available
- **THEN** evidence identifies the tested build and missing runtime check without labeling it runtime-verified.

#### Scenario: Accelerator is available
- **WHEN** a real-device smoke test qualifies an accelerated task
- **THEN** it records the revision, model, input, backend actually used, output check and result for repeated and concurrent requests where supported
- **AND** it distinguishes native limitations, including coherent batch variation, from Rust regressions and corrupted output.

### Requirement: Concise demonstrations and migration notes
The project SHALL provide small runnable examples or modes covering the public inference workflows and a short migration guide. It SHALL identify required inputs, optional dependencies, unsupported configurations and changed API semantics without duplicating upstream application code.

#### Scenario: Consumer upgrades from 0.0.2
- **WHEN** a consumer follows the documented bundled or system path
- **THEN** they can select the right native revision and link mode, run a representative example and identify which media or accelerator inputs are optional.

#### Scenario: Upstream application is not a binding feature
- **WHEN** readers look for server hosting or the video studio
- **THEN** documentation points to upstream applications and describes the raw entry point or underlying inference operations without promising a Rust server or UI.
