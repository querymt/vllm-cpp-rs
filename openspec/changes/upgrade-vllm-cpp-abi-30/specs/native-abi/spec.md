# Native ABI

## Purpose

Let Rust applications use the selected vllm.cpp C interface without relying on the layout or behavior of a different native build.

## ADDED Requirements

### Requirement: Complete pinned interface
The raw crate SHALL expose the public C API of upstream `362df8624f63f07a78c48b93efdb6a4a723a9b54` without local native modifications. The installed `include/vllm.h` is authoritative, not the C++ headers or intermediate snapshots.

#### Scenario: Downstream consumer links against the selected native library
- **WHEN** a consumer references all 59 functions, including the 35 retained names, with their declared signatures
- **THEN** each reference resolves, both callback signatures match, and the reported ABI is 30
- **AND** disabled optional functionality retains the entry points and error behavior provided by upstream.

#### Scenario: A maintainer regenerates the interface
- **WHEN** a maintainer regenerates the bindings from the pinned header with the documented toolchain
- **THEN** the resulting declarations match the checked-in bindings without a diff
- **AND** a regular consumer does not need a binding generator.

### Requirement: Layout and calling compatibility
The raw and safe crates MUST agree with the target C compiler on field types, offsets, sizes, alignments, constants and calling conventions, including structures returned by value.

#### Scenario: Layouts on a supported target
- **WHEN** comparing Rust with a C probe built for the same target and header
- **THEN** all 20 public data structures, four opaque handle pointer types, status values and callback types agree
- **AND** the three expanded parameter structures match on every field, including fields displaced by insertions.

#### Scenario: Defaults cross the boundary
- **WHEN** an application constructs model, video load and video generation defaults
- **THEN** each field has the native default for that build, including optional and sentinel values, without relying on a zeroed or ABI-17 layout.

### Requirement: Reject incompatible installations
The safe crate SHALL refuse a detected ABI mismatch before calling layout-dependent functions. A build or loader failure for an incompatible installation is acceptable where missing symbols prevent the process from starting. No fallback to a different installation or ABI is allowed.

#### Scenario: Wrong system header or incomplete exports
- **WHEN** the chosen installation supplies an ABI-17 header or lacks a required ABI-30 export
- **THEN** configuration, linking or loading fails before inference, with the incompatible header or missing symbol identifiable.

#### Scenario: Mismatched runtime with sufficient exports to start
- **WHEN** a load is attempted against a linkable library whose version query returns 17
- **THEN** the fallible path reports expected 30 and actual 17 without constructing native parameters
- **AND** infallible defaults fail before any incompatible native default call, as documented.

### Requirement: Native resources stay valid across safe calls
Safe calls MUST keep inputs alive for their full native use, return owned snapshots of transient results, and release owned native resources exactly once with the matching destructor. No safe API may rely on callers to uphold unchecked pointer, handle or threading preconditions.

#### Scenario: Conversion fails partway through a native result
- **WHEN** conversion encounters an invalid count, an overflowing size, a missing required buffer or a decoding error after ownership transferred
- **THEN** it returns an error without reading outside valid storage or leaking or double-freeing the result
- **AND** native diagnostics needed by the caller survive cleanup.

#### Scenario: Concurrent loads and task misuse
- **WHEN** safe callers load engines concurrently or attempt to pass an engine of the wrong task
- **THEN** loads that share unsafe native initialization remain serialized, and invalid combinations are unrepresentable or rejected before unsafe use
- **AND** no new thread-sharing guarantee is inferred from a raw pointer type.
