# Text analysis

## Purpose

Let applications extract labeled spans and submit architecture-specific decisions through safe Rust without reconstructing native allocations or schemas.

## ADDED Requirements

### Requirement: Zero-shot entity recognition
The safe API SHALL accept input text, caller-supplied labels, threshold and maximum span width for GLiNER. It SHALL preserve native ordering, text, label, character and token offsets, and confidence for every returned entity.

#### Scenario: Non-ASCII input and empty results
- **WHEN** a supported model extracts entities from multilingual text
- **THEN** the returned character and token spans match the C result without treating character positions as Rust byte indices
- **AND** a successful call with no matches yields an empty collection, not an error.

#### Scenario: Invalid inputs
- **WHEN** a label contains an embedded NUL or a list length cannot fit the C count
- **THEN** the safe call fails before submission rather than truncating any input.

### Requirement: Native decision and scoring dispatch
The safe API SHALL expose the pinned decision operation as a JSON request and owned JSON response. It MUST preserve architecture-specific payloads and native diagnostics rather than treating decisions as embeddings or inventing a general reranking schema.

#### Scenario: Decision and scoring models
- **WHEN** valid requests target a supported SystemOne model or a CuaS1Forms scoring model
- **THEN** each result retains the shape, scores and usage fields returned by its native task
- **AND** the response remains valid after another call or destruction of the engine.

#### Scenario: Unsupported operation
- **WHEN** a caller supplies malformed JSON or selects an unsupported task for a loaded model
- **THEN** the request fails with the corresponding error and never silently falls back to chat or embedding.

#### Scenario: Generation-capable decision model
- **WHEN** a Tev1 engine supports both generation and decisions
- **THEN** callers can use its supported operations without a duplicate load or a global restriction on unrelated engine families.
