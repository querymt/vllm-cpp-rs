# Model configuration and generation

## Purpose

Give existing Rust callers access to the pinned engine's new model controls and chat behavior without replacing familiar text and streaming APIs.

## ADDED Requirements

### Requirement: Faithful model controls
The safe API SHALL expose weight offload configuration, sliding-window control, language-only mode, per-modality limits, projector path and KV-cache dtype with native defaults and the existing parameter builder style. It MUST distinguish absence from explicit values where upstream does.

#### Scenario: Settings survive a move or clone
- **WHEN** a caller sets all six fields, clones the parameters, replaces one value and drops the original
- **THEN** the engine sees the intended independent settings, including the unmodified offload and KV-transfer configurations, with no dangling strings.

#### Scenario: Explicit settings differ from defaults
- **WHEN** a caller selects default, enabled or disabled window behavior or supplies a specific cache dtype
- **THEN** each supported state reaches native code with the correct polarity and unsupported values are not silently replaced with defaults.

### Requirement: Model resolution and retained operations
The safe crate SHALL preserve local and default-on Hugging Face model loading, blocking and streaming completion, token input, structured output, embeddings, transcription, and request submission, cancellation and waiting. Local paths and raw JSON MUST remain usable without optional Rust integrations.

#### Scenario: Local or pinned model
- **WHEN** a consumer loads a local model without `hf`, or uses the default resolver with a pinned GGUF or Safetensors revision
- **THEN** generation uses the selected model and offline mode never substitutes a network request for a cache miss.

#### Scenario: Early stop, cancellation and callback panic
- **WHEN** a streaming callback stops, a request is cancelled while active, or a Rust callback panics
- **THEN** the documented outcome or error is observable, native code never receives unwinding, and callback state and its engine remain valid through teardown.

#### Scenario: Context limit reached
- **WHEN** text, token input or rendered chat exceeds the pinned engine's accepted context budget, including an exactly full prompt with no space to generate
- **THEN** the caller observes the native refusal without silent truncation, and a subsequent valid request remains usable.

### Requirement: Multimodal and template-aware chat
Blocking and streaming chat SHALL forward the request, including media parts, template arguments, tool selections and reasoning options, to the corresponding native operation. The optional `serde` path MUST preserve the same semantics as raw JSON. The binding MUST NOT drop media, substitute a blocking call for streaming or simulate stream events.

#### Scenario: Blocking multimodal chat
- **WHEN** a compatible model receives supported media and text within the configured limits with any required projector supplied
- **THEN** blocking chat returns the result of native `vllm_chat` for the complete request.

#### Scenario: Native refusal of multimodal streaming
- **WHEN** the same valid media request is submitted to streaming chat and the pinned `vllm_chat_stream` rejects it
- **THEN** Rust returns the native `VLLM_ERR_RUNTIME` and its diagnostic about unsupported multimodal streaming
- **AND** the caller receives zero callbacks, including no synthetic completion event.

#### Scenario: Text streaming remains available
- **WHEN** a caller streams a supported text-only request on the same engine after the media refusal
- **THEN** Rust delivers the native text stream and its normal termination without requiring a reload.

#### Scenario: Invalid request or omitted field
- **WHEN** the native interface refuses a modality, over-limit input or reserved template override
- **THEN** Rust conveys the error instead of stripping input or retrying as text-only
- **AND** an omitted template setting remains absent rather than being supplied by Rust.

### Requirement: Speculative decoding counters
The safe generation API SHALL expose cumulative snapshots of drafts proposed, drafts accepted and drafted request steps for an engine. It SHALL retain native speculative configuration support without limiting the input to one algorithm.

#### Scenario: Idle and repeated reads
- **WHEN** counters are read on a new non-speculative generation engine and again without activity
- **THEN** both snapshots contain native zero counts, and reading does not reset them.

#### Scenario: Speculative work completes
- **WHEN** a supported speculative workload runs between two reads
- **THEN** callers can compute deltas from independent snapshots without fabricated acceptance percentages or a per-request attribution guarantee.
