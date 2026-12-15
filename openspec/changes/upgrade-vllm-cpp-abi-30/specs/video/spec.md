# Video generation

## Purpose

Let applications use MiniMax H3 and LTX-2.5 through a common video API without losing model-specific controls or existing mux workflows.

## ADDED Requirements

### Requirement: Model family and options
The safe API SHALL support auto-detection and explicit family selection, a resolved family query, independent load and generation options, and upstream device semantics. It MUST NOT identify a generic accelerator selection as proof of CUDA execution.

#### Scenario: Existing H3 application
- **WHEN** a caller uses existing H3 settings without optional extras
- **THEN** native defaults remain in effect, the family is identifiable, and the frame and audio results remain consumable by the mux argument helper.

#### Scenario: Family-specific options
- **WHEN** a caller supplies supported LTX recipe or reference options, or native video LoRA options at load and generation
- **THEN** each key is paired with its exact value at the requested stage and the supplied data stays valid through native use.

#### Scenario: Conflicting or unsupported settings
- **WHEN** the requested family, partition settings or extras conflict with the checkpoint or native constraints
- **THEN** the binding forwards the supplied keys unchanged, never drops a key itself or switches families, and returns the native outcome, including any refusal or conflict diagnostic
- **AND** at this pin H3 ignores unrecognized load extras, LTX rejects them, and both reject unknown render options.

### Requirement: Owned phase diagnostics
The safe interface SHALL expose the native last phase-log path as an independent snapshot, preserving absence. A subsequent render or concurrent query MUST NOT invalidate a previously returned value.

#### Scenario: No log then repeated generations
- **WHEN** a caller queries before a log exists, then captures a path after a logged render and starts another render
- **THEN** the initial query reports no log and the previously captured path remains unchanged, even if its file contents later change.

#### Scenario: Generation overlaps a query
- **WHEN** callers share a video engine and query its log while a render updates it
- **THEN** each query observes a valid complete snapshot or absence, never an invalidated native string.

### Requirement: Explicit filesystem effects
The library SHALL keep generation outputs and mux argument construction distinct. It MUST NOT launch an encoder or delete output files as a side effect of constructing or dropping a result.

#### Scenario: Mux preparation with spaces in paths
- **WHEN** a caller prepares mux arguments for paths containing spaces
- **THEN** the returned argument boundaries match native output, no process is spawned, and existing artifacts remain available.
