# Audio tasks

## Purpose

Give Rust callers owned speech and music output, speaker intervals and speaker-attributed transcripts while retaining standalone transcription.

## ADDED Requirements

### Requirement: Speech engine capabilities
The safe API SHALL own synthesis engines separately from text and transcription engines. Callers MUST be able to select or auto-detect a family and query the resolved family, sample rate, reference-audio requirement and device.

#### Scenario: Explicit device or family
- **WHEN** a caller requests an incompatible family or an accelerator unavailable to the native implementation
- **THEN** the native error is surfaced without Rust substituting CPU or a different model.

### Requirement: Speech and music output
Synthesis SHALL support IndexTTS reference audio, text and language, and MiniMax Music3 lyrics, description, duration and native generation controls. Results MUST retain planar samples, rate, channel count, samples per channel and binary WAV data.

#### Scenario: Defaults and explicit controls
- **WHEN** a caller omits guidance on one request and explicitly passes zero on another
- **THEN** native code receives distinct presence states and the specified seed, duration and step count.

#### Scenario: Successful multi-channel synthesis
- **WHEN** a result supplies two channels and N samples per channel
- **THEN** Rust returns 2N channel-major samples and the exact declared WAV bytes including embedded zeroes, independently usable after the engine is dropped.

#### Scenario: Required reference missing
- **WHEN** a model that requires reference audio rejects a request without it
- **THEN** the call returns the diagnostic, not an empty success or invented reference signal.

### Requirement: Speaker segmentation and attribution
The safe API SHALL expose diarization of WAV paths and mono 16 kHz floating-point PCM, and joint transcription with a distinct compatible ASR engine for both inputs. Output MUST preserve native order and timing, speaker IDs and, for attributed utterances, owned text and confidence.

#### Scenario: Same audio supplied two ways
- **WHEN** a compatible diarizer processes a WAV file or equivalent PCM
- **THEN** both entry points expose speaker segments matching their respective native calls, including a valid empty result for a successful zero-segment response.

#### Scenario: Attributed transcript
- **WHEN** a matching ASR engine and diarizer process audio jointly
- **THEN** each utterance is usable after both engines are dropped and neither owner is freed by the combined operation.

#### Scenario: Native support disabled
- **WHEN** the installed or bundled library supplies only diarization stubs
- **THEN** loading fails with the native unsupported diagnostic, status-bearing raw calls return the pinned invalid-argument status, and ordinary transcription remains available.
