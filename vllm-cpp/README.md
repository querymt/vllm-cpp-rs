# vllm-cpp

Safe Rust bindings for [vllm.cpp](https://github.com/localai-org/vllm.cpp) at `d2fae6120a75` (ABI 30).

Once the release candidate is available on crates.io, add it with:

```sh
cargo add 'vllm-cpp@=0.0.3-pre.2'
```

```rust,no_run
use vllm_cpp::{Device, Engine, HuggingFaceModel, ModelParams, SamplingParams};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = HuggingFaceModel::safetensors("Qwen/Qwen3-0.6B").resolve()?;
    let model = ModelParams::default().with_model_path(path)?.with_device(Device::Cpu);
    let engine = Engine::load_with_params(&model)?;
    let params = SamplingParams::greedy().with_max_tokens(32);
    println!("{}", engine.complete("The capital of France is", &params)?.text);
    Ok(())
}
```

For local models, `Engine::load(path)` accepts a model directory or standalone GGUF.
The default `hf` feature also provides `HuggingFaceModel::gguf(repo, filename)`.
Both Hub constructors support `.revision(...)`, use the normal hf-hub cache and
return local paths. Use `.offline(true)` for cache-only resolution. `resolve()`
now honors `HF_ENDPOINT`, and empty cached files count as missing in both modes.
Opt in to `resolve_with_cache_fallback()` to use
an already complete revision on transport failure; the result includes the
transport diagnostic when fallback occurs. Only this method adds revision
lookup deadlines (two seconds with a complete cache, otherwise 60 seconds).
`serde` adds `Engine::chat` for `serde_json::Value`; `chat_json` and
`chat_stream_json` need no optional dependencies.

Clone an `Engine` to submit requests concurrently. A `Request` keeps its engine
alive. Dropping it cancels unfinished work and joins delivery, deferring cleanup
when necessary to avoid a self-join. Logits processors run on sampling workers;
do not block on the same engine. A processor panic does not stop generation.

`TranscriptionEngine` can move between threads but requires exclusive access
(`Send`, not `Sync`). `EmbeddingEngine` and `VideoEngine` can be shared across
threads (`Send + Sync`). Each video handle serializes its generation calls.
Use a fresh, trusted video output directory: generation writes PPM frames and WAV
audio, can overwrite files and may leave partial output. It does not run ffmpeg.

The default build links bundled code statically. Use `dynamic-link` for shared
linking, or disable defaults and select `system` for an installed library.
If upgrading from 0.0.2 in `system` mode, replace the ABI 17 installation with
one built from the [ABI 30 pin](../CONTRIBUTING.md#updating-vllmcpp), then rebuild
the Rust application. Fallible loaders return `Error::AbiMismatch` if the loaded
library reports a different ABI; parameter defaults panic before calling the native
default constructor. For local-only bundled inference use
`--no-default-features --features bundled`.

## Examples

Run from the workspace root. The text and embedding examples accept `--model PATH`
or `--hf-repo OWNER/REPO` with optional `--hf-revision REV` and `--hf-file MODEL.gguf`.
Without `--hf-file`, the resolver selects a safetensors snapshot. Transcription
accepts a local or Hub Parakeet snapshot; video generation uses local checkpoints.

| Example | Command |
| --- | --- |
| Load once, complete, then stream | `cargo run -p vllm-cpp --example usage -- --model ./gemma` |
| One-shot or interactive completion/chat | `cargo run -p vllm-cpp --example cli -- --model ./gemma --chat --interactive --stream` |
| Continue model-specific token IDs | `cargo run -p vllm-cpp --example token_completion -- --model ./model --max-tokens 8 ID...` |
| Share one engine across threads | `cargo run -p vllm-cpp --example concurrent -- --model ./gemma` |
| Batch embeddings and compare rows | `cargo run -p vllm-cpp --example embeddings -- --model ./embed "a cat" "a dog"` |
| Transcribe a WAV with Parakeet | `cargo run -p vllm-cpp --example transcribe -- --model ./parakeet audio.wav` |
| Render MiniMax-H3 frames and audio | `cargo run -p vllm-cpp --example video_generate -- --dit dit.gguf --video-vae video.safetensors --audio-vae audio.safetensors --partition fl2va --encoder ./encoder --prompt "Waves on a shore" --output-dir ./render` |
| Print ffmpeg argv; add `--run` to mux | `cargo run -p vllm-cpp --example video_mux -- --frames './render/frame_%06d.ppm' --audio ./render/audio.wav --out clip.mp4` |

For repeated speculative statistics, pass `--interactive --stats` to `cli`
with `--speculative-config '{"method":"ngram","num_speculative_tokens":2}'`.
The counters are cumulative; each read needs the sole engine handle and a
native completion boundary. For Kimi/Nemotron-style pre-tokenized requests,
render the chat template and tokenize with the selected checkpoint first, then
pass the resulting IDs to `token_completion`. Do not reuse IDs from another model.

### Video

Existing H3 callers can omit `--family` and extras. Keep the matching H3
partition and conditioning assets (encoder and prompt, or prompt embeddings).
For keyframes use P6 PPM paths; `ref2va` accepts the reference flags for a PPM
image, a directory of numbered PPM frames, or PCM16 WAV as supported by native.

For LTX-2.5, omit `--partition` and pass the recipe and checkpoint class as
load extras. For example, with a matching distilled checkpoint and separate
assets:

```sh
cargo run -p vllm-cpp --example video_generate -- --family ltx-2.5 \
  --dit dit.safetensors --video-vae video-vae.safetensors --audio-vae audio-vae.safetensors \
  --prompt-embeds video.f32 --load-extra audio_prompt_embeds_path=audio.f32 \
  --load-extra pipeline_kind=distilled_two_stage --load-extra checkpoint_class=distilled \
  --load-extra upsampler_path=upsampler.safetensors --steps 0 --output-dir 'ltx render'
```

Use `--reference-video` for a recipe that accepts reference frames, with
`--gen-extra ref_video_strength=0.5` if needed. Image recipes that require
`image_crf=0` take it as `--gen-extra image_crf=0`; this selects the native
uncompressed path, not the native default H.264 round trip. Supported LoRAs
can be fused at load with `--load-extra lora_path=adapter.safetensors` and
`--load-extra lora_strength=0.75`. Runtime prompt tags are native behavior when
`--load-extra lora_dir=./adapters` is set and the recipe accepts them. Options
are forwarded unchanged; this pin silently ignores some unrecognized H3 load
keys, while LTX rejects unknown load keys. Device `accelerator` (legacy `cuda`
alias) is a native request, not proof CUDA ran.

Generation can leave partial files on failure. The example requires a fresh
output directory; neither the library nor the example launches an encoder or
deletes artifacts. `last_phase_log` copies the optional path, not its contents.
Use `video_mux` separately to inspect argv; only `--run` starts ffmpeg, which may
overwrite its destination. Full renders need local checkpoints, companion
assets and a native backend for the selected recipe; reduced fixture parity is
not trained-checkpoint qualification.

### Audio

`transcribe -- --model ./parakeet audio.wav` uses a local Parakeet safetensors
checkpoint. With a diarization-enabled build, use `transcribe -- --diarize
./sortformer.gguf audio.wav` for standalone segmentation. Add `--speakers
./sortformer.gguf` to an ASR command to call native joint transcription; use a
16 kHz mono PCM16 WAV with a standard 44-byte header for that path. At this pin,
the ASR directory may load for standalone transcription but leave the joint
context unset. Native can then return success with no utterances, which the
wrapper preserves. Positive speaker attribution is not verified.

Use `cargo run -p vllm-cpp --example synthesize -- --model ./checkpoint --inspect`
to inspect the resolved family, device, sample rate and reference requirement.
For IndexTTS, provide `--family indextts2 --text 'Hello' --language en
--reference-pcm reference.f32le --out speech.wav` with the original checkpoint
metadata and tokenizer, converted sibling safetensors (including conditioning
assets), and mono 16 kHz little-endian float32 PCM. For MiniMax-Music3, provide
`--family minimax-music3 --lyrics '[Verse] Morning light' --description 'Acoustic pop'
--duration 2 --steps 4 --seed 42 --out music.wav` with the complete modular checkpoint.
Omitting `--guidance` selects the native default; `--guidance 0` is explicit.
Check the resolved device rather than assuming `--accelerator` was granted:
this pin's IndexTTS loader reports CPU even when asked for an accelerator.
These waveform and speaker checks require local model assets and do not run in
ordinary offline tests. The examples do not download speech or diarizer assets.

### Text analysis

Run NER with a local GLiNER2.5 `BoundaryExtractor` checkpoint. This command uses
upstream's synthetic test fixture, not a trained model:

```sh
cargo run -p vllm-cpp --example text_analysis -- ner \
  --model vllm-cpp-sys/vllm.cpp/tests/vllm/models/fixtures/gliner2_e2e \
  --label person --label organization --threshold 0 --max-width 1 'john works at google'
```

For scoring, supply a local `CuaS1Forms` checkpoint directory with the weights
and JSON sidecar. The example does not download either file:

```sh
printf '%s\n' '{"context":"Confirm the color: red","options":["blue","red","green"]}' |
  cargo run -p vllm-cpp --example text_analysis -- decide --model "$VLLM_CPP_TEST_CUA_S1"
```

For SystemOne decisions, use a compatible checkpoint and pass its `state` and
`questions` body instead. The example returns native JSON unchanged. Trained
SystemOne/Tev1 checks need a local checkpoint; the offline suite uses synthetic
Tev1 weights to test decision and generation on the same handle.

## Tests

`cargo test --workspace` runs three offline tiers:

- **A:** Unit tests and model-free API checks (`safe_api`).
- **B:** Safe request lifecycle and a raw C ABI smoke test (`lifecycle`,
  `tiny_model_smoke`), using a generated tiny model.
- **C:** Embedding, transcription and mux checks against the pinned native
  submodule's fixtures (`fixtures`). Initialize the submodule before testing.

Run the ignored CPU tests with `cargo test -p vllm-cpp --test models -- --ignored`.
They resolve and cache pinned Gemma 3 270M weights through `hf`; the Qwen-specific
pretokenized check uses pinned Qwen3-0.6B. To use `VLLM_CPP_TEST_MODEL` for a local
checkpoint instead, filter the test names to match the checkpoint's family.

## Known limitations

On ABI 30, Vulkan generation with Qwen3-0.6B and pooling with the synthetic
Llama fixture matched direct C on an RTX 3090. This does not qualify every
model or device.

- Concurrent native `vllm_engine_load` calls can crash with a double free in
  `init_none_hash`. The safe crate serializes its loads. If mixing safe and raw
  calls, keep the raw loads from overlapping any other load.
- `complete_tokens` requires in-range IDs from the loaded model's tokenizer.
  Do not rely on Vulkan to reject invalid IDs; the embedding gather can read
  out of bounds.
- Forcing a token with `+inf` works only with greedy sampling. Non-greedy CPU and
  CUDA sampling produces `NaN` in native softmax and emits token ID 0.
- ABI 30 rejects text, token, and rendered-chat prompts that fill or exceed the
  effective context, leaving no room to generate. The bindings surface the
  native diagnostic without truncating the request.
- At this pin, blocking chat supports media on compatible models, but native
  streaming rejects processed media before delivering any events. Text-only
  streaming remains available.
- On ABI 30, Qwen3-0.6B greedy outputs matched direct C in serial, repeated,
  and batched runs on an RTX 3090 with `cuda`, `triton-aot`, and `cuda-cutlass`.
  One of the two CUTLASS prompts diverged late between serial and batched runs
  in both callers. Separate native BF16 cuBLASLt tests missed their tolerance;
  text parity does not guarantee numerical parity with CPU.
- Native async scheduling supplies empty token history to logits processors.
  The C model parameters do not expose an async-scheduling switch.
- Native parameter `Default` implementations panic on an ABI mismatch.
  Path-based loaders check and return an error before constructing defaults.
  If constructing parameters yourself for a system library, compare
  `abi_version()` and `expected_abi_version()` first.
- ABI 30 Metal ran Qwen3-0.6B with coherent output and occasional differences
  between serial and concurrent callers. `Auto` can fall back to CPU; neither
  the C API nor `Device` can require Metal.
- MLX 0.31.2 deploys in both bundled modes but returns corrupt output on
  repeated and concurrent requests in both C and Rust despite status 0. See
  [backend evidence](../vllm-cpp-sys/README.md#known-limitations) and
  [MLX deployment](../vllm-cpp-sys/README.md#mlx-runtime).
