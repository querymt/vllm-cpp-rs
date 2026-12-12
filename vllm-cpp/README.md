# vllm-cpp

Safe Rust bindings for [vllm.cpp](https://github.com/mudler/vllm.cpp) v0.0.2 (ABI 17).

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
return local paths. `serde` adds `Engine::chat` for `serde_json::Value`;
`chat_json` and `chat_stream_json` need no optional dependencies.

Clone an `Engine` to submit requests concurrently. A `Request` keeps its engine
alive. Dropping it cancels unfinished work and joins delivery, deferring cleanup
when necessary to avoid a self-join. Logits processors run on sampling workers;
do not block on the same engine. A processor panic does not stop generation.

Transcription, embedding and video engines are separate, thread-local owners.
Use a fresh, trusted video output directory: generation writes PPM frames and WAV
audio, can overwrite files and may leave partial output. It does not run ffmpeg.

The default build links bundled code statically. Use `dynamic-link` for shared
linking, or disable defaults and select `system` for an installed library.
For local-only bundled inference use `--no-default-features --features bundled`.
Parameter defaults require a matching native ABI; check `abi_version()` against
`expected_abi_version()` before constructing them with a system library.
