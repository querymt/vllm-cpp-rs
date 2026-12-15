//! Inspect a local speech checkpoint or synthesize a WAV.

use std::path::PathBuf;

use clap::Parser;
use vllm_cpp::{SpeechDevice, SpeechEngine, SpeechModelParams, SpeechParams};

#[derive(Parser)]
struct Args {
    /// Local speech or music checkpoint directory.
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    family: Option<String>,
    #[arg(long)]
    accelerator: bool,
    /// Inspect capabilities without synthesizing.
    #[arg(long, conflicts_with = "out")]
    inspect: bool,
    #[arg(long, required_unless_present = "inspect")]
    out: Option<PathBuf>,
    #[arg(long)]
    text: Option<String>,
    #[arg(long)]
    language: Option<String>,
    /// Raw mono 16 kHz, little-endian f32 reference audio.
    #[arg(long)]
    reference_pcm: Option<PathBuf>,
    #[arg(long)]
    lyrics: Option<String>,
    #[arg(long)]
    description: Option<String>,
    #[arg(long, default_value_t = 0.0)]
    duration: f64,
    #[arg(long, default_value_t = 0)]
    steps: i32,
    #[arg(long)]
    guidance: Option<f64>,
    #[arg(long, default_value_t = 0)]
    seed: i64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut model = SpeechModelParams::new(&args.model);
    model.family = args.family.as_deref();
    if args.accelerator {
        model.device = SpeechDevice::Accelerator;
    }
    let mut engine = SpeechEngine::load(&model)?;
    eprintln!(
        "{}: {} Hz, {:?}, reference required: {}",
        engine.family(),
        engine.sample_rate(),
        engine.device(),
        engine.requires_reference_audio()
    );
    if args.inspect {
        return Ok(());
    }
    let pcm = args.reference_pcm.map(std::fs::read).transpose()?;
    let pcm = pcm.as_deref().map(decode_pcm).transpose()?;
    let audio = engine.synthesize(&SpeechParams {
        text: args.text.as_deref(),
        language: args.language.as_deref(),
        reference: pcm.as_deref().map(|samples| (samples, 16_000)),
        lyrics: args.lyrics.as_deref(),
        description: args.description.as_deref(),
        audio_duration_s: args.duration,
        num_inference_steps: args.steps,
        guidance_scale: args.guidance,
        seed: args.seed,
    })?;
    std::fs::write(args.out.ok_or("missing output path")?, audio.wav)?;
    Ok(())
}

fn decode_pcm(bytes: &[u8]) -> Result<Vec<f32>, &'static str> {
    let samples = bytes.chunks_exact(4);
    if !samples.remainder().is_empty() {
        return Err("reference PCM must contain whole f32 samples");
    }
    Ok(samples
        .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .collect())
}
