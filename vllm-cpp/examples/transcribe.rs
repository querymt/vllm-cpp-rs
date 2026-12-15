//! Transcribe a WAV file with a Parakeet checkpoint.

use std::error::Error;
use std::path::PathBuf;

use clap::{ArgGroup, Parser};
use vllm_cpp::{DiarizationEngine, TranscriptionEngine, TranscriptionInput, TranscriptionParams};

#[derive(Parser)]
#[command(about = "Transcribe a WAV file with Parakeet")]
#[command(group(ArgGroup::new("source").required(true).args(
    if cfg!(feature = "hf") { &["model", "hf_repo", "diarize"][..] } else { &["model", "diarize"][..] }
)))]
struct Args {
    /// Local Parakeet model directory.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Hugging Face Parakeet model repository (owner/name).
    #[cfg(feature = "hf")]
    #[arg(long)]
    hf_repo: Option<String>,
    #[cfg(feature = "hf")]
    #[arg(long, requires = "hf_repo")]
    hf_revision: Option<String>,
    /// Segment speakers instead of transcribing, using a local diarization GGUF.
    #[arg(long)]
    diarize: Option<PathBuf>,
    /// Add attribution using a distinct local diarizer; native output may be empty.
    #[arg(long, conflicts_with = "diarize")]
    speakers: Option<PathBuf>,
    /// Input WAV file.
    wav: PathBuf,
}

impl Args {
    fn model_path(&self) -> Result<PathBuf, Box<dyn Error>> {
        #[cfg(feature = "hf")]
        if let Some(repo) = &self.hf_repo {
            let mut model = vllm_cpp::HuggingFaceModel::safetensors(repo);
            if let Some(revision) = &self.hf_revision {
                model = model.revision(revision);
            }
            return Ok(model.resolve()?);
        }
        self.model
            .clone()
            .ok_or_else(|| "missing model source".into())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let audio = TranscriptionInput::WavFile(&args.wav);
    if let Some(model) = &args.diarize {
        let mut engine = DiarizationEngine::load(model)?;
        for segment in engine.diarize(audio)? {
            println!(
                "{}\t{:.3}\t{:.3}",
                segment.speaker, segment.start, segment.end
            );
        }
        return Ok(());
    }
    let mut engine = TranscriptionEngine::load(args.model_path()?)?;
    if let Some(model) = &args.speakers {
        let mut diarizer = DiarizationEngine::load(model)?;
        for utterance in engine.transcribe_and_diarize(&mut diarizer, audio)? {
            println!("{utterance:?}");
        }
        return Ok(());
    }
    let params = TranscriptionParams::default().with_input(audio)?;
    let result = engine.transcribe(&params)?;
    println!("Token IDs: {:?}", result.token_ids);
    if let Some(text) = result.text {
        println!("{text}");
    }
    Ok(())
}
