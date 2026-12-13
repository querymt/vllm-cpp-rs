//! Transcribe a WAV file with a Parakeet checkpoint.

use std::error::Error;
use std::path::PathBuf;

use clap::{ArgGroup, Parser};
use vllm_cpp::{TranscriptionEngine, TranscriptionInput, TranscriptionParams};

#[derive(Parser)]
#[command(about = "Transcribe a WAV file with Parakeet")]
#[command(group(ArgGroup::new("source").required(true).args(
    if cfg!(feature = "hf") { &["model", "hf_repo"][..] } else { &["model"][..] }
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
    let mut engine = TranscriptionEngine::load(args.model_path()?)?;
    let params =
        TranscriptionParams::default().with_input(TranscriptionInput::WavFile(&args.wav))?;
    let result = engine.transcribe(&params)?;
    println!("Token IDs: {:?}", result.token_ids);
    if let Some(text) = result.text {
        println!("{text}");
    }
    Ok(())
}
