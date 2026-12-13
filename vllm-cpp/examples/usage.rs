//! Load once, then try the same prompt with blocking and streaming completion.

use std::error::Error;
use std::io::{self, Write};
use std::path::PathBuf;

use clap::{ArgGroup, Parser};
use vllm_cpp::{Engine, SamplingParams, StreamControl};

#[derive(Parser)]
#[command(about = "Run a blocking and a streaming completion")]
#[command(group(ArgGroup::new("source").required(true).args(
    if cfg!(feature = "hf") { &["model", "hf_repo"][..] } else { &["model"][..] }
)))]
struct Args {
    /// Local model directory or standalone GGUF.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Hugging Face model repository (owner/name).
    #[cfg(feature = "hf")]
    #[arg(long)]
    hf_repo: Option<String>,
    #[cfg(feature = "hf")]
    #[arg(long, requires = "hf_repo")]
    hf_revision: Option<String>,
    /// Standalone GGUF in the repository; omit for safetensors.
    #[cfg(feature = "hf")]
    #[arg(long, requires = "hf_repo")]
    hf_file: Option<String>,
    #[arg(long, default_value = "The Moon orbits")]
    prompt: String,
}

impl Args {
    fn model_path(&self) -> Result<PathBuf, Box<dyn Error>> {
        #[cfg(feature = "hf")]
        if let Some(repo) = &self.hf_repo {
            use vllm_cpp::HuggingFaceModel;
            let mut model = match &self.hf_file {
                Some(file) => HuggingFaceModel::gguf(repo, file),
                None => HuggingFaceModel::safetensors(repo),
            };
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
    let engine = Engine::load(args.model_path()?)?;
    let params = SamplingParams::greedy().with_max_tokens(16);
    let result = engine.complete(&args.prompt, &params)?;
    println!("Blocking: {} ({:?})", result.text, result.finish_reason);

    print!("Streaming: ");
    let mut stdout = io::stdout().lock();
    let mut written = Ok(());
    engine.complete_stream(&args.prompt, &params, |event| {
        written = stdout
            .write_all(event.delta.as_bytes())
            .and_then(|()| stdout.flush());
        if written.is_ok() {
            StreamControl::Continue
        } else {
            StreamControl::Stop
        }
    })?;
    written?;
    writeln!(stdout)?;
    Ok(())
}
