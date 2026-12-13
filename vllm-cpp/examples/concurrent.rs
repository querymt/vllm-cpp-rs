//! Share a single model across several request threads.

use std::error::Error;
use std::path::PathBuf;
use std::thread;

use clap::{ArgGroup, Parser};
use vllm_cpp::{Engine, SamplingParams};

#[derive(Parser)]
#[command(about = "Run concurrent completions on one engine")]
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
    let engine = Engine::load(Args::parse().model_path()?)?;
    let params = SamplingParams::greedy().with_max_tokens(8);
    thread::scope(|scope| -> Result<(), Box<dyn Error>> {
        let workers = [
            "The Sun is a",
            "The Moon orbits",
            "The capital of France is",
        ]
        .into_iter()
        .map(|prompt| {
            let engine = engine.clone();
            let params = &params;
            scope.spawn(move || {
                engine
                    .complete(prompt, params)
                    .map(|result| (prompt, result))
            })
        })
        .collect::<Vec<_>>();
        for worker in workers {
            let (prompt, result) = worker.join().map_err(|_| "completion thread panicked")??;
            println!("{prompt}{} ({:?})", result.text, result.finish_reason);
        }
        Ok(())
    })
}
