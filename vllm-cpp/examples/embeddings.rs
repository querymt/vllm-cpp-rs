//! Embed a batch and compare its rows by cosine similarity.

use std::error::Error;
use std::path::PathBuf;

use clap::{ArgGroup, Parser};
use vllm_cpp::EmbeddingEngine;

#[derive(Parser)]
#[command(about = "Embed text and print pairwise cosine similarities")]
#[command(group(ArgGroup::new("source").required(true).args(
    if cfg!(feature = "hf") { &["model", "hf_repo"][..] } else { &["model"][..] }
)))]
struct Args {
    /// Local embedding checkpoint.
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
    /// One or more texts, in batch order.
    #[arg(required = true)]
    texts: Vec<String>,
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

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let engine = EmbeddingEngine::load(args.model_path()?)?;
    let result = engine.embed(&args.texts)?;
    println!(
        "{} embeddings x {} dimensions",
        result.n_embeddings(),
        result.dimension()
    );
    let norms: Vec<_> = result.rows().map(|row| dot(row, row).sqrt()).collect();
    for (i, a) in result.rows().enumerate() {
        for (j, b) in result.rows().enumerate().skip(i + 1) {
            let norm = norms[i] * norms[j];
            if norm > 0.0 && norm.is_finite() {
                println!("cosine({i}, {j}) = {:.6}", dot(a, b) / norm);
            } else {
                println!("cosine({i}, {j}) is undefined");
            }
        }
    }
    Ok(())
}
