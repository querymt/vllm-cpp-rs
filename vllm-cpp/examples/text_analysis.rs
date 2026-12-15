//! Named entity recognition and native decision/scoring with local checkpoints.

use std::io::{self, Read as _};
use std::path::PathBuf;

use clap::Parser;
use vllm_cpp::{Engine, NerEngine};

#[derive(Parser)]
#[command(about = "Run named entity recognition or native JSON decisions")]
enum Command {
    /// Recognize entities with a GLiNER2.5 `BoundaryExtractor` checkpoint.
    Ner {
        #[arg(long)]
        model: PathBuf,
        /// Entity label; repeat to recognize more than one type.
        #[arg(long, required = true)]
        label: Vec<String>,
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
        #[arg(long, default_value_t = 0)]
        max_width: u32,
        text: String,
    },
    /// Read native `SystemOne` or `CuaS1Forms` request JSON from stdin.
    Decide {
        #[arg(long)]
        model: PathBuf,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Command::parse() {
        Command::Ner {
            model,
            label,
            threshold,
            max_width,
            text,
        } => {
            let mut engine = NerEngine::load(model)?;
            let labels: Vec<_> = label.iter().map(String::as_str).collect();
            for entity in engine.recognize(&text, &labels, threshold, max_width)? {
                println!("{entity:?}");
            }
        }
        Command::Decide { model } => {
            let mut request = String::new();
            io::stdin().read_to_string(&mut request)?;
            println!("{}", Engine::load(model)?.decide_json(&request)?);
        }
    }
    Ok(())
}
