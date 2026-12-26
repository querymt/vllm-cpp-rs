//! Continue IDs supplied by the selected checkpoint's tokenizer.

use std::path::PathBuf;

use clap::Parser;
use vllm_cpp::{Engine, SamplingParams};

#[derive(Parser)]
#[command(about = "Continue pre-tokenized input with a local model")]
struct Args {
    /// Local model directory or GGUF file.
    #[arg(long)]
    model: PathBuf,
    /// Model-specific prompt token IDs in order, not UTF-8 bytes.
    #[arg(required = true, num_args = 1..)]
    ids: Vec<i32>,
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(i32).range(1..))]
    max_tokens: i32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let engine = Engine::load(args.model)?;
    let params = SamplingParams::greedy().with_max_tokens(args.max_tokens);
    let result =
        engine.complete_tokens(&args.ids, &params, usize::try_from(args.max_tokens)?, true)?;
    println!("{}", serde_json::to_string(&result.token_ids)?);
    if let Some(completion) = result.completion {
        println!("{}", completion.text);
    }
    Ok(())
}
