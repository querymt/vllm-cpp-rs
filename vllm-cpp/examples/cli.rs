//! One-shot or interactive text generation. Chat uses the model's template.

use std::error::Error;
use std::io::{self, Write};
use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser};
use serde_json::{json, Value};
use vllm_cpp::{
    Engine, FinishReason, ModelParams, SamplingParams, StreamControl, StructuredOutput,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
#[command(about = "Complete text or chat with a local or Hugging Face model")]
#[command(group(ArgGroup::new("source").required(true).args(
    if cfg!(feature = "hf") { &["model", "hf_repo"][..] } else { &["model"][..] }
)))]
#[command(group(ArgGroup::new("constraint").args(["choice", "regex", "json_schema"])))]
#[allow(
    clippy::struct_excessive_bools,
    reason = "these are independent CLI flags"
)]
struct Cli {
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
    /// Run one prompt. Omit in interactive mode.
    #[arg(
        short,
        long,
        required_unless_present = "interactive",
        conflicts_with = "interactive"
    )]
    prompt: Option<String>,
    /// Read one prompt per line, until EOF. Chat retains the conversation.
    #[arg(short, long)]
    interactive: bool,
    /// Use the model's chat template instead of continuing the prompt verbatim.
    #[arg(long)]
    chat: bool,
    /// Print text as it arrives.
    #[arg(long)]
    stream: bool,
    /// Allowed output (repeatable; completion only).
    #[arg(long, conflicts_with = "chat")]
    choice: Vec<String>,
    /// Constrain output with a regex (completion only).
    #[arg(long, conflicts_with = "chat")]
    regex: Option<String>,
    /// Read a JSON Schema from this file and constrain output to it.
    #[arg(long)]
    json_schema: Option<PathBuf>,
    /// Native speculative decoding configuration, as JSON.
    #[arg(long)]
    speculative_config: Option<String>,
    /// Native KV-cache storage dtype.
    #[arg(long)]
    kv_cache_dtype: Option<String>,
    /// Print cumulative speculative counters after each blocking completion.
    #[arg(long, conflicts_with_all = ["chat", "stream", "stop"])]
    stats: bool,
    #[command(flatten)]
    sampling: Sampling,
}

#[derive(Args)]
struct Sampling {
    #[arg(long, default_value_t = 128, value_parser = clap::value_parser!(i32).range(1..))]
    max_tokens: i32,
    /// Use zero for greedy decoding.
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 0)]
    top_k: i32,
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,
    #[arg(long, default_value_t = 1.0)]
    repetition_penalty: f32,
    #[arg(long)]
    seed: Option<i64>,
    /// Stop before emitting this string (repeatable).
    #[arg(long)]
    stop: Vec<String>,
}

impl Cli {
    fn model_path(&self) -> Result<PathBuf> {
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

    fn completion_params(&self, schema: Option<&Value>) -> Result<SamplingParams> {
        let s = &self.sampling;
        let mut params = SamplingParams::default()
            .with_max_tokens(s.max_tokens)
            .with_temperature(s.temperature)
            .with_top_p(s.top_p)
            .with_top_k(s.top_k)
            .with_min_p(s.min_p)
            .with_repetition_penalty(s.repetition_penalty)
            .with_seed(s.seed.map(|seed| u64::from_ne_bytes(seed.to_ne_bytes())));
        for stop in &s.stop {
            params = params.with_stop(stop)?;
        }
        let constraint = if !self.choice.is_empty() {
            Some(StructuredOutput::Choice(self.choice.clone()))
        } else if let Some(regex) = &self.regex {
            Some(StructuredOutput::Regex(regex.clone()))
        } else {
            schema.map(|schema| StructuredOutput::JsonSchema(schema.to_string()))
        };
        if let Some(constraint) = constraint {
            params = params.with_structured_output(constraint)?;
        }
        Ok(params)
    }

    fn chat_request(&self, messages: &[Value], schema: Option<&Value>) -> Value {
        let s = &self.sampling;
        let mut request = json!({
            "messages": messages,
            "max_tokens": s.max_tokens,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "min_p": s.min_p,
            "repetition_penalty": s.repetition_penalty,
            "stop": s.stop,
        });
        if let Some(seed) = s.seed {
            request["seed"] = json!(seed);
        }
        if let Some(schema) = schema {
            request["response_format"] = json!({
                "type": "json_schema", "json_schema": { "name": "output", "schema": schema }
            });
        }
        request
    }
}

fn write_delta(out: &mut impl Write, delta: &str) -> io::Result<()> {
    out.write_all(delta.as_bytes())?;
    out.flush()
}

fn complete(engine: &Engine, params: &SamplingParams, prompt: &str, stream: bool) -> Result<()> {
    if !stream {
        let output = engine.complete(prompt, params)?;
        if matches!(
            output.finish_reason,
            Some(FinishReason::Error | FinishReason::Abort)
        ) {
            return Err(format!("generation ended with {:?}", output.finish_reason).into());
        }
        println!("{}", output.text);
        return Ok(());
    }
    let mut out = io::stdout().lock();
    let mut written = Ok(());
    engine.complete_stream(prompt, params, |event| {
        written = write_delta(&mut out, &event.delta);
        if written.is_ok() {
            StreamControl::Continue
        } else {
            StreamControl::Stop
        }
    })?;
    written?;
    writeln!(out)?;
    Ok(())
}

fn chat(engine: &Engine, request: &Value, stream: bool) -> Result<String> {
    let request = request.to_string();
    if !stream {
        let response: Value = serde_json::from_str(&engine.chat_json(&request)?)?;
        let text = response["choices"][0]["message"]["content"]
            .as_str()
            .ok_or("chat response has no message content")?;
        println!("{text}");
        return Ok(text.to_owned());
    }

    let mut out = io::stdout().lock();
    let mut text = String::new();
    let mut result: Result<()> = Ok(());
    engine.chat_stream_json(&request, |event| {
        if event.finished {
            return StreamControl::Continue;
        }
        result = (|| {
            let chunk: Value = serde_json::from_str(&event.delta)?;
            if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
                write_delta(&mut out, delta)?;
                text.push_str(delta);
            }
            Ok(())
        })();
        if result.is_ok() {
            StreamControl::Continue
        } else {
            StreamControl::Stop
        }
    })?;
    result?;
    writeln!(out)?;
    Ok(text)
}

fn main() -> Result<()> {
    let args = Cli::parse();
    let schema = args
        .json_schema
        .as_ref()
        .map(|path| -> Result<Value> { Ok(serde_json::from_reader(std::fs::File::open(path)?)?) })
        .transpose()?;
    let actual = vllm_cpp::abi_version();
    let expected = vllm_cpp::expected_abi_version();
    if actual != expected {
        return Err(vllm_cpp::Error::AbiMismatch { expected, actual }.into());
    }
    let mut model = ModelParams::default().with_model_path(args.model_path()?)?;
    if let Some(config) = &args.speculative_config {
        model = model.with_speculative_config(config)?;
    }
    if let Some(dtype) = &args.kv_cache_dtype {
        model = model.with_kv_cache_dtype(dtype)?;
    }
    let mut engine = Engine::load_with_params(&model)?;
    let params = if args.chat {
        None
    } else {
        Some(args.completion_params(schema.as_ref())?)
    };
    let mut messages = Vec::new();
    let mut run = |prompt: &str| -> Result<()> {
        if let Some(params) = &params {
            complete(&engine, params, prompt, args.stream)?;
            if args.stats {
                let counters = engine.speculative_acceptance()?;
                eprintln!(
                    "drafts proposed: {}, accepted: {}, drafted steps: {}",
                    counters.drafts_proposed,
                    counters.drafts_accepted,
                    counters.drafted_request_steps
                );
            }
        } else {
            messages.push(json!({"role": "user", "content": prompt}));
            let request = args.chat_request(&messages, schema.as_ref());
            let answer = chat(&engine, &request, args.stream)?;
            messages.push(json!({"role": "assistant", "content": answer}));
        }
        Ok(())
    };

    if let Some(prompt) = &args.prompt {
        return run(prompt);
    }
    let stdin = io::stdin();
    let mut prompt = String::new();
    loop {
        eprint!("> ");
        io::stderr().flush()?;
        prompt.clear();
        if stdin.read_line(&mut prompt)? == 0 {
            break;
        }
        let prompt = prompt.trim_end_matches(['\r', '\n']);
        if !prompt.is_empty() {
            run(prompt)?;
        }
    }
    Ok(())
}
