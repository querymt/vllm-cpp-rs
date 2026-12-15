//! Render MiniMax-H3 or LTX-2.5 frames and audio without launching an encoder.

use std::error::Error;
use std::path::PathBuf;

use clap::{ArgGroup, Parser, ValueEnum};
use vllm_cpp::{VideoDevice, VideoEngine, VideoModelParams, VideoParams, VideoPartition};

#[derive(Parser)]
#[command(about = "Generate video and audio from local H3 or LTX-2.5 checkpoints")]
#[command(group(ArgGroup::new("conditioning").required(true).args(["encoder", "prompt_embeds"])))]
struct Args {
    /// Local `DiT` weights (GGUF, safetensors, or a shard directory).
    #[arg(long)]
    dit: PathBuf,
    #[arg(long, requires = "prompt")]
    encoder: Option<PathBuf>,
    #[arg(long, requires = "encoder")]
    tokenizer: Option<PathBuf>,
    /// Precomputed prompt embeddings instead of an encoder and prompt.
    #[arg(long, conflicts_with = "prompt")]
    prompt_embeds: Option<PathBuf>,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    video_vae: PathBuf,
    #[arg(long)]
    video_vae_config: Option<PathBuf>,
    #[arg(long)]
    audio_vae: PathBuf,
    #[arg(long)]
    audio_vae_config: Option<PathBuf>,
    /// Native family name; omit for artifact detection.
    #[arg(long)]
    family: Option<String>,
    /// H3 partition matching the checkpoint. Omit for LTX.
    #[arg(long, value_enum)]
    partition: Option<Partition>,
    /// Native load setting, e.g. `pipeline_kind=distilled_two_stage` or `lora_path=adapter.safetensors`.
    #[arg(long, value_parser = extra)]
    load_extra: Vec<(String, String)>,
    /// Native per-render setting, e.g. `image_crf=0` on an LTX image recipe.
    #[arg(long, value_parser = extra)]
    gen_extra: Vec<(String, String)>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    #[arg(long)]
    dequant_bf16: bool,
    #[arg(long)]
    fp4_resident: bool,
    /// Fresh output directory in an existing parent.
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(i32).range(1..))]
    width: i32,
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(i32).range(1..))]
    height: i32,
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(i32).range(2..))]
    frames: i32,
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(i32).range(0..))]
    steps: i32,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long)]
    first_frame: Option<PathBuf>,
    #[arg(long)]
    last_frame: Option<PathBuf>,
    #[arg(long)]
    reference_image: Option<PathBuf>,
    #[arg(long)]
    reference_video: Option<PathBuf>,
    #[arg(long)]
    reference_audio: Option<PathBuf>,
    #[arg(long)]
    noise_augmentation: Option<f32>,
}

#[derive(Clone, ValueEnum)]
enum Partition {
    Fl2va,
    Ref2va,
}

#[derive(Clone, ValueEnum)]
enum Device {
    Cpu,
    #[value(alias = "cuda")]
    Accelerator,
}

fn extra(input: &str) -> Result<(String, String), &'static str> {
    let (key, value) = input.split_once('=').ok_or("expected KEY=VALUE")?;
    if key.is_empty() {
        return Err("expected a nonempty key");
    }
    Ok((key.to_owned(), value.to_owned()))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let mut model = VideoModelParams::default()
        .with_dit_path(args.dit)?
        .with_video_vae_path(args.video_vae)?
        .with_audio_vae_path(args.audio_vae)?
        .with_device(match args.device {
            Device::Cpu => VideoDevice::Cpu,
            Device::Accelerator => VideoDevice::Accelerator,
        })
        .with_dequant_bf16(args.dequant_bf16)
        .with_fp4_resident(args.fp4_resident);
    if let Some(family) = args.family {
        model = model.with_family(family)?;
    }
    if let Some(partition) = args.partition {
        model = model.with_partition(match partition {
            Partition::Fl2va => VideoPartition::Fl2va,
            Partition::Ref2va => VideoPartition::Ref2va,
        });
    }
    for (key, value) in args.load_extra {
        model = model.with_extra(key, value)?;
    }
    if let Some(path) = args.encoder {
        model = model.with_encoder_path(path)?;
    }
    if let Some(path) = args.tokenizer {
        model = model.with_tokenizer_path(path)?;
    }
    if let Some(path) = args.prompt_embeds {
        model = model.with_prompt_embeds_path(path)?;
    }
    if let Some(path) = args.video_vae_config {
        model = model.with_video_vae_config_path(path)?;
    }
    if let Some(path) = args.audio_vae_config {
        model = model.with_audio_vae_config_path(path)?;
    }

    let mut params = VideoParams::default()
        .with_output_dir(&args.output_dir)?
        .with_dimensions(args.width, args.height)
        .with_num_frames(args.frames)
        .with_steps(args.steps)
        .with_seed(args.seed);
    if let Some(prompt) = args.prompt {
        params = params.with_prompt(prompt)?;
    }
    if let Some(path) = args.first_frame {
        params = params.with_first_frame(path)?;
    }
    if let Some(path) = args.last_frame {
        params = params.with_last_frame(path)?;
    }
    if let Some(path) = args.reference_image {
        params = params.with_reference_image(path)?;
    }
    if let Some(path) = args.reference_video {
        params = params.with_reference_video(path)?;
    }
    if let Some(path) = args.reference_audio {
        params = params.with_reference_audio(path)?;
    }
    if let Some(value) = args.noise_augmentation {
        params = params.with_noise_augmentation(value);
    }

    for (key, value) in args.gen_extra {
        params = params.with_extra(key, value)?;
    }
    let engine = VideoEngine::load(&model)?;
    println!("Family: {}", engine.family());
    // Refuse existing paths, including symlinks, so old artifacts cannot be overwritten.
    std::fs::create_dir(&args.output_dir)?;
    let result = engine.generate(&params)?;
    println!(
        "{} frames ({}x{} at {} fps): {}",
        result.frame_count,
        result.width,
        result.height,
        result.fps,
        result.frame_dir.display()
    );
    println!(
        "Audio ({} Hz): {}",
        result.sample_rate,
        result.audio_path.display()
    );
    if let Some(path) = engine.last_phase_log()? {
        println!("Phase log: {}", path.display());
    }
    println!("Mux argv: {:?}", result.mux_argv);
    Ok(())
}
