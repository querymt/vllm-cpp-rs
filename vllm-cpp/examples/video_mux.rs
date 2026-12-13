//! Compose native ffmpeg arguments without interpreting them in a shell.

use std::error::Error;
use std::path::PathBuf;
use std::process::Command;

use clap::Parser;
use vllm_cpp::{compose_video_mux_argv, VideoMuxParams};

#[derive(Parser)]
#[command(about = "Print the ffmpeg arguments for muxing MiniMax-H3 artifacts")]
struct Args {
    /// Printf-style pattern, e.g. frame_%06d.ppm.
    #[arg(long)]
    frames: PathBuf,
    /// Omit for a silent clip.
    #[arg(long)]
    audio: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    fps: Option<i32>,
    #[arg(long)]
    crf: Option<i32>,
    /// Execute ffmpeg after printing the arguments.
    #[arg(long)]
    run: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let mut params = VideoMuxParams::default()
        .with_frame_pattern(args.frames)?
        .with_output_path(args.out)?;
    if let Some(audio) = args.audio {
        params = params.with_audio_path(audio)?;
    }
    if let Some(fps) = args.fps {
        params = params.with_fps(fps);
    }
    if let Some(crf) = args.crf {
        params = params.with_crf(crf);
    }

    let command = compose_video_mux_argv(&params)?;
    // Debug formatting preserves argument boundaries, including spaces in paths.
    println!("{command:?}");
    if args.run {
        let (program, arguments) = command.split_first().ok_or("missing ffmpeg executable")?;
        let status = Command::new(program).args(arguments).status()?;
        if !status.success() {
            return Err(format!("ffmpeg exited with {status}").into());
        }
    }
    Ok(())
}
