use std::ffi::OsString;

use static_assertions::{assert_impl_all, assert_not_impl_any};
use vllm_cpp::{
    compose_video_mux_argv, EmbeddingEngine, Engine, Error, ModelParams, Request, SamplingParams,
    StructuredOutput, TranscriptionEngine, VideoEngine, VideoModelParams, VideoMuxParams,
    VideoParams,
};

assert_impl_all!(Engine: Send, Sync, Clone);
assert_impl_all!(Request: Send);
assert_not_impl_any!(Request: Sync, Clone);
assert_not_impl_any!(TranscriptionEngine: Send, Sync, Clone);
assert_not_impl_any!(EmbeddingEngine: Send, Sync, Clone);
assert_not_impl_any!(VideoEngine: Send, Sync, Clone);
assert_impl_all!(SamplingParams: Clone, Send, Sync);
assert_impl_all!(ModelParams: Clone, Send, Sync);
assert_impl_all!(VideoModelParams: Clone, Send, Sync);
assert_impl_all!(VideoParams: Clone, Send, Sync);
assert_impl_all!(VideoMuxParams: Clone, Send, Sync);

#[test]
fn native_errors_keep_their_status_and_message() {
    let error = Engine::load("/nonexistent/vllm-cpp-rs-safe-api-model").unwrap_err();
    assert!(matches!(error, Error::ModelLoad { message } if !message.is_empty()));
    let error = compose_video_mux_argv(&VideoMuxParams::default()).unwrap_err();
    assert!(matches!(error, Error::InvalidArgument { message } if !message.is_empty()));
}

#[test]
fn nul_is_rejected_at_the_conversion_boundary() {
    for error in [
        Engine::load("bad\0model").unwrap_err(),
        SamplingParams::default().with_stop("a\0b").unwrap_err(),
        SamplingParams::default()
            .with_structured_output(StructuredOutput::Choice(vec!["a\0b".into()]))
            .unwrap_err(),
        VideoParams::default()
            .with_prompt("bad\0prompt")
            .unwrap_err(),
        VideoMuxParams::default()
            .with_audio_path("a\0b")
            .unwrap_err(),
    ] {
        assert!(matches!(error, Error::InteriorNul { .. }));
    }
    assert!(matches!(
        SamplingParams::default().with_structured_output(StructuredOutput::Choice(vec![])),
        Err(Error::InvalidConfiguration { .. })
    ));
}

#[test]
fn frame_directory_bound_is_in_bytes() {
    let max = "x".repeat(481);
    let longer = format!("{max}x");
    assert!(VideoParams::default().with_output_dir(&max).is_ok());
    assert!(VideoParams::default().with_reference_video(&max).is_ok());
    assert!(VideoParams::default().with_output_dir(&longer).is_err());
    assert!(VideoParams::default()
        .with_reference_video(&longer)
        .is_err());
}

#[test]
fn native_mux_keeps_paths_as_single_arguments() -> Result<(), Error> {
    let params = VideoMuxParams::default()
        .with_frame_pattern("input dir/frame_%06d.ppm")?
        .with_audio_path("sound & track.wav")?
        .with_output_path("one file.mp4")?
        .with_fps(0)
        .with_crf(0);
    let copy = params.clone();
    drop(params);
    let args = compose_video_mux_argv(&copy)?;
    assert_eq!(args[0], "ffmpeg");
    assert!(args.contains(&OsString::from("input dir/frame_%06d.ppm")));
    assert!(args.contains(&OsString::from("sound & track.wav")));
    assert_eq!(args.last().unwrap(), "one file.mp4");
    Ok(())
}
