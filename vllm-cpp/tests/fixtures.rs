//! CPU tests for the fixtures committed with the pinned native submodule.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use vllm_cpp::{
    compose_video_mux_argv, Device, EmbeddingEngine, Error, ModelParams, TranscriptionEngine,
    TranscriptionInput, TranscriptionParams, VideoEngine, VideoModelParams, VideoMuxParams,
};

fn fixture(relative: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../vllm-cpp-sys/vllm.cpp/tests/vllm/models/fixtures")
        .join(relative);
    assert!(
        path.exists(),
        "missing native fixture: {}; initialize the pinned submodule",
        path.display()
    );
    path
}

fn cpu_model(path: &Path) -> ModelParams {
    ModelParams::default()
        .with_model_path(path)
        .unwrap()
        .with_device(Device::Cpu)
}

#[test]
fn embedding_batch_rows_match_each_input_in_order() {
    let mut engine =
        EmbeddingEngine::load_with_params(&cpu_model(&fixture("llama_embed_e2e"))).unwrap();
    let texts = ["the quick brown fox", "the lazy dog"];
    let batch = engine.embed(texts).unwrap();
    assert_eq!(batch.n_embeddings(), texts.len());
    assert_eq!(batch.dimension(), 64);
    assert!(batch.prompt_tokens() > 0);

    for (row, input) in batch.rows().zip(texts) {
        let single = engine.embed([input]).unwrap();
        for (&actual, &expected) in row.iter().zip(single.row(0).unwrap()) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "{input}: {actual} != {expected}"
            );
        }
        let squared_norm = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        assert!((squared_norm - 1.0).abs() < 1e-5);
    }
    assert_ne!(batch.row(0), batch.row(1));
    drop(engine);
    assert_eq!(batch.values().len(), 128);
}

fn wav(path: &Path) -> TranscriptionParams<'_> {
    TranscriptionParams::default()
        .with_input(TranscriptionInput::WavFile(path))
        .unwrap()
}

#[test]
fn parakeet_transcribes_wav_and_pcm_but_rejects_the_wrong_task() {
    let root = fixture("parakeet_e2e");
    let mut engine = TranscriptionEngine::load_with_params(&cpu_model(&root.join("ctc"))).unwrap();
    let path = root.join("audio.wav");
    let from_path = engine.transcribe(&wav(&path)).unwrap();
    assert_eq!(from_path.token_ids, [3, 4, 3]);
    assert_eq!(from_path.text.as_deref(), Some("atheat"));

    // The pinned fixture generator emits a fixed 44-byte PCM16 mono header.
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        16_000
    );
    let samples: Vec<_> = bytes[44..]
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect();
    let pcm = TranscriptionParams::default()
        .with_input(TranscriptionInput::Pcm {
            samples: &samples,
            sample_rate: 16_000,
        })
        .unwrap();
    assert_eq!(engine.transcribe(&pcm).unwrap(), from_path);

    let mut wrong =
        TranscriptionEngine::load_with_params(&cpu_model(&fixture("llama_embed_e2e"))).unwrap();
    assert!(matches!(
        wrong.transcribe(&wav(&path)),
        Err(Error::InvalidArgument { .. })
    ));
    let mut wrong = EmbeddingEngine::load_with_params(&cpu_model(&root.join("ctc"))).unwrap();
    assert!(matches!(
        wrong.embed(["test"]),
        Err(Error::InvalidArgument { .. })
    ));
}

#[test]
fn transcription_rejects_non_wav_input() {
    let model = fixture("parakeet_e2e/ctc");
    let mut engine = TranscriptionEngine::load_with_params(&cpu_model(&model)).unwrap();
    let error = engine
        .transcribe(&wav(&model.join("config.json")))
        .unwrap_err();
    assert!(matches!(error, Error::Runtime { message } if message.contains("RIFF/WAVE")));
}

#[test]
fn video_mux_matches_audio_and_silent_goldens() {
    let root = fixture("minimax_h3_video_fold");
    let audio = VideoMuxParams::default()
        .with_frame_pattern(root.join("frame_%06d.ppm"))
        .unwrap()
        .with_output_path(root.join("video.mp4"))
        .unwrap()
        .with_audio_path(root.join("audio.wav"))
        .unwrap();
    let silent = VideoMuxParams::default()
        .with_frame_pattern("frames_%06d.ppm")
        .unwrap()
        .with_output_path("silent.mp4")
        .unwrap();
    for (params, file) in [
        (audio, "golden_mux_argv.txt"),
        (silent, "golden_mux_argv_silent.txt"),
    ] {
        let golden = std::fs::read_to_string(root.join(file)).unwrap();
        let expected = golden
            .split_ascii_whitespace()
            .map(|arg| {
                arg.strip_prefix("W/").map_or_else(
                    || OsString::from(arg),
                    |path| root.join(path).into_os_string(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(compose_video_mux_argv(&params).unwrap(), expected);
    }
}

#[test]
fn parakeet_directory_is_not_a_video_dit() {
    let path = fixture("parakeet_e2e/ctc");
    let params = VideoModelParams::default()
        .with_dit_path(&path)
        .unwrap()
        .with_video_vae_path(&path)
        .unwrap()
        .with_audio_vae_path(&path)
        .unwrap();
    assert!(matches!(
        VideoEngine::load(&params),
        Err(Error::ModelLoad { .. })
    ));
}
