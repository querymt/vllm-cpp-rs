use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Barrier, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use vllm_cpp::{
    compose_video_mux_argv, Device, EmbeddingEngine, Engine, Error, FinishReason, ModelParams,
    Request, RequestOutcome, SamplingParams, StreamControl, StructuredOutput, TranscriptionEngine,
    TranscriptionInput, TranscriptionParams, VideoEngine, VideoModelParams, VideoMuxParams,
};

fn model_path() -> Option<PathBuf> {
    let path = std::env::var_os("VLLM_CPP_TEST_MODEL").map(PathBuf::from)?;
    assert!(
        path.is_dir(),
        "VLLM_CPP_TEST_MODEL is not a directory: {}",
        path.display()
    );
    Some(path)
}

fn with_engine(test: impl FnOnce(&Engine, &Path)) {
    let Some(path) = model_path() else {
        eprintln!("skipping model test; set VLLM_CPP_TEST_MODEL with `just setup-test-model`");
        return;
    };
    if std::env::var_os("VLLM_CPP_TEST_ISOLATED_ENGINE").is_some() {
        let engine = load_engine(&path);
        test(&engine, &path);
        return;
    }
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    let engine = ENGINE.get_or_init(|| Mutex::new(load_engine(&path)));
    let engine = engine.lock().expect("model test engine lock");
    test(&engine, &path);
}

fn load_engine(path: &Path) -> Engine {
    Engine::load_with_params(
        &ModelParams::default()
            .with_model_path(path)
            .unwrap()
            .with_num_blocks(64)
            .with_max_model_len(256)
            .with_max_num_seqs(2)
            .with_max_num_batched_tokens(256),
    )
    .expect("load Qwen3-0.6B")
}

fn wait_until_done(request: &Request) {
    let deadline = Instant::now() + Duration::from_secs(180);
    while !request.is_done() {
        assert!(
            Instant::now() < deadline,
            "request did not finish before timeout"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn native_fixture(relative: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../vllm-cpp-sys/vllm.cpp/tests/vllm/models/fixtures")
        .join(relative);
    if path.exists() {
        Some(path)
    } else {
        eprintln!(
            "skipping native fixture test; fixture is absent: {}",
            path.display()
        );
        None
    }
}

#[derive(Debug, PartialEq)]
struct FixtureWav {
    samples: Vec<f32>,
    sample_rate: u32,
}

fn decode_pcm16_mono_wav(bytes: &[u8]) -> Result<FixtureWav, String> {
    // parakeet_e2e_fixture_gen.py emits exactly this 44-byte PCM WAV header.
    if bytes.len() < 44
        || &bytes[..4] != b"RIFF"
        || &bytes[8..16] != b"WAVEfmt "
        || &bytes[36..40] != b"data"
    {
        return Err("unexpected fixture WAV layout".to_owned());
    }
    let u32_at = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let u16_at = |offset| u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
    if u32_at(16) != 16
        || u16_at(20) != 1
        || u16_at(22) != 1
        || u32_at(24) != 16_000
        || u32_at(28) != 32_000
        || u16_at(32) != 2
        || u16_at(34) != 16
    {
        return Err("fixture WAV must be mono PCM16 at 16000 Hz".to_owned());
    }
    let data = &bytes[44..];
    if data.is_empty()
        || data.len() % 2 != 0
        || u64::from(u32_at(4)) != (bytes.len() - 8) as u64
        || u64::from(u32_at(40)) != data.len() as u64
    {
        return Err("invalid fixture WAV lengths".to_owned());
    }
    Ok(FixtureWav {
        samples: data
            .chunks_exact(2)
            .map(|sample| i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32768.0)
            .collect(),
        sample_rate: 16_000,
    })
}

fn read_pcm16_mono_wav(path: &Path) -> Result<FixtureWav, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("failed to read fixture WAV {}: {error}", path.display()))?;
    decode_pcm16_mono_wav(&bytes)
}

#[test]
fn fixture_wav_rejects_bad_header_and_lengths() {
    let Some(path) = native_fixture("parakeet_e2e/audio.wav") else {
        return;
    };
    let bytes = std::fs::read(path).expect("read committed fixture WAV");
    assert!(decode_pcm16_mono_wav(&bytes).is_ok());
    for offset in [0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 40] {
        let mut invalid = bytes.clone();
        invalid[offset] ^= 1;
        assert!(decode_pcm16_mono_wav(&invalid).is_err(), "byte {offset}");
    }
    for length in [0, 43, 44, bytes.len() - 1] {
        assert!(decode_pcm16_mono_wav(&bytes[..length]).is_err());
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(decode_pcm16_mono_wav(&trailing).is_err());
}

#[test]
fn pretokenized_completion_matches_qwen_hello_and_reports_truncation() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(4);
        let full = engine
            .complete_tokens(&[9707], &params, 8, true)
            .expect("full pre-tokenized completion");
        assert_eq!(full.token_ids.len(), 4);
        assert!(!full.truncated);
        let details = full.completion.as_ref().expect("completion details");
        assert_eq!(details.prompt_tokens, 1);
        assert_eq!(details.completion_tokens, 4);
        assert_eq!(
            details,
            &engine
                .complete("Hello", &params)
                .expect("string-prompt parity completion")
        );

        let small = engine
            .complete_tokens(&[9707], &params, 2, false)
            .expect("truncated pre-tokenized completion");
        assert_eq!(small.token_ids, full.token_ids[..2]);
        assert!(small.completion.is_none());
        assert!(small.truncated);

        let zero = engine
            .complete_tokens(&[9707], &params, 0, false)
            .expect("zero-capacity pre-tokenized completion");
        assert!(zero.token_ids.is_empty());
        assert!(zero.completion.is_none());
        assert!(zero.truncated);
    });
}

#[test]
fn pretokenized_logits_processor_controls_tokens_and_panic_leaves_engine_reusable() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy()
            .with_max_tokens(3)
            .with_logits_processor(|_, logits| {
                logits.fill(f32::NEG_INFINITY);
                logits[10] = f32::INFINITY;
            });
        let forced = engine
            .complete_tokens(&[9707], &params, 3, false)
            .expect("forced token completion");
        assert_eq!(forced.token_ids, [10, 10, 10]);

        let panicking = SamplingParams::greedy()
            .with_max_tokens(1)
            .with_logits_processor(|_, _| panic!("intentional token processor panic"));
        assert_eq!(
            engine
                .complete_tokens(&[9707], &panicking, 1, true)
                .expect_err("processor panic"),
            Error::LogitsProcessorPanicked
        );
        engine
            .complete_tokens(
                &[9707],
                &SamplingParams::greedy().with_max_tokens(1),
                1,
                false,
            )
            .expect("engine remains reusable");
    });
}

#[test]
fn committed_transcription_fixture_supports_path_pcm_and_wrong_task() {
    let Some(root) = native_fixture("parakeet_e2e") else {
        return;
    };
    let model = root.join("ctc");
    let wav = root.join("audio.wav");
    let mut engine = TranscriptionEngine::load_with_params(
        &ModelParams::default()
            .with_model_path(&model)
            .unwrap()
            .with_device(Device::Cpu),
    )
    .expect("load CTC fixture on CPU");
    let cuda_error = TranscriptionEngine::load_with_params(
        &ModelParams::default()
            .with_model_path(&model)
            .unwrap()
            .with_device(Device::Cuda),
    )
    .err()
    .expect("transcription fixture must refuse explicit CUDA");
    assert!(
        matches!(cuda_error, Error::InvalidArgument { .. }),
        "{cuda_error:?}"
    );
    let from_path = engine
        .transcribe(
            &TranscriptionParams::default()
                .with_input(TranscriptionInput::WavFile(&wav))
                .unwrap(),
        )
        .expect("transcribe fixture path");
    assert_eq!(from_path.token_ids, [3, 4, 3]);
    assert_eq!(from_path.text.as_deref(), Some("atheat"));

    let fixture = read_pcm16_mono_wav(&wav).expect("parse fixture WAV");
    let from_pcm = engine
        .transcribe(
            &TranscriptionParams::default()
                .with_input(TranscriptionInput::Pcm {
                    samples: &fixture.samples,
                    sample_rate: fixture.sample_rate,
                })
                .unwrap(),
        )
        .expect("transcribe fixture PCM");
    assert_eq!(from_pcm, from_path);

    let text = Engine::load(&model).expect("task-neutral load of CTC fixture");
    assert!(matches!(
        text.complete_tokens(&[0], &SamplingParams::greedy().with_max_tokens(1), 1, false),
        Err(Error::InvalidArgument { .. })
    ));

    if let Some(embedding_model) = native_fixture("llama_embed_e2e") {
        let mut wrong =
            TranscriptionEngine::load(&embedding_model).expect("task-neutral embedding load");
        assert!(matches!(
            wrong.transcribe(
                &TranscriptionParams::default()
                    .with_input(TranscriptionInput::WavFile(&wav))
                    .unwrap()
            ),
            Err(Error::InvalidArgument { .. })
        ));
    }
}

#[test]
fn committed_embedding_fixture_preserves_shape_order_ownership_and_wrong_task() {
    let Some(model) = native_fixture("llama_embed_e2e") else {
        return;
    };
    let mut engine = EmbeddingEngine::load_with_params(
        &ModelParams::default()
            .with_model_path(&model)
            .unwrap()
            .with_block_size(16)
            .with_num_blocks(32)
            .with_max_model_len(128)
            .with_max_num_seqs(2)
            .with_max_num_batched_tokens(128)
            .with_prefix_caching(vllm_cpp::Toggle::Off)
            .with_device(Device::Cpu)
            .with_gpu_memory_utilization(1.25)
            .with_kv_cache_memory_bytes(4096),
    )
    .expect("load configured embedding fixture");
    let result = engine
        .embed(["the quick brown fox", "the lazy dog"])
        .expect("embed fixture inputs");
    assert_eq!(result.n_embeddings(), 2);
    assert_eq!(result.dimension(), 64);
    assert!(result.prompt_tokens() > 0);
    assert_ne!(result.row(0), result.row(1));
    for row in result.rows() {
        let l2 = row
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((l2 - 1.0).abs() < 1e-5);
    }
    drop(engine);
    assert_eq!(result.values().len(), 128);

    let text = Engine::load(&model).expect("task-neutral embedding load");
    assert!(matches!(
        text.complete_tokens(&[0], &SamplingParams::greedy().with_max_tokens(1), 1, false),
        Err(Error::InvalidArgument { .. })
    ));

    if let Some(transcription_root) = native_fixture("parakeet_e2e") {
        let mut wrong = EmbeddingEngine::load(transcription_root.join("ctc"))
            .expect("task-neutral transcription load");
        assert!(matches!(
            wrong.embed(["hello"]),
            Err(Error::InvalidArgument { .. })
        ));
    }

    let mut engine = EmbeddingEngine::load(&model).expect("reload embedding fixture");
    engine
        .embed(["the fox"])
        .expect("embedding owner remains usable");
}

#[test]
fn committed_video_mux_goldens_preserve_exact_argument_boundaries() {
    let Some(root) = native_fixture("minimax_h3_video_fold") else {
        return;
    };

    let audio = compose_video_mux_argv(
        &VideoMuxParams::default()
            .with_frame_pattern(root.join("frame_%06d.ppm"))
            .unwrap()
            .with_output_path(root.join("video.mp4"))
            .unwrap()
            .with_audio_path(root.join("audio.wav"))
            .unwrap(),
    )
    .expect("compose committed audio mux golden");
    let golden =
        std::fs::read_to_string(root.join("golden_mux_argv.txt")).expect("read audio mux golden");
    let expected = golden
        .split_ascii_whitespace()
        .map(|argument| {
            argument.strip_prefix("W/").map_or_else(
                || OsString::from(argument),
                |relative| root.join(relative).into_os_string(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(audio, expected);

    let silent = compose_video_mux_argv(
        &VideoMuxParams::default()
            .with_frame_pattern("frames_%06d.ppm")
            .unwrap()
            .with_output_path("silent.mp4")
            .unwrap(),
    )
    .expect("compose committed silent mux golden");
    let golden = std::fs::read_to_string(root.join("golden_mux_argv_silent.txt"))
        .expect("read silent mux golden");
    let expected = golden
        .split_ascii_whitespace()
        .map(OsString::from)
        .collect::<Vec<_>>();
    assert_eq!(silent, expected);
}

#[test]
fn committed_parakeet_directory_is_rejected_as_video_dit() {
    let Some(root) = native_fixture("parakeet_e2e") else {
        return;
    };
    let model = root.join("ctc");
    let error = VideoEngine::load(
        &VideoModelParams::default()
            .with_dit_path(&model)
            .unwrap()
            .with_video_vae_path(&model)
            .unwrap()
            .with_audio_vae_path(&model)
            .unwrap(),
    )
    .err()
    .expect("Parakeet must not load as a video DiT");
    match error {
        Error::ModelLoad { message } => {
            assert!(message.contains("vllm_engine_load"), "{message}");
        }
        other => panic!("unexpected wrong-direction error: {other:?}"),
    }
}

#[test]
fn greedy_completion_and_streaming_match() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(8);
        let completion = engine
            .complete("The capital of France is", &params)
            .expect("blocking completion");
        assert!(!completion.text.is_empty());
        assert_eq!(completion.completion_tokens, 8);
        assert_eq!(completion.finish_reason, Some(FinishReason::Length));

        let mut streamed = String::new();
        let outcome = engine
            .complete_stream("The capital of France is", &params, |event| {
                streamed.push_str(&event.delta);
                StreamControl::Continue
            })
            .expect("streaming completion");
        assert!(!outcome.stopped_by_callback);
        assert_eq!(streamed, completion.text);
    });
}

#[test]
fn seeded_sampling_is_repeatable() {
    with_engine(|engine, _| {
        let params = SamplingParams::default()
            .with_temperature(0.8)
            .with_seed(Some(42))
            .with_max_tokens(8);
        let first = engine
            .complete("A surprising fact about rust is", &params)
            .expect("first seeded completion");
        let second = engine
            .complete("A surprising fact about rust is", &params)
            .expect("second seeded completion");
        assert_eq!(first, second);
    });
}

#[test]
fn early_stop_and_callback_panic_leave_engine_reusable() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(8);
        let outcome = engine
            .complete_stream("Count from one to ten:", &params, |_| StreamControl::Stop)
            .expect("early stop");
        assert!(outcome.stopped_by_callback);

        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = engine.complete_stream("Say hello", &params, |_| {
                panic!("intentional callback panic")
            });
        }));
        assert!(panic.is_err());

        let completion = engine
            .complete("Say hello", &SamplingParams::greedy().with_max_tokens(2))
            .expect("engine remains reusable");
        assert!(!completion.text.is_empty());
    });
}

#[test]
fn concurrent_requests_batch_with_correct_output() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(12);
        let expected_first = engine
            .complete("The capital of France is", &params)
            .expect("first reference completion")
            .text;
        let expected_second = engine
            .complete("The capital of Germany is", &params)
            .expect("second reference completion")
            .text;

        let first_text = Arc::new(Mutex::new(String::new()));
        let second_text = Arc::new(Mutex::new(String::new()));
        let mut first = engine
            .submit("The capital of France is", &params, {
                let text = Arc::clone(&first_text);
                move |event| {
                    text.lock()
                        .expect("first callback text")
                        .push_str(&event.delta);
                    StreamControl::Continue
                }
            })
            .expect("submit first request");
        let mut second = engine
            .submit("The capital of Germany is", &params, {
                let text = Arc::clone(&second_text);
                move |event| {
                    text.lock()
                        .expect("second callback text")
                        .push_str(&event.delta);
                    StreamControl::Continue
                }
            })
            .expect("submit second request");

        assert_eq!(first.wait().expect("wait first"), RequestOutcome::Completed);
        assert_eq!(
            second.wait().expect("wait second"),
            RequestOutcome::Completed
        );
        assert_eq!(*first_text.lock().expect("first result"), expected_first);
        assert_eq!(*second_text.lock().expect("second result"), expected_second);
        assert_eq!(first.native_error().expect("first native error"), None);
        assert_eq!(second.native_error().expect("second native error"), None);
    });
}

#[test]
fn engine_clones_submit_and_wait_from_multiple_rust_threads() {
    with_engine(|engine, _| {
        let start = Arc::new(Barrier::new(3));
        let workers = ["The capital of France is", "The capital of Germany is"]
            .into_iter()
            .map(|prompt| {
                let engine = engine.clone();
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    let output = Arc::new(Mutex::new(String::new()));
                    start.wait();
                    let mut request = engine
                        .submit(prompt, &SamplingParams::greedy().with_max_tokens(8), {
                            let output = Arc::clone(&output);
                            move |event| {
                                output
                                    .lock()
                                    .expect("cross-thread callback output")
                                    .push_str(&event.delta);
                                StreamControl::Continue
                            }
                        })
                        .expect("submit from Rust worker thread");
                    let outcome = request.wait().expect("wait on Rust worker thread");
                    let native_error = request
                        .native_error()
                        .expect("native error on Rust worker thread");
                    let output = output.lock().expect("cross-thread output").clone();
                    (outcome, native_error, output)
                })
            })
            .collect::<Vec<_>>();

        start.wait();
        for worker in workers {
            let (outcome, native_error, output) = worker.join().expect("Rust request worker");
            assert_eq!(outcome, RequestOutcome::Completed);
            assert_eq!(native_error, None);
            assert!(!output.is_empty());
        }
    });
}

#[test]
fn live_request_moves_to_rust_thread_for_cancel_wait_and_drop() {
    with_engine(|engine, _| {
        let callback_release = Arc::new(Barrier::new(2));
        let (callback_started_sender, callback_started_receiver) = mpsc::channel();
        let (callback_drop_sender, callback_drop_receiver) = mpsc::channel();
        struct CallbackDropProbe(mpsc::Sender<thread::ThreadId>);
        impl Drop for CallbackDropProbe {
            fn drop(&mut self) {
                let _ = self.0.send(thread::current().id());
            }
        }

        let mut callback_started_sender = Some(callback_started_sender);
        let request = engine
            .submit(
                "Write a long numbered list:",
                &SamplingParams::greedy().with_max_tokens(64),
                {
                    let callback_release = Arc::clone(&callback_release);
                    let drop_probe = CallbackDropProbe(callback_drop_sender);
                    move |_| {
                        let _ = &drop_probe;
                        if let Some(sender) = callback_started_sender.take() {
                            sender.send(()).expect("report live callback");
                            callback_release.wait();
                        }
                        StreamControl::Continue
                    }
                },
            )
            .expect("submit request before moving it");

        let worker = thread::spawn(move || {
            let mut request = request;
            callback_started_receiver
                .recv_timeout(Duration::from_secs(180))
                .expect("callback starts while request is live");
            let cancel_result = request.cancel();
            callback_release.wait();
            cancel_result.expect("cancel moved request");
            let outcome = request.wait().expect("wait for moved request");
            let native_error = request.native_error().expect("moved request error");
            let worker_thread = thread::current().id();
            drop(request);
            (worker_thread, outcome, native_error)
        });

        let (worker_thread, outcome, native_error) = worker.join().expect("moved request worker");
        assert!(matches!(
            outcome,
            RequestOutcome::Cancelled | RequestOutcome::Completed
        ));
        assert_eq!(native_error, None);
        assert_eq!(
            callback_drop_receiver
                .recv_timeout(Duration::from_secs(30))
                .expect("callback state drops with moved request"),
            worker_thread
        );
    });
}

#[test]
fn request_outcomes_and_probes_are_precise() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(64);
        let mut stopped = engine
            .submit("Count upward forever:", &params, |_| StreamControl::Stop)
            .expect("submit callback-stop request");
        assert_eq!(
            stopped.wait().expect("wait callback-stop request"),
            RequestOutcome::StoppedByCallback
        );
        assert!(stopped.is_done());
        assert!(stopped.is_done());
        assert_eq!(
            stopped.wait().expect("repeat callback-stop wait"),
            RequestOutcome::StoppedByCallback
        );

        let mut terminal_stopped = engine
            .submit(
                "Say hello",
                &SamplingParams::greedy().with_max_tokens(1),
                |event| {
                    if event.finished {
                        StreamControl::Stop
                    } else {
                        StreamControl::Continue
                    }
                },
            )
            .expect("submit terminal callback-stop request");
        assert_eq!(
            terminal_stopped
                .wait()
                .expect("wait terminal callback-stop request"),
            RequestOutcome::StoppedByCallback
        );

        let barrier = Arc::new(Barrier::new(2));
        let mut cancelled = engine
            .submit("Write a long numbered list:", &params, {
                let barrier = Arc::clone(&barrier);
                let mut first = true;
                move |_| {
                    if first {
                        first = false;
                        barrier.wait();
                        thread::sleep(Duration::from_millis(20));
                    }
                    StreamControl::Continue
                }
            })
            .expect("submit cancellable request");
        barrier.wait();
        cancelled.cancel().expect("first cancel");
        cancelled.cancel().expect("idempotent cancel");
        assert!(matches!(
            cancelled.wait().expect("wait cancelled request"),
            RequestOutcome::Cancelled | RequestOutcome::Completed
        ));
        assert!(cancelled.is_done());
        assert!(cancelled.is_done());
        assert_eq!(cancelled.native_error().expect("cancel native error"), None);
    });
}

#[test]
fn callback_panic_is_reported_and_engine_is_reusable() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(16);
        let mut request = engine
            .submit("Say hello", &params, |_| {
                panic!("intentional async callback panic")
            })
            .expect("submit panic request");
        assert_eq!(request.wait().unwrap_err(), Error::CallbackPanicked);
        assert_eq!(request.wait().unwrap_err(), Error::CallbackPanicked);

        let completion = engine
            .complete("Say hello", &SamplingParams::greedy().with_max_tokens(2))
            .expect("engine remains reusable after async panic");
        assert!(!completion.text.is_empty());
    });
}

#[test]
fn request_retains_engine_and_live_drop_is_safe() {
    let Some(path) = model_path() else {
        eprintln!("skipping model test; set VLLM_CPP_TEST_MODEL using `just setup-test-model`");
        return;
    };
    let engine = Engine::load_with_params(
        &ModelParams::default()
            .with_model_path(path)
            .unwrap()
            .with_num_blocks(64)
            .with_max_model_len(256)
            .with_max_num_seqs(2)
            .with_max_num_batched_tokens(256),
    )
    .expect("load drop-order engine");
    let params = SamplingParams::greedy().with_max_tokens(64);
    let final_clone = engine.clone();
    let live = engine
        .submit("Write a long numbered list:", &params, |_| {
            thread::sleep(Duration::from_millis(1));
            StreamControl::Continue
        })
        .expect("submit live request");
    drop(engine);
    drop(live);
    let completion = final_clone
        .complete("Say hello", &SamplingParams::greedy().with_max_tokens(2))
        .expect("final public engine clone remains usable");
    assert!(!completion.text.is_empty());

    let retained = final_clone
        .submit(
            "Count from one:",
            &SamplingParams::greedy().with_max_tokens(4),
            |_| StreamControl::Continue,
        )
        .expect("submit engine-retaining request");
    drop(final_clone);
    let mut retained = retained;
    assert_eq!(
        retained.wait().expect("request outlives public engines"),
        RequestOutcome::Completed
    );
}

#[test]
fn callback_thread_self_wait_is_rejected_and_self_drop_is_deferred() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(16);
        let slot = Arc::new(Mutex::new(None::<Request>));
        let wait_error = Arc::new(Mutex::new(None));
        let callback_finished = Arc::new(Barrier::new(2));
        let callback_started = Arc::new(Barrier::new(2));
        let callback_thread = Arc::new(Mutex::new(None));
        let (drop_sender, drop_receiver) = mpsc::channel();
        struct CallbackDropProbe(mpsc::Sender<thread::ThreadId>);
        impl Drop for CallbackDropProbe {
            fn drop(&mut self) {
                let _ = self.0.send(thread::current().id());
            }
        }
        let request = engine
            .submit("Count from one:", &params, {
                let slot = Arc::clone(&slot);
                let wait_error = Arc::clone(&wait_error);
                let callback_started = Arc::clone(&callback_started);
                let callback_finished = Arc::clone(&callback_finished);
                let callback_thread = Arc::clone(&callback_thread);
                let drop_probe = CallbackDropProbe(drop_sender);
                move |_| {
                    let _ = &drop_probe;
                    *callback_thread.lock().expect("callback thread") =
                        Some(thread::current().id());
                    callback_started.wait();
                    if let Some(mut request) = slot.lock().expect("request slot").take() {
                        *wait_error.lock().expect("wait result") =
                            Some(request.wait().unwrap_err());
                        drop(request);
                        callback_finished.wait();
                    }
                    StreamControl::Stop
                }
            })
            .expect("submit self-lifecycle request");
        *slot.lock().expect("request slot") = Some(request);
        callback_started.wait();
        callback_finished.wait();
        assert_eq!(
            wait_error.lock().expect("wait result").take(),
            Some(Error::RequestCallbackThread { operation: "wait" })
        );
        let callback_thread = callback_thread
            .lock()
            .expect("callback thread")
            .expect("callback thread recorded");
        let cleanup_thread = drop_receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("deferred callback state drop");
        assert_ne!(cleanup_thread, callback_thread);
    });
}

#[test]
fn concurrent_request_lifecycle_stress() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy().with_max_tokens(16);
        for round in 0..16 {
            let mut requests = Vec::new();
            for index in 0..4 {
                let request = engine
                    .submit(
                        &format!("Round {round}, item {index}:"),
                        &params,
                        move |event| {
                            if (round + index) % 4 != 0
                                && (round + index) % 5 == 0
                                && !event.finished
                            {
                                StreamControl::Stop
                            } else {
                                StreamControl::Continue
                            }
                        },
                    )
                    .expect("submit stress request");
                requests.push(request);
            }

            for (index, mut request) in requests.drain(..).enumerate() {
                match (round + index) % 4 {
                    0 => {
                        request.cancel().expect("stress cancel");
                        request.cancel().expect("stress repeated cancel");
                        assert!(matches!(
                            request.wait().expect("wait stress cancel"),
                            RequestOutcome::Cancelled | RequestOutcome::Completed
                        ));
                    }
                    1 => {
                        wait_until_done(&request);
                        assert!(request.is_done());
                        request.wait().expect("wait probed stress request");
                    }
                    2 => {
                        request.wait().expect("wait stress request");
                    }
                    _ => drop(request),
                }
            }
        }

        let completion = engine
            .complete("Say hello", &SamplingParams::greedy().with_max_tokens(2))
            .expect("engine remains reusable after lifecycle stress");
        assert!(!completion.text.is_empty());
    });
}

#[test]
fn custom_logits_processor_controls_tokens_and_receives_history() {
    with_engine(|engine, _| {
        let histories = Arc::new(Mutex::new(Vec::<Vec<i32>>::new()));
        let params = SamplingParams::greedy()
            .with_max_tokens(3)
            .with_logits_processor({
                let histories = Arc::clone(&histories);
                move |tokens, logits| {
                    histories
                        .lock()
                        .expect("processor histories")
                        .push(tokens.to_vec());
                    let forced = if tokens.is_empty() { 10 } else { 11 };
                    logits.fill(f32::NEG_INFINITY);
                    logits[forced] = f32::INFINITY;
                }
            });
        let completion = engine
            .complete("Say anything", &params)
            .expect("custom processor completion");
        assert_eq!(completion.completion_tokens, 3);
        assert_eq!(
            *histories.lock().expect("processor histories"),
            vec![vec![], vec![10], vec![10, 11]]
        );
    });
}

#[test]
fn logits_processor_panic_is_contained_for_blocking_and_async_requests() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy()
            .with_max_tokens(2)
            .with_logits_processor(|_, _| panic!("intentional logits processor panic"));
        let error = engine
            .complete("Say hello", &params)
            .expect_err("blocking processor panic");
        assert_eq!(error, Error::LogitsProcessorPanicked);

        let mut request = engine
            .submit("Say hello", &params, |_| StreamControl::Continue)
            .expect("submit processor panic request");
        assert_eq!(
            request.wait().expect_err("async processor panic"),
            Error::LogitsProcessorPanicked
        );

        let completion = engine
            .complete("Say hello", &SamplingParams::greedy().with_max_tokens(1))
            .expect("engine remains reusable");
        assert!(!completion.text.is_empty());
    });
}

#[test]
fn logits_processor_self_wait_is_rejected_and_state_is_released_after_cleanup() {
    with_engine(|engine, _| {
        let slot = Arc::new(Mutex::new(None::<Request>));
        let processor_ready = Arc::new(Barrier::new(2));
        let (result_sender, result_receiver) = mpsc::channel();
        let (drop_sender, drop_receiver) = mpsc::channel();

        struct ProcessorDropProbe(mpsc::Sender<thread::ThreadId>);
        impl Drop for ProcessorDropProbe {
            fn drop(&mut self) {
                let _ = self.0.send(thread::current().id());
            }
        }

        let params = SamplingParams::greedy()
            .with_max_tokens(8)
            .with_logits_processor({
                let slot = Arc::clone(&slot);
                let processor_ready = Arc::clone(&processor_ready);
                let result_sender = result_sender.clone();
                let drop_probe = ProcessorDropProbe(drop_sender);
                move |_, _| {
                    let _ = &drop_probe;
                    processor_ready.wait();
                    if let Some(mut request) = slot.lock().expect("request slot").take() {
                        let thread_id = thread::current().id();
                        let error = request.wait().expect_err("self wait rejection");
                        result_sender
                            .send((thread_id, error))
                            .expect("processor result");
                        drop(request);
                    }
                }
            });
        let request = engine
            .submit("Count from one:", &params, |_| StreamControl::Continue)
            .expect("submit processor self-lifecycle request");
        drop(params);
        *slot.lock().expect("request slot") = Some(request);
        processor_ready.wait();

        let (_processor_thread, error) = result_receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("processor self-wait result");
        assert_eq!(error, Error::RequestCallbackThread { operation: "wait" });
        assert!(matches!(
            drop_receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        drop(slot);
        drop_receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("processor state released after request cleanup");
    });
}

#[test]
fn structured_choice_is_enforced() {
    with_engine(|engine, _| {
        let params = SamplingParams::greedy()
            .with_max_tokens(8)
            .with_structured_output(StructuredOutput::Choice(vec![
                "red".to_owned(),
                "blue".to_owned(),
            ]))
            .unwrap();
        let completion = engine
            .complete("Choose exactly one color: red or blue. Answer:", &params)
            .expect("structured completion");
        assert!(
            completion.text.trim() == "red" || completion.text.trim() == "blue",
            "unexpected choice: {:?}",
            completion.text
        );
    });
}

#[test]
fn structured_json_schema_is_enforced() {
    with_engine(|engine, _| {
        let schema = r#"{
            "type": "object",
            "properties": {
                "location": { "type": "string" },
                "temperature_celsius": { "type": "number" },
                "condition": { "type": "string" }
            },
            "required": ["location", "temperature_celsius", "condition"],
            "additionalProperties": false
        }"#;
        let params = SamplingParams::greedy()
            .with_max_tokens(64)
            .with_structured_output(StructuredOutput::JsonSchema(schema.to_owned()))
            .unwrap();
        let completion = engine
            .complete(
                "Extract the weather report as JSON: Paris is sunny and 22 degrees Celsius.",
                &params,
            )
            .expect("JSON Schema completion");
        let value: serde_json::Value =
            serde_json::from_str(completion.text.trim()).expect("valid structured JSON");
        let object = value.as_object().expect("JSON object");
        assert_eq!(object.len(), 3, "unexpected properties: {object:?}");
        assert!(object
            .get("location")
            .is_some_and(|value| value.is_string()));
        assert!(object
            .get("temperature_celsius")
            .is_some_and(|value| value.is_number()));
        assert!(object
            .get("condition")
            .is_some_and(|value| value.is_string()));
    });
}

#[test]
fn terminal_stop_is_natural_finish_for_completion_and_chat() {
    with_engine(|engine, _| {
        let mut completion_finished = false;
        let completion_outcome = engine
            .complete_stream(
                "Reply with hello.",
                &SamplingParams::greedy().with_max_tokens(4),
                |event| {
                    completion_finished |= event.finished;
                    if event.finished {
                        StreamControl::Stop
                    } else {
                        StreamControl::Continue
                    }
                },
            )
            .expect("terminal completion stop");
        assert!(completion_finished);
        assert!(!completion_outcome.stopped_by_callback);

        let request = r#"{
            "messages":[{"role":"user","content":"Reply with hello."}],
            "temperature":0,
            "max_tokens":4
        }"#;
        let mut chat_finished = false;
        let chat_outcome = engine
            .chat_stream_json(request, |event| {
                chat_finished |= event.finished;
                if event.finished {
                    StreamControl::Stop
                } else {
                    StreamControl::Continue
                }
            })
            .expect("terminal chat stop");
        assert!(chat_finished);
        assert!(!chat_outcome.stopped_by_callback);
    });
}

#[test]
fn blocking_and_streaming_chat_return_json() {
    with_engine(|engine, _| {
        let request = r#"{
            "messages":[{"role":"user","content":"Reply with hello."}],
            "temperature":0,
            "max_tokens":4
        }"#;
        let response = engine.chat_json(request).expect("blocking chat");
        let json: serde_json::Value = serde_json::from_str(&response).expect("valid response JSON");
        assert_eq!(json["object"], "chat.completion");
        assert!(json["choices"]
            .as_array()
            .is_some_and(|choices| !choices.is_empty()));

        let mut chunks = Vec::new();
        let outcome = engine
            .chat_stream_json(request, |event| {
                if !event.finished {
                    let chunk: serde_json::Value =
                        serde_json::from_str(&event.delta).expect("valid chunk JSON");
                    chunks.push(chunk);
                }
                StreamControl::Continue
            })
            .expect("streaming chat");
        assert!(!outcome.stopped_by_callback);
        assert!(!chunks.is_empty());
    });
}
