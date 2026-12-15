use super::*;

static_assertions::assert_not_impl_any!(DiarizationEngine: Clone, Send, Sync);
static_assertions::assert_not_impl_any!(SpeechEngine: Clone, Send, Sync);

fn fixture() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../vllm-cpp-sys/vllm.cpp/tests/vllm/models/fixtures/parakeet_e2e"
    ))
}

#[test]
fn audio_diarization_diagnostics_preserve_standalone_asr() {
    let missing = fixture().join("missing.gguf");
    let err = DiarizationEngine::load(missing).unwrap_err();
    assert!(
        matches!(err, Error::ModelLoad { message } if message.starts_with("vllm_diarization_load:") && ["diarization not compiled in", "parakeet_capi_load failed"].iter().any(|text| message.contains(text)))
    );
    assert!(matches!(
        DiarizationEngine::load("a\0b"),
        Err(Error::InteriorNul { .. })
    ));
    assert_eq!(pcm_count(16_000, 16_000).unwrap(), 16_000);
    assert!(pcm_count(0, 16_000).is_err());
    assert!(pcm_count(1, 48_000).is_err());
    assert!(pcm_count(i32::MAX as usize + 1, 16_000).is_err());

    let asr_path = fixture().join("ctc");
    let wav_path = fixture().join("audio.wav");
    let mut asr = crate::TranscriptionEngine::load(&asr_path).unwrap();
    let audio = TranscriptionInput::WavFile(&wav_path);
    let request = crate::TranscriptionParams::default()
        .with_input(audio)
        .unwrap();
    assert_ne!(asr.transcribe(&request).unwrap().token_ids, [] as [i32; 0]);

    // Use a real non-diarizer to distinguish a disabled stub from an enabled
    // task refusal, without constructing a fake diarizer or modifying native code.
    let params = crate::ModelParams::default()
        .with_model_path(&asr_path)
        .unwrap();
    let native = crate::engine::OwnedEngine::<()>::load(&params).unwrap();
    let wav = path_to_cstring(&wav_path, "test WAV").unwrap();
    let mut out = ffi::vllm_diarization {
        segments: ptr::null_mut(),
        n_segments: -1,
    };
    for pcm in [false, true] {
        // SAFETY: ABI matched, one owned handle, and all buffers are live and sized.
        let status = unsafe {
            if pcm {
                ffi::vllm_diarize_pcm(native.raw.as_ptr(), [0.0].as_ptr(), 1, 16_000, &raw mut out)
            } else {
                ffi::vllm_diarize_path(native.raw.as_ptr(), wav.as_ptr(), &raw mut out)
            }
        };
        let Err(Error::InvalidArgument { message }) = status_result(status) else {
            panic!("expected native argument refusal")
        };
        if cfg!(feature = "bundled") {
            let expected = if cfg!(feature = "diarization") {
                "engine is not a diarization engine"
            } else {
                "diarization not compiled in"
            };
            assert!(message.ends_with(expected), "{message}");
        }
        assert!(out.segments.is_null());
        assert_eq!(out.n_segments, 0);
    }
    let mut joint = ffi::vllm_sas_result {
        utterances: ptr::null_mut(),
        n_utterances: -1,
    };
    for pcm in [false, true] {
        // SAFETY: distinct live handles and valid buffers. Native validates task
        // compatibility before dispatch; the second handle is intentionally wrong-task.
        let status = unsafe {
            if pcm {
                ffi::vllm_transcribe_and_diarize_pcm(
                    asr.raw_mut(),
                    native.raw.as_ptr(),
                    [0.0].as_ptr(),
                    1,
                    16_000,
                    &raw mut joint,
                )
            } else {
                ffi::vllm_transcribe_and_diarize(
                    asr.raw_mut(),
                    native.raw.as_ptr(),
                    wav.as_ptr(),
                    &raw mut joint,
                )
            }
        };
        let Err(Error::InvalidArgument { message }) = status_result(status) else {
            panic!("expected native argument refusal")
        };
        if cfg!(feature = "bundled") {
            let expected = if cfg!(feature = "diarization") {
                "diar_engine is not a diarization engine"
            } else {
                "diarization not compiled in"
            };
            assert!(message.ends_with(expected), "{message}");
        }
        assert!(joint.utterances.is_null());
        assert_eq!(joint.n_utterances, 0);
    }
    assert_ne!(asr.transcribe(&request).unwrap().token_ids, [] as [i32; 0]);
}

fn pcm16_mono_fixture(wav: &Path) -> Vec<f32> {
    let bytes = std::fs::read(wav).expect("unable to read the test WAV");
    assert!(bytes.len() >= 44 && bytes.len() % 2 == 0);
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..24], b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    assert_eq!(&bytes[24..28], &16_000_u32.to_le_bytes());
    assert_eq!(&bytes[34..40], b"\x10\0data");
    assert_eq!(
        bytes.len() - 44,
        u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize
    );
    bytes[44..]
        .chunks_exact(2)
        .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.0)
        .collect()
}

#[test]
#[ignore = "requires a local Sortformer GGUF and canonical 16 kHz PCM16 mono WAV"]
fn audio_diarization_matches_native_with_local_model() {
    let model = std::env::var_os("VLLM_CPP_TEST_DIAR_GGUF").unwrap();
    let wav = std::path::PathBuf::from(std::env::var_os("VLLM_CPP_TEST_DIAR_WAV").unwrap());
    let pcm = pcm16_mono_fixture(&wav);
    let pcm_len = pcm_count(pcm.len(), 16_000).unwrap();
    let mut engine = DiarizationEngine::load(&model).unwrap();
    let native = DiarizationEngine::load(&model).unwrap();
    let wav_c = path_to_cstring(&wav, "test WAV").unwrap();
    let mut first = None;
    for _ in 0..2 {
        for input in [
            TranscriptionInput::WavFile(&wav),
            TranscriptionInput::Pcm {
                samples: &pcm,
                sample_rate: 16_000,
            },
        ] {
            let segments = engine.diarize(input).unwrap();
            let mut out = MaybeUninit::uninit();
            // SAFETY: both handles are distinct, buffers are live and output is writable.
            let mut out = unsafe {
                let status = match input {
                    TranscriptionInput::WavFile(_) => {
                        ffi::vllm_diarize_path(native.0.as_ptr(), wav_c.as_ptr(), out.as_mut_ptr())
                    }
                    TranscriptionInput::Pcm { .. } => ffi::vllm_diarize_pcm(
                        native.0.as_ptr(),
                        pcm.as_ptr(),
                        pcm_len,
                        16_000,
                        out.as_mut_ptr(),
                    ),
                };
                status_result(status).unwrap();
                out.assume_init()
            };
            let guard = NativeDiarization(&mut out);
            let count = usize::try_from(guard.0.n_segments).unwrap();
            // SAFETY: the positive count is supplied by the owning native result.
            let expected =
                unsafe { output_slice(guard.0.segments, count, "test segments").unwrap() };
            assert_eq!(segments.len(), expected.len());
            for (s, n) in segments.iter().zip(expected) {
                assert_eq!(
                    (s.speaker, s.start.to_bits(), s.end.to_bits()),
                    (n.speaker, n.start.to_bits(), n.end.to_bits())
                );
            }
            first.get_or_insert(segments);
        }
        assert!(engine
            .diarize(TranscriptionInput::WavFile(Path::new("")))
            .is_err());
    }
    drop(engine);
    drop(native);
    assert!(
        !first.unwrap().is_empty(),
        "use a fixture with audible speech"
    );
}

fn native_joint(
    asr: &mut TranscriptionEngine,
    diar: &mut DiarizationEngine,
    input: TranscriptionInput<'_>,
) -> (ffi::vllm_status, Result<Vec<SpeakerUtterance>, Error>) {
    let mut out = ffi::vllm_sas_result {
        utterances: ptr::null_mut(),
        n_utterances: 0,
    };
    let status = match input {
        TranscriptionInput::WavFile(path) => {
            let path = path_to_cstring(path, "test WAV").unwrap();
            // SAFETY: distinct live owners, a live C string, and writable output.
            unsafe {
                ffi::vllm_transcribe_and_diarize(
                    asr.raw_mut(),
                    diar.0.as_ptr(),
                    path.as_ptr(),
                    &raw mut out,
                )
            }
        }
        TranscriptionInput::Pcm {
            samples,
            sample_rate,
        } => {
            let count = pcm_count(samples.len(), sample_rate).unwrap();
            // SAFETY: distinct live owners, count matches the PCM slice, and output is writable.
            unsafe {
                ffi::vllm_transcribe_and_diarize_pcm(
                    asr.raw_mut(),
                    diar.0.as_ptr(),
                    samples.as_ptr(),
                    count,
                    16_000,
                    &raw mut out,
                )
            }
        }
    };
    let result = if let Err(error) = status_result(status) {
        assert!(out.utterances.is_null());
        assert_eq!(out.n_utterances, 0);
        Err(error)
    } else {
        let guard = NativeUtterances(&mut out);
        let count = usize::try_from(guard.0.n_utterances).unwrap();
        // SAFETY: the guard owns the native array and all nested strings.
        let utterances =
            unsafe { output_slice(guard.0.utterances, count, "test utterances") }.unwrap();
        Ok(utterances
            .iter()
            .map(|u| SpeakerUtterance {
                speaker: u.speaker,
                text: (!u.text.is_null()).then(|| {
                    // SAFETY: non-null text is NUL-terminated and lives with the result.
                    unsafe { CStr::from_ptr(u.text) }
                        .to_str()
                        .expect("native text is not UTF-8")
                        .to_owned()
                }),
                start: u.start,
                end: u.end,
                confidence: u.conf,
            })
            .collect())
    };
    assert!(out.utterances.is_null());
    assert_eq!(out.n_utterances, 0);
    (status, result)
}

#[test]
#[ignore = "requires diarization support, VLLM_CPP_TEST_DIAR_GGUF and a canonical VLLM_CPP_TEST_DIAR_WAV"]
fn audio_joint_matches_native_with_local_owners() {
    let model = std::env::var_os("VLLM_CPP_TEST_DIAR_GGUF").unwrap();
    let wav = std::path::PathBuf::from(std::env::var_os("VLLM_CPP_TEST_DIAR_WAV").unwrap());
    let pcm = pcm16_mono_fixture(&wav);
    let wav = TranscriptionInput::WavFile(&wav);
    let pcm = TranscriptionInput::Pcm {
        samples: &pcm,
        sample_rate: 16_000,
    };
    let asr_path = fixture().join("ctc");
    let load_asr =
        || TranscriptionEngine::load(&asr_path).unwrap_or_else(|_| panic!("test ASR load failed"));
    let load_diar =
        || DiarizationEngine::load(&model).unwrap_or_else(|_| panic!("test diarizer load failed"));
    let (mut asr, mut diar) = (load_asr(), load_diar());
    let (mut c_asr, mut c_diar) = (load_asr(), load_diar());
    let standalone = |asr: &mut TranscriptionEngine, diar: &mut DiarizationEngine| {
        let request = crate::TranscriptionParams::default()
            .with_input(wav)
            .unwrap();
        assert!(
            asr.transcribe(&request)
                .is_ok_and(|r| !r.token_ids.is_empty()),
            "standalone ASR control failed"
        );
        assert!(
            diar.diarize(wav).is_ok_and(|r| !r.is_empty()),
            "standalone diarizer control failed"
        );
    };
    standalone(&mut asr, &mut diar);
    standalone(&mut c_asr, &mut c_diar);

    let missing = fixture().join("missing-joint-test.wav");
    assert!(!missing.exists());
    let mut results = Vec::new();
    for (label, input) in [
        ("WAV", wav),
        ("PCM", pcm),
        ("missing WAV", TranscriptionInput::WavFile(&missing)),
        ("WAV after error", wav),
        ("PCM after error", pcm),
    ] {
        let actual = asr.transcribe_and_diarize(&mut diar, input);
        let (status, expected) = native_joint(&mut c_asr, &mut c_diar, input);
        if label == "missing WAV" {
            assert_ne!(status, ffi::vllm_status_VLLM_OK);
        }
        results.push((label, actual, status, expected));
    }
    standalone(&mut asr, &mut diar);
    standalone(&mut c_asr, &mut c_diar);
    drop((asr, diar, c_asr, c_diar));

    for (label, actual, status, expected) in results {
        match (actual, expected) {
            (Ok(actual), Ok(expected)) => {
                eprintln!(
                    "joint {label}: status={status}, utterances={}",
                    actual.len()
                );
                assert_eq!(actual.len(), expected.len(), "joint {label} count");
                for (a, e) in actual.iter().zip(&expected) {
                    assert_eq!(
                        (
                            a.speaker,
                            a.start.to_bits(),
                            a.end.to_bits(),
                            a.confidence.to_bits()
                        ),
                        (
                            e.speaker,
                            e.start.to_bits(),
                            e.end.to_bits(),
                            e.confidence.to_bits()
                        )
                    );
                    assert!(a.text == e.text, "joint {label} text differs");
                }
            }
            (Err(actual), Err(expected)) => {
                eprintln!("joint {label}: status={status}");
                assert!(
                    std::mem::discriminant(&actual) == std::mem::discriminant(&expected)
                        && actual.to_string() == expected.to_string(),
                    "joint {label} diagnostic differs"
                );
            }
            _ => panic!("joint {label} success/error differs (C status {status})"),
        }
    }
}

#[test]
fn audio_speech_native_controls_distinguish_omitted_and_zero() {
    let pcm = [-0.5, 0.0, 0.5];
    let mut params = SpeechParams {
        text: Some("read"),
        language: Some("en"),
        reference: Some((&pcm, 16_000)),
        lyrics: Some("lyrics"),
        description: Some("description"),
        audio_duration_s: 3.0,
        num_inference_steps: 6,
        seed: -11,
        ..SpeechParams::default()
    };
    let strings = SpeechStrings::new(&params).unwrap();
    let omitted = strings.native_params(&params).unwrap();
    params.guidance_scale = Some(0.0);
    let explicit = strings.native_params(&params).unwrap();
    assert_eq!(
        (omitted.has_guidance_scale, explicit.has_guidance_scale),
        (0, 1)
    );
    assert_eq!(explicit.guidance_scale.to_bits(), 0.0_f64.to_bits());
    assert_eq!(explicit.audio_duration_s.to_bits(), 3.0_f64.to_bits());
    assert_eq!((explicit.num_inference_steps, explicit.seed), (6, -11));
    assert_eq!(explicit.reference_audio, pcm.as_ptr());
    assert_eq!(
        (explicit.n_reference_audio, explicit.reference_sample_rate),
        (3, 16_000)
    );
    for (pointer, value) in [
        (explicit.text, c"read"),
        (explicit.language, c"en"),
        (explicit.lyrics, c"lyrics"),
        (explicit.description, c"description"),
    ] {
        // SAFETY: strings owns an immutable terminated buffer for each present field.
        assert_eq!(unsafe { CStr::from_ptr(pointer) }, value);
    }
    assert!(SpeechStrings::new(&SpeechParams {
        text: Some("a\0b"),
        ..params
    })
    .is_err());
    let empty = SpeechParams::default();
    let empty_raw = SpeechStrings::new(&empty)
        .unwrap()
        .native_params(&empty)
        .unwrap();
    assert!(empty_raw.text.is_null() && empty_raw.reference_audio.is_null());
}

#[test]
fn audio_indextts_capabilities_and_native_refusal() {
    // The pinned native family recognizes config.yaml before staging weights.
    // This proves capabilities and refusal only, not voice synthesis.
    let root = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../vllm-cpp-sys/vllm.cpp/tests/vllm/models"
    ));
    let base = fixture().join("ctc");
    let err = SpeechEngine::load(&SpeechModelParams::new(&base)).unwrap_err();
    assert!(
        matches!(err, Error::ModelLoad { message } if message.contains("indextts2") && message.contains("minimax-music3"))
    );
    let scratch =
        std::env::temp_dir().join(format!("vllm-cpp-index-config-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::copy(
        root.join("indextts2_config.yaml"),
        scratch.join("config.yaml"),
    )
    .unwrap();
    let mut config = SpeechModelParams::new(&scratch);
    for family in [None, Some("indextts2")] {
        config.family = family;
        let mut engine = SpeechEngine::load(&config).unwrap();
        assert_eq!(
            (engine.family(), engine.sample_rate(), engine.device()),
            ("indextts2", 22_050, SpeechDevice::Cpu)
        );
        assert!(engine.requires_reference_audio());
        let params = SpeechParams {
            text: Some("hello"),
            ..SpeechParams::default()
        };
        for _ in 0..2 {
            assert!(
                matches!(engine.synthesize(&params), Err(Error::Runtime { message }) if message.contains("reference clip is REQUIRED"))
            );
        }
        let params = SpeechParams {
            reference: Some((&[0.0; 16], 16_000)),
            ..params
        };
        assert!(
            matches!(engine.synthesize(&params), Err(Error::Runtime { message }) if message.contains(".tiktoken"))
        );
    }
    config.family = Some("not-a-speech-family");
    assert!(
        matches!(SpeechEngine::load(&config), Err(Error::ModelLoad { message }) if message.contains("not-a-speech-family"))
    );
    config.family = Some("indextts2");
    config.device = SpeechDevice::Accelerator;
    // This native family currently ignores the accelerator request. Report
    // the device actually granted rather than echoing the requested device.
    assert_eq!(
        SpeechEngine::load(&config).unwrap().device(),
        SpeechDevice::Cpu
    );
}

#[test]
fn audio_joint_result_preserves_empty_and_nested_output() {
    check_abi().unwrap();
    let mut out = ffi::vllm_sas_result {
        utterances: ptr::null_mut(),
        n_utterances: 0,
    };
    assert_eq!(NativeUtterances(&mut out).copy_utterances().unwrap(), []);
    out.n_utterances = 1;
    assert!(NativeUtterances(&mut out).copy_utterances().is_err());
    assert_eq!(out.n_utterances, 0);

    for (bytes, valid) in [(b"word\0".as_slice(), true), (b"\xff\0".as_slice(), false)] {
        let native = [
            ffi::vllm_speaker_utterance {
                speaker: 7,
                text: c_copy(bytes).cast(),
                start: 0.0,
                end: 0.25,
                conf: 0.75,
            },
            ffi::vllm_speaker_utterance {
                speaker: 3,
                text: ptr::null_mut(),
                start: 0.25,
                end: 1.0,
                conf: 0.5,
            },
        ];
        out = ffi::vllm_sas_result {
            utterances: c_copy(&native),
            n_utterances: 2,
        };
        let result = NativeUtterances(&mut out).copy_utterances();
        assert!(out.utterances.is_null());
        assert_eq!(out.n_utterances, 0);
        if valid {
            assert_eq!(
                result.unwrap(),
                [
                    SpeakerUtterance {
                        speaker: 7,
                        text: Some("word".into()),
                        start: 0.0,
                        end: 0.25,
                        confidence: 0.75
                    },
                    SpeakerUtterance {
                        speaker: 3,
                        text: None,
                        start: 0.25,
                        end: 1.0,
                        confidence: 0.5
                    },
                ]
            );
        } else {
            assert!(matches!(result, Err(Error::InvalidUtf8 { .. })));
        }
    }
}

fn c_copy<T: Copy>(values: &[T]) -> *mut T {
    unsafe extern "C" {
        fn malloc(bytes: usize) -> *mut std::ffi::c_void;
    }
    // SAFETY: allocate with the native result destructor's allocator and copy exactly the slice size.
    unsafe {
        let out = malloc(std::mem::size_of_val(values)).cast::<T>();
        assert!(!out.is_null());
        ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
        out
    }
}

#[test]
fn audio_diarization_copies_order_and_releases_native_allocation() {
    check_abi().unwrap();
    let input = [
        ffi::vllm_speaker_segment {
            speaker: 7,
            start: 0.0,
            end: 0.25,
        },
        ffi::vllm_speaker_segment {
            speaker: 3,
            start: 0.25,
            end: 1.0,
        },
    ];
    let mut out = ffi::vllm_diarization {
        segments: c_copy(&input),
        n_segments: 2,
    };
    let copy = NativeDiarization(&mut out).copy_segments().unwrap();
    assert_eq!(
        copy,
        [
            SpeakerSegment {
                speaker: 7,
                start: 0.0,
                end: 0.25
            },
            SpeakerSegment {
                speaker: 3,
                start: 0.25,
                end: 1.0
            }
        ]
    );
    assert!(out.segments.is_null());
    assert_eq!(out.n_segments, 0);
    assert_eq!(NativeDiarization(&mut out).copy_segments().unwrap(), []);
    for count in [-1, 1] {
        out.n_segments = count;
        assert!(NativeDiarization(&mut out).copy_segments().is_err());
        assert_eq!(out.n_segments, 0);
    }
}

#[test]
fn audio_diarization_releases_nonnull_empty_result() {
    check_abi().unwrap();
    // The native JSON parser allocates one byte for zero segments. This is
    // an ownership fixture, not an inference result.
    let mut out = ffi::vllm_diarization {
        segments: c_copy(&[0_u8]).cast(),
        n_segments: 0,
    };
    let segments = {
        let guard = NativeDiarization(&mut out);
        assert!(!guard.0.segments.is_null());
        guard.copy_segments().unwrap()
    };
    assert_eq!(segments, []);
    assert!(out.segments.is_null());
    assert_eq!(out.n_segments, 0);
}

#[test]
fn audio_waveform_copies_planar_samples_and_length_delimited_bytes() {
    check_abi().unwrap();
    let samples = [-0.5_f32, 0.0, 0.25, 0.5, -0.75, 0.0];
    let wav = b"RIFF\0\0\xffWAVE\0";
    let mut out = ffi::vllm_speech_result {
        samples: c_copy(&samples),
        n_samples: 3,
        sample_rate: 44_100,
        channels: 2,
        wav: c_copy(wav).cast(),
        n_wav: i64::try_from(wav.len()).unwrap(),
    };
    let audio = NativeSpeech(&mut out).copy_audio().unwrap();
    assert_eq!(audio.samples, samples);
    assert_eq!(audio.wav, wav);
    assert_eq!(
        (audio.samples_per_channel, audio.sample_rate, audio.channels),
        (3, 44_100, 2)
    );
    assert!(out.samples.is_null() && out.wav.is_null());
    assert_eq!((out.n_samples, out.n_wav), (0, 0));
}

#[test]
fn audio_waveform_rejects_bad_metadata_and_frees_on_error() {
    check_abi().unwrap();
    for (samples, wav, rate, channels) in [
        (-1, 1, 44_100, 2),
        (1, -1, 44_100, 2),
        (0, 1, -1, 2),
        (0, 1, 44_100, 0),
        (i64::MAX, 1, 44_100, 4),
        (i64::MAX / 2, 1, 44_100, 1),
    ] {
        let mut out = ffi::vllm_speech_result {
            samples: c_copy(&[0.0_f32; 2]),
            n_samples: samples,
            sample_rate: rate,
            channels,
            wav: c_copy(&[0_u8]).cast(),
            n_wav: wav,
        };
        assert!(matches!(
            NativeSpeech(&mut out).copy_audio(),
            Err(Error::InvalidNativeOutput { .. })
        ));
        assert!(out.samples.is_null() && out.wav.is_null());
        assert_eq!((out.n_samples, out.n_wav), (0, 0));
    }
    let mut out = ffi::vllm_speech_result {
        samples: ptr::null_mut(),
        n_samples: 0,
        sample_rate: 44_100,
        channels: 1,
        wav: ptr::null_mut(),
        n_wav: 1,
    };
    assert!(matches!(
        NativeSpeech(&mut out).copy_audio(),
        Err(Error::InvalidNativeOutput {
            field: "speech WAV",
            ..
        })
    ));
}
