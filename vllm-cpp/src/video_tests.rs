use super::*;
use crate::{VideoDevice, VideoPartition};

fn assert_native_pairs(
    keys: *const *const c_char,
    values: *const *const c_char,
    count: i32,
    expected: &[(&CStr, &CStr)],
) {
    assert_eq!(usize::try_from(count).unwrap(), expected.len());
    for (index, &(key, value)) in expected.iter().enumerate() {
        // SAFETY: executed inside with_native while both arrays and strings live.
        unsafe {
            assert_eq!(CStr::from_ptr(*keys.add(index)), key);
            assert_eq!(CStr::from_ptr(*values.add(index)), value);
        }
    }
}

#[test]
fn video_extras_are_independent_after_clone_and_move() {
    let load = VideoModelParams::default();
    let render = VideoParams::default();
    load.with_native(|raw| {
        assert!(raw.family.is_null() && raw.extra_keys.is_null() && raw.extra_values.is_null());
        assert_eq!((raw.n_extras, raw.device), (0, 0));
    });
    render.with_native(|raw| {
        assert!(raw.extra_keys.is_null() && raw.extra_values.is_null());
        assert_eq!(raw.n_extras, 0);
    });
    let load = load
        .with_family(String::from("ltx-2.5"))
        .unwrap()
        .with_device(VideoDevice::Accelerator)
        .with_extra(String::from("pipeline_kind"), String::from("ic_lora"))
        .unwrap()
        .with_extra("lora_path", "adapter = 1.safetensors")
        .unwrap();
    let render = render
        .with_extra("image_crf", String::from("0"))
        .unwrap()
        .with_extra("ref_video_strength", "0.5")
        .unwrap();
    let clone = load.clone().with_extra("lora_strength", "0.75").unwrap();
    load.with_native(|raw| assert_eq!(raw.n_extras, 2));
    let moved = Box::new(clone);
    drop(load);
    moved.with_native(|raw| {
        assert_eq!(raw.device, 1);
        // SAFETY: the live params own the NUL-terminated family.
        assert_eq!(unsafe { CStr::from_ptr(raw.family) }, c"ltx-2.5");
        assert_native_pairs(
            raw.extra_keys,
            raw.extra_values,
            raw.n_extras,
            &[
                (c"pipeline_kind", c"ic_lora"),
                (c"lora_path", c"adapter = 1.safetensors"),
                (c"lora_strength", c"0.75"),
            ],
        );
    });
    let render_clone = render.clone();
    drop(render);
    render_clone.with_native(|raw| {
        assert_native_pairs(
            raw.extra_keys,
            raw.extra_values,
            raw.n_extras,
            &[(c"image_crf", c"0"), (c"ref_video_strength", c"0.5")],
        );
    });
    assert!(moved.with_extra("key\0", "value").is_err());
    assert!(render_clone.with_extra("key", "value\0").is_err());
    assert_eq!(VideoDevice::Accelerator, VideoDevice::Cuda);
}

#[test]
fn video_load_preserves_native_partition_conflict() {
    let base = VideoModelParams::default()
        .with_dit_path("unused.gguf")
        .unwrap()
        .with_partition(VideoPartition::Fl2va);
    let conflict = base.clone().with_extra("partition", "ref2va").unwrap();
    assert!(
        matches!(VideoEngine::load(&conflict), Err(Error::InvalidArgument { message }) if message.contains("disagree"))
    );
    let replaced = conflict
        .with_extra("partition", "fl2va")
        .unwrap()
        .with_family("not-a-video-family")
        .unwrap();
    assert!(
        matches!(VideoEngine::load(&replaced), Err(Error::ModelLoad { message }) if message.contains("no family named"))
    );
    let empty = base.with_extra("", "value").unwrap();
    assert!(
        matches!(VideoEngine::load(&empty), Err(Error::InvalidArgument { message }) if message.contains("empty key"))
    );
}

#[test]
fn video_mux_space_boundaries_match_c_without_touching_files() {
    let params = VideoMuxParams::default()
        .with_frame_pattern("input dir/frame_%06d.ppm")
        .unwrap()
        .with_audio_path("input dir/audio mix.wav")
        .unwrap()
        .with_output_path("output dir/final cut.mp4")
        .unwrap();
    let mut argv = ptr::null_mut();
    let mut count = 0;
    // SAFETY: params owns its paths; output slots are writable and distinct.
    status_result(unsafe {
        ffi::vllm_video_mux_argv(&raw const params.raw, &raw mut argv, &raw mut count)
    })
    .unwrap();
    let guard = NativeArgv(argv, count);
    let expected: Vec<_> = (0..usize::try_from(count).unwrap())
        .map(|i| {
            // SAFETY: the guard retains the argc native entries and strings.
            OsString::from(unsafe { CStr::from_ptr(*guard.0.add(i)) }.to_str().unwrap())
        })
        .collect();
    drop(guard);
    let actual = compose_video_mux_argv(&params).unwrap();
    assert_eq!(actual, expected);
    for arg in [
        "input dir/frame_%06d.ppm",
        "input dir/audio mix.wav",
        "output dir/final cut.mp4",
    ] {
        assert!(actual.iter().any(|a| a == arg));
    }
}

fn fixture_model(root: &Path, ltx: bool) -> VideoModelParams {
    let base = VideoModelParams::default()
        .with_dit_path(root.join(if ltx { "dit.safetensors" } else { "dit.gguf" }))
        .unwrap()
        .with_video_vae_path(root.join("video_vae.safetensors"))
        .unwrap()
        .with_audio_vae_path(root.join("audio_vae.safetensors"))
        .unwrap();
    if ltx {
        base.with_family("ltx-2.5")
            .unwrap()
            .with_prompt_embeds_path(root.join("video_prompt_embeds.f32"))
            .unwrap()
            .with_extra(
                "audio_prompt_embeds_path",
                root.join("audio_prompt_embeds.f32").to_str().unwrap(),
            )
            .unwrap()
            .with_extra("pipeline_kind", "distilled_two_stage")
            .unwrap()
            .with_extra("checkpoint_class", "distilled")
            .unwrap()
            .with_extra("max_phase", "0")
            .unwrap()
    } else {
        base.with_video_vae_config_path(root.join("video_vae_config.json"))
            .unwrap()
            .with_audio_vae_config_path(root.join("audio_vae_config.json"))
            .unwrap()
            .with_prompt_embeds_path(root.join("prompt_embeds.f32"))
            .unwrap()
            .with_partition(VideoPartition::Fl2va)
    }
}

#[test]
#[ignore = "requires locally generated pinned upstream H3 and LTX fixtures"]
fn video_fixture_renders_match_direct_c_and_keep_phase_snapshots() {
    let fixtures = PathBuf::from(std::env::var_os("VLLM_CPP_TEST_VIDEO_FIXTURES").unwrap());
    let output = fixtures.join(format!("video parity {}", std::process::id()));
    std::fs::create_dir(&output).unwrap();
    compare_fixture(&fixtures.join("h3"), &output, false);
    compare_fixture(&fixtures.join("ltx"), &output, true);
    verify_native_load_extra_behavior(&fixtures);
}

fn verify_native_load_extra_behavior(fixtures: &Path) {
    let h3 = fixture_model(&fixtures.join("h3"), false);
    let ltx = fixture_model(&fixtures.join("ltx"), true);
    for (model, expected) in [(h3, "minimax-h3"), (ltx, "ltx-2.5")] {
        let model = model.with_extra("not_a_video_extra", "1").unwrap();
        let mut handle = ptr::null_mut();
        // SAFETY: the test owns all inputs and the initialized output slot.
        let status =
            model.with_native(|raw| unsafe { ffi::vllm_video_engine_load(raw, &raw mut handle) });
        let native = status_result(status);
        let safe = VideoEngine::load(&model);
        if expected == "minimax-h3" {
            native.unwrap();
            assert!(!handle.is_null());
            // SAFETY: success transferred this distinct native owner to the test.
            unsafe { ffi::vllm_video_engine_free(handle) };
            assert_eq!(safe.unwrap().family(), expected);
        } else {
            assert!(handle.is_null());
            let error = native.unwrap_err();
            assert!(
                matches!(&error, Error::ModelLoad { message } if message.contains("unknown load extra"))
            );
            assert_eq!(safe.unwrap_err().to_string(), error.to_string());
        }
    }
}

fn compare_fixture(root: &Path, output: &Path, ltx: bool) {
    let model = fixture_model(root, ltx);
    let name = if ltx { "ltx-2.5" } else { "minimax-h3" };
    let c_out = output.join(format!("{name} C output"));
    let rust_out = output.join(format!("{name} Rust output"));
    let second_out = output.join(format!("{name} second output"));
    let side = if ltx { 64 } else { 32 };
    let params = VideoParams::default()
        .with_dimensions(side, side)
        .with_num_frames(if ltx { 9 } else { 5 })
        .with_steps(if ltx { 0 } else { 3 })
        .with_seed(Some(7))
        .with_output_dir(&c_out)
        .unwrap();
    let (native, c_log) = direct_fixture_render(&model, &params, name);
    let engine = VideoEngine::load(&model).unwrap();
    assert_eq!(engine.family(), name);
    assert_eq!(engine.last_phase_log().unwrap(), None);
    let rendered = engine
        .generate(&params.clone().with_output_dir(&rust_out).unwrap())
        .unwrap();
    assert_eq!(rendered.frame_dir, rust_out);
    assert_eq!(rendered.audio_path, rust_out.join("audio.wav"));
    assert_eq!(
        (
            rendered.frame_count,
            rendered.width,
            rendered.height,
            rendered.fps,
            rendered.sample_rate
        ),
        (
            native.frame_count,
            native.width,
            native.height,
            native.fps,
            native.sample_rate
        )
    );
    compare_artifacts(&c_out, &rust_out, rendered.frame_count);
    let first = engine.last_phase_log().unwrap();
    assert_eq!(
        c_log.as_deref().and_then(Path::file_name),
        first.as_deref().and_then(Path::file_name)
    );
    assert_eq!(first.is_some(), ltx);
    let bad = params.clone().with_extra("not_a_video_extra", "1").unwrap();
    let error = engine.generate(&bad).unwrap_err();
    let mut invalid = MaybeUninit::uninit();
    // SAFETY: this test is single-threaded here and all call inputs are live.
    let status = bad.with_native(|raw| unsafe {
        ffi::vllm_video_generate(engine.raw.as_ptr(), raw, invalid.as_mut_ptr())
    });
    let direct = status_result(status).unwrap_err();
    assert!(matches!(&direct, Error::Runtime { message } if message.contains("not_a_video_extra")));
    assert_eq!(error.to_string(), direct.to_string());
    assert_eq!(engine.last_phase_log().unwrap(), first);
    let barrier = std::sync::Barrier::new(2);
    let second = std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            barrier.wait();
            engine
                .generate(&params.with_output_dir(&second_out).unwrap())
                .unwrap()
        });
        barrier.wait();
        for _ in 0..16 {
            if let Some(snapshot) = engine.last_phase_log().unwrap() {
                let parent = snapshot.parent().unwrap();
                assert!(parent == rust_out || parent == second_out);
            }
        }
        worker.join().unwrap()
    });
    let last = engine.last_phase_log().unwrap();
    drop(engine);
    if ltx {
        assert_eq!(first.as_deref().unwrap().parent().unwrap(), rust_out);
        assert_eq!(last.as_deref().unwrap().parent().unwrap(), second_out);
        assert!(first.unwrap().is_file() && last.unwrap().is_file());
    }
    let audio = second.audio_path.clone();
    drop(second);
    assert!(audio.is_file());
    assert!(!second_out.join("video.mp4").exists());
}

fn compare_artifacts(c_out: &Path, rust_out: &Path, frame_count: u32) {
    assert!(frame_count > 0);
    let mut count = 0;
    for entry in std::fs::read_dir(c_out).unwrap() {
        let entry = entry.unwrap();
        if entry
            .path()
            .extension()
            .is_some_and(|ext| ext == "ppm" || ext == "wav")
        {
            assert_eq!(
                std::fs::read(entry.path()).unwrap(),
                std::fs::read(rust_out.join(entry.file_name())).unwrap()
            );
            count += 1;
        }
    }
    assert_eq!(count, frame_count + 1);
}

fn direct_fixture_render(
    model: &VideoModelParams,
    params: &VideoParams,
    family: &str,
) -> (VideoResult, Option<PathBuf>) {
    check_abi().unwrap();
    let mut engine = ptr::null_mut();
    {
        let _lock = ENGINE_LOAD.lock().unwrap();
        // SAFETY: views hold all inputs and the call transfers a new handle on success.
        status_result(
            model.with_native(|raw| unsafe { ffi::vllm_video_engine_load(raw, &raw mut engine) }),
        )
        .unwrap();
    }
    let raw = NonNull::new(engine).unwrap();
    let owner = VideoEngine {
        raw,
        family: String::new(),
        native_lock: Mutex::new(()),
    };
    // SAFETY: this live handle is only used on this thread.
    unsafe {
        assert_eq!(
            CStr::from_ptr(ffi::vllm_video_engine_family(engine))
                .to_str()
                .unwrap(),
            family
        );
    };
    let mut result = MaybeUninit::uninit();
    // SAFETY: the owner is live and exclusive in this test, and the C view covers all inputs.
    status_result(
        params.with_native(|p| unsafe { ffi::vllm_video_generate(engine, p, result.as_mut_ptr()) }),
    )
    .unwrap();
    // SAFETY: success initialized the result and transferred ownership.
    let result = NativeVideo(unsafe { result.assume_init() });
    // SAFETY: there are no concurrent calls and the handle remains live through copying.
    let log = unsafe { ffi::vllm_video_last_phase_log(engine) };
    let path = (!log.is_null()).then(|| c_path_to_owned(log, "C phase log").unwrap());
    let copy = video_result_from_raw(&result.0).unwrap();
    drop(result);
    drop(owner);
    (copy, path)
}
