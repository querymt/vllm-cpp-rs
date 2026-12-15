//! Verifies that every ABI symbol links with the expected signature.

use std::collections::BTreeSet;
#[cfg(feature = "bundled")]
use std::ffi::CString;
use std::ffi::{c_char, c_void, CStr};

use vllm_cpp_sys as ffi;

const ABI_VERSION: i32 = 30;
const _: [(); ABI_VERSION as usize] = [(); ffi::VLLM_ABI_VERSION as usize];

unsafe extern "C" fn token_callback(
    _delta_text: *const c_char,
    _finished: bool,
    _user_data: *mut c_void,
) -> bool {
    true
}

unsafe extern "C" fn logits_processor(
    _token_ids: *const i32,
    _n_token_ids: i32,
    _logits: *mut f32,
    _vocab_size: i32,
    _user_data: *mut c_void,
) {
}

macro_rules! c_api_inventory {
    ($($name:ident: $signature:ty;)+) => {
        #[test]
        fn every_c_api_symbol_links_with_the_header_signature() {
            let symbols: [(&str, *const ()); 59] = [$({
                let function: $signature = ffi::$name;
                (stringify!($name), function as *const ())
            }),+];
            assert_eq!(
                symbols.iter().map(|(name, _)| name).collect::<BTreeSet<_>>().len(),
                symbols.len()
            );
            // Keep the symbol references live even in optimized test builds.
            std::hint::black_box(symbols);
        }
    };
}

c_api_inventory! {
    vllm_model_params_default: unsafe extern "C" fn() -> ffi::vllm_model_params;
    vllm_sampling_params_default: unsafe extern "C" fn() -> ffi::vllm_sampling_params;
    vllm_engine_load: unsafe extern "C" fn(*const ffi::vllm_model_params, *mut *mut ffi::vllm_engine) -> ffi::vllm_status;
    vllm_engine_free: unsafe extern "C" fn(*mut ffi::vllm_engine);
    vllm_complete: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *const ffi::vllm_sampling_params, *mut ffi::vllm_completion) -> ffi::vllm_status;
    vllm_complete_tokens: unsafe extern "C" fn(*mut ffi::vllm_engine, *const i32, i32, *const ffi::vllm_sampling_params, *mut i32, i32, *mut i32, *mut ffi::vllm_completion) -> ffi::vllm_status;
    vllm_complete_stream: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *const ffi::vllm_sampling_params, ffi::vllm_token_callback, *mut c_void) -> ffi::vllm_status;
    vllm_request_submit: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *const ffi::vllm_sampling_params, ffi::vllm_token_callback, *mut c_void, *mut *mut ffi::vllm_request) -> ffi::vllm_status;
    vllm_request_cancel: unsafe extern "C" fn(*mut ffi::vllm_request) -> ffi::vllm_status;
    vllm_request_wait: unsafe extern "C" fn(*mut ffi::vllm_request) -> ffi::vllm_status;
    vllm_request_done: unsafe extern "C" fn(*const ffi::vllm_request) -> bool;
    vllm_request_error: unsafe extern "C" fn(*const ffi::vllm_request) -> *const c_char;
    vllm_request_free: unsafe extern "C" fn(*mut ffi::vllm_request);
    vllm_chat: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *mut *mut c_char) -> ffi::vllm_status;
    vllm_chat_stream: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, ffi::vllm_token_callback, *mut c_void) -> ffi::vllm_status;
    vllm_transcription_params_default: unsafe extern "C" fn() -> ffi::vllm_transcription_params;
    vllm_transcribe: unsafe extern "C" fn(*mut ffi::vllm_engine, *const ffi::vllm_transcription_params, *mut ffi::vllm_transcription) -> ffi::vllm_status;
    vllm_transcription_free: unsafe extern "C" fn(*mut ffi::vllm_transcription);
    vllm_embed: unsafe extern "C" fn(*mut ffi::vllm_engine, *const *const c_char, i32, *mut ffi::vllm_embedding_result) -> ffi::vllm_status;
    vllm_embedding_result_free: unsafe extern "C" fn(*mut ffi::vllm_embedding_result);
    vllm_video_model_params_default: unsafe extern "C" fn() -> ffi::vllm_video_model_params;
    vllm_video_params_default: unsafe extern "C" fn() -> ffi::vllm_video_params;
    vllm_video_engine_load: unsafe extern "C" fn(*const ffi::vllm_video_model_params, *mut *mut ffi::vllm_video_engine) -> ffi::vllm_status;
    vllm_video_engine_free: unsafe extern "C" fn(*mut ffi::vllm_video_engine);
    vllm_video_generate: unsafe extern "C" fn(*mut ffi::vllm_video_engine, *const ffi::vllm_video_params, *mut ffi::vllm_video_result) -> ffi::vllm_status;
    vllm_video_result_free: unsafe extern "C" fn(*mut ffi::vllm_video_result);
    vllm_video_mux_params_default: unsafe extern "C" fn() -> ffi::vllm_video_mux_params;
    vllm_video_mux_argv: unsafe extern "C" fn(*const ffi::vllm_video_mux_params, *mut *mut *mut c_char, *mut i32) -> ffi::vllm_status;
    vllm_video_mux_argv_free: unsafe extern "C" fn(*mut *mut c_char, i32);
    vllm_string_free: unsafe extern "C" fn(*mut c_char);
    vllm_completion_free: unsafe extern "C" fn(*mut ffi::vllm_completion);
    vllm_last_error: unsafe extern "C" fn() -> *const c_char;
    vllm_version: unsafe extern "C" fn() -> *const c_char;
    vllm_server_main: unsafe extern "C" fn(i32, *mut *mut c_char) -> i32;
    vllm_abi_version: unsafe extern "C" fn() -> i32;

    // Added in the ABI 30 snapshot.
    vllm_engine_spec_acceptance: unsafe extern "C" fn(*const ffi::vllm_engine, *mut ffi::vllm_spec_acceptance) -> ffi::vllm_status;
    vllm_diarization_load: unsafe extern "C" fn(*const c_char) -> *mut ffi::vllm_engine;
    vllm_diarize_path: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *mut ffi::vllm_diarization) -> ffi::vllm_status;
    vllm_diarize_pcm: unsafe extern "C" fn(*mut ffi::vllm_engine, *const f32, i64, i32, *mut ffi::vllm_diarization) -> ffi::vllm_status;
    vllm_diarization_free: unsafe extern "C" fn(*mut ffi::vllm_diarization);
    vllm_transcribe_and_diarize: unsafe extern "C" fn(*mut ffi::vllm_engine, *mut ffi::vllm_engine, *const c_char, *mut ffi::vllm_sas_result) -> ffi::vllm_status;
    vllm_transcribe_and_diarize_pcm: unsafe extern "C" fn(*mut ffi::vllm_engine, *mut ffi::vllm_engine, *const f32, i64, i32, *mut ffi::vllm_sas_result) -> ffi::vllm_status;
    vllm_sas_result_free: unsafe extern "C" fn(*mut ffi::vllm_sas_result);
    vllm_gliner_ner: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *const *const c_char, i32, f32, i32, *mut ffi::vllm_ner_result) -> ffi::vllm_status;
    vllm_ner_result_free: unsafe extern "C" fn(*mut ffi::vllm_ner_result);
    vllm_decide: unsafe extern "C" fn(*mut ffi::vllm_engine, *const c_char, *mut *mut c_char) -> ffi::vllm_status;
    vllm_decide_free: unsafe extern "C" fn(*mut c_char);
    vllm_video_engine_family: unsafe extern "C" fn(*const ffi::vllm_video_engine) -> *const c_char;
    vllm_video_last_phase_log: unsafe extern "C" fn(*const ffi::vllm_video_engine) -> *const c_char;
    vllm_speech_model_params_default: unsafe extern "C" fn() -> ffi::vllm_speech_model_params;
    vllm_speech_params_default: unsafe extern "C" fn() -> ffi::vllm_speech_params;
    vllm_speech_engine_load: unsafe extern "C" fn(*const ffi::vllm_speech_model_params, *mut *mut ffi::vllm_speech_engine) -> ffi::vllm_status;
    vllm_speech_engine_free: unsafe extern "C" fn(*mut ffi::vllm_speech_engine);
    vllm_speech_engine_family: unsafe extern "C" fn(*const ffi::vllm_speech_engine) -> *const c_char;
    vllm_speech_engine_sample_rate: unsafe extern "C" fn(*const ffi::vllm_speech_engine) -> i32;
    vllm_speech_engine_requires_reference_audio: unsafe extern "C" fn(*const ffi::vllm_speech_engine) -> i32;
    vllm_speech_engine_device: unsafe extern "C" fn(*const ffi::vllm_speech_engine) -> i32;
    vllm_synthesize: unsafe extern "C" fn(*mut ffi::vllm_speech_engine, *const ffi::vllm_speech_params, *mut ffi::vllm_speech_result) -> ffi::vllm_status;
    vllm_speech_result_free: unsafe extern "C" fn(*mut ffi::vllm_speech_result);
}

#[test]
fn reports_target_identity_and_handles_invalid_model_path() {
    // Check the version before invoking a function returning parameters by value.
    assert_eq!(unsafe { ffi::vllm_abi_version() }, ABI_VERSION);

    let version = unsafe { CStr::from_ptr(ffi::vllm_version()) };
    assert!(version.to_bytes().starts_with(b"0.0.3"), "{version:?}");

    let mut params = unsafe { ffi::vllm_model_params_default() };
    params.model_path = c"/nonexistent/vllm-cpp-rs-sys-model".as_ptr();
    let mut engine = std::ptr::null_mut();
    let status = unsafe { ffi::vllm_engine_load(&raw const params, &raw mut engine) };

    assert_eq!(status, ffi::vllm_status_VLLM_ERR_MODEL_LOAD);
    assert!(engine.is_null());
    let error = unsafe { CStr::from_ptr(ffi::vllm_last_error()) };
    assert_ne!(error.to_bytes(), []);
}

#[cfg(feature = "bundled")]
#[test]
fn bundled_server_entry_point_reports_the_server_off_stub() {
    let mut arguments = [
        CString::new("vllm-server").unwrap(),
        CString::new("--help").unwrap(),
    ];
    let mut argv = arguments
        .iter_mut()
        .map(|argument| argument.as_ptr().cast_mut())
        .collect::<Vec<_>>();
    let status =
        unsafe { ffi::vllm_server_main(i32::try_from(argv.len()).unwrap(), argv.as_mut_ptr()) };
    assert_eq!(status, 1);
    let error = unsafe { CStr::from_ptr(ffi::vllm_last_error()) };
    assert_eq!(
        error.to_bytes(),
        b"vllm_server_main: this library was built without VLLM_CPP_SERVER; rebuild with -DVLLM_CPP_SERVER=ON to serve HTTP"
    );
}

#[cfg(feature = "bundled")]
#[test]
fn bundled_diarization_loader_matches_the_selected_feature() {
    let path = c"/nonexistent/vllm-cpp-rs-diarizer.gguf";
    // SAFETY: path is a readable NUL-terminated string; the nonexistent model returns no handle.
    let engine = unsafe { ffi::vllm_diarization_load(path.as_ptr()) };
    assert!(engine.is_null());
    // SAFETY: last_error is borrowed from this thread until the next native call.
    let error = unsafe { CStr::from_ptr(ffi::vllm_last_error()) };
    if cfg!(feature = "diarization") {
        let mut expected = b"vllm_diarization_load: parakeet_capi_load failed: ".to_vec();
        expected.extend_from_slice(path.to_bytes());
        assert_eq!(error.to_bytes(), expected);
    } else {
        assert_eq!(error, c"vllm_diarization_load: diarization not compiled in");
    }
}

#[test]
fn callback_types_match_header_contract_and_are_nullable() {
    let token: ffi::vllm_token_callback = Some(token_callback);
    let no_token: ffi::vllm_token_callback = None;
    let logits: ffi::vllm_logits_processor = Some(logits_processor);
    let no_logits: ffi::vllm_logits_processor = None;
    assert!(token.is_some());
    assert!(no_token.is_none());
    assert!(logits.is_some());
    assert!(no_logits.is_none());
}
