//! Exercise the raw pretokenized completion ABI independently of the safe wrapper.

#[path = "support/tiny_model.rs"]
mod tiny_model;

use std::ffi::{CStr, CString};
use std::ptr;
use vllm_cpp_sys as sys;

#[test]
fn native_pretokenized_completion() {
    let model = tiny_model::TinyModel::new().unwrap();
    let path = CString::new(model.path().as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: All inputs and output storage remain live through their calls.
    // Free native owners before asserting on the copied results.
    let (status, tokens, count, text) = unsafe {
        let mut model_params = sys::vllm_model_params_default();
        model_params.model_path = path.as_ptr();
        model_params.device = 1; // CPU
        model_params.num_blocks = 16;
        model_params.max_model_len = 128;
        model_params.max_num_seqs = 4;
        model_params.max_num_batched_tokens = 128;
        let mut engine = ptr::null_mut();
        let status = sys::vllm_engine_load(&raw const model_params, &raw mut engine);
        assert_eq!(status, sys::vllm_status_VLLM_OK);
        assert!(!engine.is_null());

        let mut params = sys::vllm_sampling_params_default();
        params.temperature = 0.0;
        params.max_tokens = 3;
        let prompt = [0, 1]; // "a" with the Metaspace prefix.
        let mut tokens = [-1; 3];
        let mut count = 0;
        let mut out = sys::vllm_completion {
            text: ptr::null_mut(),
            finish_reason: ptr::null(),
            prompt_tokens: 0,
            completion_tokens: 0,
        };
        let status = sys::vllm_complete_tokens(
            engine,
            prompt.as_ptr(),
            2,
            &raw const params,
            tokens.as_mut_ptr(),
            3,
            &raw mut count,
            &raw mut out,
        );
        let text = (!out.text.is_null()).then(|| CStr::from_ptr(out.text).to_owned());
        sys::vllm_completion_free(&raw mut out);
        sys::vllm_engine_free(engine);
        (status, tokens, count, text)
    };
    assert_eq!(status, sys::vllm_status_VLLM_OK);
    assert_eq!(count, 3);
    assert_eq!(tokens, [2, 3, 2]);
    assert_eq!(text.as_deref(), Some(c"bcb"));
}
