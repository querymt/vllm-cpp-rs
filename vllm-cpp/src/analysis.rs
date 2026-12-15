use std::ffi::CStr;
use std::mem::{size_of, MaybeUninit};
use std::os::raw::c_char;
use std::path::Path;
use std::ptr::{self, NonNull};

use vllm_cpp_sys as ffi;

use crate::abi::check_abi;
use crate::engine::OwnedEngine;
use crate::error::{invalid_configuration, status_result};
use crate::params::{check_blocking, to_cstring};
use crate::{Engine, Error, ModelParams};

#[derive(Debug)]
struct NerTask;

/// A GLiNER2.5 named entity recognition handle with exclusive access.
#[derive(Debug)]
pub struct NerEngine {
    inner: OwnedEngine<NerTask>,
}

/// An owned span returned by GLiNER2.5.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NerEntity {
    /// Supplied entity label.
    pub label: String,
    /// Surface text copied from the native result.
    pub text: String,
    /// Inclusive UTF-8 byte offset (native `char_start`).
    pub char_start: u32,
    /// Exclusive UTF-8 byte offset (native `char_end`).
    pub char_end: u32,
    /// Inclusive token index.
    pub token_start: u32,
    /// Exclusive token index.
    pub token_end: u32,
    /// Native sigmoid probability of the span score.
    pub confidence: f32,
}

impl NerEngine {
    /// Loads a local `BoundaryExtractor` checkpoint with native defaults.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch, invalid path, or failed load.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        Self::load_with_params(&ModelParams::default().with_model_path(path)?)
    }

    /// Loads a checkpoint with the specified model parameters.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch or failed load. Task compatibility
    /// is checked by [`Self::recognize`].
    pub fn load_with_params(params: &ModelParams) -> Result<Self, Error> {
        Ok(Self {
            inner: OwnedEngine::load(params)?,
        })
    }

    /// Runs blocking zero-shot NER, preserving the native order and spans.
    ///
    /// `threshold` is in `0.0..=1.0` (typically `0.5`). `max_width` is measured
    /// in tokens; zero selects the native default (12). Native byte offsets
    /// are approximate and need not be UTF-8 boundaries. Prefer the returned
    /// surface text to slicing the input.
    /// No matches is a successful empty result.
    ///
    /// # Errors
    /// Returns an error for invalid inputs, an unsupported model, failed
    /// inference, or malformed native output.
    pub fn recognize(
        &mut self,
        text: &str,
        labels: &[&str],
        threshold: f32,
        max_width: u32,
    ) -> Result<Vec<NerEntity>, Error> {
        let count = label_count(labels.len())?;
        if !(0.0..=1.0).contains(&threshold) {
            return Err(invalid_configuration("NER threshold must be in [0, 1]"));
        }
        let max_width = i32::try_from(max_width)
            .map_err(|_| invalid_configuration("NER span width exceeds i32::MAX"))?;
        i32::try_from(text.len())
            .map_err(|_| invalid_configuration("NER text exceeds the native offset range"))?;
        let text = to_cstring(text, "NER input text")?;
        let labels = labels
            .iter()
            .map(|label| to_cstring(label, "NER label"))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers: Vec<_> = labels.iter().map(|label| label.as_ptr()).collect();
        let mut out = MaybeUninit::uninit();
        // SAFETY: the live engine is exclusively borrowed for the call, the
        // NUL-terminated inputs outlive it and count matches the pointer array.
        status_result(unsafe {
            ffi::vllm_gliner_ner(
                self.inner.raw.as_ptr(),
                text.as_ptr(),
                pointers.as_ptr(),
                count,
                threshold,
                max_width,
                out.as_mut_ptr(),
            )
        })?;
        // SAFETY: success initializes the result and transfers ownership.
        let guard = NativeNer(unsafe { out.assume_init_mut() });
        guard.copy_entities()
    }
}

fn label_count(len: usize) -> Result<i32, Error> {
    if len == 0 {
        return Err(invalid_configuration("NER requires at least one label"));
    }
    i32::try_from(len).map_err(|_| invalid_configuration("too many NER labels"))
}

struct NativeNer<'a>(&'a mut ffi::vllm_ner_result);

impl Drop for NativeNer<'_> {
    fn drop(&mut self) {
        // SAFETY: this guard uniquely owns the result and all nested storage.
        unsafe { ffi::vllm_ner_result_free(self.0) };
    }
}

impl NativeNer<'_> {
    fn copy_entities(&self) -> Result<Vec<NerEntity>, Error> {
        let count = usize::try_from(self.0.n_entities)
            .map_err(|_| bad_output("NER entities", "negative count"))?;
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > isize::MAX as usize / size_of::<ffi::vllm_ner_entity>()
            || self.0.entities.is_null()
        {
            return Err(bad_output("NER entities", "invalid array pointer or size"));
        }
        // SAFETY: success guarantees a live aligned array of count elements;
        // the size fits isize and the guard outlives the borrow.
        let entities = unsafe { std::slice::from_raw_parts(self.0.entities, count) };
        entities.iter().map(copy_entity).collect()
    }
}

fn copy_entity(entity: &ffi::vllm_ner_entity) -> Result<NerEntity, Error> {
    let copy_string = |pointer: *const c_char, field| {
        if pointer.is_null() {
            return Err(bad_output(field, "null string"));
        }
        // SAFETY: native result strings are live and NUL-terminated.
        unsafe { CStr::from_ptr(pointer) }
            .to_str()
            .map(str::to_owned)
            .map_err(|_| Error::InvalidUtf8 { field })
    };
    let span = |start, end, field| {
        if end < start {
            return Err(bad_output(field, "reversed span"));
        }
        let start = u32::try_from(start).map_err(|_| bad_output(field, "negative offset"))?;
        let end = u32::try_from(end).map_err(|_| bad_output(field, "negative offset"))?;
        Ok((start, end))
    };
    let (char_start, char_end) = span(entity.char_start, entity.char_end, "NER byte span")?;
    let (token_start, token_end) = span(entity.token_start, entity.token_end, "NER token span")?;
    Ok(NerEntity {
        label: copy_string(entity.label, "NER label")?,
        text: copy_string(entity.text, "NER surface text")?,
        char_start,
        char_end,
        token_start,
        token_end,
        confidence: entity.confidence,
    })
}

impl Engine {
    /// Runs the loaded model's decision or scoring operation and copies its JSON response.
    ///
    /// Supply the model's native request body: `SystemOne` uses `state` and
    /// `questions`; `CuaS1Forms` uses `context` and `options`. No `serde`
    /// feature is needed. A `Tev1Model` can also generate on the same handle.
    ///
    /// After submission, this engine no longer allows speculative counter
    /// reads: the decision API has no public runner quiescence guarantee.
    ///
    /// # Errors
    /// Returns an error for an interior NUL, native request refusal (including
    /// unsupported models), failed inference, or malformed native output.
    pub fn decide_json(&self, request_json: &str) -> Result<String, Error> {
        let raw = self.inner.raw.as_ptr();
        check_blocking(raw.addr(), "decide_json")?;
        let request = to_cstring(request_json, "decision request JSON")?;
        let mut output = ptr::null_mut();
        self.inner.mark_acceptance_unfenced();
        // SAFETY: the live engine supports concurrent native decisions via
        // embed_mutex or Tev1's scheduler. Input lives through the blocking call.
        status_result(unsafe { ffi::vllm_decide(raw, request.as_ptr(), &raw mut output) })?;
        let response = NativeDecision(
            NonNull::new(output).ok_or_else(|| bad_output("decision response", "null string"))?,
        );
        // SAFETY: the guard owns the successful NUL-terminated native response.
        unsafe { CStr::from_ptr(response.0.as_ptr()) }
            .to_str()
            .map(str::to_owned)
            .map_err(|_| Error::InvalidUtf8 {
                field: "decision response",
            })
    }
}

struct NativeDecision(NonNull<c_char>);

impl Drop for NativeDecision {
    fn drop(&mut self) {
        // SAFETY: this guard uniquely owns a string allocated by vllm_decide.
        unsafe { ffi::vllm_decide_free(self.0.as_ptr()) };
    }
}

fn bad_output(field: &'static str, message: &'static str) -> Error {
    Error::InvalidNativeOutput { field, message }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::ffi::CString;
    use std::path::PathBuf;

    static_assertions::assert_not_impl_any!(NerEngine: Clone, Send, Sync);

    fn native_decision(engine: &Engine, request: &str) -> Result<Value, Error> {
        let request = CString::new(request).unwrap();
        let mut out = ptr::null_mut();
        // SAFETY: the live engine and C string outlive the call; out is writable.
        status_result(unsafe {
            ffi::vllm_decide(engine.inner.raw.as_ptr(), request.as_ptr(), &raw mut out)
        })?;
        assert!(!out.is_null());
        // SAFETY: native success transfers a NUL-terminated string; copy before freeing.
        let response = unsafe {
            let response = CStr::from_ptr(out).to_owned();
            ffi::vllm_decide_free(out);
            response
        };
        Ok(serde_json::from_slice(response.to_bytes()).unwrap())
    }

    fn compare_decision(answer: &str, mut expected: Value) -> Value {
        let mut actual: Value = serde_json::from_str(answer).unwrap();
        for response in [&mut actual, &mut expected] {
            let latency = response
                .as_object_mut()
                .unwrap()
                .remove("latency_ms")
                .unwrap();
            assert!(latency.as_f64().unwrap() >= 0.0);
        }
        assert_eq!(actual, expected);
        actual
    }

    fn decision_engine(path: PathBuf) -> Engine {
        Engine::load_with_params(
            &ModelParams::default()
                .with_model_path(path)
                .unwrap()
                .with_device(crate::Device::Cpu)
                .with_max_model_len(1024),
        )
        .unwrap()
    }

    #[test]
    #[ignore = "requires the local CuaS1Forms checkpoint in VLLM_CPP_TEST_CUA_S1"]
    fn cua_score_matches_direct_c() {
        let engine = decision_engine(std::env::var_os("VLLM_CPP_TEST_CUA_S1").unwrap().into());
        let request = r#"{"model":"score","context":"Confirm the color: red","options":["blue","red","green"]}"#;
        let refusal = r#"{"state":"red","questions":{}}"#;
        for (request, diagnostic) in [
            ("{", "invalid JSON body"),
            (refusal, "context is required"),
            (
                r#"{"context":"red","options":[]}"#,
                "options must not be empty",
            ),
        ] {
            let error = engine.decide_json(request).unwrap_err();
            assert_eq!(error, native_decision(&engine, request).unwrap_err());
            assert!(
                matches!(error, Error::InvalidArgument { message } if message.contains(diagnostic))
            );
        }
        let answer = engine.decide_json(request).unwrap();
        let expected = native_decision(&engine, request).unwrap();
        engine
            .decide_json(r#"{"context":"","options":["single"]}"#)
            .unwrap();
        drop(engine);
        let answer = compare_decision(&answer, expected);
        let scores = answer["probabilities"].as_array().unwrap();
        assert_eq!(scores.len(), 3);
        let winner = usize::try_from(answer["winner"].as_u64().unwrap()).unwrap();
        assert_eq!(answer["confidence"], scores[winner]);
        assert!(answer["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert_eq!(answer["usage"]["output_tokens"], 0);
        assert_eq!(answer["model"], "score");
    }

    // A two-layer reduction of upstream's synthetic hybrid Tev1 test
    // (test_tev1_systemone.cpp and qwen3_5_decision_fixture.h). Not trained weights.
    fn tiny_tev1(dir: &Path) {
        use serde_json::json;
        use std::fs;

        let config = json!({
            "architectures": ["Tev1Model"], "model_type": "qwen3_5_text",
            "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 256,
            "layer_types": ["linear_attention", "full_attention"], "full_attention_interval": 2,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "intermediate_size": 16, "max_position_embeddings": 1024,
            "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
            "rms_norm_eps": 1e-6, "torch_dtype": "bfloat16", "hidden_act": "silu"
        });
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut vocab = serde_json::Map::new();
        let mut extra = 256;
        for byte in 0..=255 {
            let codepoint = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            vocab.insert(char::from_u32(codepoint).unwrap().to_string(), json!(byte));
        }
        let split = concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
            r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|",
            r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|",
            r"\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        let tokenizer = json!({
            "version": "1.0", "added_tokens": [],
            "pre_tokenizer": {"type":"Sequence", "pretokenizers":[
                {"type":"Split", "pattern":{"Regex":split}, "behavior":"Isolated", "invert":false},
                {"type":"ByteLevel", "add_prefix_space":false, "use_regex":false}
            ]},
            "decoder": {"type":"ByteLevel"},
            "model": {"type":"BPE", "vocab":vocab, "merges":[], "unk_token":null}
        });
        fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        write_tev1_weights(fs::File::create(dir.join("model.safetensors")).unwrap());
    }

    fn write_tev1_weights(mut file: std::fs::File) {
        use serde_json::json;
        use std::io::Write;

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize], bits: u16| {
            let start = data.len();
            for _ in 0..shape.iter().product::<usize>() {
                data.extend_from_slice(&bits.to_le_bytes());
            }
            header.insert(
                name.to_owned(),
                json!({"dtype":"BF16", "shape":shape,
                "data_offsets":[start, data.len()]}),
            );
        };
        add("model.embed_tokens.weight", &[256, 32], 0x3f80);
        add("model.norm.weight", &[32], 0);
        for layer in 0..2 {
            for (tensor, shape) in [
                ("input_layernorm", &[32][..]),
                ("post_attention_layernorm", &[32]),
                ("mlp.gate_proj", &[16, 32]),
                ("mlp.up_proj", &[16, 32]),
                ("mlp.down_proj", &[32, 16]),
            ] {
                add(&format!("model.layers.{layer}.{tensor}.weight"), shape, 0);
            }
        }
        for (tensor, shape) in [
            ("in_proj_qkv.weight", &[64, 32][..]),
            ("in_proj_z.weight", &[32, 32]),
            ("in_proj_a.weight", &[4, 32]),
            ("in_proj_b.weight", &[4, 32]),
            ("conv1d.weight", &[64, 1, 4]),
            ("A_log", &[4]),
            ("dt_bias", &[4]),
            ("norm.weight", &[8]),
            ("out_proj.weight", &[32, 32]),
        ] {
            add(&format!("model.layers.0.linear_attn.{tensor}"), shape, 0);
        }
        for (tensor, shape) in [
            ("self_attn.q_proj", &[64, 32][..]),
            ("self_attn.k_proj", &[16, 32]),
            ("self_attn.v_proj", &[16, 32]),
            ("self_attn.o_proj", &[32, 32]),
            ("self_attn.q_norm", &[8]),
            ("self_attn.k_norm", &[8]),
        ] {
            add(&format!("model.layers.1.{tensor}.weight"), shape, 0);
        }
        // Distinguish the A and B candidate logits of the tied head.
        let b = usize::from(b'B') * 32 * 2;
        for value in data[b..b + 64].chunks_exact_mut(2) {
            value.copy_from_slice(&0x3f7c_u16.to_le_bytes());
        }
        let header = Value::Object(header).to_string();
        file.write_all(&u64::try_from(header.len()).unwrap().to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&data).unwrap();
    }

    fn native_complete(engine: &Engine) -> (String, i32, i32) {
        let mut out = MaybeUninit::uninit();
        // SAFETY: ABI checked by the live engine's loader; parameters and out
        // are valid for the duration of this call.
        unsafe {
            let mut params = ffi::vllm_sampling_params_default();
            params.temperature = 0.0;
            params.max_tokens = 1;
            status_result(ffi::vllm_complete(
                engine.inner.raw.as_ptr(),
                c"red".as_ptr(),
                &raw const params,
                out.as_mut_ptr(),
            ))
            .unwrap();
            let out = out.assume_init_mut();
            let text = CStr::from_ptr(out.text).to_string_lossy().into_owned();
            let result = (text, out.prompt_tokens, out.completion_tokens);
            ffi::vllm_completion_free(out);
            result
        }
    }

    #[test]
    fn tev1_decide_matches_direct_c_and_coexists_with_generation() {
        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("vllm-cpp-tev1-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let dir = Scratch(dir);
        tiny_tev1(&dir.0);
        let mut engine = decision_engine(dir.0.clone());
        assert_eq!(engine.speculative_acceptance().unwrap().drafts_proposed, 0);
        let request = r#"{"model":"tiny","state":"red","questions":{"color":{"type":"choice","instructions":"Pick the color","criteria":{"red":"Red","blue":"Blue"}}}}"#;
        let params = crate::SamplingParams::default()
            .with_temperature(0.0)
            .with_max_tokens(1);
        let (expected, base) = std::thread::scope(|scope| {
            let c = scope.spawn(|| native_decision(&engine, request).unwrap());
            let generation = native_complete(&engine);
            (c.join().unwrap(), generation)
        });
        let (answer, concurrent) = std::thread::scope(|scope| {
            let rust = scope.spawn(|| engine.decide_json(request).unwrap());
            let generation = engine.complete("red", &params).unwrap();
            (rust.join().unwrap(), generation)
        });
        assert_eq!(base.0, concurrent.text);
        assert_eq!(u32::try_from(base.1).unwrap(), concurrent.prompt_tokens);
        assert_eq!(base.2, 1);
        assert_eq!(concurrent.completion_tokens, 1);
        assert!(
            matches!(engine.speculative_acceptance(), Err(Error::InvalidConfiguration { message }) if message.contains("quiescence"))
        );
        assert_eq!(
            engine.decide_json("{").unwrap_err(),
            native_decision(&engine, "{").unwrap_err()
        );
        drop(engine);
        let answer = compare_decision(&answer, expected);
        assert_eq!(answer["model"], "tiny");
        assert_eq!(answer["answers"]["color"]["type"], "choice");
        assert_eq!(answer["answers"]["color"]["choice"], "red");
        let probabilities = &answer["answers"]["color"]["probabilities"];
        assert!(probabilities["red"].as_f64().unwrap() > probabilities["blue"].as_f64().unwrap());
        assert!(answer["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert_eq!(answer["usage"]["output_tokens"], 1);
    }

    #[test]
    fn decide_refuses_unsupported_tasks_and_interior_nul() {
        let mut engine = decision_engine(ner_fixture());
        assert!(matches!(
            engine.decide_json("{}\0"),
            Err(Error::InteriorNul { .. })
        ));
        let request = r#"{"context":"red","options":["blue","red"]}"#;
        let error = engine.decide_json(request).unwrap_err();
        assert_eq!(error, native_decision(&engine, request).unwrap_err());
        assert!(
            matches!(error, Error::InvalidArgument { message } if message.contains("BoundaryExtractor"))
        );
        assert!(engine.speculative_acceptance().is_err());
    }

    fn ner_fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vllm-cpp-sys/vllm.cpp/tests/vllm/models/fixtures/gliner2_e2e")
    }

    fn ner() -> NerEngine {
        // Apache-2.0 synthetic weights from the pinned upstream generator,
        // scripts/gen-gliner2-e2e-fixture.py. No external model is needed.
        let params = ModelParams::default()
            .with_model_path(ner_fixture())
            .unwrap()
            .with_device(crate::Device::Cpu);
        NerEngine::load_with_params(&params).unwrap()
    }

    fn native_ner(
        engine: &mut NerEngine,
        text: &str,
        threshold: f32,
        width: i32,
    ) -> ffi::vllm_ner_result {
        let text = CString::new(text).unwrap();
        let labels = [c"person".as_ptr(), c"organization".as_ptr()];
        let mut out = MaybeUninit::uninit();
        // SAFETY: arguments and the output slot are valid for the call.
        status_result(unsafe {
            ffi::vllm_gliner_ner(
                engine.inner.raw.as_ptr(),
                text.as_ptr(),
                labels.as_ptr(),
                2,
                threshold,
                width,
                out.as_mut_ptr(),
            )
        })
        .unwrap();
        // SAFETY: success initializes the result; caller owns its allocations.
        unsafe { out.assume_init() }
    }

    #[test]
    fn ner_preserves_native_order_controls_and_byte_offsets() {
        let mut engine = ner();
        // The tiny tokenizer has an ASCII vocabulary plus the Metaspace glyph.
        let input = "\u{2581}john works at google";
        let labels = ["person", "organization"];
        let compare = |engine: &mut NerEngine, text, threshold, width| {
            let mut raw = native_ner(engine, text, threshold, i32::try_from(width).unwrap());
            let guard = NativeNer(&mut raw);
            let actual = engine.recognize(text, &labels, threshold, width).unwrap();
            assert_eq!(actual.len(), usize::try_from(guard.0.n_entities).unwrap());
            for (index, entity) in actual.iter().enumerate() {
                // SAFETY: index is within the live result (whose count just matched).
                let expected = unsafe { &*guard.0.entities.add(index) };
                // SAFETY: the nested native strings are live and NUL-terminated.
                let (label, surface) = unsafe {
                    (
                        CStr::from_ptr(expected.label),
                        CStr::from_ptr(expected.text),
                    )
                };
                assert_eq!(entity.label.as_bytes(), label.to_bytes());
                assert_eq!(entity.text.as_bytes(), surface.to_bytes());
                assert_eq!(entity.confidence.to_bits(), expected.confidence.to_bits());
                assert_eq!(
                    entity.char_start,
                    u32::try_from(expected.char_start).unwrap()
                );
                assert_eq!(entity.char_end, u32::try_from(expected.char_end).unwrap());
                assert_eq!(
                    entity.token_start,
                    u32::try_from(expected.token_start).unwrap()
                );
                assert_eq!(entity.token_end, u32::try_from(expected.token_end).unwrap());
            }
            actual
        };
        let narrow = compare(&mut engine, input, 0.0, 1);
        assert!(narrow.iter().all(|e| e.token_end - e.token_start == 1));
        let wide = compare(&mut engine, input, 0.0, 0);
        assert!(wide.iter().any(|e| e.token_end - e.token_start > 1));
        assert_eq!(compare(&mut engine, input, 1.0, 0), []);
        assert_eq!(compare(&mut engine, "", 0.0, 0), []);
        drop(engine);
        assert!(labels
            .iter()
            .all(|label| narrow.iter().any(|e| e.label == *label)));
        assert!(narrow
            .iter()
            .any(|e| e.text == "j" && e.char_start == 3 && e.char_end == 4));
    }

    #[test]
    fn ner_validates_inputs() {
        assert!(label_count(i32::MAX as usize + 1).is_err());
        let mut engine = ner();
        assert!(engine.recognize("text", &[], 0.5, 0).is_err());
        assert!(engine.recognize("text", &["label"], f32::NAN, 0).is_err());
        assert!(engine.recognize("text", &["label"], 0.5, u32::MAX).is_err());
        for (text, label) in [("text\0", "label"), ("text", "label\0")] {
            assert!(matches!(
                engine.recognize(text, &[label], 0.5, 0),
                Err(Error::InteriorNul { .. })
            ));
        }
    }

    #[test]
    fn ner_conversion_failure_drops_the_native_nested_allocation() {
        let mut raw = native_ner(&mut ner(), "john works", 0.0, 1);
        assert!(raw.n_entities >= 2);
        {
            let guard = NativeNer(&mut raw);
            // SAFETY: the second label belongs to the result, is nonempty and
            // uniquely owned. Corrupt its UTF-8 without changing allocation metadata.
            unsafe { *(*guard.0.entities.add(1)).label.cast::<u8>() = 0xff };
            assert!(matches!(
                guard.copy_entities(),
                Err(Error::InvalidUtf8 { .. })
            ));
        }
        // The native destructor frees every nested string, frees the array and
        // clears its metadata. The non-Copy guard is the only owning drop site.
        assert!(raw.entities.is_null());
        assert_eq!(raw.n_entities, 0);
        for count in [-1, 1] {
            raw.n_entities = count;
            assert!(matches!(
                NativeNer(&mut raw).copy_entities(),
                Err(Error::InvalidNativeOutput { .. })
            ));
            assert_eq!(raw.n_entities, 0);
        }
    }
}
