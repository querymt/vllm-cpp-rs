//! Model-free exercises of the bundled settings and native queries.
#![cfg(feature = "bundled")]

#[cfg(not(feature = "dynamic-link"))]
use std::ffi::{c_char, CStr};
use std::{num::NonZeroU32, process::Command};
use vllm_cpp::{
    detect_tool_parser, device_memory_info, init_native_settings as init, read_gguf_text_metadata,
    resolve_model_device, Device, NativeSettingsError,
};

const CAP: &str = "VT_SERVER_MAX_NEW_TOKENS";
const PING: &str = "VT_SERVER_SSE_PING_S";
const CPU: &str = "VLLM_CPP_CPU_THREADS";
const CHILD: &str = "VLLM_CPP_SETTINGS_TEST_CASE";

#[test]
fn native_settings_rules() {
    if let Ok(case) = std::env::var(CHILD) {
        run_case(&case);
        return;
    }

    let mut cases = vec!["concurrent", "inherit"];
    if !cfg!(feature = "dynamic-link") {
        cases.extend(["unset", "empty", "late-cap", "late-cpu", "cached-env-cap"]);
    }
    for case in cases {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "native_settings_rules", "--nocapture"])
            .env(CHILD, case)
            .env(CPU, "5");
        for (key, value) in web_env(case) {
            if let Some(value) = value {
                command.env(key, value);
            } else {
                command.env_remove(key);
            }
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{case}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn web_env(case: &str) -> [(&'static str, Option<&'static str>); 2] {
    let (cap, ping) = match case {
        "inherit" | "unset" | "late-cap" => (None, None),
        "empty" => (Some(""), Some("")),
        "cached-env-cap" => (Some("99"), None),
        _ => (Some("99"), Some("7")),
    };
    [(CAP, cap), (PING, ping)]
}

fn run_case(case: &str) {
    let three = NonZeroU32::new(3);
    match case {
        "concurrent" => {
            assert_eq!(
                init(NonZeroU32::new(513)),
                Err(NativeSettingsError::InvalidThreadCount)
            );
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        assert_eq!(init(three), Ok(()));
                        #[cfg(not(feature = "dynamic-link"))]
                        assert_eq!(read(c"VLLM_CPP_CPU_THREADS"), c"3");
                    });
                }
            });
            assert_eq!(
                init(NonZeroU32::new(4)),
                Err(NativeSettingsError::Conflict {
                    active: three.unwrap()
                })
            );
            assert_eq!(init(None), Ok(()));
            #[cfg(not(feature = "dynamic-link"))]
            {
                assert_eq!(read(c"VT_SERVER_MAX_NEW_TOKENS"), c"99");
                assert_eq!(read(c"VT_SERVER_SSE_PING_S"), c"7");
                let earlier = read(c"VLLM_CPP_CPU_THREADS");
                assert_eq!(init(three), Ok(()));
                assert!(std::ptr::eq(
                    earlier.as_ptr(),
                    read(c"VLLM_CPP_CPU_THREADS").as_ptr()
                ));
                assert_eq!(earlier, c"3");
                assert_eq!(read(c"VLLM_CPP_SETTINGS_TEST_CASE"), c"concurrent");
            }
        }
        "inherit" => {
            assert_eq!(init(None), Ok(()));
            #[cfg(not(feature = "dynamic-link"))]
            let cap = read(c"VT_SERVER_MAX_NEW_TOKENS");
            assert_eq!(init(three), Ok(()));
            assert_eq!(init(None), Ok(()));
            #[cfg(not(feature = "dynamic-link"))]
            {
                assert_eq!(read(c"VLLM_CPP_CPU_THREADS"), c"3");
                assert_eq!(cap, c"0");
                assert!(std::ptr::eq(cap, read(c"VT_SERVER_MAX_NEW_TOKENS")));
            }
        }
        #[cfg(not(feature = "dynamic-link"))]
        "unset" | "empty" => {
            assert_eq!(init(None), Ok(()));
            assert_eq!(read(c"VT_SERVER_MAX_NEW_TOKENS"), c"0");
            assert_eq!(read(c"VT_SERVER_SSE_PING_S"), c"1");
            assert_eq!(read(c"VLLM_CPP_CPU_THREADS"), c"5");
        }
        #[cfg(not(feature = "dynamic-link"))]
        "late-cap" => {
            assert_eq!(lookup(c"VT_SERVER_MAX_NEW_TOKENS"), None);
            assert_eq!(init(three), Err(NativeSettingsError::AlreadyRead));
            assert_eq!(lookup(c"VT_SERVER_SSE_PING_S"), None);
        }
        #[cfg(not(feature = "dynamic-link"))]
        "late-cpu" => {
            assert_eq!(init(None), Ok(()));
            assert_eq!(read(c"VLLM_CPP_CPU_THREADS"), c"5");
            assert_eq!(init(three), Err(NativeSettingsError::AlreadyRead));
            assert_eq!(init(None), Ok(()));
            assert_eq!(read(c"VLLM_CPP_CPU_THREADS"), c"5");
        }
        #[cfg(not(feature = "dynamic-link"))]
        "cached-env-cap" => {
            assert_eq!(read(c"VT_SERVER_MAX_NEW_TOKENS"), c"99");
            assert_eq!(init(None), Ok(()));
            assert_eq!(read(c"VT_SERVER_SSE_PING_S"), c"1");
        }
        _ => panic!("unknown test case {case}"),
    }
    for (key, value) in web_env(case) {
        assert_eq!(std::env::var(key).ok().as_deref(), value);
    }
    assert_eq!(std::env::var(CPU).unwrap(), "5");
}

#[cfg(not(feature = "dynamic-link"))]
fn read(name: &CStr) -> &'static CStr {
    lookup(name).unwrap()
}

#[cfg(not(feature = "dynamic-link"))]
fn lookup(name: &CStr) -> Option<&'static CStr> {
    extern "C" {
        fn vllm_cpp_bindings_getenv(name: *const c_char) -> *const c_char;
    }
    // SAFETY: name is a C string; the tests set the fallback environment when
    // spawning the child and never modify it. Overrides live for the process.
    let ptr = unsafe { vllm_cpp_bindings_getenv(name.as_ptr()) };
    // SAFETY: under the conditions above, non-null pointers are live C strings.
    (!ptr.is_null()).then(|| unsafe { CStr::from_ptr(ptr) })
}

#[test]
fn detects_tool_parser_from_the_full_template() {
    for (template, expected) in [
        ("[TOOL_CALLS]", "mistral"),
        ("<tool_call>", "hermes"),
        ("<tool_call><function=", "step3p5"),
        ("", "hermes"),
        ("<tool_call>\0[TOOL_CALLS]", "mistral"),
    ] {
        assert_eq!(detect_tool_parser(template).unwrap(), expected);
    }
}

#[test]
fn resolves_cpu_without_loading_a_model() {
    let cpu = resolve_model_device("Qwen3ForCausalLM", Device::Cpu).unwrap();
    assert_eq!(cpu, "cpu");
    assert_eq!(device_memory_info(&cpu).unwrap(), None);
    assert_eq!(device_memory_info("metal").unwrap(), None);
    assert_eq!(device_memory_info("vulkan").unwrap(), None);
    assert!(device_memory_info("auto").is_err());
    if !cfg!(any(
        feature = "cuda",
        feature = "rocm",
        feature = "metal",
        feature = "vulkan"
    )) {
        assert_eq!(
            resolve_model_device("Qwen3ForCausalLM", Device::Auto).unwrap(),
            "cpu"
        );
        assert!(resolve_model_device("Qwen3ForCausalLM", Device::Cuda).is_err());
    }
}

fn gguf_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&u64::try_from(value.len()).unwrap().to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn gguf_header(tensors: u64, count: u64) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&tensors.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes
}

#[test]
fn reads_gguf_metadata_without_loading_a_model() {
    // One scratch file per test process, removed even on assertion failure.
    struct Fixture(std::path::PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let path = std::env::temp_dir().join(format!("vllm-cpp-metadata-{}.gguf", std::process::id()));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    let fixture = Fixture(path);
    let read = |mut bytes: Vec<u8>, payload_len| {
        bytes.resize(bytes.len().next_multiple_of(32) + payload_len, 0);
        std::fs::write(&fixture.0, bytes).unwrap();
        read_gguf_text_metadata(&fixture.0).unwrap()
    };

    let mut bytes = gguf_header(2, 9);
    for (key, value) in [
        ("general.architecture", "qwen3"),
        ("tokenizer.chat_template", "raw\0template"),
    ] {
        gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&8_u32.to_le_bytes()); // string
        gguf_string(&mut bytes, value);
    }
    for (key, value) in [
        ("llama.context_length", 128_u32),
        ("qwen3.context_length", 32_768),
        ("qwen3.block_count", 24),
        ("qwen3.attention.head_count_kv", 8),
        ("qwen3.attention.key_length", 128),
        ("qwen3.embedding_length", 1_024),
        ("qwen3.attention.head_count", 16),
    ] {
        gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&4_u32.to_le_bytes()); // u32
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for (name, width, ty, offset) in [("dense", 2_u64, 0_u32, 0_u64), ("quant", 32, 2, 32)] {
        gguf_string(&mut bytes, name);
        bytes.extend_from_slice(&1_u32.to_le_bytes()); // one dimension
        bytes.extend_from_slice(&width.to_le_bytes());
        bytes.extend_from_slice(&ty.to_le_bytes()); // F32 and Q4_0
        bytes.extend_from_slice(&offset.to_le_bytes());
    }
    let metadata = read(bytes, 50);
    assert_eq!(metadata.architecture.as_deref(), Some("qwen3"));
    assert_eq!(metadata.chat_template.as_deref(), Some("raw\0template"));
    assert_eq!(
        [
            metadata.context_length,
            metadata.layer_count,
            metadata.kv_head_count,
            metadata.head_width,
            metadata.embedding_width,
            metadata.attention_head_count,
        ]
        .map(|n| n.map(std::num::NonZeroU64::get)),
        [
            Some(32_768),
            Some(24),
            Some(8),
            Some(128),
            Some(1_024),
            Some(16)
        ]
    );
    // 8-byte F32 tensor + 18-byte Q4_0 block; neither gap nor header is counted.
    assert_eq!(metadata.tensor_bytes, Some(26));

    let mut bytes = gguf_header(0, 3);
    gguf_string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8_u32.to_le_bytes()); // string
    gguf_string(&mut bytes, "qwen3");
    for key in [
        "qwen3.attention.head_count_kv",
        "qwen3.attention.key_length",
    ] {
        gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&9_u32.to_le_bytes()); // array
        bytes.extend_from_slice(&4_u32.to_le_bytes()); // u32 elements
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend_from_slice(&16_u32.to_le_bytes());
    }
    let metadata = read(bytes, 0);
    assert!(metadata.kv_head_count.is_none());
    assert!(metadata.head_width.is_none());
    assert!(metadata.layer_count.is_none());
    assert_eq!(metadata.tensor_bytes, Some(0));

    let metadata = read(gguf_header(0, 0), 0);
    assert!(metadata.architecture.is_none());
    assert!(metadata.context_length.is_none());
    assert!(metadata.chat_template.is_none());
    assert!(metadata.embedding_width.is_none());
    assert!(metadata.attention_head_count.is_none());

    std::fs::write(&fixture.0, b"GGUF").unwrap();
    assert!(read_gguf_text_metadata(&fixture.0).is_err());
}

struct EstimateFixture(std::path::PathBuf);

impl Drop for EstimateFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn estimate_fixture(
    prefix: &str,
    tensors: &[(&str, u64, u64, u32, u64)],
    payload: u64,
) -> vllm_cpp::GgufTextMetadata {
    use std::io::Write;
    let path = std::env::temp_dir().join(format!(
        "vllm-estimate-{}-{prefix}.gguf",
        std::process::id()
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    let fixture = EstimateFixture(path);
    let mut bytes = gguf_header(u64::try_from(tensors.len()).unwrap(), 1);
    gguf_string(&mut bytes, "general.architecture");
    bytes.extend(8_u32.to_le_bytes());
    gguf_string(&mut bytes, prefix);
    for &(name, width, rows, dtype, offset) in tensors {
        gguf_string(&mut bytes, name);
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend(width.to_le_bytes());
        bytes.extend(rows.to_le_bytes());
        bytes.extend(dtype.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    file.write_all(&bytes).unwrap();
    file.set_len(u64::try_from(bytes.len()).unwrap() + payload)
        .unwrap();
    vllm_cpp::read_gguf_text_metadata(&fixture.0).unwrap()
}

#[test]
fn estimates_gguf_resident_weights() {
    const CASE: &str = "VLLM_CPP_GGUF_ESTIMATE_TEST";
    let Ok(case) = std::env::var(CASE) else {
        for case in ["defaults", "expand"] {
            let mut child = Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", "estimates_gguf_resident_weights"])
                .env(CASE, case)
                .env_remove("VT_CPU_REF")
                .env_remove("VT_GGUF_KEEP_QUANT")
                .env_remove("VT_GGUF_KEEP_F16");
            if case == "expand" {
                child.env("VT_CPU_REF", "1").env("VT_GGUF_KEEP_QUANT", "1");
            }
            let run = child.output().unwrap();
            assert!(
                run.status.success(),
                "{case}: {}",
                String::from_utf8_lossy(&run.stdout)
            );
        }
        return;
    };
    // Sparse: 5B elements expand to BF16; 3B stay packed outside Metal.
    let info = estimate_fixture(
        "qwen3",
        &[
            ("blk.0.ffn_gate.weight", 256, 19_531_250, 12, 0),
            ("blk.0.ffn_down.weight", 256, 11_718_750, 12, 2_812_500_000),
        ],
        4_500_000_000,
    );
    assert_eq!(info.tensor_bytes, Some(4_500_000_000));
    assert_eq!(
        info.registered_architecture.as_deref(),
        Some("Qwen3ForCausalLM")
    );
    assert_eq!(info.ordinary_kv_cache, Some(true));
    for device in ["cpu", "cuda", "rocm", "vulkan", "metal"] {
        let expected = if device == "metal" || case == "expand" {
            16_000_000_000
        } else {
            11_687_500_000
        };
        assert_eq!(
            info.resident_weight_bytes(device),
            Some(expected),
            "{device}"
        );
    }
    assert_eq!(info.resident_weight_bytes("auto"), None);

    let tied = estimate_fixture("qwen3", &[("token_embd.weight", 32, 1, 8, 0)], 34);
    let tied_cpu = if case == "expand" { 128 } else { 68 };
    assert_eq!(tied.resident_weight_bytes("cpu"), Some(tied_cpu));
    assert_eq!(tied.resident_weight_bytes("vulkan"), Some(128));
    assert!(!tied.qwen3_has_nk_output_head("cpu"));
    for (kind, bytes) in [
        (0, 2048),
        (1, 1024),
        (8, 544),
        (12, 288),
        (14, 420),
        (30, 1024),
    ] {
        let head = [("output.weight", 256, 2, kind, 0)];
        let qwen3 = estimate_fixture("qwen3", &head, bytes);
        assert_eq!(
            qwen3.qwen3_has_nk_output_head("cpu"),
            case != "expand",
            "encoding {kind}"
        );
        let qwen35 = estimate_fixture("qwen35", &head, bytes);
        assert!(!qwen35.qwen3_has_nk_output_head("cpu"), "encoding {kind}");
    }
    let untied = estimate_fixture(
        "qwen3",
        &[
            ("token_embd.weight", 32, 1, 8, 0),
            ("output.weight", 32, 1, 8, 64),
        ],
        98,
    );
    assert_eq!(
        untied.resident_weight_bytes("vulkan"),
        Some(if case == "expand" { 128 } else { 98 })
    );
    let laguna = estimate_fixture("laguna", &[("blk.0.attn_norm.weight", 32, 1, 30, 0)], 64);
    assert_eq!(laguna.resident_weight_bytes("cpu"), Some(128));
    let unknown = estimate_fixture("qwen3", &[("output.weight", 32, 1, 2, 0)], 18);
    assert_eq!(unknown.tensor_bytes, Some(18));
    assert_eq!(unknown.resident_weight_bytes("cpu"), None);
    let unknown = estimate_fixture("not-registered", &[("output.weight", 32, 1, 8, 0)], 34);
    assert_eq!(unknown.registered_architecture, None);
    assert_eq!(unknown.ordinary_kv_cache, None);
    assert_eq!(unknown.resident_weight_bytes("cpu"), None);
}

#[test]
fn cuda_quantization_preflight_matches_generated_headers_and_native_dispatch() {
    let cuda = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vllm-cpp-sys/vllm.cpp/src/vt/cuda/cuda_quant_dot.cu"),
    )
    .unwrap();
    let dispatch = [
        "IsCudaKeepQuantSupported",
        "IsCuda32BlockKeepQuantSupported",
    ]
    .map(|name| {
        cuda.split_once(&format!("bool {name}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0
    });
    for (id, name, width, bytes) in [
        (21, "IQ3_S", 256, 110),
        (29, "IQ1_M", 256, 56),
        (39, "MXFP4", 32, 17),
    ] {
        let weight = [("blk.0.ffn_gate.weight", width, 1, id, 0)];
        let info = estimate_fixture("not-registered", &weight, bytes);
        assert_eq!(info.unsupported_quantization("cuda"), Some(name));
        assert_eq!(info.unsupported_quantization("cpu"), None);
        for dispatch in dispatch {
            assert!(
                !dispatch.lines().any(|line| line
                    .trim_start()
                    .starts_with(&format!("case DType::k{name}:"))),
                "CUDA now dispatches {name}; update the preflight"
            );
        }
    }

    let token_table = ("token_embd.weight", 256, 1, 21, 0);
    let tied = estimate_fixture("qwen35", &[token_table], 110);
    assert_eq!(tied.unsupported_quantization("cuda"), Some("IQ3_S"));
    let untied = estimate_fixture(
        "qwen35",
        &[token_table, ("output.weight", 32, 1, 8, 128)],
        128 + 34,
    );
    assert_eq!(untied.unsupported_quantization("cuda"), None);
    let unsupported_head = estimate_fixture(
        "qwen35",
        &[token_table, ("output.weight", 256, 1, 21, 128)],
        128 + 110,
    );
    assert_eq!(
        unsupported_head.unsupported_quantization("cuda"),
        Some("IQ3_S")
    );

    for (id, width, bytes) in [
        (8, 32, 34),
        (12, 256, 144),
        (2, 32, 18),
        (6, 32, 22),
        (20, 32, 18),
        (23, 256, 136),
    ] {
        let info = estimate_fixture(
            "qwen35",
            &[("blk.0.ffn_down.weight", width, 1, id, 0)],
            bytes,
        );
        assert_eq!(info.unsupported_quantization("cuda"), None, "type {id}");
    }
}

#[test]
fn gguf_registry_matches_native_dispatch() {
    use std::fs::{read_dir, read_to_string};
    use std::path::Path;

    fn rows(source: &str, table: &str) -> Vec<(String, String)> {
        source
            .split_once(table)
            .unwrap()
            .1
            .split_once("};")
            .unwrap()
            .0
            .lines()
            .filter_map(|line| line.trim().strip_prefix('{'))
            .map(|line| {
                let (prefix, rest) = line.split_once(',').unwrap();
                let value = rest.trim().split([',', '}']).next().unwrap();
                (prefix.to_owned(), value.to_owned())
            })
            .collect()
    }

    let sys = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vllm-cpp-sys");
    let native = sys.join("vllm.cpp");
    let model_sources = |dir: &str, ext: &str| {
        read_dir(native.join(dir))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|s| s == ext))
            .map(|p| read_to_string(p).unwrap())
            .collect::<Vec<_>>()
    };
    let headers = model_sources("include/vllm/model_executor/models", "h");
    let builders = model_sources("src/vllm/model_executor/models", "cpp");
    let loader = read_to_string(native.join("src/vllm/entrypoints/model_loader.cpp")).unwrap();
    let shim = read_to_string(sys.join("native/settings.cpp")).unwrap();
    let native_rows = rows(&loader, "kGgufArchArms[] = {");
    let bindings_rows = rows(&shim, "kGgufArchitectures[] = {");
    assert_eq!(native_rows.len(), bindings_rows.len());
    for (prefix, builder) in native_rows {
        let prefix = if let Some(symbol) = prefix.strip_prefix("vllm::") {
            let definition = format!("{symbol} = ");
            headers
                .iter()
                .find_map(|h| h.split_once(&definition))
                .unwrap()
                .1
                .split('"')
                .nth(1)
                .unwrap()
                .to_owned()
        } else {
            prefix.trim_matches('"').to_owned()
        };
        let builder = builder.strip_prefix("&vllm::").unwrap();
        let signature = format!("HfConfig {builder}(");
        let body = builders
            .iter()
            .find_map(|s| s.split_once(&signature))
            .unwrap()
            .1
            .split("\n}")
            .next()
            .unwrap();
        let registry = if let Some((_, assignment)) = body.split_once("c.architectures = {") {
            let expression = assignment.split('}').next().unwrap();
            let literals = expression.split('"').skip(1).step_by(2).collect::<Vec<_>>();
            match literals.as_slice() {
                [registry] => *registry,
                [dense_prefix, yes, no] if expression.contains("arch ==") => {
                    if &prefix == dense_prefix {
                        *yes
                    } else {
                        *no
                    }
                }
                _ => panic!("unknown native architecture expression: {expression}"),
            }
        } else {
            body.split_once("{\"architectures\", {\"")
                .unwrap()
                .1
                .split('"')
                .next()
                .unwrap()
        };
        assert!(
            bindings_rows.contains(&(format!("\"{prefix}\""), format!("\"{registry}\""))),
            "{prefix} => {registry}"
        );
        let actual = estimate_fixture(&prefix, &[], 0);
        assert_eq!(actual.registered_architecture.as_deref(), Some(registry));
        assert_eq!(
            actual.ordinary_kv_cache,
            Some(matches!(
                prefix.as_str(),
                "muse-glimmer" | "qwen3" | "laguna" | "kolibri1" | "flint"
            ))
        );
    }
}
