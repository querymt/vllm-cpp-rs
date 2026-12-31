//! Builds the pinned native library or links an installed ABI-compatible library.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

const SHARED: bool = cfg!(feature = "dynamic-link");
const DIARIZATION: bool = cfg!(feature = "diarization");
const PARAKEET_LIBS: [&str; 4] = ["parakeet", "ggml", "ggml-cpu", "ggml-base"];
const CUDA: bool = cfg!(feature = "cuda");
const CUTLASS: bool = cfg!(feature = "cuda-cutlass");
const TRITON: bool = cfg!(feature = "triton-aot");
const ROCM: bool = cfg!(feature = "rocm");
const VULKAN: bool = cfg!(feature = "vulkan");
const METAL: bool = cfg!(feature = "metal");
const MLX: bool = cfg!(feature = "mlx");

fn main() {
    watch("build.rs");
    if build_env("DOCS_RS").is_some() {
        return;
    }

    let system = cfg!(feature = "system");
    assert!(
        system != cfg!(feature = "bundled"),
        "enable exactly one of `bundled` and `system` (disable default features for `system`)"
    );
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    assert!(
        matches!(
            (os.as_str(), arch.as_str()),
            ("linux", "x86_64" | "aarch64") | ("macos", "aarch64")
        ),
        "vllm-cpp-sys supports Linux x86_64/aarch64 and macOS arm64, not {os}/{arch}"
    );
    let macos = os == "macos";
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    assert!(
        !(system && DIARIZATION),
        "`diarization` configures only `bundled`; for `system`, use a library built with diarization"
    );
    assert!(
        !(system && ROCM),
        "`rocm` configures only `bundled`; for `system`, use a library built with ROCm"
    );
    assert!(!(ROCM && macos), "the `rocm` feature requires Linux");
    assert!(
        !(system && (CUDA || VULKAN || METAL)),
        "backend features only configure bundled builds; configure the system library separately"
    );
    if system {
        link_system(&out, macos);
    } else {
        // Upstream's Vulkan loader opens libvulkan.so.1 at runtime.
        assert!(!(VULKAN && macos), "the `vulkan` feature requires Linux");
        build_bundled(&out);
    }

    if !SHARED {
        if macos {
            println!("cargo:rustc-link-lib=c++");
            if METAL {
                println!("cargo:rustc-link-lib=framework=Metal");
                println!("cargo:rustc-link-lib=framework=Foundation");
            }
        } else {
            for lib in ["stdc++", "pthread", "dl"] {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
    }
}

fn build_bundled(out: &Path) {
    let source = Path::new("vllm.cpp");
    assert!(
        source.join("CMakeLists.txt").is_file(),
        "vllm.cpp source is missing; run `git submodule update --init --recursive`"
    );
    for input in [
        "CMakeLists.txt",
        "cmake",
        "include",
        "src",
        "tests/vt/test_rocm_backend.cpp",
        "third_party",
        "tools/bench",
    ] {
        watch(source.join(input));
    }
    for name in [
        "CMAKE_BUILD_PARALLEL_LEVEL",
        "CMAKE_GENERATOR",
        "CMAKE_GENERATOR_PLATFORM",
        "CMAKE_GENERATOR_TOOLSET",
        "CMAKE_PREFIX_PATH",
        "CC",
        "CFLAGS",
        "CXX",
        "CXXFLAGS",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }

    // The generator expression keeps multi-config generators from appending /Release.
    let lib_dir = out.join("lib");
    let output = lib_dir.join("$<0:>");
    let mut cmake = cmake::Config::new(source);
    configure_native_settings(&mut cmake);
    cmake
        .profile("Release")
        .build_target(if SHARED { "vllm_shared" } else { "vllm" })
        .define("CMAKE_ARCHIVE_OUTPUT_DIRECTORY", &output)
        .define("CMAKE_LIBRARY_OUTPUT_DIRECTORY", &output)
        .define("CMAKE_BUILD_WITH_INSTALL_RPATH", "ON");

    for name in [
        "VLLM_CPP_BUILD_TESTS",
        "VLLM_CPP_BUILD_EXAMPLES",
        "VLLM_CPP_SERVER",
        "VLLM_CPP_HF_DOWNLOAD",
        "VLLM_CPP_TENSTORRENT",
        "VLLM_CPP_BENCH_PROFILE_CONTROL",
    ] {
        cmake.define(name, "OFF");
    }
    for (name, enabled) in [
        ("VLLM_CPP_WITH_DIARIZATION", DIARIZATION),
        ("VLLM_CPP_CUDA", CUDA),
        ("VLLM_CPP_HIP", ROCM),
        ("VLLM_CPP_METAL", METAL),
        ("VLLM_CPP_VULKAN", VULKAN),
        ("VLLM_CPP_MLX", MLX),
        ("VLLM_CPP_TRITON", TRITON),
    ] {
        cmake.define(name, if enabled { "ON" } else { "OFF" });
    }
    #[cfg(feature = "triton-aot")]
    {
        let assets = vllm_cpp_triton_aot::vendored_dir();
        watch(assets);
        watch(source.join("triton_kernels"));
        watch(source.join("scripts/triton-aot-compile.py"));
        cmake.define("VLLM_CPP_TRITON_VENDORED_DIR", assets);
    }
    if DIARIZATION {
        configure_diarization(&mut cmake);
    }
    if CUDA {
        configure_cuda(&mut cmake, out);
    }
    if ROCM {
        configure_rocm(&mut cmake);
    }
    if MLX {
        let root = build_env("MLX_ROOT").map(absolute_path);
        // Re-run find_library when MLX_ROOT changes instead of reusing the old path.
        cmake
            .configure_arg("-UMLX_LIBRARY")
            .define("MLX_ROOT", root.as_deref().unwrap_or_else(|| Path::new("")));
    }
    let sanitizer = build_env("VLLM_CPP_SANITIZE").unwrap_or_else(|| "OFF".into());
    cmake.define("VLLM_CPP_SANITIZE", &sanitizer);
    cmake.build();

    let cache = out.join("build/CMakeCache.txt");
    if MLX {
        stage_mlx(&cache, &out.join("mlx-runtime"));
    }
    link_search(&lib_dir);
    if SHARED {
        println!("cargo:rustc-link-lib=dylib=vllm");
    } else {
        link_bundled_static(&cache);
    }
    link_sanitizers(&sanitizer);
}

fn configure_native_settings(cmake: &mut cmake::Config) {
    let native = absolute_path("native".into());
    watch(&native);
    cmake.define(
        "CMAKE_PROJECT_vllm_cpp_INCLUDE",
        native.join("settings.cmake"),
    );
}

fn link_bundled_static(cache: &Path) {
    link_static("vllm", "blake3_vendored");
    if DIARIZATION {
        for name in PARAKEET_LIBS {
            println!("cargo:rustc-link-lib=static={name}");
        }
    }
    if CUDA {
        link_cuda_dependencies(cache);
    }
    if ROCM {
        link_rocm_dependencies(cache);
    }
}

fn link_sanitizers(sanitizer: &std::ffi::OsStr) {
    for name in sanitizer.to_string_lossy().split(',') {
        match name {
            "address" => println!("cargo:rustc-link-lib=asan"),
            "undefined" => println!("cargo:rustc-link-lib=ubsan"),
            "thread" => println!("cargo:rustc-link-lib=tsan"),
            _ => {}
        }
    }
}

fn configure_diarization(cmake: &mut cmake::Config) {
    let source = absolute_path(build_env("VLLM_CPP_PARAKEET_CPP_DIR").expect(
        "`diarization` requires VLLM_CPP_PARAKEET_CPP_DIR pointing to the pinned Parakeet checkout",
    ));
    for (input, hint) in [
        ("CMakeLists.txt", "use the pinned Parakeet checkout"),
        (
            "include/parakeet_capi.h",
            "use the pinned Parakeet checkout",
        ),
        (
            "third_party/ggml/CMakeLists.txt",
            "initialize Parakeet's pinned ggml submodule",
        ),
    ] {
        let file = source.join(input);
        assert!(file.is_file(), "missing {}: {hint}", file.display());
    }
    for input in ["CMakeLists.txt", "src", "include", "third_party"] {
        watch(source.join(input));
    }
    // Keep Parakeet's CPU archives independent of optional host SDKs/runtimes.
    cmake
        .define("VLLM_CPP_PARAKEET_CPP_DIR", source)
        .define("PARAKEET_SHARED", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("GGML_ACCELERATE", "OFF")
        .define("GGML_BLAS", "OFF");
}

fn configure_cuda(cmake: &mut cmake::Config, out: &Path) {
    for name in ["CUDACXX", "CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    // Otherwise upstream silently builds for its default GPU (sm_121a).
    let arch = build_env("VLLM_CPP_CUDA_ARCHITECTURES")
        .filter(|value| !value.is_empty())
        .expect("`cuda` requires VLLM_CPP_CUDA_ARCHITECTURES (for example 86)");
    let cutlass = if CUTLASS {
        let root = absolute_path(
            build_env("VLLM_CPP_CUTLASS_DIR")
                .expect("`cuda-cutlass` requires VLLM_CPP_CUTLASS_DIR pointing to CUTLASS >=4.5.0"),
        );
        // Upstream falls back to portable kernels if headers or eligible architectures are absent.
        assert!(
            root.join("include/cutlass/cutlass.h").is_file(),
            "missing include/cutlass/cutlass.h under VLLM_CPP_CUTLASS_DIR={}",
            root.display()
        );
        assert!(
            !arch
                .to_string_lossy()
                .split(';')
                .all(|arch| matches!(arch, "103a" | "110")),
            "`cuda-cutlass` has no upstream kernel for VLLM_CPP_CUDA_ARCHITECTURES={}",
            arch.to_string_lossy()
        );
        watch(root.join("include"));
        watch(root.join("tools/util/include"));
        root
    } else {
        // Don't auto-enable CUTLASS from an upstream checkout's third_party directory.
        out.join("disabled-cutlass-feature")
    };
    cmake
        .define("VLLM_CPP_CUDA_ARCHITECTURES", arch)
        .define("VLLM_CPP_CUTLASS_DIR", cutlass)
        .define("VLLM_CPP_CUTLASS_FETCH", "OFF")
        .define("VLLM_CPP_NCCL", "OFF")
        .define("VLLM_CPP_MARLIN", "ON")
        .define("VLLM_CPP_FLASH_ATTN", "ON")
        .define("VLLM_CPP_TRITON_REGEN", "OFF");
}

fn configure_rocm(cmake: &mut cmake::Config) {
    let targets = build_env("VLLM_CPP_HIP_ARCHITECTURES")
        .and_then(|value| value.into_string().ok())
        .filter(|value| value.split(';').all(is_gfx_target))
        .expect("`rocm` requires VLLM_CPP_HIP_ARCHITECTURES, a semicolon-separated list of gfx targets (e.g. gfx1152)");
    let sdk = build_env("ROCM_PATH")
        .filter(|value| !value.is_empty())
        .map(absolute_path)
        .filter(|path| path.is_dir())
        .expect("`rocm` requires ROCM_PATH pointing to an existing ROCm SDK directory");
    let compiler = build_env("HIPCXX")
        .filter(|value| !value.is_empty())
        .map(absolute_path)
        .filter(|path| path.is_file() && path.file_name().is_some_and(|name| name != "hipcc"))
        .expect("`rocm` requires HIPCXX pointing to the ROCm clang++ executable (not hipcc)");
    build_env("HIPFLAGS");

    for key in [
        "CMAKE_HIP_FLAGS",
        "VLLM_CPP_AMDHIP64_LIB",
        "VLLM_CPP_HIPBLAS_INCLUDE",
        "VLLM_CPP_HIPBLAS_LIB",
        "VLLM_CPP_HIPBLASLT_INCLUDE",
        "VLLM_CPP_HIPBLASLT_LIB",
    ] {
        cmake.configure_arg(format!("-U{key}"));
    }
    cmake
        .define("ROCM_PATH", &sdk)
        .define("CMAKE_HIP_COMPILER_ROCM_ROOT", &sdk)
        .define("CMAKE_HIP_COMPILER", compiler)
        // CMake reads HIP_ARCHITECTURES on the target, not on individual sources.
        .define("CMAKE_HIP_ARCHITECTURES", &targets)
        .define("VLLM_CPP_HIP_ARCHITECTURES", targets)
        .define("CMAKE_INSTALL_RPATH_USE_LINK_PATH", "ON");
}

fn is_gfx_target(target: &str) -> bool {
    target.strip_prefix("gfx").is_some_and(|suffix| {
        !suffix.is_empty()
            && suffix
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    })
}

fn stage_mlx(cache: &Path, runtime: &Path) {
    let root = cmake_cache_path(cache, "MLX_ROOT");
    watch(root.join("include"));
    let library = cmake_cache_path(cache, "MLX_LIBRARY");
    let lib_dir = library.parent().unwrap();
    watch(lib_dir);
    watch(&library);

    // Keep only this SDK's runtime files when switching MLX_ROOT.
    if let Err(error) = fs::remove_dir_all(runtime) {
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::NotFound,
            "could not clear {}: {error}",
            runtime.display()
        );
    }
    fs::create_dir(runtime)
        .unwrap_or_else(|error| panic!("could not create {}: {error}", runtime.display()));
    for entry in fs::read_dir(lib_dir)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", lib_dir.display()))
    {
        let source = entry
            .expect("could not read MLX library directory entry")
            .path();
        if source.extension().is_some_and(|ext| ext == "dylib") && source.is_file() {
            copy_mlx_file(&source, runtime);
        }
    }
    let shaders = lib_dir.join("mlx.metallib");
    if shaders.is_file() {
        copy_mlx_file(&shaders, runtime);
    } else {
        copy_mlx_file(&root.join("mlx.metallib"), runtime);
    }

    // Cargo adds link-search paths under OUT_DIR to the test/run dyld fallback
    // path. Preserve the SDK's install names so deployed apps can use an rpath.
    link_search(runtime);
    if !SHARED {
        println!("cargo:rustc-link-lib=dylib=mlx");
    }
}

fn copy_mlx_file(source: &Path, runtime: &Path) {
    watch(source);
    fs::copy(source, runtime.join(source.file_name().unwrap()))
        .unwrap_or_else(|error| panic!("could not stage {}: {error}", source.display()));
}

fn cmake_cache_path(cache: &Path, key: &str) -> PathBuf {
    let contents = fs::read_to_string(cache)
        .unwrap_or_else(|err| panic!("could not read {}: {err}", cache.display()));
    resolved_cmake_path(&contents, key)
        .unwrap_or_else(|| panic!("CMake did not resolve {key} in {}", cache.display()))
        .to_path_buf()
}

fn resolved_cmake_path<'a>(contents: &'a str, key: &str) -> Option<&'a Path> {
    contents
        .lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(entry, path)| (entry.split_once(':')?.0 == key).then(|| Path::new(path)))
        .filter(|path| path.is_absolute() && path.exists())
}

fn link_shared(library: &Path, name: &str) {
    link_search(library.parent().unwrap());
    println!("cargo:rustc-link-lib=dylib={name}");
}

fn link_cuda_dependencies(cache: &Path) {
    let link = |key, name| {
        let library = cmake_cache_path(cache, key);
        watch(&library);
        link_shared(&library, name);
    };
    link("CUDA_CUDART", "cudart");
    link("CUDA_cublasLt_LIBRARY", "cublasLt");
    if TRITON {
        link("CUDA_cuda_driver_LIBRARY", "cuda");
    }
}

fn link_rocm_dependencies(cache: &Path) {
    let contents = fs::read_to_string(cache)
        .unwrap_or_else(|err| panic!("could not read {}: {err}", cache.display()));
    let link = |library: &Path, name| {
        watch(library);
        link_shared(library, name);
    };
    for (key, name) in [
        ("VLLM_CPP_AMDHIP64_LIB", "amdhip64"),
        ("VLLM_CPP_HIPBLAS_LIB", "hipblas"),
    ] {
        let library = resolved_cmake_path(&contents, key).unwrap_or_else(|| {
            panic!("`rocm` could not resolve lib{name}; check ROCM_PATH and CMAKE_PREFIX_PATH")
        });
        link(library, name);
    }
    if resolved_cmake_path(&contents, "VLLM_CPP_HIPBLASLT_INCLUDE").is_some() {
        if let Some(library) = resolved_cmake_path(&contents, "VLLM_CPP_HIPBLASLT_LIB") {
            link(library, "hipblaslt");
        }
    }
}

fn link_system(out: &Path, macos: bool) {
    let root = absolute_path(build_env("VLLM_CPP_ROOT").expect("`system` requires VLLM_CPP_ROOT"));
    check_system_header(&root.join("include/vllm.h"));
    let filename = match (SHARED, macos) {
        (false, _) => "libvllm.a",
        (true, false) => "libvllm.so",
        (true, true) => "libvllm.dylib",
    };
    let lib_dir = if let Some(dir) = build_env("VLLM_CPP_LIB_DIR") {
        absolute_path(dir)
    } else {
        let lib = root.join("lib");
        let lib64 = root.join("lib64");
        if lib64.join(filename).is_file() {
            if lib.join(filename).is_file() {
                assert_eq!(
                    lib.join(filename).canonicalize().unwrap(),
                    lib64.join(filename).canonicalize().unwrap(),
                    "found {filename} in both lib and lib64; set VLLM_CPP_LIB_DIR"
                );
            }
            lib64
        } else {
            lib
        }
    };
    let vllm = lib_dir.join(filename);
    assert!(
        vllm.is_file(),
        "missing {}; set VLLM_CPP_LIB_DIR to the directory containing {filename}",
        vllm.display()
    );
    watch_file(&vllm);
    if SHARED {
        link_search(&lib_dir);
        println!("cargo:rustc-link-lib=dylib=vllm");
    } else {
        let blake3 = build_env("VLLM_CPP_BLAKE3_LIB_DIR")
            .map(absolute_path)
            .unwrap_or(lib_dir)
            .join("libblake3_vendored.a");
        assert!(
            blake3.is_file(),
            "missing {}; set VLLM_CPP_BLAKE3_LIB_DIR to the directory containing the matching BLAKE3 archive",
            blake3.display()
        );
        // Private names keep other native search paths from shadowing the selection.
        stage_archive(out, &vllm, "vllm_cpp_sys_vllm");
        stage_archive(out, &blake3, "vllm_cpp_sys_blake3");
        link_search(out);
        link_static("vllm_cpp_sys_vllm", "vllm_cpp_sys_blake3");
        if let Some(dir) = build_env("VLLM_CPP_PARAKEET_LIB_DIR").map(absolute_path) {
            for name in PARAKEET_LIBS {
                let archive = dir.join(format!("lib{name}.a"));
                assert!(
                    archive.is_file(),
                    "missing {} in VLLM_CPP_PARAKEET_LIB_DIR",
                    archive.display()
                );
                let private = format!("vllm_cpp_sys_{name}");
                stage_archive(out, &archive, &private);
                println!("cargo:rustc-link-lib=static={private}");
            }
        }
    }
}

fn stage_archive(out: &Path, src: &Path, name: &str) {
    watch(src);
    let dst = out.join(format!("lib{name}.a"));
    // fs::copy preserves permissions; the previous copy may be read-only.
    if let Err(error) = fs::remove_file(&dst) {
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::NotFound,
            "could not remove {}: {error}",
            dst.display()
        );
    }
    fs::copy(src, &dst).unwrap_or_else(|error| {
        panic!(
            "could not copy {} to {}: {error}",
            src.display(),
            dst.display()
        )
    });
}

fn check_system_header(header: &Path) {
    watch_file(header);
    let contents = fs::read_to_string(header)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", header.display()));
    let mut definitions = contents.lines().filter_map(|line| {
        let line = line.split("//").next()?.trim_start().strip_prefix('#')?;
        let mut words = line.split_whitespace();
        if words.next()? == "define" && words.next()? == "VLLM_ABI_VERSION" {
            let value = words.next().unwrap_or("<empty>");
            Some(if words.next().is_none() {
                value
            } else {
                "<not a literal>"
            })
        } else {
            None
        }
    });
    let version = definitions.next().unwrap_or("<missing>");
    let found = if definitions.next().is_some() {
        "<multiple definitions>"
    } else {
        version
    };
    assert_eq!(
        found,
        "30",
        "incompatible vllm.cpp header {}: expected a single VLLM_ABI_VERSION 30 definition, found {found}",
        header.display(),
    );
}

fn link_static(vllm: &str, blake3: &str) {
    // Native backend and op registrars have no direct callers to pull them in.
    println!("cargo:rustc-link-lib=static:+whole-archive={vllm}");
    // Otherwise rustc bundles these objects into the rlib, which GNU ld can scan
    // before seeing vllm's references in the separately extracted whole archive.
    println!("cargo:rustc-link-lib=static:+whole-archive={blake3}");
}

fn link_search(dir: &Path) {
    println!("cargo:rustc-link-search=native={}", dir.display());
}

fn build_env(name: &str) -> Option<OsString> {
    println!("cargo:rerun-if-env-changed={name}");
    env::var_os(name)
}

fn absolute_path(path: OsString) -> PathBuf {
    std::path::absolute(path).expect("could not resolve build input path")
}

fn watch(path: impl AsRef<Path>) {
    println!("cargo:rerun-if-changed={}", path.as_ref().display());
}

fn watch_file(path: &Path) {
    assert!(path.is_file(), "missing {}", path.display());
    watch(path);
}
