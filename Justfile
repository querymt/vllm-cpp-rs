export CMAKE_GENERATOR := env_var_or_default("CMAKE_GENERATOR", "Ninja")

[private]
default:
    @just --list

# Regenerate the checked-in bindings with bindgen-cli 0.72.1.
[working-directory: 'vllm-cpp-sys']
bindings:
    test "$(bindgen --version)" = 'bindgen 0.72.1'
    bindgen wrapper.h \
      --allowlist-function '^vllm_.*' \
      --allowlist-type '^vllm_.*' \
      --allowlist-var '^VLLM_.*' \
      --no-doc-comments \
      --no-layout-tests \
      --formatter rustfmt \
      --rust-target 1.85 \
      --output src/bindings.rs \
      -- -std=c11 -I.

fmt:
    cargo fmt --all

# Check all Rust targets without building or linking native libraries.
lint:
    DOCS_RS=1 cargo clippy --locked --workspace --all-targets --all-features -- -D warnings

# Run workspace tests without downloading or using an external model.
test:
    env -u VLLM_CPP_TEST_MODEL cargo test --locked --workspace --all-targets

# Run the Qwen3 tests with a prepared local model directory.
test-models model:
    test -d {{ quote(model) }}
    VLLM_CPP_TEST_MODEL="$(cd {{ quote(model) }} && pwd)" cargo test --locked -p vllm-cpp --release --test qwen3 -- --test-threads=1

# Verify both crates as packaged without uploading them.
package:
    cargo publish --locked --workspace --dry-run
