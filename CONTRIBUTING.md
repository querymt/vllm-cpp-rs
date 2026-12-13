# Contributing

## Updating vllm.cpp

The Rust crates track [vllm.cpp releases](https://github.com/mudler/vllm.cpp/releases).
To update the native pin:

1. Fetch the upstream release tag in `vllm-cpp-sys/vllm.cpp`, check out the commit it points to, and stage the submodule change.
2. Install bindgen CLI 0.72.1 and libclang (or enter `nix develop`), then run `just bindings`.
3. Update the expected ABI in `vllm-cpp-sys/tests/symbols.rs` to match `include/vllm.h`. The safe crate checks the runtime ABI against the generated constant.
4. Review the C API changes and map new functions to safe Rust APIs in `vllm-cpp` where appropriate.
5. Run `just lint` and `just test`, and check the backend and link-mode jobs in CI.
