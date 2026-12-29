# Contributing

## Updating vllm.cpp

The Rust crates pin one exact [upstream vllm.cpp](https://github.com/localai-org/vllm.cpp) commit:

- Current: `d2fae6120a75e23261547eb1fb593f5bc5f1b46d` (ABI 30).
- Previous (`v0.0.2`): `7020de93652ca920424a10ac5255b34810dd2f24` (ABI 17).

To update the native pin:

1. Fetch the selected upstream commit in `vllm-cpp-sys/vllm.cpp`, check it out without local changes, and stage the submodule change.
2. With bindgen CLI 0.72.1 and libclang, run `just bindings` twice and compare the results.
3. Update the expected ABI in `vllm-cpp-sys/tests/symbols.rs` to match `include/vllm.h`. The safe crate checks the runtime ABI against the generated constant.
4. Review the C API changes and map new functions to safe Rust APIs in `vllm-cpp` where appropriate.
5. Run `just lint` and `just test`, and check the backend and link-mode jobs in CI.
