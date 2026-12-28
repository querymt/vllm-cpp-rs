# vllm-cpp-triton-aot

Build inputs for the `triton-aot` feature of `vllm-cpp-sys`. This crate is
not a runtime dependency and does not compile or download kernels itself.

The `triton_aot_vendored` directory comes from
[`src/vt/cuda/triton_aot_vendored`](https://github.com/localai-org/vllm.cpp/tree/d2fae6120a75e23261547eb1fb593f5bc5f1b46d/src/vt/cuda/triton_aot_vendored)
in vllm.cpp at `d2fae6120a75e23261547eb1fb593f5bc5f1b46d`. Each architecture's
`MANIFEST` records generator versions and hashes of the generator, kernel
sources, and generated files. The generator and Python source inputs ship
with `vllm-cpp-sys`.

See `NOTICE` and `LICENSE-APACHE` for the upstream vllm.cpp notices and license,
and `licenses/` for the Flash Linear Attention kernel and Triton launcher
licenses.
