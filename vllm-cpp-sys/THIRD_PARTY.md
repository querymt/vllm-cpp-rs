# Third-Party Notices

`vllm-cpp-sys` redistributes the pinned vllm.cpp source required for offline native builds. vllm.cpp is Apache-2.0 and incorporates or vendors components under their own licenses.

| Component | Packaged source | Provenance | License text |
|---|---|---|---|
| vllm.cpp | `vllm.cpp/**` | vllm.cpp `v0.0.2`, commit `7020de93652ca920424a10ac5255b34810dd2f24` | `vllm.cpp/LICENSE`, `vllm.cpp/NOTICE` |
| vLLM and xgrammar ports | vllm.cpp C++ implementation | vLLM and xgrammar, as attributed in the source | `vllm.cpp/LICENSE`, `vllm.cpp/NOTICE` |
| llama.cpp / ggml ports | `vllm.cpp/src/vt/cpu/cpu_{threadpool,ops,quant_*,matmul_elem*}.*`, `vllm.cpp/src/vt/dtype.cpp`, `vllm.cpp/include/vt/{ops,quant,dtype}.h`, `vllm.cpp/src/vt/cuda/cuda_quant_{dot.cu,iq_tables.cuh}`, `vllm.cpp/src/vt/metal/metal_{backend,context,buffers,msl}.*`, `vllm.cpp/src/vt/vulkan/vulkan_{backend,context,buffers,loader}.*`, `vllm.cpp/{include,src}/vllm/model_executor/model_loader/gguf_{dequant,keep_quant}.*` | llama.cpp `237ad9b96`, as attributed in the source | [`licenses/GGML-MIT.txt`](licenses/GGML-MIT.txt) |
| NVIDIA CUTLASS ports | `vllm.cpp/include/vt/cuda/tile/{cp_async,tma_pipeline}.cuh` | CUTLASS C++ / CuTe ports as attributed in the headers | [`licenses/CUTLASS-BSD-3-CLAUSE.txt`](licenses/CUTLASS-BSD-3-CLAUSE.txt) |
| BLAKE3 C reference | `vllm.cpp/third_party/blake3/**` | BLAKE3 1.5.5, commit `81f772a` | `vllm.cpp/third_party/blake3/LICENSE_A2`, `vllm.cpp/third_party/blake3/LICENSE_CC0` |
| google/minja | `vllm.cpp/third_party/minja/**` | minja commit `021c229` | `vllm.cpp/third_party/minja/LICENSE` |
| Vulkan-Headers | `vllm.cpp/third_party/vulkan/**` | Vulkan SDK 1.4.328.1, generated Khronos headers | Apache-2.0 text in `vllm.cpp/LICENSE`; notices in the headers |
| FlashAttention-2 slice | `vllm.cpp/src/vt/cuda/flash_attn/**` | `vllm-project/flash-attention` commit `2c839c33`, as recorded by the vllm.cpp import | `licenses/FLASH-ATTENTION-BSD-3-CLAUSE.txt` |
| Marlin / GPTQ-Marlin slice | `vllm.cpp/src/vt/cuda/marlin/**` | vLLM commit `e24d1b24`, with retained file notices and vllm.cpp adapter changes | Apache-2.0 in `vllm.cpp/LICENSE` and retained source notices |
| Flash Linear Attention Triton kernels | `vllm.cpp/triton_kernels/**` | FLA source ported through vLLM 0.24.0 | `licenses/FLASH-LINEAR-ATTENTION-MIT.txt` |
| Generated Triton AOT kernels and C launchers | `vllm.cpp/src/vt/cuda/triton_aot_vendored/**` | Generator versions and kernel/artifact hashes are recorded in each AOT `MANIFEST` | `vllm.cpp/LICENSE` (generated artifact notice); `licenses/FLASH-LINEAR-ATTENTION-MIT.txt` (kernel sources); `licenses/TRITON-MIT.txt` (Triton launcher templates) |
| nlohmann/json | `vllm.cpp/third_party/nlohmann/**` | nlohmann/json 3.12.0, including the sources attributed in the amalgamated header | [`licenses/NLOHMANN-JSON-MIT.txt`](licenses/NLOHMANN-JSON-MIT.txt); copyright notices in `json.hpp` |
| doctest | `vllm.cpp/third_party/doctest/doctest.h` | doctest 2.5.2, required by the packaged ROCm syntax-check source | `licenses/DOCTEST-MIT.txt` |

The package excludes upstream tests, fixtures, benchmarks, models, external SDKs, and build output. It contains only native source/build inputs and required licenses/notices, including the one ROCm test translation unit compiled unconditionally as a syntax check.

vllm.cpp is an independent community project and is not affiliated with or endorsed by the vLLM project, the PyTorch Foundation, or the Linux Foundation.
