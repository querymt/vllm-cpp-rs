#!/usr/bin/env bash
set -euo pipefail

archive=$(realpath "$1")
aot_archive=$(realpath "$2")
scratch=$(mktemp -d "${TMPDIR:-/tmp}/vllm-package.XXXXXXXX")
cd "$scratch"
tar -xzf "$archive"
tar -xzf "$aot_archive"
pkg=$(basename "$archive" .crate)
aot_pkg=$(basename "$aot_archive" .crate)
aot_dir="$aot_pkg/triton_aot_vendored"

# These inputs must come from the tarball, not from an adjacent submodule.
for input in \
    LICENSE-APACHE LICENSE-MIT NOTICE THIRD_PARTY.md \
    vllm.cpp/LICENSE vllm.cpp/NOTICE vllm.cpp/include/vllm.h \
    vllm.cpp/cmake/vllm_export.map vllm.cpp/scripts/triton-aot-compile.py \
    vllm.cpp/src/vt/tenstorrent/tenstorrent_device.h \
    vllm.cpp/src/vt/vulkan/vulkan_spirv.cpp \
    vllm.cpp/third_party/blake3/{LICENSE_A2,LICENSE_CC0} \
    vllm.cpp/third_party/minja/LICENSE; do
    test -f "$pkg/$input" || { echo "Missing archive input: $input" >&2; exit 1; }
done
for dir in licenses vllm.cpp/tools/bench vllm.cpp/src/vt/rocm vllm.cpp/triton_kernels; do
    test -d "$pkg/$dir"
done
# Only the asset crate may ship the generated trees, as regular files.
test ! -e "$pkg/vllm.cpp/src/vt/cuda/triton_aot_vendored"
for input in README.md NOTICE LICENSE-APACHE LICENSE-MIT \
    licenses/{FLASH-LINEAR-ATTENTION-MIT,TRITON-MIT}.txt; do
    test -f "$aot_pkg/$input"
done
test ! -L "$aot_dir"
test -z "$(find "$aot_pkg" -type l -print)"
test "$(find "$aot_dir" -type f | wc -l)" -eq 486
cat >check-triton.cmake <<'EOF'
cmake_minimum_required(VERSION 3.24)
include("${SOURCE_ROOT}/cmake/TritonAOTMultiArch.cmake")
vt_triton_aot_available_arches(arches)
list(LENGTH arches count)
if(NOT count EQUAL 6)
  message(FATAL_ERROR "Expected six Triton AOT architectures")
endif()
foreach(arch IN LISTS arches)
  vt_triton_aot_tree_defect(defect "${arch}" "${ASSETS}" "${SOURCE_ROOT}")
  if(NOT defect STREQUAL "")
    message(FATAL_ERROR "${arch}: ${defect}")
  endif()
endforeach()
EOF
cmake -DSOURCE_ROOT="$scratch/$pkg/vllm.cpp" -DASSETS="$scratch/$aot_dir" -P check-triton.cmake
# Check the backend's complete CMake source list, not just for any .hip file.
cmake_sources=$(sed -nE 's@^ +(src/vt/rocm/[^ )]+\.hip|src/vllm/platforms/rocm\.cpp)\)?$@\1@p' "$pkg/vllm.cpp/CMakeLists.txt" | sort -u)
[[ "$cmake_sources" == *src/vt/rocm/rocm_backend.hip* ]]
while IFS= read -r input; do
    test -f "$pkg/vllm.cpp/$input" || { echo "Missing archive input: $input" >&2; exit 1; }
done <<< "$cmake_sources"
if git -C "$pkg" rev-parse --is-inside-work-tree 2>/dev/null; then
    echo "Expected extracted package outside a Git worktree" >&2
    exit 1
fi
for crate in "$archive" "$aot_archive"; do
    bytes=$(wc -c <"$crate")
    printf '%s: %s bytes\n' "$crate" "$bytes"
    test "$bytes" -le 10485760
done

mkdir src
cat >Cargo.toml <<EOF
[package]
name = "vllm-package-smoke"
version = "0.0.0"
edition = "2021"

[dependencies]
vllm-cpp-sys = { path = "$pkg" }

[patch.crates-io]
vllm-cpp-triton-aot = { path = "$aot_pkg" }
EOF
cat >src/main.rs <<'EOF'
fn main() {
    // SAFETY: this ABI probe takes no pointers.
    assert_eq!(unsafe { vllm_cpp_sys::vllm_abi_version() }, 30);
}
EOF
# The extracted helper is resolvable but must not be built for default or plain CUDA.
graph=$(cargo tree --offline -e normal,build)
[[ "$graph" != *vllm-cpp-triton-aot* ]]
graph=$(cargo tree --offline -e normal,build --features vllm-cpp-sys/cuda)
[[ "$graph" != *vllm-cpp-triton-aot* ]]
graph=$(cargo tree --offline -e normal,build --features vllm-cpp-sys/triton-aot)
[[ "$graph" == *vllm-cpp-triton-aot* ]]
# Don't reuse a target directory from the original checkout.
CARGO_TARGET_DIR="$scratch/target" cargo run --offline
