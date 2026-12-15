#!/usr/bin/env bash
set -euo pipefail

archive=$(realpath "$1")
scratch=$(mktemp -d "${TMPDIR:-/tmp}/vllm-package.XXXXXXXX")
cd "$scratch"
tar -xzf "$archive"
pkg=${archive##*/}
pkg=${pkg%.crate}

# These inputs must come from the tarball, not from an adjacent submodule.
for input in \
    LICENSE-APACHE LICENSE-MIT NOTICE THIRD_PARTY.md \
    vllm.cpp/LICENSE vllm.cpp/NOTICE vllm.cpp/include/vllm.h \
    vllm.cpp/cmake/vllm_export.map \
    vllm.cpp/src/vt/tenstorrent/tenstorrent_device.h \
    vllm.cpp/src/vt/vulkan/vulkan_spirv.cpp \
    vllm.cpp/third_party/blake3/{LICENSE_A2,LICENSE_CC0} \
    vllm.cpp/third_party/minja/LICENSE; do
    test -f "$pkg/$input" || { echo "Missing archive input: $input" >&2; exit 1; }
done
for dir in licenses vllm.cpp/tools/bench vllm.cpp/src/vt/rocm \
    vllm.cpp/src/vt/cuda/triton_aot_vendored; do
    test -d "$pkg/$dir"
done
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
wc -c "$archive"

mkdir src
cat >Cargo.toml <<EOF
[package]
name = "vllm-package-smoke"
version = "0.0.0"
edition = "2021"

[dependencies]
vllm-cpp-sys = { path = "$pkg" }
EOF
cat >src/main.rs <<'EOF'
fn main() {
    // SAFETY: this ABI probe takes no pointers.
    assert_eq!(unsafe { vllm_cpp_sys::vllm_abi_version() }, 30);
}
EOF
# Don't reuse a target directory from the original checkout.
CARGO_TARGET_DIR="$scratch/target" cargo run --offline
