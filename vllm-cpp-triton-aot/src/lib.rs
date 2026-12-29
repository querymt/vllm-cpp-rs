//! Pre-generated Triton AOT build inputs for `vllm-cpp-sys`.

use std::path::Path;

/// Returns the absolute path to the shipped `sm_*` trees and their manifests.
///
/// This is for host build scripts, not runtime lookup.
#[must_use]
pub fn vendored_dir() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/triton_aot_vendored"))
}
