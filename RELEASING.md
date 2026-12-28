# Releasing

1. Update the workspace version and both exact internal dependency pins in
   `Cargo.toml`. Update `Cargo.lock` and replace `Unreleased` in `CHANGELOG.md`
   with the version and release date.
2. Run `just package` from a clean recursive checkout and confirm CI passes on
   the release commit. The Triton asset link requires a checkout with symlinks.
3. Complete the first-publication setup below for any new crate **before**
   triggering the release workflow.
4. Create and publish a GitHub release directly (not from a draft) with tag
   `v<version>` at that commit. The `release: created` workflow uses trusted
   publishing and `cargo publish --locked --workspace`. Cargo publishes in
   dependency order: `vllm-cpp-triton-aot`, `vllm-cpp-sys`, then `vllm-cpp`.
   For `v0.0.3-pre.2` only, the workflow excludes `vllm-cpp-triton-aot`:
   it must already be in the index after the manual first publication. Cargo
   rejects a non-dry-run publish that includes an already published version.
5. Confirm all three versions are available on crates.io.

## One-time setup

Create a GitHub Actions environment named `release` in `querymt/vllm-cpp-rs`.
For a new crate such as `vllm-cpp-triton-aot`, an authorized maintainer must
publish its first version manually from the approved release commit with a
short-lived crates.io token scoped to publishing new crates. Publish only the
new package (`cargo publish --locked -p vllm-cpp-triton-aot`), wait for it to
appear in the index, and revoke the bootstrap token. Do not put that token in
GitHub Actions.

As a crates.io owner, open **Settings > Trusted Publishing** for each of
`vllm-cpp-triton-aot`, `vllm-cpp-sys`, and `vllm-cpp`, and add a GitHub publisher
with owner `querymt`, repository `vllm-cpp-rs`, workflow `publish.yml`, and
environment `release`. Subsequent CI publishes do not need a stored token.
