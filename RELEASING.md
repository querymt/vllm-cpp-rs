# Releasing

1. Update the version inherited by both crates and the exact `vllm-cpp-sys` dependency
   in the workspace `Cargo.toml`. Update `Cargo.lock` and replace `Unreleased` in
   `CHANGELOG.md` with the release date.
2. Run `just package` from a clean checkout and confirm CI passes on the release commit.
3. Create and publish a GitHub release directly (not from a draft) with tag `v<version>`
   at that commit. The `release: created` workflow authenticates with crates.io and
   runs `cargo publish --workspace`; Cargo publishes `vllm-cpp-sys` before `vllm-cpp`.
4. Confirm both versions are available on crates.io.

## One-time setup

Create a GitHub Actions environment named `release` in `querymt/vllm-cpp-rs`.
As a crates.io owner, open **Settings > Trusted Publishing** for each of `vllm-cpp-sys`
and `vllm-cpp`, and add a GitHub publisher with owner `querymt`, repository `vllm-cpp-rs`,
workflow `publish.yml` and environment `release`. No long-lived token is needed.
