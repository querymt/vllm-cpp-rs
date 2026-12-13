use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;

use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Cache, Repo, RepoType};

use crate::HuggingFaceError;

const CONFIG: &str = "config.json";
const TOKENIZER: &str = "tokenizer.json";
const OPTIONAL_FILES: [&str; 3] = [
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
];
const SAFETENSORS: &str = "model.safetensors";
const SAFETENSORS_INDEX: &str = "model.safetensors.index.json";
const DEFAULT_REVISION: &str = "main";
const HF_TOKEN: &str = "HF_TOKEN";

/// A synchronous Hugging Face model resolver.
///
/// Resolution is separate from [`crate::Engine::load`]. The resolver returns a
/// standalone GGUF path or a Safetensors snapshot
/// directory in the normal Hugging Face cache layout.
#[derive(Clone)]
pub struct HuggingFaceModel {
    repo_id: String,
    revision: String,
    kind: ModelKind,
    cache_dir: Option<PathBuf>,
    token: Option<String>,
    progress: bool,
    offline: bool,
}

#[derive(Clone, Debug)]
enum ModelKind {
    Gguf { filename: String },
    Safetensors,
}

impl fmt::Debug for HuggingFaceModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HuggingFaceModel")
            .field("repo_id", &self.repo_id)
            .field("revision", &self.revision)
            .field("kind", &self.kind)
            .field("cache_dir", &self.cache_dir)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("progress", &self.progress)
            .field("offline", &self.offline)
            .finish()
    }
}

impl HuggingFaceModel {
    /// Selects one standalone GGUF file from the repository's `main` revision.
    #[must_use]
    pub fn gguf(repo_id: impl Into<String>, filename: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            revision: DEFAULT_REVISION.to_owned(),
            kind: ModelKind::Gguf {
                filename: filename.into(),
            },
            cache_dir: None,
            token: None,
            progress: false,
            offline: false,
        }
    }

    /// Selects a Safetensors directory from the repository's `main` revision.
    #[must_use]
    pub fn safetensors(repo_id: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            revision: DEFAULT_REVISION.to_owned(),
            kind: ModelKind::Safetensors,
            cache_dir: None,
            token: None,
            progress: false,
            offline: false,
        }
    }

    /// Overrides the repository revision with a branch, tag, or commit.
    #[must_use]
    pub fn revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    /// Overrides the Hugging Face Hub cache directory.
    ///
    /// The path is the Hub cache itself (for example, `~/.cache/huggingface/hub`),
    /// not its parent.
    #[must_use]
    pub fn cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache_dir.into());
        self
    }

    /// Sets the Hugging Face token for this resolver.
    ///
    /// An explicit token takes precedence over `HF_TOKEN` and the cached token.
    #[must_use]
    pub fn token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Enables or disables download progress bars. Progress is disabled by default.
    #[must_use]
    pub fn progress(mut self, progress: bool) -> Self {
        self.progress = progress;
        self
    }

    /// Enables or disables cache-only resolution. Offline mode never builds an API.
    #[must_use]
    pub fn offline(mut self, offline: bool) -> Self {
        self.offline = offline;
        self
    }

    /// Returns a cached GGUF file or the snapshot directory for a local load.
    /// Offline mode uses cached optional files and requires all indexed shards.
    ///
    /// # Errors
    /// Returns an error for invalid identifiers, missing files, or a failed Hub or cache operation.
    #[allow(
        clippy::case_sensitive_file_extension_comparisons,
        reason = "Hub filenames use the literal .gguf suffix"
    )]
    pub fn resolve(&self) -> Result<PathBuf, HuggingFaceError> {
        validate_path(&self.repo_id)?;
        validate_path(&self.revision)?;
        let file = match &self.kind {
            ModelKind::Gguf { filename } => {
                validate_path(filename)?;
                if !filename.ends_with(".gguf") || is_split_gguf(filename) {
                    return Err(invalid("select one standalone .gguf file"));
                }
                filename.as_str()
            }
            ModelKind::Safetensors => CONFIG,
        };
        let cache = self
            .cache_dir
            .clone()
            .map_or_else(Cache::from_env, Cache::new);
        let repo =
            Repo::with_revision(self.repo_id.clone(), RepoType::Model, self.revision.clone());
        let cached = cache.repo(repo.clone());
        if self.offline {
            let path = cached
                .get(file)
                .ok_or_else(|| cache_miss(format!("{}@{}: {file}", self.repo_id, self.revision)))?;
            if file != CONFIG {
                return Ok(path);
            }
            let dir = path
                .parent()
                .ok_or_else(|| incomplete("missing snapshot directory"))?;
            require_file(dir, TOKENIZER)?;
            let index = dir.join(SAFETENSORS_INDEX);
            if index.is_file() {
                for name in read_index(&index)? {
                    require_file(dir, &name)?;
                }
            } else {
                require_file(dir, SAFETENSORS)?;
            }
            return Ok(dir.to_owned());
        }

        let mut builder = ApiBuilder::from_cache(cache).with_progress(self.progress);
        if let Some(token) = self.token.clone().or_else(|| {
            std::env::var(HF_TOKEN)
                .ok()
                .filter(|s| !s.trim().is_empty())
        }) {
            builder = builder.with_token(Some(token));
        }
        let context = |operation: &str, error: &dyn fmt::Display| HuggingFaceError::Hub {
            message: format!("{}@{}: {operation}: {error}", self.repo_id, self.revision),
        };
        let api = builder
            .build()
            .map_err(|error| context("build client", &error))?;
        // Resolve mutable revisions once, even when the file is already cached.
        let info = api
            .repo(repo)
            .info()
            .map_err(|error| context("resolve revision", &error))?;
        validate_path(&info.sha)?;
        let pinned = api.repo(Repo::with_revision(
            self.repo_id.clone(),
            RepoType::Model,
            info.sha.clone(),
        ));
        let get = |name: &str| pinned.get(name).map_err(|error| context(name, &error));
        let path = get(file)?;
        if file == CONFIG {
            let names: BTreeSet<_> = info.siblings.iter().map(|s| s.rfilename.as_str()).collect();
            get(TOKENIZER)?;
            for name in OPTIONAL_FILES {
                if names.contains(name) {
                    get(name)?;
                }
            }
            if names.contains(SAFETENSORS_INDEX) {
                for name in read_index(&get(SAFETENSORS_INDEX)?)? {
                    if !names.contains(name.as_str()) {
                        return Err(missing_file(&name));
                    }
                    get(&name)?;
                }
            } else if names.contains(SAFETENSORS) {
                get(SAFETENSORS)?;
            } else {
                return Err(incomplete("no safetensors weights or index"));
            }
        }
        cached
            .create_ref(&info.sha)
            .map_err(|e| HuggingFaceError::Io {
                message: format!("{}@{}: update cache ref: {e}", self.repo_id, self.revision),
            })?;
        if file != CONFIG {
            return Ok(path);
        }
        path.parent()
            .map(ToOwned::to_owned)
            .ok_or_else(|| incomplete("missing snapshot directory"))
    }
}

fn missing_file(name: &str) -> HuggingFaceError {
    incomplete(format!("missing {name}"))
}

fn require_file(dir: &std::path::Path, name: &str) -> Result<(), HuggingFaceError> {
    if dir.join(name).is_file() {
        Ok(())
    } else {
        Err(missing_file(name))
    }
}

fn read_index(path: &std::path::Path) -> Result<Vec<String>, HuggingFaceError> {
    let contents = std::fs::read(path).map_err(|error| HuggingFaceError::Io {
        message: format!("{}: {error}", path.display()),
    })?;
    indexed_shards(&contents)
}

// Native opens every root .safetensors file, including alternate weights.
fn indexed_shards(index: &[u8]) -> Result<Vec<String>, HuggingFaceError> {
    let index: serde_json::Value = serde_json::from_slice(index)
        .map_err(|error| incomplete(format!("invalid {SAFETENSORS_INDEX}: {error}")))?;
    let weights = index["weight_map"]
        .as_object()
        .filter(|weights| !weights.is_empty())
        .ok_or_else(|| {
            incomplete(format!(
                "missing or empty weight_map in {SAFETENSORS_INDEX}"
            ))
        })?;
    let mut files = BTreeSet::new();
    for name in weights.values() {
        files.insert(
            name.as_str().ok_or_else(|| {
                incomplete(format!("non-string shard name in {SAFETENSORS_INDEX}"))
            })?,
        );
    }
    for &name in &files {
        validate_path(name)?;
        if !name.ends_with(".safetensors") || name.contains('/') {
            return Err(invalid("expected a root safetensors shard filename"));
        }
    }
    Ok(files.into_iter().map(str::to_owned).collect())
}

// hf-hub joins revisions and filenames to cache paths.
fn validate_path(path: &str) -> Result<(), HuggingFaceError> {
    if path.contains(['\\', '\0', ':', '?', '#'])
        || path
            .split('/')
            .any(|p| matches!(p, "." | "..") || p.trim().is_empty())
    {
        return Err(invalid("expected a repository-relative path"));
    }
    Ok(())
}

fn is_split_gguf(filename: &str) -> bool {
    let stem = filename.strip_suffix(".gguf").unwrap_or(filename);
    let Some((prefix, total)) = stem.rsplit_once("-of-") else {
        return false;
    };
    let Some((_, part)) = prefix.rsplit_once('-') else {
        return false;
    };
    !part.is_empty()
        && !total.is_empty()
        && part.bytes().all(|value| value.is_ascii_digit())
        && total.bytes().all(|value| value.is_ascii_digit())
}

fn invalid(message: impl Into<String>) -> HuggingFaceError {
    HuggingFaceError::InvalidInput {
        message: message.into(),
    }
}

fn cache_miss(message: impl Into<String>) -> HuggingFaceError {
    HuggingFaceError::CacheMiss {
        message: message.into(),
    }
}

fn incomplete(message: impl Into<String>) -> HuggingFaceError {
    HuggingFaceError::Incomplete {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_cache_traversal_before_lookup() {
        for path in [
            "../escape.gguf",
            "/absolute.gguf",
            "a/../b.gguf",
            "a\\b.gguf",
        ] {
            assert!(matches!(
                HuggingFaceModel::gguf("owner/model", path)
                    .offline(true)
                    .resolve(),
                Err(HuggingFaceError::InvalidInput { .. })
            ));
            assert!(matches!(
                HuggingFaceModel::safetensors("owner/model")
                    .revision(path)
                    .offline(true)
                    .resolve(),
                Err(HuggingFaceError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn offline_snapshot_requires_every_indexed_shard() {
        struct CacheRoot(PathBuf);
        impl Drop for CacheRoot {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("vllm-hf-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let cache = CacheRoot(root);
        let model = HuggingFaceModel::safetensors("owner/model")
            .cache_dir(cache.0.clone())
            .offline(true);
        let dir = cache.0.join("models--owner--model/snapshots/pinned");
        std::fs::create_dir_all(&dir).unwrap();
        Cache::new(cache.0.clone())
            .model("owner/model".into())
            .create_ref("pinned")
            .unwrap();
        for file in [CONFIG, TOKENIZER, SAFETENSORS] {
            std::fs::write(dir.join(file), "").unwrap();
        }
        std::fs::write(
            dir.join(SAFETENSORS_INDEX),
            br#"{"weight_map":{"a":"part-2.safetensors","b":"part-1.safetensors"}}"#,
        )
        .unwrap();
        for shard in ["part-1.safetensors", "part-2.safetensors"] {
            let error = model.resolve().unwrap_err();
            assert!(
                matches!(error, HuggingFaceError::Incomplete { message } if message.contains(shard))
            );
            std::fs::write(dir.join(shard), "").unwrap();
        }
        assert_eq!(model.resolve().unwrap(), dir);
    }

    #[test]
    fn selects_only_unique_indexed_shards() {
        let index = br#"{"weight_map":{"a":"part-2.safetensors","b":"part-1.safetensors","c":"part-1.safetensors"}}"#;
        assert_eq!(
            indexed_shards(index).unwrap(),
            ["part-1.safetensors", "part-2.safetensors"]
        );
    }

    #[test]
    fn rejects_invalid_index_entries() {
        assert!(indexed_shards(br#"{"weight_map":{}}"#).is_err());
        assert!(indexed_shards(br#"{"weight_map":{"a":42}}"#).is_err());
        for name in [
            "../model.safetensors",
            "nested/model.safetensors",
            "model.bin",
        ] {
            let index = serde_json::json!({"weight_map": {"a": name}}).to_string();
            assert!(matches!(
                indexed_shards(index.as_bytes()),
                Err(HuggingFaceError::InvalidInput { .. })
            ));
        }
    }
}
