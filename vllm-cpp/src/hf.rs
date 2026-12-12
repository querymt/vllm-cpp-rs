use std::fmt;
use std::path::PathBuf;

use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Cache, Repo, RepoType};

use crate::HuggingFaceError;

const CONFIG: &str = "config.json";
const TOKENIZER: &str = "tokenizer.json";
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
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
    /// Offline mode leaves shard completeness checks to the native loader.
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
            .map(Cache::new)
            .unwrap_or_else(Cache::from_env);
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
            if !dir.join(TOKENIZER).is_file()
                || !(dir.join(SAFETENSORS).is_file() || dir.join(SAFETENSORS_INDEX).is_file())
            {
                return Err(incomplete("missing tokenizer or weights"));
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
        let api = builder.build().map_err(hub)?;
        let requested = api.repo(repo);
        if file != CONFIG {
            return requested.get(file).map_err(hub);
        }

        // Resolve mutable revisions once so the downloads cannot straddle a
        // branch update. Let hf-hub manage blobs, links and cache hits.
        let info = requested.info().map_err(hub)?;
        validate_path(&info.sha)?;
        let pinned = api.repo(Repo::with_revision(
            self.repo_id.clone(),
            RepoType::Model,
            info.sha.clone(),
        ));
        let names: Vec<_> = info.siblings.iter().map(|s| s.rfilename.as_str()).collect();
        let weights = weight_files(&names)?;
        let config = pinned.get(CONFIG).map_err(hub)?;
        pinned.get(TOKENIZER).map_err(hub)?;
        if names.contains(&TOKENIZER_CONFIG) {
            pinned.get(TOKENIZER_CONFIG).map_err(hub)?;
        }
        for name in weights {
            pinned.get(name).map_err(hub)?;
        }
        cached
            .create_ref(&info.sha)
            .map_err(|e| HuggingFaceError::Io {
                message: e.to_string(),
            })?;
        config
            .parent()
            .map(ToOwned::to_owned)
            .ok_or_else(|| incomplete("missing snapshot directory"))
    }
}

// Native interprets the index. Download root shards, not training assets,
// alternate formats, or nested copies of the checkpoint.
fn weight_files<'a>(names: &[&'a str]) -> Result<Vec<&'a str>, HuggingFaceError> {
    if names.contains(&SAFETENSORS) {
        return Ok(vec![SAFETENSORS]);
    }
    if !names.contains(&SAFETENSORS_INDEX) {
        return Err(incomplete("no safetensors weights or index"));
    }
    let mut files = vec![SAFETENSORS_INDEX];
    for &name in names {
        if name.ends_with(".safetensors") && !name.contains('/') {
            validate_path(name)?;
            files.push(name);
        }
    }
    if files.len() == 1 {
        return Err(incomplete("no safetensors shards"));
    }
    Ok(files)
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

fn hub(error: impl fmt::Display) -> HuggingFaceError {
    HuggingFaceError::Hub {
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_cache_traversal_before_lookup() {
        for path in ["../escape", "/absolute", "a/../b", "a\\b"] {
            assert!(matches!(
                HuggingFaceModel::gguf("owner/model", path)
                    .offline(true)
                    .resolve(),
                Err(HuggingFaceError::InvalidInput { .. })
            ));
            assert!(HuggingFaceModel::safetensors("owner/model")
                .revision(path)
                .offline(true)
                .resolve()
                .is_err());
        }
    }

    #[test]
    fn selects_single_weights_or_root_shards() {
        let shard = "model-00001-of-00001.safetensors";
        let names = [
            SAFETENSORS_INDEX,
            shard,
            "nested/model.safetensors",
            "model.bin",
        ];
        assert_eq!(weight_files(&names).unwrap(), [SAFETENSORS_INDEX, shard]);
        assert_eq!(weight_files(&[SAFETENSORS, shard]).unwrap(), [SAFETENSORS]);
        assert!(weight_files(&[SAFETENSORS_INDEX]).is_err());
    }
}
