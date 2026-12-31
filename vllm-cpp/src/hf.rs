use std::collections::BTreeSet;
use std::fmt;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::Duration;

use hf_hub::api::sync::{ApiBuilder, ApiError};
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
const CACHED_REVISION_TIMEOUT: Duration = Duration::from_secs(2);
const UNCACHED_REVISION_TIMEOUT: Duration = Duration::from_secs(60);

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
    pub fn resolve(&self) -> Result<PathBuf, HuggingFaceError> {
        self.resolve_at(false, endpoint().as_deref())
            .map(|(path, _)| path)
    }

    /// Like [`Self::resolve`], but falls back to a complete cached revision on
    /// transport failures. The optional string is the transport diagnostic;
    /// `offline(true)` returns no diagnostic and makes no network request.
    /// Revision lookup allows two seconds with a complete cache, or 60 otherwise.
    /// Downloads retain the Hub client's usual timeouts. HTTP errors never fall back.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::resolve`] when fallback is unavailable.
    pub fn resolve_with_cache_fallback(
        &self,
    ) -> Result<(PathBuf, Option<String>), HuggingFaceError> {
        self.resolve_at(true, endpoint().as_deref())
    }

    #[allow(
        clippy::case_sensitive_file_extension_comparisons,
        reason = "Hub filenames use the literal .gguf suffix"
    )]
    fn resolve_at(
        &self,
        fallback: bool,
        endpoint: Option<&str>,
    ) -> Result<(PathBuf, Option<String>), HuggingFaceError> {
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
        if self.offline {
            return cached_model(&cache, &repo, file).map(|path| (path, None));
        }
        let cached = if fallback {
            cached_model(&cache, &repo, file).ok()
        } else {
            None
        };
        let timeout = fallback.then_some(if cached.is_some() {
            CACHED_REVISION_TIMEOUT
        } else {
            UNCACHED_REVISION_TIMEOUT
        });
        let mut transport = None;
        let online = self.resolve_online(&cache, &repo, file, endpoint, timeout, &mut transport);
        if let (Some(path), Some(diagnostic)) = (cached, transport) {
            return Ok((path, Some(diagnostic)));
        }
        online.map(|path| (path, None))
    }

    fn resolve_online(
        &self,
        cache: &Cache,
        repo: &Repo,
        file: &str,
        endpoint: Option<&str>,
        timeout: Option<Duration>,
        transport: &mut Option<String>,
    ) -> Result<PathBuf, HuggingFaceError> {
        let target = format!("{}@{}", self.repo_id, self.revision);
        let context = |operation: &str, error: &dyn fmt::Display| HuggingFaceError::Hub {
            message: format!("{target}: {operation}: {error}"),
        };
        let api = self
            .api_builder(cache.clone(), endpoint)
            .build()
            .map_err(|error| context("build client", &error))?;
        let mut request_error = |operation: &str, error: ApiError| {
            if timeout.is_some()
                && matches!(&error, ApiError::RequestError(err) if transport_failure(err))
            {
                *transport = Some(error.to_string());
            }
            context(operation, &error)
        };
        // Resolve once; all file lookups use the returned immutable commit.
        let info = api
            .repo(repo.clone())
            .info_request()
            .config()
            .timeout_global(timeout)
            .build()
            .call()
            .and_then(|mut response| response.body_mut().read_json::<hf_hub::api::RepoInfo>())
            .map_err(|error| {
                request_error("resolve revision", ApiError::RequestError(Box::new(error)))
            })?;
        let pinned_revision = is_commit_hash(&self.revision);
        if !is_commit_hash(&info.sha)
            || (pinned_revision && !self.revision.eq_ignore_ascii_case(&info.sha))
        {
            return Err(context(
                "resolve revision",
                &"invalid commit returned by the Hub",
            ));
        }
        let snapshot = cache.repo(repo.clone()).pointer_path(&info.sha);
        let pinned = api.repo(Repo::with_revision(
            self.repo_id.clone(),
            RepoType::Model,
            info.sha.clone(),
        ));
        let mut get = |name: &str| {
            let local = snapshot.join(name);
            if nonempty_file(&local) {
                return Ok(local);
            }
            let downloaded = pinned
                .download(name)
                .map_err(|error| request_error(name, error))?;
            if downloaded != local {
                return Err(context(name, &"invalid commit returned by the Hub"));
            }
            require_file(downloaded, name)
        };
        let path = get(file)?;
        if file == CONFIG {
            let names: BTreeSet<_> = info.siblings.iter().map(|s| s.rfilename.as_str()).collect();
            get(TOKENIZER)?;
            for name in OPTIONAL_FILES {
                if names.contains(name) {
                    get(name)?;
                }
            }
            let index = names
                .contains(SAFETENSORS_INDEX)
                .then(|| get(SAFETENSORS_INDEX))
                .transpose()?;
            for name in snapshot_weights(index.as_deref())? {
                if !names.contains(name.as_str()) {
                    return Err(missing_file(&name));
                }
                get(&name)?;
            }
        }
        if !pinned_revision {
            cache
                .repo(repo.clone())
                .create_ref(&info.sha)
                .map_err(|error| HuggingFaceError::Io {
                    message: format!("{target}: update cache ref: {error}"),
                })?;
        }
        Ok(if file == CONFIG { snapshot } else { path })
    }

    fn api_builder(&self, cache: Cache, endpoint: Option<&str>) -> ApiBuilder {
        let mut builder = ApiBuilder::from_cache(cache).with_progress(self.progress);
        if let Some(endpoint) = endpoint {
            builder = builder.with_endpoint(endpoint.trim_end_matches('/').to_owned());
        }
        if let Some(token) = self.token.clone().or_else(|| {
            std::env::var(HF_TOKEN)
                .ok()
                .filter(|s| !s.trim().is_empty())
        }) {
            builder = builder.with_token(Some(token));
        }
        builder
    }
}

fn endpoint() -> Option<String> {
    std::env::var("HF_ENDPOINT").ok().filter(|s| !s.is_empty())
}

fn is_commit_hash(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

fn cached_model(cache: &Cache, repo: &Repo, file: &str) -> Result<PathBuf, HuggingFaceError> {
    let revision = repo.revision();
    let missing = || cache_miss(format!("{}@{revision}: {file}", repo.url()));
    let recorded;
    let commit = if is_commit_hash(revision) {
        revision
    } else {
        let reference = cache
            .path()
            .join(repo.folder_name())
            .join("refs")
            .join(revision);
        recorded = std::fs::read_to_string(reference).map_err(|_| missing())?;
        recorded.trim()
    };
    if !is_commit_hash(commit) {
        return Err(missing());
    }
    let snapshot = cache.repo(repo.clone()).pointer_path(commit);
    let path = snapshot.join(file);
    if !nonempty_file(&path) {
        return Err(missing());
    }
    if file != CONFIG {
        return Ok(path);
    }
    require_file(snapshot.join(TOKENIZER), TOKENIZER)?;
    let index = snapshot.join(SAFETENSORS_INDEX);
    let indexed = index.try_exists().map_err(|error| HuggingFaceError::Io {
        message: format!("{}: {error}", index.display()),
    })?;
    for name in snapshot_weights(indexed.then_some(index.as_path()))? {
        require_file(snapshot.join(&name), &name)?;
    }
    Ok(snapshot)
}

fn require_file(path: PathBuf, name: &str) -> Result<PathBuf, HuggingFaceError> {
    if nonempty_file(&path) {
        Ok(path)
    } else {
        Err(missing_file(name))
    }
}

fn nonempty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

fn transport_failure(error: &ureq::Error) -> bool {
    match error {
        ureq::Error::Timeout(_) | ureq::Error::HostNotFound | ureq::Error::ConnectionFailed => true,
        ureq::Error::Io(error) => {
            matches!(
                error.kind(),
                ErrorKind::ConnectionRefused
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::NotConnected
                    | ErrorKind::TimedOut
                    | ErrorKind::NetworkUnreachable
                    | ErrorKind::HostUnreachable
                    | ErrorKind::NetworkDown
                    | ErrorKind::BrokenPipe
                    | ErrorKind::UnexpectedEof
            ) || error
                .to_string()
                .starts_with("failed to lookup address information:")
                || (cfg!(windows) && matches!(error.raw_os_error(), Some(11001..=11004)))
        }
        _ => false,
    }
}

fn missing_file(name: &str) -> HuggingFaceError {
    incomplete(format!("missing {name}"))
}

fn snapshot_weights(index: Option<&Path>) -> Result<Vec<String>, HuggingFaceError> {
    let Some(path) = index else {
        return Ok(vec![SAFETENSORS.to_owned()]);
    };
    if !nonempty_file(path) {
        return Err(missing_file(SAFETENSORS_INDEX));
    }
    let bytes = std::fs::read(path).map_err(|error| HuggingFaceError::Io {
        message: format!("{}: {error}", path.display()),
    })?;
    indexed_shards(&bytes)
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
        let name = name
            .as_str()
            .ok_or_else(|| incomplete(format!("non-string shard name in {SAFETENSORS_INDEX}")))?;
        validate_path(name)?;
        if !name.ends_with(".safetensors") || name.contains('/') {
            return Err(invalid("expected a root safetensors shard filename"));
        }
        files.insert(name);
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

    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Instant;

    const COMMIT: &str = "0123456789012345678901234567890123456789";

    fn fixture(cache: &Path) -> PathBuf {
        let repo = cache.join("models--owner--model");
        let snapshot = repo.join("snapshots").join(COMMIT);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
        for file in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "test.gguf",
        ] {
            std::fs::write(snapshot.join(file), b"fixture").unwrap();
        }
        snapshot
    }

    fn endpoint(listener: &TcpListener) -> String {
        format!("http://{}", listener.local_addr().unwrap())
    }

    #[test]
    fn complete_requested_revision_is_used_on_connection_failure() {
        if let Some(cache) = test_cache() {
            let snapshot = fixture(&cache);
            for (file, revision) in [(None, "main"), (Some("test.gguf"), COMMIT)] {
                let m = test_model(&cache, revision, file);
                assert!(matches!(m.resolve(), Err(HuggingFaceError::Hub { .. })));
                let (path, note) = m.resolve_with_cache_fallback().unwrap();
                assert!(note.unwrap().contains("Connection refused"));
                assert_eq!(
                    path,
                    file.map_or_else(|| snapshot.clone(), |name| snapshot.join(name))
                );
            }
            std::fs::write(snapshot.join(SAFETENSORS), b"").unwrap();
            for revision in ["main", "another-branch"] {
                let m = test_model(&cache, revision, None);
                let plain = m.resolve().unwrap_err().to_string();
                assert_eq!(
                    plain,
                    m.resolve_with_cache_fallback().unwrap_err().to_string()
                );
                assert!(
                    plain.contains("resolve revision: request error:")
                        && plain.contains("Connection refused"),
                    "{plain}"
                );
            }
            return;
        }
        let cache = CacheRoot::new();
        let unused = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = endpoint(&unused);
        drop(unused);
        run_public_test(
            "complete_requested_revision_is_used_on_connection_failure",
            &cache.0,
            &address,
        );
    }

    #[test]
    fn offline_recipes_use_pinned_or_unpinned_cache_without_connecting() {
        if let Some(cache) = test_cache() {
            let snapshot = fixture(&cache);
            for revision in ["main", COMMIT] {
                for file in [None, Some("test.gguf")] {
                    let expected =
                        file.map_or_else(|| snapshot.clone(), |name| snapshot.join(name));
                    let m = test_model(&cache, revision, file).offline(true);
                    assert_eq!(m.resolve().unwrap(), expected);
                    assert_eq!(m.resolve_with_cache_fallback().unwrap(), (expected, None));
                }
            }
            std::fs::write(snapshot.join("empty.gguf"), b"").unwrap();
            std::fs::create_dir(snapshot.join("directory.gguf")).unwrap();
            for file in ["missing.gguf", "empty.gguf", "directory.gguf"] {
                let m = test_model(&cache, COMMIT, Some(file)).offline(true);
                assert!(matches!(
                    m.resolve(),
                    Err(HuggingFaceError::CacheMiss { .. })
                ));
                assert!(matches!(
                    m.resolve_with_cache_fallback(),
                    Err(HuggingFaceError::CacheMiss { .. })
                ));
            }
            return;
        }
        let cache = CacheRoot::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        run_public_test(
            "offline_recipes_use_pinned_or_unpinned_cache_without_connecting",
            &cache.0,
            &endpoint(&listener),
        );
        assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    }

    #[test]
    fn dns_failure_is_a_transport_error() {
        // ureq's std::net DNS resolver maps lookup failures to I/O errors.
        for error in [
            ureq::Error::HostNotFound,
            ureq::Error::Io(std::io::Error::other(
                "failed to lookup address information: temporary failure",
            )),
        ] {
            assert!(transport_failure(&error));
        }
    }

    #[test]
    fn hub_revision_responses_are_shared_by_both_entry_points() {
        const OTHER: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const CASES: [&str; 8] = [
            "main",
            COMMIT,
            "401",
            "403",
            "404",
            "503",
            "bad-wire-sha",
            OTHER,
        ];
        if let Some(cache) = test_cache() {
            let snapshot = fixture(&cache);
            let refs = cache.join("models--owner--model/refs");
            for revision in &CASES[2..7] {
                std::fs::write(refs.join(revision), COMMIT).unwrap();
            }
            let other = snapshot.with_file_name(OTHER);
            std::fs::create_dir(&other).unwrap();
            std::fs::copy(snapshot.join("test.gguf"), other.join("test.gguf")).unwrap();
            for revision in CASES {
                let m = test_model(
                    &cache,
                    revision,
                    (revision != "main").then_some("test.gguf"),
                );
                if revision == "main" || revision == COMMIT {
                    let path = if revision == "main" {
                        snapshot.clone()
                    } else {
                        snapshot.join("test.gguf")
                    };
                    assert_eq!(m.resolve().unwrap(), path);
                    assert_eq!(m.resolve_with_cache_fallback().unwrap(), (path, None));
                } else {
                    let expected = if revision.parse::<u16>().is_ok() {
                        revision
                    } else {
                        "invalid commit"
                    };
                    let plain = m.resolve().unwrap_err().to_string();
                    assert_eq!(
                        plain,
                        m.resolve_with_cache_fallback().unwrap_err().to_string()
                    );
                    assert!(plain.contains(expected), "{plain}");
                }
            }
            assert!(!refs.join(COMMIT).exists());
            assert!(!refs.join(OTHER).exists());
            return;
        }
        let cache = CacheRoot::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = endpoint(&listener);
        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let stop = Instant::now() + Duration::from_secs(8);
            for revision in CASES.into_iter().flat_map(|revision| [revision; 2]) {
                let (mut client, request) = fake_request(&listener, stop);
                assert!(
                    request
                        .starts_with(&format!("GET /api/models/owner/model/revision/{revision} ")),
                    "{request}"
                );
                let status = revision.parse::<u16>().unwrap_or(200);
                let sha = if revision == "bad-wire-sha" {
                    "not-a-commit"
                } else {
                    COMMIT
                };
                let body =
                    format!(r#"{{"sha":"{sha}","siblings":[{{"rfilename":"{SAFETENSORS}"}}]}}"#);
                write!(client, "HTTP/1.1 {status} Response\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        run_public_test(
            "hub_revision_responses_are_shared_by_both_entry_points",
            &cache.0,
            &address,
        );
        server.join().unwrap();
    }

    const TEST_CACHE: &str = "VLLM_CPP_TEST_HUB_CACHE";

    fn test_cache() -> Option<PathBuf> {
        std::env::var_os(TEST_CACHE).map(PathBuf::from)
    }

    fn test_model(cache: &Path, revision: &str, file: Option<&str>) -> HuggingFaceModel {
        let model = match file {
            Some(file) => HuggingFaceModel::gguf("owner/model", file),
            None => HuggingFaceModel::safetensors("owner/model"),
        };
        model.cache_dir(cache).revision(revision)
    }

    fn run_public_test(test: &str, cache: &Path, endpoint: &str) {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("hf::tests::{test}")])
            .env(TEST_CACHE, cache)
            .env("HF_ENDPOINT", endpoint)
            .env(HF_TOKEN, "hf-test-token")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }

    fn fake_request(listener: &TcpListener, stop: Instant) -> (std::net::TcpStream, String) {
        let client = loop {
            match listener.accept() {
                Ok((client, _)) => break client,
                Err(error) if error.kind() == ErrorKind::WouldBlock && Instant::now() < stop => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("fake Hub accept: {error}"),
            }
        };
        client.set_nonblocking(false).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut reader = BufReader::new(&client);
        let mut request = String::new();
        while reader.read_line(&mut request).unwrap() > 0 && !request.ends_with("\r\n\r\n") {}
        (client, request)
    }

    #[test]
    fn slow_revision_check_can_download_into_an_empty_cache() {
        const CACHE: &str = "VLLM_CPP_TEST_HUB_CACHE";
        if let Some(cache) = std::env::var_os(CACHE) {
            let (path, fallback) = HuggingFaceModel::gguf("owner/model", "test.gguf")
                .cache_dir(PathBuf::from(cache))
                .resolve_with_cache_fallback()
                .unwrap();
            assert_eq!(std::fs::read(path).unwrap(), b"gguf");
            assert!(fallback.is_none());
            return;
        }
        let cache = CacheRoot::new();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = endpoint(&listener);
        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let stop = Instant::now() + Duration::from_secs(8);
            for i in 0..3 {
                let mut client = loop {
                    match listener.accept() {
                        Ok((client, _)) => break client,
                        Err(error) if error.kind() == ErrorKind::WouldBlock => {
                            if Instant::now() >= stop {
                                return;
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => panic!("fake Hub accept: {error}"),
                    }
                };
                client.set_nonblocking(false).unwrap();
                client
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut reader = BufReader::new(&client);
                let mut request = String::new();
                while reader.read_line(&mut request).unwrap() > 0 && !request.ends_with("\r\n\r\n")
                {
                }
                if i == 0 {
                    assert!(request.starts_with("GET /api/models/owner/model"));
                    assert!(request.lines().any(
                        |line| line.eq_ignore_ascii_case("authorization: Bearer hf-test-token")
                    ));
                    thread::sleep(Duration::from_secs(3));
                    let body =
                        format!(r#"{{"sha":"{COMMIT}","siblings":[{{"rfilename":"test.gguf"}}]}}"#);
                    let _ = write!(
                        client,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                } else {
                    assert!(request
                        .starts_with(&format!("GET /owner/model/resolve/{COMMIT}/test.gguf ")));
                    let (end, body) = if i == 1 { (0, "g") } else { (3, "gguf") };
                    write!(client, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{end}/4\r\nETag: test-blob\r\nX-Repo-Commit: {COMMIT}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
                }
            }
        });
        let started = Instant::now();
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hf::tests::slow_revision_check_can_download_into_an_empty_cache",
            ])
            .env(CACHE, &cache.0)
            .env("HF_ENDPOINT", &endpoint)
            .env(HF_TOKEN, "hf-test-token")
            .output()
            .unwrap();
        let elapsed = started.elapsed();
        println!("empty cache: {elapsed:.3?}");
        server.join().unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(elapsed >= Duration::from_secs(3), "{elapsed:?}");
    }

    #[test]
    fn stalled_revision_check_uses_cache_within_the_timeout() {
        let cache = CacheRoot::new();
        let snapshot = fixture(&cache.0);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = endpoint(&listener);
        let (done, stop) = std::sync::mpsc::channel();
        let server = thread::spawn(move || {
            let (_client, _) = listener.accept().unwrap();
            let _ = stop.recv_timeout(Duration::from_secs(3));
        });
        let started = Instant::now();
        let result = resolve_at(
            "owner/model",
            "main",
            None,
            Some(&cache.0),
            false,
            Some(&endpoint),
        );
        let elapsed = started.elapsed();
        let _ = done.send(());
        server.join().unwrap();
        println!("complete cache: {elapsed:.3?}");
        let (path, note) = result.unwrap();
        assert_eq!(path, snapshot);
        assert!(note.unwrap().contains("timeout"));
        assert!(
            (CACHED_REVISION_TIMEOUT..Duration::from_secs(3)).contains(&elapsed),
            "{elapsed:?}"
        );
    }

    fn resolve_at(
        repo: &str,
        revision: &str,
        file: Option<&str>,
        cache: Option<&Path>,
        offline: bool,
        endpoint: Option<&str>,
    ) -> Result<(PathBuf, Option<String>), HuggingFaceError> {
        let mut model = match file {
            Some(file) => HuggingFaceModel::gguf(repo, file),
            None => HuggingFaceModel::safetensors(repo),
        }
        .revision(revision)
        .offline(offline);
        if let Some(cache) = cache {
            model = model.cache_dir(cache);
        }
        model.resolve_at(true, endpoint)
    }

    struct CacheRoot(PathBuf);
    impl Drop for CacheRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    impl CacheRoot {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let root =
                std::env::temp_dir().join(format!("vllm-hf-{}-{nonce}-{seq}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            Self(root)
        }
    }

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
        let cache = CacheRoot::new();
        let model = HuggingFaceModel::safetensors("owner/model")
            .cache_dir(cache.0.clone())
            .offline(true);
        let dir = cache.0.join("models--owner--model/snapshots").join(COMMIT);
        std::fs::create_dir_all(&dir).unwrap();
        Cache::new(cache.0.clone())
            .model("owner/model".into())
            .create_ref(COMMIT)
            .unwrap();
        for file in [CONFIG, TOKENIZER, SAFETENSORS] {
            std::fs::write(dir.join(file), b"fixture").unwrap();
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
            std::fs::write(dir.join(shard), b"fixture").unwrap();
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
