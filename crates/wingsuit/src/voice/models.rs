//! Pinned local voice model manifest, XDG discovery, streaming SHA-256 fetch, and verification.
//!
//! Only downloads pinned public Silero VAD v5 and Parakeet TDT 0.6B v3 INT8 ONNX artifacts on
//! explicit user request (`wingsuit models fetch`), using symlink-safe ancestor/target checks,
//! `O_NOFOLLOW` reads, bounded streaming, and atomic `create_new` + `rename` placement.

use std::env;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io::{ErrorKind, Read as _, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rustix::fs::{Mode, OFlags};
use sha2::{Digest as _, Sha256};
use wingsuit_core::PortError;

use crate::inference::gemini::ensure_rustls_provider;
use crate::voice::asr::WINGSUIT_MODEL_DIR_ENV;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const HASH_READ_CHUNK_BYTES: usize = 64 * 1024;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Candidate filenames for the Parakeet TDT encoder ONNX artifact.
pub const ENCODER_CANDIDATES: &[&str] = &[
    "encoder-model.onnx",
    "encoder-model.int8.onnx",
    "encoder.onnx",
];

/// Candidate filenames for the Parakeet TDT decoder/joint ONNX artifact.
pub const DECODER_JOINT_CANDIDATES: &[&str] = &[
    "decoder_joint-model.onnx",
    "decoder_joint-model.int8.onnx",
    "decoder_joint.onnx",
];

/// Candidate filenames for the Parakeet TDT vocabulary artifact.
pub const VOCAB_CANDIDATES: &[&str] = &["vocab.txt", "tokens.txt"];

/// Candidate filenames for the optional Silero VAD v5 ONNX artifact.
pub const SILERO_VAD_CANDIDATES: &[&str] = &["silero_vad.onnx", "silero_vad_v5.onnx"];

/// Pinned downloadable voice model artifact with expected SHA-256 digest and size cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelArtifact {
    /// Target filename written inside the model directory.
    pub filename: &'static str,
    /// Pinned HTTPS download URL for this artifact.
    pub url: &'static str,
    /// Expected lowercase hexadecimal SHA-256 digest.
    pub sha256: &'static str,
    /// Maximum allowed artifact size in bytes during download and hashing.
    pub max_bytes: u64,
}

/// Pinned manifest of default local voice models (Silero VAD v5.1.2 + Parakeet TDT 0.6B v3 INT8).
pub const DEFAULT_VOICE_MODELS: [ModelArtifact; 4] = [
    ModelArtifact {
        filename: "silero_vad.onnx",
        url: "https://raw.githubusercontent.com/snakers4/silero-vad/6478567951ae5c9979ad7b234185b5515f4be7a1/src/silero_vad/data/silero_vad.onnx",
        sha256: "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
        max_bytes: 16 * 1024 * 1024,
    },
    ModelArtifact {
        filename: "encoder-model.onnx",
        url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce/encoder-model.int8.onnx",
        sha256: "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
        max_bytes: 768 * 1024 * 1024,
    },
    ModelArtifact {
        filename: "decoder_joint-model.onnx",
        url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce/decoder_joint-model.int8.onnx",
        sha256: "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
        max_bytes: 64 * 1024 * 1024,
    },
    ModelArtifact {
        filename: "vocab.txt",
        url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce/vocab.txt",
        sha256: "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
        max_bytes: 4 * 1024 * 1024,
    },
];

/// Non-empty model artifact files discovered inside a model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceModelInventory {
    /// Path to the Parakeet TDT encoder ONNX file, or `None` when missing or empty.
    pub encoder: Option<PathBuf>,
    /// Path to the Parakeet TDT decoder/joint ONNX file, or `None` when missing or empty.
    pub decoder_joint: Option<PathBuf>,
    /// Path to the Parakeet TDT vocabulary file, or `None` when missing or empty.
    pub vocab: Option<PathBuf>,
    /// Path to the optional Silero VAD ONNX file, or `None` when missing or empty.
    pub silero_vad: Option<PathBuf>,
}

impl VoiceModelInventory {
    /// Discovers non-empty Parakeet TDT + Silero VAD files inside `dir` using shared candidate names.
    #[must_use]
    pub fn from_dir(dir: &Path) -> Self {
        Self {
            encoder: find_model_artifact(dir, ENCODER_CANDIDATES),
            decoder_joint: find_model_artifact(dir, DECODER_JOINT_CANDIDATES),
            vocab: find_model_artifact(dir, VOCAB_CANDIDATES),
            silero_vad: find_model_artifact(dir, SILERO_VAD_CANDIDATES),
        }
    }
}

/// Returns the first existing, non-empty regular file in `dir` matching `candidates`.
#[must_use]
pub fn find_model_artifact(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(|name| dir.join(name))
        .find(|candidate| is_non_empty_file(candidate))
}

fn is_non_empty_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

/// Resolves the local voice model directory from explicit CLI input or environment variables.
///
/// Precedence:
/// 1. `explicit` (`Some(path)` when non-empty)
/// 2. non-empty `$WINGSUIT_MODEL_DIR`
/// 3. `$XDG_DATA_HOME/wingsuit/models`
/// 4. `$HOME/.local/share/wingsuit/models`
#[must_use]
pub fn resolve_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    let wingsuit_dir = env::var_os(WINGSUIT_MODEL_DIR_ENV);
    let xdg_data_home = env::var_os("XDG_DATA_HOME");
    let home = env::var_os("HOME");
    resolve_model_dir_from(
        explicit,
        wingsuit_dir.as_deref(),
        xdg_data_home.as_deref(),
        home.as_deref(),
    )
}

/// Pure helper resolving the voice model directory from injected environment values.
#[must_use]
pub fn resolve_model_dir_from(
    explicit: Option<&Path>,
    wingsuit_model_dir: Option<&OsStr>,
    xdg_data_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(dir) = explicit.filter(|path| !path.as_os_str().is_empty()) {
        return Some(dir.to_path_buf());
    }
    if let Some(dir) = non_empty_os_str(wingsuit_model_dir) {
        return Some(PathBuf::from(dir));
    }
    let base = non_empty_os_str(xdg_data_home)
        .map(PathBuf::from)
        .or_else(|| {
            non_empty_os_str(home).map(|value| PathBuf::from(value).join(".local").join("share"))
        })?;
    Some(base.join("wingsuit").join("models"))
}

fn non_empty_os_str(value: Option<&OsStr>) -> Option<&OsStr> {
    value.filter(|entry| !entry.is_empty())
}

/// Per-artifact result from [`fetch_manifest_to_dir`] or [`fetch_default_models`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchArtifactOutcome {
    /// Artifact filename inside the target directory.
    pub filename: &'static str,
    /// Final filesystem path of the verified artifact.
    pub path: PathBuf,
    /// Verified artifact size on disk in bytes.
    pub bytes: u64,
    /// `true` when fetched over HTTP, or `false` when a matching local file was reused.
    pub downloaded: bool,
}

/// Aggregate result from fetching a voice model manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchReport {
    /// Target model directory where artifacts were verified or installed.
    pub dir: PathBuf,
    /// Per-artifact fetch results in manifest order.
    pub artifacts: Vec<FetchArtifactOutcome>,
}

/// Local inspection record for one manifest artifact from [`model_status`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFileStatus {
    /// Expected artifact filename inside the inspected directory.
    pub filename: &'static str,
    /// Resolved filesystem path inspected for this artifact.
    pub path: PathBuf,
    /// `true` when a regular non-symlink file exists at `path`.
    pub present: bool,
    /// File size on disk in bytes, or `None` when `present` is `false`.
    pub bytes: Option<u64>,
    /// Checksum match when verified (`Some(true)`/`Some(false)`), or `None` when absent or unverified.
    pub sha256_matches: Option<bool>,
}

/// Aggregate local status report for a voice model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatusReport {
    /// Inspected model directory path.
    pub dir: PathBuf,
    /// Per-artifact status records in manifest order.
    pub files: Vec<ModelFileStatus>,
}

/// Downloads all pinned [`DEFAULT_VOICE_MODELS`] into the resolved directory (or `dir` if given).
///
/// Existing files matching the expected SHA-256 digest are skipped unless `force` is `true`.
///
/// # Errors
///
/// Returns [`PortError`] if no target directory can be resolved, a symlink is detected in the
/// path hierarchy, the HTTP download fails or exceeds `max_bytes`, or SHA-256 verification fails.
pub async fn fetch_default_models(
    dir: Option<&Path>,
    force: bool,
) -> Result<FetchReport, PortError> {
    let target_dir = require_resolved_model_dir(dir)?;
    fetch_manifest_to_dir(&DEFAULT_VOICE_MODELS, &target_dir, force).await
}

/// Downloads `manifest` artifacts into `dir` with streaming SHA-256 verification and atomic rename.
///
/// # Errors
///
/// Returns [`PortError`] on symlink ancestors/targets, HTTP errors, size cap violations,
/// SHA-256 mismatches, or filesystem failures.
pub async fn fetch_manifest_to_dir(
    manifest: &[ModelArtifact],
    dir: &Path,
    force: bool,
) -> Result<FetchReport, PortError> {
    ensure_safe_model_dir(dir)?;
    let client = build_download_client()?;
    let mut outcomes = Vec::with_capacity(manifest.len());

    for artifact in manifest {
        let outcome = fetch_single_artifact(&client, artifact, dir, force).await?;
        outcomes.push(outcome);
    }

    Ok(FetchReport {
        dir: dir.to_path_buf(),
        artifacts: outcomes,
    })
}

/// Inspects local voice model presence and optional SHA-256 integrity without network access.
///
/// Without `verify`, missing files are reported as `present: false` and this returns `Ok`.
/// With `verify`, any missing file or SHA-256 mismatch returns `Err(PortError)`.
///
/// # Errors
///
/// Returns [`PortError`] if the model directory cannot be resolved, if any path component or
/// target is a symlink, or (when `verify` is `true`) if any file is missing or corrupt.
pub fn model_status(dir: Option<&Path>, verify: bool) -> Result<ModelStatusReport, PortError> {
    let target_dir = require_resolved_model_dir(dir)?;
    model_status_in_dir(&DEFAULT_VOICE_MODELS, &target_dir, verify)
}

/// Inspects `manifest` inside an explicit `dir` without creating directories or touching the network.
///
/// # Errors
///
/// Returns [`PortError`] on symlink path components/targets or verification failure (`verify == true`).
pub fn model_status_in_dir(
    manifest: &[ModelArtifact],
    dir: &Path,
    verify: bool,
) -> Result<ModelStatusReport, PortError> {
    validate_existing_ancestors(dir)?;
    let dir_exists = inspect_existing_dir(dir)?;
    let mut files = Vec::with_capacity(manifest.len());

    for artifact in manifest {
        let status = inspect_artifact_status(artifact, dir, dir_exists, verify)?;
        files.push(status);
    }

    if verify {
        verify_status_report(&files)?;
    }

    Ok(ModelStatusReport {
        dir: dir.to_path_buf(),
        files,
    })
}

fn require_resolved_model_dir(explicit: Option<&Path>) -> Result<PathBuf, PortError> {
    resolve_model_dir(explicit).ok_or_else(|| {
        PortError::new(
            "voice_models",
            "unable to resolve model directory; pass `--dir` or set `WINGSUIT_MODEL_DIR` / `XDG_DATA_HOME` / `HOME`",
        )
    })
}

fn build_download_client() -> Result<reqwest::Client, PortError> {
    ensure_rustls_provider();
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()
        .map_err(|err| PortError::new("voice_models", format!("build HTTP client: {err}")))
}

async fn fetch_single_artifact(
    client: &reqwest::Client,
    artifact: &ModelArtifact,
    dir: &Path,
    force: bool,
) -> Result<FetchArtifactOutcome, PortError> {
    let final_path = dir.join(artifact.filename);
    let exists = ensure_target_not_symlink(&final_path)?;

    if exists
        && !force
        && let Some(bytes) = matching_existing_bytes(&final_path, artifact)
    {
        return Ok(FetchArtifactOutcome {
            filename: artifact.filename,
            path: final_path,
            bytes,
            downloaded: false,
        });
    }

    let tmp_path = temp_artifact_path(dir, artifact.filename);
    let bytes = download_and_verify_to_temp(client, artifact, &tmp_path).await?;
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(PortError::new(
            "voice_models",
            format!("install model {}: {err}", final_path.display()),
        ));
    }

    Ok(FetchArtifactOutcome {
        filename: artifact.filename,
        path: final_path,
        bytes,
        downloaded: true,
    })
}

fn matching_existing_bytes(path: &Path, artifact: &ModelArtifact) -> Option<u64> {
    let (digest, bytes) = sha256_file_nofollow(path, Some(artifact.max_bytes)).ok()?;
    (digest == artifact.sha256).then_some(bytes)
}

async fn download_and_verify_to_temp(
    client: &reqwest::Client,
    artifact: &ModelArtifact,
    tmp_path: &Path,
) -> Result<u64, PortError> {
    let result = stream_artifact_to_temp(client, artifact, tmp_path).await;
    if result.is_err() {
        let _ = fs::remove_file(tmp_path);
    }
    result
}

async fn stream_artifact_to_temp(
    client: &reqwest::Client,
    artifact: &ModelArtifact,
    tmp_path: &Path,
) -> Result<u64, PortError> {
    let mut response = send_artifact_request(client, artifact).await?;
    let mut file = create_temp_model_file(tmp_path)?;
    let mut hasher = Sha256::new();
    let mut total_bytes = 0_u64;

    while let Some(chunk) = response.chunk().await.map_err(|err| {
        PortError::new(
            "voice_models",
            format!("stream {} failed: {err}", artifact.filename),
        )
    })? {
        total_bytes = checked_add_artifact_bytes(total_bytes, chunk.len(), artifact)?;
        hasher.update(&chunk);
        file.write_all(&chunk).map_err(|err| {
            PortError::new(
                "voice_models",
                format!("write temp file {}: {err}", tmp_path.display()),
            )
        })?;
    }

    finalize_temp_file(&mut file, tmp_path)?;
    verify_digest_hex(&hasher.finalize(), artifact)?;
    Ok(total_bytes)
}

async fn send_artifact_request(
    client: &reqwest::Client,
    artifact: &ModelArtifact,
) -> Result<reqwest::Response, PortError> {
    let response =
        client.get(artifact.url).send().await.map_err(|err| {
            PortError::new("voice_models", format!("GET {}: {err}", artifact.url))
        })?;

    let status = response.status();
    if !status.is_success() {
        return Err(PortError::new(
            "voice_models",
            format!("GET {} returned HTTP {status}", artifact.url),
        ));
    }

    if let Some(len) = response.content_length()
        && len > artifact.max_bytes
    {
        return Err(PortError::new(
            "voice_models",
            format!(
                "{} content-length {len} exceeds cap {} bytes",
                artifact.filename, artifact.max_bytes
            ),
        ));
    }

    Ok(response)
}

fn checked_add_artifact_bytes(
    current: u64,
    chunk_len: usize,
    artifact: &ModelArtifact,
) -> Result<u64, PortError> {
    let chunk_u64 = u64::try_from(chunk_len).unwrap_or(u64::MAX);
    let next = current.saturating_add(chunk_u64);
    if next > artifact.max_bytes {
        return Err(PortError::new(
            "voice_models",
            format!(
                "{} exceeded size cap of {} bytes",
                artifact.filename, artifact.max_bytes
            ),
        ));
    }
    Ok(next)
}

fn finalize_temp_file(file: &mut fs::File, tmp_path: &Path) -> Result<(), PortError> {
    file.flush().map_err(|err| {
        PortError::new(
            "voice_models",
            format!("flush temp file {}: {err}", tmp_path.display()),
        )
    })?;
    file.sync_all().map_err(|err| {
        PortError::new(
            "voice_models",
            format!("sync temp file {}: {err}", tmp_path.display()),
        )
    })
}

fn verify_digest_hex(digest: &[u8], artifact: &ModelArtifact) -> Result<(), PortError> {
    let actual = encode_hex_lower(digest);
    if actual != artifact.sha256 {
        return Err(PortError::new(
            "voice_models",
            format!(
                "SHA-256 mismatch for {}: expected {}, got {actual}",
                artifact.filename, artifact.sha256
            ),
        ));
    }
    Ok(())
}

fn temp_artifact_path(dir: &Path, filename: &str) -> PathBuf {
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".{filename}.tmp.{}.{seq}", std::process::id()))
}

#[expect(
    clippy::disallowed_methods,
    reason = "persists pinned public voice model artifacts atomically into XDG_DATA_HOME/wingsuit/models; zero user media"
)]
fn create_temp_model_file(tmp_path: &Path) -> Result<fs::File, PortError> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .open(tmp_path)
        .map_err(|err| {
            PortError::new(
                "voice_models",
                format!("create temp file {}: {err}", tmp_path.display()),
            )
        })
}

fn ensure_safe_model_dir(dir: &Path) -> Result<(), PortError> {
    validate_existing_ancestors(dir)?;
    fs::create_dir_all(dir).map_err(|err| {
        PortError::new(
            "voice_models",
            format!("create model directory {}: {err}", dir.display()),
        )
    })?;
    let meta = fs::symlink_metadata(dir).map_err(|err| {
        PortError::new(
            "voice_models",
            format!("verify model directory {}: {err}", dir.display()),
        )
    })?;
    validate_dir_metadata(&meta, dir)
}

fn validate_existing_ancestors(dir: &Path) -> Result<(), PortError> {
    for ancestor in dir.ancestors() {
        if ancestor.as_os_str().is_empty() {
            continue;
        }
        match fs::symlink_metadata(ancestor) {
            Ok(meta) => validate_dir_metadata(&meta, ancestor)?,
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => {
                return Err(PortError::new(
                    "voice_models",
                    format!("inspect model ancestor {}: {err}", ancestor.display()),
                ));
            }
        }
    }
    Ok(())
}

fn inspect_existing_dir(dir: &Path) -> Result<bool, PortError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            validate_dir_metadata(&meta, dir)?;
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(PortError::new(
            "voice_models",
            format!("inspect model directory {}: {err}", dir.display()),
        )),
    }
}

fn validate_dir_metadata(meta: &fs::Metadata, path: &Path) -> Result<(), PortError> {
    if meta.file_type().is_symlink() {
        return Err(PortError::new(
            "voice_models",
            format!(
                "model directory path must not be a symlink: {}",
                path.display()
            ),
        ));
    }
    if !meta.file_type().is_dir() {
        return Err(PortError::new(
            "voice_models",
            format!(
                "model directory path is not a directory: {}",
                path.display()
            ),
        ));
    }
    Ok(())
}

fn ensure_target_not_symlink(path: &Path) -> Result<bool, PortError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(PortError::new(
            "voice_models",
            format!("model file path must not be a symlink: {}", path.display()),
        )),
        Ok(meta) if !meta.file_type().is_file() => Err(PortError::new(
            "voice_models",
            format!("model file path is not a regular file: {}", path.display()),
        )),
        Ok(_) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(PortError::new(
            "voice_models",
            format!("inspect model file {}: {err}", path.display()),
        )),
    }
}

fn inspect_artifact_status(
    artifact: &ModelArtifact,
    dir: &Path,
    dir_exists: bool,
    verify: bool,
) -> Result<ModelFileStatus, PortError> {
    let path = dir.join(artifact.filename);
    if !dir_exists || !ensure_target_not_symlink(&path)? {
        return Ok(ModelFileStatus {
            filename: artifact.filename,
            path,
            present: false,
            bytes: None,
            sha256_matches: None,
        });
    }

    if verify {
        let (digest, bytes) = sha256_file_nofollow(&path, Some(artifact.max_bytes))?;
        return Ok(ModelFileStatus {
            filename: artifact.filename,
            path,
            present: true,
            bytes: Some(bytes),
            sha256_matches: Some(digest == artifact.sha256),
        });
    }

    let meta = fs::symlink_metadata(&path).map_err(|err| {
        PortError::new(
            "voice_models",
            format!("inspect model file {}: {err}", path.display()),
        )
    })?;
    Ok(ModelFileStatus {
        filename: artifact.filename,
        path,
        present: true,
        bytes: Some(meta.len()),
        sha256_matches: None,
    })
}

fn verify_status_report(files: &[ModelFileStatus]) -> Result<(), PortError> {
    let missing: Vec<&str> = files
        .iter()
        .filter(|entry| !entry.present)
        .map(|entry| entry.filename)
        .collect();
    if !missing.is_empty() {
        return Err(PortError::new(
            "voice_models",
            format!("missing voice model files: {}", missing.join(", ")),
        ));
    }

    let mismatched: Vec<&str> = files
        .iter()
        .filter(|entry| entry.sha256_matches == Some(false))
        .map(|entry| entry.filename)
        .collect();
    if !mismatched.is_empty() {
        return Err(PortError::new(
            "voice_models",
            format!(
                "SHA-256 mismatch for voice model files: {}",
                mismatched.join(", ")
            ),
        ));
    }
    Ok(())
}

fn sha256_file_nofollow(path: &Path, max_bytes: Option<u64>) -> Result<(String, u64), PortError> {
    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| {
        PortError::new(
            "voice_models",
            format!("open model file {} with O_NOFOLLOW: {err}", path.display()),
        )
    })?;
    let mut file = fs::File::from(fd);
    let meta = file.metadata().map_err(|err| {
        PortError::new(
            "voice_models",
            format!("stat model file {}: {err}", path.display()),
        )
    })?;
    if !meta.file_type().is_file() {
        return Err(PortError::new(
            "voice_models",
            format!("model path is not a regular file: {}", path.display()),
        ));
    }
    hash_reader_bounded(&mut file, path, max_bytes)
}

fn hash_reader_bounded(
    file: &mut fs::File,
    path: &Path,
    max_bytes: Option<u64>,
) -> Result<(String, u64), PortError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; HASH_READ_CHUNK_BYTES];
    let mut total_bytes = 0_u64;

    loop {
        let read_n = file.read(&mut buf).map_err(|err| {
            PortError::new(
                "voice_models",
                format!("read model file {}: {err}", path.display()),
            )
        })?;
        let Some(slice) = buf.get(..read_n).filter(|s| !s.is_empty()) else {
            break;
        };
        total_bytes = checked_add_read_bytes(total_bytes, slice.len(), path, max_bytes)?;
        hasher.update(slice);
    }

    Ok((encode_hex_lower(&hasher.finalize()), total_bytes))
}

fn checked_add_read_bytes(
    current: u64,
    read_n: usize,
    path: &Path,
    max_bytes: Option<u64>,
) -> Result<u64, PortError> {
    let next = current.saturating_add(u64::try_from(read_n).unwrap_or(u64::MAX));
    if let Some(cap) = max_bytes.filter(|&cap| next > cap) {
        return Err(PortError::new(
            "voice_models",
            format!("model file {} exceeds cap of {cap} bytes", path.display()),
        ));
    }
    Ok(next)
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::symlink;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::TcpListener;

    use super::*;

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "wingsuit-voice-models-{label}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test fixture writes synthetic model bytes into isolated temp dir"
    )]
    fn write_fixture_file(path: &Path, data: &[u8]) {
        fs::write(path, data).expect("write fixture file");
    }

    fn sha256_hex_static(data: &[u8]) -> &'static str {
        let digest = Sha256::digest(data);
        Box::leak(encode_hex_lower(&digest).into_boxed_str())
    }

    fn leak_str(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    async fn spawn_fixture_server(
        routes: HashMap<String, (u16, Vec<u8>)>,
    ) -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let routes = Arc::new(routes);

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let routes = Arc::clone(&routes);
                let hits_req = Arc::clone(&hits_bg);
                tokio::spawn(async move {
                    let mut buf = [0_u8; 2048];
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("/");
                    hits_req.fetch_add(1, Ordering::Relaxed);
                    let (status, body) = routes
                        .get(path)
                        .cloned()
                        .unwrap_or((404, b"not found".to_vec()));
                    let header = format!(
                        "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes()).await;
                    let _ = stream.write_all(&body).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        (format!("http://{addr}"), hits)
    }

    fn has_temp_files(dir: &Path) -> bool {
        fs::read_dir(dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
    }

    #[test]
    fn resolves_model_dir_precedence_and_ignores_empty_vars() {
        let explicit = resolve_model_dir_from(
            Some(Path::new("/explicit/models")),
            Some(OsStr::new("/env/models")),
            Some(OsStr::new("/xdg/data")),
            Some(OsStr::new("/home/alice")),
        );
        assert_eq!(explicit, Some(PathBuf::from("/explicit/models")));

        let env_dir = resolve_model_dir_from(
            None,
            Some(OsStr::new("/env/models")),
            Some(OsStr::new("/xdg/data")),
            Some(OsStr::new("/home/alice")),
        );
        assert_eq!(env_dir, Some(PathBuf::from("/env/models")));

        let xdg_dir = resolve_model_dir_from(
            Some(Path::new("")),
            Some(OsStr::new("")),
            Some(OsStr::new("/xdg/data")),
            Some(OsStr::new("/home/alice")),
        );
        assert_eq!(xdg_dir, Some(PathBuf::from("/xdg/data/wingsuit/models")));

        let home_dir = resolve_model_dir_from(
            None,
            None,
            Some(OsStr::new("")),
            Some(OsStr::new("/home/alice")),
        );
        assert_eq!(
            home_dir,
            Some(PathBuf::from("/home/alice/.local/share/wingsuit/models"))
        );

        assert_eq!(resolve_model_dir_from(None, None, None, None), None);
    }

    fn assert_default_manifest_filenames() {
        assert_eq!(DEFAULT_VOICE_MODELS.len(), 4);
        assert_eq!(DEFAULT_VOICE_MODELS[0].filename, "silero_vad.onnx");
        assert_eq!(DEFAULT_VOICE_MODELS[1].filename, "encoder-model.onnx");
        assert_eq!(DEFAULT_VOICE_MODELS[2].filename, "decoder_joint-model.onnx");
        assert_eq!(DEFAULT_VOICE_MODELS[3].filename, "vocab.txt");
    }

    fn assert_inventory_discovers_non_empty_candidates(dir: &Path) {
        write_fixture_file(&dir.join("encoder-model.int8.onnx"), b"enc");
        write_fixture_file(&dir.join("decoder_joint-model.int8.onnx"), b"dec");
        write_fixture_file(&dir.join("tokens.txt"), b"tok");
        write_fixture_file(&dir.join("silero_vad_v5.onnx"), b"");

        let inv = VoiceModelInventory::from_dir(dir);
        assert_eq!(inv.encoder, Some(dir.join("encoder-model.int8.onnx")));
        assert_eq!(
            inv.decoder_joint,
            Some(dir.join("decoder_joint-model.int8.onnx"))
        );
        assert_eq!(inv.vocab, Some(dir.join("tokens.txt")));
        // Empty 0-byte file must not count as present.
        assert_eq!(inv.silero_vad, None);
    }

    #[test]
    fn default_manifest_pins_exact_four_artifacts_and_shared_candidates() {
        assert_default_manifest_filenames();
        let dir = TestDir::new("candidates");
        assert_inventory_discovers_non_empty_candidates(&dir.path);
    }

    #[tokio::test]
    async fn fetch_downloads_verifies_skips_valid_and_forces_overwrite() {
        let payload_a = b"fake-silero-onnx-bytes".to_vec();
        let payload_b = b"fake-vocab-tokens".to_vec();
        let routes = HashMap::from([
            ("/silero.onnx".to_owned(), (200, payload_a.clone())),
            ("/vocab.txt".to_owned(), (200, payload_b.clone())),
        ]);
        let (base_url, hits) = spawn_fixture_server(routes).await;

        let manifest = [
            ModelArtifact {
                filename: "silero_vad.onnx",
                url: leak_str(format!("{base_url}/silero.onnx")),
                sha256: sha256_hex_static(&payload_a),
                max_bytes: 1024,
            },
            ModelArtifact {
                filename: "vocab.txt",
                url: leak_str(format!("{base_url}/vocab.txt")),
                sha256: sha256_hex_static(&payload_b),
                max_bytes: 1024,
            },
        ];

        let dir = TestDir::new("clean-fetch");
        let target_dir = dir.path.join("nested").join("models");

        let first = fetch_manifest_to_dir(&manifest, &target_dir, false)
            .await
            .expect("initial fetch");
        assert_eq!(hits.load(Ordering::Relaxed), 2);
        assert!(first.artifacts.iter().all(|a| a.downloaded));
        assert!(!has_temp_files(&target_dir));
        assert_eq!(
            fs::read(target_dir.join("silero_vad.onnx")).expect("read"),
            payload_a
        );

        // Second fetch without --force skips both files without touching HTTP server.
        let second = fetch_manifest_to_dir(&manifest, &target_dir, false)
            .await
            .expect("skip valid");
        assert_eq!(hits.load(Ordering::Relaxed), 2);
        assert!(second.artifacts.iter().all(|a| !a.downloaded));

        // --force re-downloads both files cleanly.
        let forced = fetch_manifest_to_dir(&manifest, &target_dir, true)
            .await
            .expect("force fetch");
        assert_eq!(hits.load(Ordering::Relaxed), 4);
        assert!(forced.artifacts.iter().all(|a| a.downloaded));
        assert!(!has_temp_files(&target_dir));
    }

    #[tokio::test]
    async fn fetch_rejects_hash_mismatch_and_oversize_without_leaving_temp_or_clobbering() {
        let valid_bytes = b"valid-model-bytes".to_vec();
        let corrupt_bytes = b"corrupt-model-bytes".to_vec();
        let oversize_bytes = vec![0xAB_u8; 256];
        let routes = HashMap::from([
            ("/corrupt.onnx".to_owned(), (200, corrupt_bytes)),
            ("/oversize.onnx".to_owned(), (200, oversize_bytes)),
        ]);
        let (base_url, _) = spawn_fixture_server(routes).await;

        let dir = TestDir::new("failures");
        let existing_path = dir.path.join("model.onnx");
        write_fixture_file(&existing_path, &valid_bytes);

        let mismatch_manifest = [ModelArtifact {
            filename: "model.onnx",
            url: leak_str(format!("{base_url}/corrupt.onnx")),
            sha256: sha256_hex_static(&valid_bytes),
            max_bytes: 1024,
        }];
        let err = fetch_manifest_to_dir(&mismatch_manifest, &dir.path, true)
            .await
            .expect_err("must reject sha256 mismatch");
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!has_temp_files(&dir.path));
        assert_eq!(fs::read(&existing_path).expect("preserved"), valid_bytes);

        let oversize_manifest = [ModelArtifact {
            filename: "big.onnx",
            url: leak_str(format!("{base_url}/oversize.onnx")),
            sha256: sha256_hex_static(b"unused"),
            max_bytes: 64,
        }];
        let err = fetch_manifest_to_dir(&oversize_manifest, &dir.path, false)
            .await
            .expect_err("must reject oversize stream");
        assert!(err.to_string().contains("exceeds cap"));
        assert!(!dir.path.join("big.onnx").exists());
        assert!(!has_temp_files(&dir.path));
    }

    #[tokio::test]
    async fn fetch_and_status_refuse_symlink_ancestors_dirs_and_targets() {
        let payload = b"model-payload".to_vec();
        let (base_url, hits) = spawn_fixture_server(HashMap::from([(
            "/m.onnx".to_owned(),
            (200, payload.clone()),
        )]))
        .await;
        let manifest = [ModelArtifact {
            filename: "m.onnx",
            url: leak_str(format!("{base_url}/m.onnx")),
            sha256: sha256_hex_static(&payload),
            max_bytes: 1024,
        }];

        let dir = TestDir::new("symlinks");
        let real_dir = dir.path.join("real");
        fs::create_dir_all(&real_dir).expect("mkdir real");
        let link_dir = dir.path.join("link_dir");
        symlink(&real_dir, &link_dir).expect("symlink dir");

        let ancestor_err = fetch_manifest_to_dir(&manifest, &link_dir.join("nested"), false)
            .await
            .expect_err("must refuse symlink ancestor");
        assert!(ancestor_err.to_string().contains("symlink"));
        assert_eq!(hits.load(Ordering::Relaxed), 0);

        let target_victim = dir.path.join("victim");
        write_fixture_file(&target_victim, &payload);
        let link_target = real_dir.join("m.onnx");
        symlink(&target_victim, &link_target).expect("symlink target");

        let target_err = fetch_manifest_to_dir(&manifest, &real_dir, false)
            .await
            .expect_err("must refuse symlink target");
        assert!(target_err.to_string().contains("symlink"));

        let status_err = model_status_in_dir(&manifest, &real_dir, true)
            .expect_err("status must refuse symlink target");
        assert!(status_err.to_string().contains("symlink"));
    }

    fn assert_missing_status_behavior(manifest: &[ModelArtifact], missing_dir: &Path) {
        let ok_missing = model_status_in_dir(manifest, missing_dir, false)
            .expect("status without --verify returns Ok even when missing");
        assert_eq!(ok_missing.files.len(), 1);
        assert!(!ok_missing.files[0].present);
        assert_eq!(ok_missing.files[0].sha256_matches, None);

        let err_missing = model_status_in_dir(manifest, missing_dir, true)
            .expect_err("status --verify must fail when missing");
        assert!(err_missing.to_string().contains("missing"));
    }

    fn assert_verified_status_behavior(manifest: &[ModelArtifact], dir: &Path, payload: &[u8]) {
        fs::create_dir_all(dir).expect("mkdir");
        write_fixture_file(&dir.join("vocab.txt"), b"corrupt");
        let err_corrupt = model_status_in_dir(manifest, dir, true)
            .expect_err("status --verify must fail on checksum mismatch");
        assert!(err_corrupt.to_string().contains("SHA-256 mismatch"));

        write_fixture_file(&dir.join("vocab.txt"), payload);
        let ok_verified = model_status_in_dir(manifest, dir, true)
            .expect("status --verify passes on matching sha256");
        assert!(ok_verified.files[0].present);
        assert_eq!(ok_verified.files[0].sha256_matches, Some(true));
        assert_eq!(
            ok_verified.files[0].bytes,
            Some(u64::try_from(payload.len()).expect("len"))
        );
    }

    #[test]
    fn model_status_allows_missing_without_verify_and_errors_with_verify() {
        let payload = b"good-vocab".to_vec();
        let manifest = [ModelArtifact {
            filename: "vocab.txt",
            url: "http://127.0.0.1:0/unused",
            sha256: sha256_hex_static(&payload),
            max_bytes: 1024,
        }];

        let dir = TestDir::new("status");
        let missing_dir = dir.path.join("absent");

        assert_missing_status_behavior(&manifest, &missing_dir);
        assert_verified_status_behavior(&manifest, &missing_dir, &payload);
    }
}
