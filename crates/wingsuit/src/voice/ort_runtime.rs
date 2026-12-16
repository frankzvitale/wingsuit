//! Unified ONNX Runtime dynamic loader (`ort` 2.0 `load-dynamic`, `api-27`) shared across
//! local VAD and ASR adapters, with compile-time CPU default and optional `cuda` EP fallback.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
#[cfg(feature = "cuda")]
use tracing::warn;
use tracing::{debug, info};
use wingsuit_core::PortError;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Environment variable specifying the `libonnxruntime.so` path (set by Nix `wrapProgram` and `devenv`).
pub const ORT_DYLIB_ENV: &str = "ORT_DYLIB_PATH";

/// Health status of the local ONNX Runtime dynamic library for `wingsuit doctor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrtRuntimeStatus {
    /// `ORT_DYLIB_PATH` points to an existing shared library file.
    Configured(PathBuf),
    /// `ORT_DYLIB_PATH` is set but the target path does not exist.
    MissingPath(PathBuf),
    /// `ORT_DYLIB_PATH` is not set (will rely on system dynamic linker `libonnxruntime.so`).
    Unset,
}

/// Inspects `ORT_DYLIB_PATH` without loading ONNX Runtime.
pub fn probe_onnx_runtime() -> OrtRuntimeStatus {
    match env::var_os(ORT_DYLIB_ENV).filter(|v| !v.is_empty()) {
        Some(raw) => {
            let path = PathBuf::from(raw);
            if path.is_file() {
                OrtRuntimeStatus::Configured(path)
            } else {
                OrtRuntimeStatus::MissingPath(path)
            }
        }
        None => OrtRuntimeStatus::Unset,
    }
}

/// Initializes the shared process-global ONNX Runtime [`Environment`] once.
///
/// Uses `ORT_DYLIB_PATH` when set, falling back to `libonnxruntime.so` from the dynamic linker.
///
/// # Errors
///
/// Returns [`PortError`] if `libonnxruntime.so` cannot be loaded or initialized.
pub fn shared_ort_environment() -> Result<Environment, PortError> {
    let result = ORT_ENV.get_or_init(init_ort_environment);
    match result {
        Ok(env) => Ok(env.clone()),
        Err(msg) => Err(PortError::new("ort", msg.clone())),
    }
}

fn init_ort_environment() -> Result<Environment, String> {
    let dylib_path = resolve_dylib_path();
    debug!(path = %dylib_path.display(), "initializing ONNX Runtime dynamically");
    let builder = ort::init_from(&dylib_path).map_err(|err| {
        format!(
            "failed to load ONNX Runtime from `{}`: {err}",
            dylib_path.display()
        )
    })?;
    builder
        .with_name("wingsuit")
        .with_telemetry(false)
        .build()
        .map_err(|err| format!("failed to build ONNX Runtime environment: {err}"))
}

fn resolve_dylib_path() -> PathBuf {
    env::var_os(ORT_DYLIB_ENV)
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from("libonnxruntime.so"), PathBuf::from)
}

/// Builds an ONNX Runtime [`Session`] for `model_path`.
///
/// When compiled with `--features cuda`, attempts CUDA EP first and falls back to CPU cleanly
/// if no compatible GPU or CUDA driver is available at runtime.
///
/// # Errors
///
/// Returns [`PortError`] if `model_path` does not exist or ONNX session creation fails.
pub fn build_ort_session(model_path: &Path, intra_threads: usize) -> Result<Session, PortError> {
    if !model_path.is_file() {
        return Err(PortError::new(
            "ort",
            format!("ONNX model file not found: {}", model_path.display()),
        ));
    }
    let env = shared_ort_environment()?;
    let threads = intra_threads.max(1);

    #[cfg(feature = "cuda")]
    {
        if let Ok(session) = try_build_cuda_session(&env, model_path, threads) {
            info!(model = %model_path.display(), "loaded ONNX session with CUDA execution provider");
            return Ok(session);
        }
        warn!(
            model = %model_path.display(),
            "CUDA execution provider unavailable at runtime; falling back to CPU"
        );
    }

    build_cpu_session(&env, model_path, threads)
}

#[cfg(feature = "cuda")]
fn try_build_cuda_session(
    env: &Environment,
    model_path: &Path,
    threads: usize,
) -> Result<Session, PortError> {
    let cuda = ort::ep::CUDA::default().build();
    let cpu = ort::ep::CPU::default().build();
    Session::builder(env)
        .map_err(|err| PortError::new("ort", format!("session builder: {err}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|err| PortError::new("ort", format!("optimization level: {err}")))?
        .with_intra_threads(threads)
        .map_err(|err| PortError::new("ort", format!("intra threads: {err}")))?
        .with_execution_providers([cuda, cpu])
        .map_err(|err| PortError::new("ort", format!("cuda execution provider: {err}")))?
        .commit_from_file(model_path)
        .map_err(|err| PortError::new("ort", format!("load CUDA ONNX model: {err}")))
}

fn build_cpu_session(
    env: &Environment,
    model_path: &Path,
    threads: usize,
) -> Result<Session, PortError> {
    let cpu = ort::ep::CPU::default().build();
    let session = Session::builder(env)
        .map_err(|err| PortError::new("ort", format!("session builder: {err}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|err| PortError::new("ort", format!("optimization level: {err}")))?
        .with_intra_threads(threads)
        .map_err(|err| PortError::new("ort", format!("intra threads: {err}")))?
        .with_execution_providers([cpu])
        .map_err(|err| PortError::new("ort", format!("cpu execution provider: {err}")))?
        .commit_from_file(model_path)
        .map_err(|err| PortError::new("ort", format!("load CPU ONNX model: {err}")))?;
    info!(model = %model_path.display(), "loaded ONNX session with CPU execution provider");
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_file_returns_clear_error_without_loading_ort() {
        let err = build_ort_session(Path::new("/nonexistent/wingsuit/model.onnx"), 1)
            .expect_err("missing file must error");
        assert!(err.to_string().contains("not found"));
    }
}
