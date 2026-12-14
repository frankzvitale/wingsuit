//! Local UNIX domain socket control protocol for `wingsuit abort`, `confirm`, `deny`, `resume`, `status`, and `instruct`.

use std::env;
use std::fmt;
use std::fs;
use std::os::unix::fs::DirBuilderExt as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tracing::instrument;
use wingsuit_core::PortError;

/// Command sent from CLI subcommands or compositor keybinds to the running daemon.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ControlRequest {
    Abort { reason: Option<String> },
    Confirm,
    Deny,
    Resume,
    Status,
    Instruct { instruction: String },
}

impl fmt::Debug for ControlRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Abort { reason } => f.debug_struct("Abort").field("reason", reason).finish(),
            Self::Confirm => f.write_str("Confirm"),
            Self::Deny => f.write_str("Deny"),
            Self::Resume => f.write_str("Resume"),
            Self::Status => f.write_str("Status"),
            Self::Instruct { instruction } => f
                .debug_struct("Instruct")
                .field("instruction", &"<redacted>")
                .field("instruction_len", &instruction.len())
                .finish(),
        }
    }
}

/// JSON reply returned by the daemon for every [`ControlRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlReply {
    pub ok: bool,
    pub state: String,
    pub arming_mode: String,
    pub message: String,
}

/// Returns the default per-user UNIX control socket path under `$XDG_RUNTIME_DIR/wingsuit/control.sock`.
pub fn default_socket_path() -> PathBuf {
    let base = env::var_os("XDG_RUNTIME_DIR").map_or_else(env::temp_dir, PathBuf::from);
    base.join("wingsuit").join("control.sock")
}

/// Creates a `0700` parent directory, removes any stale socket file, and binds a [`UnixListener`].
///
/// # Errors
///
/// Returns [`PortError`] if creating the runtime directory or binding the socket fails.
pub fn bind_control_socket(path: &Path) -> Result<UnixListener, PortError> {
    if let Some(parent) = path.parent() {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(parent)
            .map_err(|err| PortError::new("control", format!("create socket dir failed: {err}")))?;
    }

    if path.exists() {
        fs::remove_file(path).map_err(|err| {
            PortError::new("control", format!("remove stale socket failed: {err}"))
        })?;
    }

    UnixListener::bind(path)
        .map_err(|err| PortError::new("control", format!("bind UNIX socket failed: {err}")))
}

/// Sends one [`ControlRequest`] over the daemon's UNIX control socket and returns its [`ControlReply`].
///
/// # Errors
///
/// Returns [`PortError`] if the daemon is not running or protocol framing fails.
#[instrument(skip_all)]
pub async fn send_control_request(
    path: &Path,
    request: &ControlRequest,
) -> Result<ControlReply, PortError> {
    let mut stream = UnixStream::connect(path).await.map_err(|err| {
        PortError::new(
            "control",
            format!("connect to {} failed: {err}", path.display()),
        )
    })?;

    let mut payload = serde_json::to_string(request)
        .map_err(|err| PortError::new("control", format!("serialize request: {err}")))?;
    payload.push('\n');

    stream
        .write_all(payload.as_bytes())
        .await
        .map_err(|err| PortError::new("control", format!("write request failed: {err}")))?;
    stream
        .shutdown()
        .await
        .map_err(|err| PortError::new("control", format!("socket shutdown failed: {err}")))?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .await
        .map_err(|err| PortError::new("control", format!("read reply failed: {err}")))?;

    serde_json::from_str(&line)
        .map_err(|err| PortError::new("control", format!("invalid reply JSON: {err}")))
}

/// Reads one newline-delimited [`ControlRequest`] from an accepted client connection.
///
/// # Errors
///
/// Returns [`PortError`] on I/O or JSON parse failure.
pub async fn read_request(stream: &mut UnixStream) -> Result<ControlRequest, PortError> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .await
        .map_err(|err| PortError::new("control", format!("read request failed: {err}")))?;
    if n == 0 {
        return Err(PortError::new(
            "control",
            "client disconnected before sending request",
        ));
    }
    serde_json::from_str(&line)
        .map_err(|err| PortError::new("control", format!("invalid request JSON: {err}")))
}

/// Writes one newline-delimited [`ControlReply`] to an accepted client connection.
///
/// # Errors
///
/// Returns [`PortError`] on serialization or write failure.
pub async fn write_reply(stream: &mut UnixStream, reply: &ControlReply) -> Result<(), PortError> {
    let mut payload = serde_json::to_string(reply)
        .map_err(|err| PortError::new("control", format!("serialize reply: {err}")))?;
    payload.push('\n');
    stream
        .write_all(payload.as_bytes())
        .await
        .map_err(|err| PortError::new("control", format!("write reply failed: {err}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_instruction_payload() {
        let req = ControlRequest::Instruct {
            instruction: "open private banking app".into(),
        };
        let rendered = format!("{req:?}");
        assert!(!rendered.contains("private banking"));
        assert!(rendered.contains("<redacted>"));
    }
}
