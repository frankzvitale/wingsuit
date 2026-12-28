//! Read-only `$NIRI_SOCKET` JSON IPC client for sub-millisecond local multi-monitor
//! topology discovery and window-to-monitor routing.

use std::collections::HashMap;
use std::env;
use std::fmt;
use std::io::{BufRead as _, BufReader, Write as _};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use serde_json::Value;
use wingsuit_core::{MonitorGeometry, MonitorTarget, OutputId, OutputTransform, PortError};

use super::compositor_ipc::{
    CompositorSnapshot, CompositorWindow, CompositorWorkspace, WindowView, WorkspaceView,
    route_view_to_monitor, scale_to_milli, sort_monitors_by_layout,
};

const IPC_TIMEOUT: Duration = Duration::from_millis(250);

/// Environment variable pointing to Niri's live IPC UNIX socket.
pub const NIRI_SOCKET_ENV: &str = "NIRI_SOCKET";

/// Metadata for one Niri workspace returned by `"Workspaces"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NiriWorkspace {
    pub id: u64,
    pub output: Option<OutputId>,
    pub is_active: bool,
    pub is_focused: bool,
}

impl From<NiriWorkspace> for CompositorWorkspace {
    fn from(ws: NiriWorkspace) -> Self {
        Self {
            id: ws.id,
            output: ws.output,
            is_active: ws.is_active,
            is_focused: ws.is_focused,
        }
    }
}

/// Metadata for one Niri window returned by `"Windows"`.
///
/// [`fmt::Debug`] redacts [`Self::title`] so arbitrary window titles do not leak into logs.
#[derive(Clone, PartialEq, Eq)]
pub struct NiriWindow {
    pub id: u64,
    pub title: Option<String>,
    pub app_id: Option<String>,
    pub workspace_id: Option<u64>,
    pub is_focused: bool,
}

impl From<NiriWindow> for CompositorWindow {
    fn from(win: NiriWindow) -> Self {
        Self {
            id: win.id,
            title: win.title,
            app_id: win.app_id,
            workspace_id: win.workspace_id,
            is_focused: win.is_focused,
        }
    }
}

impl fmt::Debug for NiriWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NiriWindow")
            .field("id", &self.id)
            .field("app_id", &self.app_id)
            .field("title", &self.title.as_ref().map(|_| "<redacted>"))
            .field("workspace_id", &self.workspace_id)
            .field("is_focused", &self.is_focused)
            .finish()
    }
}

/// Read-only snapshot of Niri's outputs, workspaces, windows, and focused output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NiriSnapshot {
    pub outputs: Vec<MonitorGeometry>,
    pub workspaces: Vec<NiriWorkspace>,
    pub windows: Vec<NiriWindow>,
    pub focused_output: Option<OutputId>,
}

impl From<NiriSnapshot> for CompositorSnapshot {
    fn from(snap: NiriSnapshot) -> Self {
        Self {
            outputs: snap.outputs,
            workspaces: snap.workspaces.into_iter().map(Into::into).collect(),
            windows: snap.windows.into_iter().map(Into::into).collect(),
            focused_output: snap.focused_output,
        }
    }
}

/// Resolves `$NIRI_SOCKET` if set and non-empty.
pub fn niri_socket_path() -> Option<PathBuf> {
    env::var_os(NIRI_SOCKET_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Queries a live Niri compositor over `$NIRI_SOCKET` for outputs, workspaces, windows, and focus.
///
/// # Errors
///
/// Returns [`PortError`] if `$NIRI_SOCKET` is unavailable, I/O fails, or responses are malformed.
pub fn query_niri_snapshot(socket_path: &Path) -> Result<NiriSnapshot, PortError> {
    let outputs_raw = send_niri_request(socket_path, "\"Outputs\"")?;
    let workspaces_raw = send_niri_request(socket_path, "\"Workspaces\"")?;
    let windows_raw = send_niri_request(socket_path, "\"Windows\"")?;
    let focused_raw = send_niri_request(socket_path, "\"FocusedOutput\"")?;

    Ok(NiriSnapshot {
        outputs: parse_outputs_response(&outputs_raw)?,
        workspaces: parse_workspaces_response(&workspaces_raw)?,
        windows: parse_windows_response(&windows_raw)?,
        focused_output: parse_focused_output_response(&focused_raw)?,
    })
}

fn send_niri_request(socket_path: &Path, request_json: &str) -> Result<String, PortError> {
    let mut stream = UnixStream::connect(socket_path)
        .map_err(|err| PortError::new("niri_ipc", format!("connect failed: {err}")))?;
    let _ = stream.set_read_timeout(Some(IPC_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IPC_TIMEOUT));
    writeln!(stream, "{request_json}")
        .map_err(|err| PortError::new("niri_ipc", format!("write request: {err}")))?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|err| PortError::new("niri_ipc", format!("read reply: {err}")))?;
    Ok(line)
}

#[derive(Deserialize)]
struct RawLogical {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    scale: f64,
    transform: String,
}

#[derive(Deserialize)]
struct RawMode {
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
struct RawOutput {
    name: String,
    #[serde(default)]
    modes: Vec<RawMode>,
    current_mode: Option<usize>,
    logical: Option<RawLogical>,
}

/// Parses a Niri `"Outputs"` JSON response into sorted [`MonitorGeometry`] records.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid or Niri returned an error payload.
pub fn parse_outputs_response(raw: &str) -> Result<Vec<MonitorGeometry>, PortError> {
    let inner = unwrap_niri_ok(raw, "Outputs")?;
    let map: HashMap<String, RawOutput> = serde_json::from_value(inner)
        .map_err(|err| PortError::new("niri_ipc", format!("parse Outputs: {err}")))?;

    let mut outputs = Vec::new();
    for (key, out) in map {
        if let Some(geom) = build_monitor_geometry(&key, &out) {
            outputs.push(geom);
        }
    }
    sort_monitors_by_layout(&mut outputs);
    Ok(outputs)
}

fn build_monitor_geometry(key: &str, out: &RawOutput) -> Option<MonitorGeometry> {
    let logical = out.logical.as_ref()?;
    let id = OutputId::new(if out.name.is_empty() { key } else { &out.name })?;
    let (physical_width, physical_height) = out
        .current_mode
        .and_then(|idx| out.modes.get(idx))
        .map_or((logical.width, logical.height), |m| (m.width, m.height));
    let scale_milli = scale_to_milli(logical.scale);
    Some(MonitorGeometry {
        id,
        logical_x: logical.x,
        logical_y: logical.y,
        logical_width: logical.width,
        logical_height: logical.height,
        physical_width,
        physical_height,
        scale_milli,
        transform: OutputTransform::parse_label(&logical.transform),
    })
}

#[derive(Deserialize)]
struct RawWorkspace {
    id: u64,
    output: Option<String>,
    #[serde(default)]
    is_active: bool,
    #[serde(default)]
    is_focused: bool,
}

/// Parses a Niri `"Workspaces"` JSON response.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_workspaces_response(raw: &str) -> Result<Vec<NiriWorkspace>, PortError> {
    let inner = unwrap_niri_ok(raw, "Workspaces")?;
    let items: Vec<RawWorkspace> = serde_json::from_value(inner)
        .map_err(|err| PortError::new("niri_ipc", format!("parse Workspaces: {err}")))?;
    Ok(items
        .into_iter()
        .map(|ws| NiriWorkspace {
            id: ws.id,
            output: ws.output.and_then(OutputId::new),
            is_active: ws.is_active,
            is_focused: ws.is_focused,
        })
        .collect())
}

#[derive(Deserialize)]
struct RawWindow {
    id: u64,
    title: Option<String>,
    app_id: Option<String>,
    workspace_id: Option<u64>,
    #[serde(default)]
    is_focused: bool,
}

/// Parses a Niri `"Windows"` JSON response.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_windows_response(raw: &str) -> Result<Vec<NiriWindow>, PortError> {
    let inner = unwrap_niri_ok(raw, "Windows")?;
    let items: Vec<RawWindow> = serde_json::from_value(inner)
        .map_err(|err| PortError::new("niri_ipc", format!("parse Windows: {err}")))?;
    Ok(items
        .into_iter()
        .map(|win| NiriWindow {
            id: win.id,
            title: win.title,
            app_id: win.app_id,
            workspace_id: win.workspace_id,
            is_focused: win.is_focused,
        })
        .collect())
}

/// Parses a Niri `"FocusedOutput"` JSON response.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_focused_output_response(raw: &str) -> Result<Option<OutputId>, PortError> {
    let inner = unwrap_niri_ok(raw, "FocusedOutput")?;
    if inner.is_null() {
        return Ok(None);
    }
    let name = inner
        .get("name")
        .and_then(Value::as_str)
        .and_then(OutputId::new);
    Ok(name)
}

fn unwrap_niri_ok(raw: &str, variant: &str) -> Result<Value, PortError> {
    let parsed: Value = serde_json::from_str(raw)
        .map_err(|err| PortError::new("niri_ipc", format!("invalid JSON reply: {err}")))?;
    if let Some(err_msg) = parsed.get("Err") {
        return Err(PortError::new(
            "niri_ipc",
            format!("Niri returned error: {err_msg}"),
        ));
    }
    parsed
        .get("Ok")
        .and_then(|ok| ok.get(variant))
        .cloned()
        .ok_or_else(|| {
            PortError::new(
                "niri_ipc",
                format!("Niri reply missing Ok.{variant} payload"),
            )
        })
}

/// Routes a user instruction to the most likely target monitor using local Niri metadata (<1 ms).
///
/// Priority:
/// 1. Explicit connector name mentioned in instruction (e.g., `"DP-2"`, `"HDMI-A-1"`).
/// 2. Directional monitor hint (`"left monitor"`, `"right monitor"`, `"center monitor"`, etc.).
/// 3. Matching open window `app_id` or `title` mapped through its workspace to its output.
/// 4. Currently focused output.
pub fn route_instruction_to_monitor(
    snapshot: &NiriSnapshot,
    instruction: &str,
) -> Option<MonitorTarget> {
    route_view_to_monitor(
        &snapshot.outputs,
        snapshot.workspaces.iter().map(|ws| WorkspaceView {
            id: ws.id,
            output: ws.output.as_ref(),
            is_active: ws.is_active,
        }),
        snapshot.windows.iter().map(|win| WindowView {
            title: win.title.as_deref(),
            app_id: win.app_id.as_deref(),
            workspace_id: win.workspace_id,
        }),
        snapshot.focused_output.as_ref(),
        instruction,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot() -> NiriSnapshot {
        let outputs_json = r#"{
            "Ok": {
                "Outputs": {
                    "DP-1": {
                        "name": "DP-1",
                        "modes": [{"width": 1920, "height": 1080}],
                        "current_mode": 0,
                        "logical": {"x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "transform": "Normal"}
                    },
                    "DP-2": {
                        "name": "DP-2",
                        "modes": [{"width": 3840, "height": 2160}],
                        "current_mode": 0,
                        "logical": {"x": 1920, "y": 0, "width": 3072, "height": 1728, "scale": 1.25, "transform": "Normal"}
                    },
                    "HDMI-A-1": {
                        "name": "HDMI-A-1",
                        "modes": [{"width": 1920, "height": 1080}],
                        "current_mode": 0,
                        "logical": {"x": 4992, "y": 0, "width": 1080, "height": 1920, "scale": 1.0, "transform": "90"}
                    }
                }
            }
        }"#;
        let workspaces_json = r#"{
            "Ok": {
                "Workspaces": [
                    {"id": 1, "output": "DP-1", "is_active": true, "is_focused": false},
                    {"id": 2, "output": "DP-2", "is_active": true, "is_focused": true},
                    {"id": 3, "output": "HDMI-A-1", "is_active": true, "is_focused": false}
                ]
            }
        }"#;
        let windows_json = r#"{
            "Ok": {
                "Windows": [
                    {"id": 10, "title": "GitHub - Mozilla Firefox", "app_id": "org.mozilla.firefox", "workspace_id": 1, "is_focused": false},
                    {"id": 11, "title": "wingsuit - Alacritty", "app_id": "Alacritty", "workspace_id": 2, "is_focused": true},
                    {"id": 12, "title": "Slack - Engineering", "app_id": "Slack", "workspace_id": 3, "is_focused": false}
                ]
            }
        }"#;
        let focused_json = r#"{"Ok":{"FocusedOutput":{"name":"DP-2"}}}"#;

        NiriSnapshot {
            outputs: parse_outputs_response(outputs_json).expect("outputs"),
            workspaces: parse_workspaces_response(workspaces_json).expect("workspaces"),
            windows: parse_windows_response(windows_json).expect("windows"),
            focused_output: parse_focused_output_response(focused_json).expect("focused"),
        }
    }

    #[test]
    fn parses_niri_ipc_fixtures_with_fractional_scale_and_rotation() {
        let snap = sample_snapshot();
        assert_eq!(snap.outputs.len(), 3);
        assert_eq!(snap.outputs[1].scale_milli, 1250);
        assert_eq!(snap.outputs[2].transform, OutputTransform::Rotate90);
        assert_eq!(
            snap.focused_output.as_ref().map(OutputId::as_str),
            Some("DP-2")
        );
    }

    #[test]
    fn converts_niri_snapshot_to_compositor_snapshot() {
        let niri = sample_snapshot();
        let unified: CompositorSnapshot = niri.clone().into();
        assert_eq!(unified.outputs, niri.outputs);
        assert_eq!(unified.workspaces.len(), niri.workspaces.len());
        assert_eq!(unified.windows.len(), niri.windows.len());
        assert_eq!(unified.focused_output, niri.focused_output);
    }

    #[test]
    fn routes_instruction_by_app_id_direction_explicit_output_or_focus() {
        let snap = sample_snapshot();
        assert_eq!(
            route_instruction_to_monitor(&snap, "click reload in Firefox")
                .expect("firefox")
                .output
                .as_str(),
            "DP-1"
        );
        assert_eq!(
            route_instruction_to_monitor(&snap, "scroll down in Slack")
                .expect("slack")
                .output
                .as_str(),
            "HDMI-A-1"
        );
        assert_eq!(
            route_instruction_to_monitor(&snap, "focus the right monitor")
                .expect("right")
                .output
                .as_str(),
            "HDMI-A-1"
        );
        assert_eq!(
            route_instruction_to_monitor(&snap, "highlight DP-1")
                .expect("explicit")
                .output
                .as_str(),
            "DP-1"
        );
        assert_eq!(
            route_instruction_to_monitor(&snap, "scroll down")
                .expect("fallback focus")
                .output
                .as_str(),
            "DP-2"
        );
    }

    #[test]
    fn explicit_output_respects_boundaries_and_hyphenated_app_id_beats_title_stopwords() {
        let mut snap = sample_snapshot();
        snap.outputs.push(MonitorGeometry {
            id: OutputId::new("eDP-1").expect("id"),
            logical_x: 6072,
            logical_y: 0,
            logical_width: 1920,
            logical_height: 1080,
            physical_width: 1920,
            physical_height: 1080,
            scale_milli: 1000,
            transform: OutputTransform::Normal,
        });
        snap.workspaces.push(NiriWorkspace {
            id: 4,
            output: OutputId::new("eDP-1"),
            is_active: true,
            is_focused: false,
        });
        snap.windows.insert(
            0,
            NiriWindow {
                id: 99,
                title: Some("Scroll down settings guide".into()),
                app_id: Some("docs-viewer".into()),
                workspace_id: Some(1),
                is_focused: false,
            },
        );
        snap.windows.push(NiriWindow {
            id: 100,
            title: Some("Inbox".into()),
            app_id: Some("google-chrome".into()),
            workspace_id: Some(4),
            is_focused: false,
        });

        assert_eq!(
            route_instruction_to_monitor(&snap, "highlight eDP-1")
                .expect("edp-1")
                .output
                .as_str(),
            "eDP-1"
        );
        assert_eq!(
            route_instruction_to_monitor(&snap, "scroll down in chrome")
                .expect("chrome")
                .output
                .as_str(),
            "eDP-1"
        );
    }

    #[test]
    fn window_debug_redacts_title() {
        let win = NiriWindow {
            id: 1,
            title: Some("Private Banking Login".into()),
            app_id: Some("firefox".into()),
            workspace_id: Some(1),
            is_focused: true,
        };
        let dbg = format!("{win:?}");
        assert!(!dbg.contains("Private Banking"));
        assert!(dbg.contains("<redacted>"));
    }
}
