//! Read-only `$HYPRLAND_INSTANCE_SIGNATURE` JSON IPC client for local multi-monitor
//! topology discovery and window-to-monitor routing.

use std::collections::{HashMap, HashSet};
use std::env;
use std::ffi::OsString;
use std::io::{Read as _, Write as _};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use serde_json::Value;
use wingsuit_core::{MonitorGeometry, OutputId, OutputTransform, PortError};

use super::compositor_ipc::{
    CompositorSnapshot, CompositorWindow, CompositorWorkspace, scale_to_milli,
    sort_monitors_by_layout,
};

const IPC_TIMEOUT: Duration = Duration::from_millis(250);

/// Environment variable identifying the running Hyprland instance.
pub const HYPRLAND_INSTANCE_SIGNATURE_ENV: &str = "HYPRLAND_INSTANCE_SIGNATURE";

/// Resolves Hyprland's read-only IPC socket path if `$HYPRLAND_INSTANCE_SIGNATURE` is non-empty.
///
/// Prefers `$XDG_RUNTIME_DIR/hypr/<sig>/.socket.sock` when present (or when `$XDG_RUNTIME_DIR`
/// is set and `/tmp/hypr/<sig>/.socket.sock` does not exist), falling back to
/// `/tmp/hypr/<sig>/.socket.sock`.
pub fn hyprland_socket_path() -> Option<PathBuf> {
    resolve_hyprland_socket_path(
        env::var_os(HYPRLAND_INSTANCE_SIGNATURE_ENV),
        env::var_os("XDG_RUNTIME_DIR"),
        Path::new("/tmp/hypr"),
    )
}

fn resolve_hyprland_socket_path(
    signature: Option<OsString>,
    xdg_runtime_dir: Option<OsString>,
    legacy_root: &Path,
) -> Option<PathBuf> {
    let sig = signature.filter(|v| !v.is_empty())?;
    let legacy = legacy_root.join(&sig).join(".socket.sock");
    if let Some(xdg) = xdg_runtime_dir.filter(|v| !v.is_empty()) {
        let runtime_sock = PathBuf::from(xdg)
            .join("hypr")
            .join(&sig)
            .join(".socket.sock");
        if runtime_sock.exists() || !legacy.exists() {
            return Some(runtime_sock);
        }
    }
    Some(legacy)
}

/// Queries a live Hyprland compositor over `.socket.sock` for monitors, workspaces, clients,
/// and the active workspace using read-only `j/*` commands.
///
/// # Errors
///
/// Returns [`PortError`] if connecting, writing, reading, or parsing Hyprland JSON fails.
pub fn query_hyprland_snapshot(socket_path: &Path) -> Result<CompositorSnapshot, PortError> {
    let monitors_raw = send_hyprland_request(socket_path, "j/monitors")?;
    let workspaces_raw = send_hyprland_request(socket_path, "j/workspaces")?;
    let clients_raw = send_hyprland_request(socket_path, "j/clients")?;
    let active_ws_raw = send_hyprland_request(socket_path, "j/activeworkspace")?;

    build_hyprland_snapshot(&monitors_raw, &workspaces_raw, &clients_raw, &active_ws_raw)
}

fn send_hyprland_request(socket_path: &Path, request: &str) -> Result<String, PortError> {
    let mut stream = UnixStream::connect(socket_path)
        .map_err(|err| PortError::new("hyprland_ipc", format!("connect failed: {err}")))?;
    let _ = stream.set_read_timeout(Some(IPC_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IPC_TIMEOUT));
    stream
        .write_all(request.as_bytes())
        .map_err(|err| PortError::new("hyprland_ipc", format!("write request: {err}")))?;
    let _ = stream.shutdown(Shutdown::Write);
    let mut reply = String::new();
    stream
        .read_to_string(&mut reply)
        .map_err(|err| PortError::new("hyprland_ipc", format!("read reply: {err}")))?;
    Ok(reply)
}

#[derive(Deserialize)]
struct RawWorkspaceRef {
    id: i64,
}

#[derive(Deserialize)]
struct RawHyprlandMonitor {
    #[serde(default)]
    id: Option<i64>,
    name: String,
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    scale: f64,
    #[serde(default)]
    transform: i64,
    #[serde(default, rename = "activeWorkspace")]
    active_workspace: Option<RawWorkspaceRef>,
    #[serde(default)]
    focused: bool,
    #[serde(default)]
    disabled: bool,
}

#[derive(Deserialize)]
struct RawHyprlandWorkspace {
    id: i64,
    #[serde(default)]
    monitor: Option<String>,
    #[serde(default, rename = "monitorID")]
    monitor_id: Option<i64>,
}

#[derive(Deserialize)]
struct RawHyprlandClient {
    #[serde(default)]
    address: Option<String>,
    #[serde(default)]
    mapped: Option<bool>,
    #[serde(default)]
    workspace: Option<RawWorkspaceRef>,
    #[serde(default)]
    class: Option<String>,
    #[serde(default, rename = "initialClass")]
    initial_class: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    pid: Option<u64>,
    #[serde(default, rename = "focusHistoryID")]
    focus_history_id: Option<i64>,
    #[serde(default)]
    focused: Option<bool>,
}

#[derive(Default)]
struct ParsedMonitors {
    outputs: Vec<MonitorGeometry>,
    id_to_output: HashMap<i64, OutputId>,
    active_workspace_ids: HashSet<u64>,
    focused_output: Option<OutputId>,
}

impl ParsedMonitors {
    fn record(&mut self, mon: &RawHyprlandMonitor) {
        if mon.disabled {
            return;
        }
        let Some(geom) = build_monitor_geometry(mon) else {
            return;
        };
        if let Some(mon_id) = mon.id {
            self.id_to_output.insert(mon_id, geom.id.clone());
        }
        if let Some(ws_id) = mon
            .active_workspace
            .as_ref()
            .and_then(|ws| u64::try_from(ws.id).ok())
        {
            self.active_workspace_ids.insert(ws_id);
        }
        if mon.focused && self.focused_output.is_none() {
            self.focused_output = Some(geom.id.clone());
        }
        self.outputs.push(geom);
    }
}

/// Parses Hyprland `j/monitors` JSON into sorted [`MonitorGeometry`] records.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_hyprland_monitors(raw: &str) -> Result<Vec<MonitorGeometry>, PortError> {
    parse_monitors_detailed(raw).map(|parsed| parsed.outputs)
}

fn parse_monitors_detailed(raw: &str) -> Result<ParsedMonitors, PortError> {
    let items: Vec<RawHyprlandMonitor> = serde_json::from_str(raw)
        .map_err(|err| PortError::new("hyprland_ipc", format!("parse monitors: {err}")))?;

    let mut parsed = ParsedMonitors::default();
    for mon in &items {
        parsed.record(mon);
    }
    sort_monitors_by_layout(&mut parsed.outputs);

    Ok(parsed)
}

fn build_monitor_geometry(mon: &RawHyprlandMonitor) -> Option<MonitorGeometry> {
    let id = OutputId::new(&mon.name)?;
    let transform = hyprland_transform(mon.transform);
    let scale_milli = scale_to_milli(mon.scale);
    let scaled_w = scale_dimension(mon.width, mon.scale);
    let scaled_h = scale_dimension(mon.height, mon.scale);
    let (logical_width, logical_height) = if transform.swaps_axes() {
        (scaled_h, scaled_w)
    } else {
        (scaled_w, scaled_h)
    };

    Some(MonitorGeometry {
        id,
        logical_x: mon.x,
        logical_y: mon.y,
        logical_width,
        logical_height,
        physical_width: mon.width,
        physical_height: mon.height,
        scale_milli,
        transform,
    })
}

const fn hyprland_transform(code: i64) -> OutputTransform {
    match code {
        1 => OutputTransform::Rotate90,
        2 => OutputTransform::Rotate180,
        3 => OutputTransform::Rotate270,
        4 => OutputTransform::Flipped,
        5 => OutputTransform::Flipped90,
        6 => OutputTransform::Flipped180,
        7 => OutputTransform::Flipped270,
        _ => OutputTransform::Normal,
    }
}

fn scale_dimension(physical: u32, scale: f64) -> u32 {
    if physical == 0 {
        return 0;
    }
    let safe_scale = if scale.is_finite() && scale > 0.0 {
        scale.clamp(0.1, 10.0)
    } else {
        1.0
    };
    let logical = (f64::from(physical) / safe_scale).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "logical dimension is finite and clamped to [1.0, u32::MAX as f64]"
    )]
    let clamped = logical.clamp(1.0, f64::from(u32::MAX)) as u32;
    clamped
}

/// Parses Hyprland `j/workspaces` JSON into [`CompositorWorkspace`] records.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_hyprland_workspaces(raw: &str) -> Result<Vec<CompositorWorkspace>, PortError> {
    let items: Vec<RawHyprlandWorkspace> = serde_json::from_str(raw)
        .map_err(|err| PortError::new("hyprland_ipc", format!("parse workspaces: {err}")))?;
    Ok(items
        .into_iter()
        .filter_map(|ws| raw_workspace_to_compositor(ws, &HashMap::new()))
        .collect())
}

fn raw_workspace_to_compositor(
    ws: RawHyprlandWorkspace,
    id_to_output: &HashMap<i64, OutputId>,
) -> Option<CompositorWorkspace> {
    let id = u64::try_from(ws.id).ok()?;
    let output = ws.monitor.and_then(OutputId::new).or_else(|| {
        ws.monitor_id
            .and_then(|mid| id_to_output.get(&mid).cloned())
    });
    Some(CompositorWorkspace {
        id,
        output,
        is_active: false,
        is_focused: false,
    })
}

/// Parses Hyprland `j/clients` JSON into [`CompositorWindow`] records.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_hyprland_clients(raw: &str) -> Result<Vec<CompositorWindow>, PortError> {
    let items: Vec<RawHyprlandClient> = serde_json::from_str(raw)
        .map_err(|err| PortError::new("hyprland_ipc", format!("parse clients: {err}")))?;

    Ok(items
        .into_iter()
        .enumerate()
        .filter_map(|(idx, client)| build_client_window(idx, client))
        .collect())
}

fn build_client_window(idx: usize, client: RawHyprlandClient) -> Option<CompositorWindow> {
    if client.mapped == Some(false) {
        return None;
    }
    let id = parse_client_id(client.address.as_deref(), client.pid, idx);
    let app_id = non_empty_string(client.class).or_else(|| non_empty_string(client.initial_class));
    let title = non_empty_string(client.title);
    let workspace_id = client.workspace.and_then(|ws| u64::try_from(ws.id).ok());
    let is_focused = client.focused.unwrap_or(false) || client.focus_history_id == Some(0);

    Some(CompositorWindow {
        id,
        title,
        app_id,
        workspace_id,
        is_focused,
    })
}

fn parse_client_id(address: Option<&str>, pid: Option<u64>, fallback_idx: usize) -> u64 {
    if let Some(addr) = address {
        let trimmed = addr.trim();
        let hex = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        if let Ok(parsed) = u64::from_str_radix(hex, 16) {
            return parsed;
        }
    }
    pid.unwrap_or_else(|| u64::try_from(fallback_idx).unwrap_or(0))
}

fn non_empty_string(opt: Option<String>) -> Option<String> {
    opt.and_then(|s| (!s.trim().is_empty()).then_some(s))
}

/// Parses Hyprland `j/activeworkspace` JSON into a focused [`CompositorWorkspace`], if present.
///
/// # Errors
///
/// Returns [`PortError`] if the JSON structure is invalid.
pub fn parse_hyprland_active_workspace(
    raw: &str,
) -> Result<Option<CompositorWorkspace>, PortError> {
    parse_active_workspace_with_map(raw, &HashMap::new())
}

fn parse_active_workspace_with_map(
    raw: &str,
    id_to_output: &HashMap<i64, OutputId>,
) -> Result<Option<CompositorWorkspace>, PortError> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|err| PortError::new("hyprland_ipc", format!("parse activeworkspace: {err}")))?;
    if val.is_null() || val.as_object().is_some_and(serde_json::Map::is_empty) {
        return Ok(None);
    }
    let raw_ws: RawHyprlandWorkspace = serde_json::from_value(val)
        .map_err(|err| PortError::new("hyprland_ipc", format!("parse activeworkspace: {err}")))?;
    Ok(
        raw_workspace_to_compositor(raw_ws, id_to_output).map(|mut ws| {
            ws.is_active = true;
            ws.is_focused = true;
            ws
        }),
    )
}

fn build_hyprland_snapshot(
    monitors_raw: &str,
    workspaces_raw: &str,
    clients_raw: &str,
    active_ws_raw: &str,
) -> Result<CompositorSnapshot, PortError> {
    let monitors = parse_monitors_detailed(monitors_raw)?;
    let raw_workspaces: Vec<RawHyprlandWorkspace> = serde_json::from_str(workspaces_raw)
        .map_err(|err| PortError::new("hyprland_ipc", format!("parse workspaces: {err}")))?;
    let active_ws = parse_active_workspace_with_map(active_ws_raw, &monitors.id_to_output)?;
    let windows = parse_hyprland_clients(clients_raw)?;

    let focused_ws_id = active_ws.as_ref().map(|ws| ws.id);
    let workspaces = raw_workspaces
        .into_iter()
        .filter_map(|ws| raw_workspace_to_compositor(ws, &monitors.id_to_output))
        .map(|mut ws| {
            ws.is_focused = focused_ws_id == Some(ws.id);
            ws.is_active = ws.is_focused || monitors.active_workspace_ids.contains(&ws.id);
            ws
        })
        .collect();

    let focused_output = monitors
        .focused_output
        .or_else(|| active_ws.and_then(|ws| ws.output));

    Ok(CompositorSnapshot {
        outputs: monitors.outputs,
        workspaces,
        windows,
        focused_output,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    use super::super::compositor_ipc::route_instruction_to_monitor;
    use super::*;

    const MONITORS_FIXTURE: &str = r#"[
        {
            "id": 0,
            "name": "DP-1",
            "width": 1920,
            "height": 1080,
            "x": 0,
            "y": 0,
            "activeWorkspace": {"id": 1, "name": "1"},
            "scale": 1.0,
            "transform": 0,
            "focused": false,
            "disabled": false
        },
        {
            "id": 1,
            "name": "DP-2",
            "width": 3840,
            "height": 2160,
            "x": 1920,
            "y": 0,
            "activeWorkspace": {"id": 2, "name": "2"},
            "scale": 1.25,
            "transform": 0,
            "focused": true,
            "disabled": false
        },
        {
            "id": 2,
            "name": "HDMI-A-1",
            "width": 1920,
            "height": 1080,
            "x": 4992,
            "y": 0,
            "activeWorkspace": {"id": 3, "name": "3"},
            "scale": 1.0,
            "transform": 1,
            "focused": false,
            "disabled": false
        }
    ]"#;

    const WORKSPACES_FIXTURE: &str = r#"[
        {"id": 1, "name": "1", "monitor": "DP-1", "monitorID": 0},
        {"id": 2, "name": "2", "monitor": "DP-2", "monitorID": 1},
        {"id": 3, "name": "3", "monitor": "HDMI-A-1", "monitorID": 2},
        {"id": -99, "name": "special:scratchpad", "monitor": "DP-1", "monitorID": 0}
    ]"#;

    const CLIENTS_FIXTURE: &str = r#"[
        {
            "address": "0x55a8c0c10001",
            "mapped": true,
            "workspace": {"id": 1, "name": "1"},
            "monitor": 0,
            "class": "",
            "initialClass": "firefox",
            "title": "Secret Banking Tab",
            "pid": 101,
            "focusHistoryID": 2
        },
        {
            "address": "0x55a8c0c10002",
            "mapped": true,
            "workspace": {"id": 2, "name": "2"},
            "monitor": 1,
            "class": "Alacritty",
            "initialClass": "Alacritty",
            "title": "wingsuit - Alacritty",
            "pid": 102,
            "focusHistoryID": 0
        },
        {
            "address": "0x55a8c0c10003",
            "mapped": true,
            "workspace": {"id": 3, "name": "3"},
            "monitor": 2,
            "class": "Slack",
            "initialClass": "Slack",
            "title": "Slack - Engineering",
            "pid": 103,
            "focusHistoryID": 1
        }
    ]"#;

    const ACTIVE_WORKSPACE_FIXTURE: &str =
        r#"{"id": 2, "name": "2", "monitor": "DP-2", "monitorID": 1}"#;

    fn unique_test_dir(prefix: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()))
    }

    #[test]
    fn resolves_hyprland_socket_path_with_xdg_and_legacy_fallback() {
        let dir = unique_test_dir("wingsuit-hypr-path");
        let xdg_dir = dir.join("xdg");
        let legacy_root = dir.join("tmp-hypr");
        let sig = "sig123";

        assert_eq!(
            resolve_hyprland_socket_path(None, Some(xdg_dir.as_os_str().into()), &legacy_root),
            None
        );
        assert_eq!(
            resolve_hyprland_socket_path(
                Some(OsString::new()),
                Some(xdg_dir.as_os_str().into()),
                &legacy_root
            ),
            None
        );

        let expected_xdg = xdg_dir.join("hypr").join(sig).join(".socket.sock");
        assert_eq!(
            resolve_hyprland_socket_path(
                Some(sig.into()),
                Some(xdg_dir.as_os_str().into()),
                &legacy_root
            ),
            Some(expected_xdg.clone())
        );

        // When only legacy socket exists, fall back to legacy path.
        let legacy_sock = legacy_root.join(sig).join(".socket.sock");
        fs::create_dir_all(legacy_sock.parent().expect("parent")).expect("mkdir legacy");
        let _legacy_listener = UnixListener::bind(&legacy_sock).expect("bind legacy");
        assert_eq!(
            resolve_hyprland_socket_path(
                Some(sig.into()),
                Some(xdg_dir.as_os_str().into()),
                &legacy_root
            ),
            Some(legacy_sock)
        );

        // When XDG socket also exists, XDG takes precedence.
        fs::create_dir_all(expected_xdg.parent().expect("parent")).expect("mkdir xdg");
        let _xdg_listener = UnixListener::bind(&expected_xdg).expect("bind xdg");
        assert_eq!(
            resolve_hyprland_socket_path(
                Some(sig.into()),
                Some(xdg_dir.as_os_str().into()),
                &legacy_root
            ),
            Some(expected_xdg)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn assert_monitor_transform(mon: &MonitorGeometry, expected: OutputTransform) {
        assert_eq!(mon.transform, expected);
        assert_eq!(mon.scale_milli, 1500);
        assert_eq!((mon.physical_width, mon.physical_height), (3840, 2160));
        let expected_logical = if expected.swaps_axes() {
            (1440, 2560)
        } else {
            (2560, 1440)
        };
        assert_eq!((mon.logical_width, mon.logical_height), expected_logical);
    }

    #[test]
    fn parses_all_eight_hyprland_transforms_and_fractional_scales() {
        let entries: Vec<String> = (0..=7)
            .map(|t| {
                format!(
                    r#"{{"id": {t}, "name": "OUT-{t}", "width": 3840, "height": 2160, "x": {x}, "y": 0, "scale": 1.5, "transform": {t}, "focused": false}}"#,
                    x = t * 3000
                )
            })
            .collect();
        let json = format!("[{}]", entries.join(","));
        let monitors = parse_hyprland_monitors(&json).expect("monitors");
        assert_eq!(monitors.len(), 8);

        let expected_transforms = [
            OutputTransform::Normal,
            OutputTransform::Rotate90,
            OutputTransform::Rotate180,
            OutputTransform::Rotate270,
            OutputTransform::Flipped,
            OutputTransform::Flipped90,
            OutputTransform::Flipped180,
            OutputTransform::Flipped270,
        ];
        for (mon, expected) in monitors.iter().zip(expected_transforms) {
            assert_monitor_transform(mon, expected);
        }
    }

    fn assert_routed_output(snap: &CompositorSnapshot, instruction: &str, expected: &str) {
        let target = route_instruction_to_monitor(snap, instruction).expect("route target");
        assert_eq!(target.output.as_str(), expected);
    }

    #[test]
    fn parses_hyprland_fixtures_and_routes_instructions() {
        let snap = build_hyprland_snapshot(
            MONITORS_FIXTURE,
            WORKSPACES_FIXTURE,
            CLIENTS_FIXTURE,
            ACTIVE_WORKSPACE_FIXTURE,
        )
        .expect("snapshot");

        assert_eq!(snap.outputs.len(), 3);
        assert_eq!(snap.outputs[1].scale_milli, 1250);
        assert_eq!(
            (
                snap.outputs[1].logical_width,
                snap.outputs[1].logical_height
            ),
            (3072, 1728)
        );
        assert_eq!(snap.outputs[2].transform, OutputTransform::Rotate90);
        assert_eq!(
            (
                snap.outputs[2].logical_width,
                snap.outputs[2].logical_height
            ),
            (1080, 1920)
        );
        assert_eq!(
            snap.focused_output.as_ref().map(OutputId::as_str),
            Some("DP-2")
        );

        assert_routed_output(&snap, "click in firefox", "DP-1");
        assert_routed_output(&snap, "focus right monitor", "HDMI-A-1");
        assert_routed_output(&snap, "highlight DP-2", "DP-2");
        assert_routed_output(&snap, "scroll down", "DP-2");
    }

    #[test]
    fn client_debug_redacts_title_and_focus_history_marks_focused() {
        let clients = parse_hyprland_clients(CLIENTS_FIXTURE).expect("clients");
        assert_eq!(clients.len(), 3);
        assert_eq!(clients[0].app_id.as_deref(), Some("firefox"));
        assert!(!clients[0].is_focused);
        assert!(clients[1].is_focused);

        let dbg = format!("{:?}", clients[0]);
        assert!(!dbg.contains("Secret Banking Tab"));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn parses_active_workspace_and_resolves_monitor_id_fallback() {
        let active = parse_hyprland_active_workspace(ACTIVE_WORKSPACE_FIXTURE)
            .expect("active")
            .expect("some");
        assert_eq!(active.id, 2);
        assert_eq!(active.output.as_ref().map(OutputId::as_str), Some("DP-2"));
        assert!(active.is_focused);

        let snap = build_hyprland_snapshot(
            r#"[{"id": 5, "name": "eDP-1", "width": 1920, "height": 1080, "x": 0, "y": 0, "scale": 1.0, "transform": 0, "focused": false}]"#,
            r#"[{"id": 7, "monitorID": 5}]"#,
            r#"[{"address": "0x1", "workspace": {"id": 7}, "class": "kitty", "title": "term", "focused": true}]"#,
            r#"{"id": 7, "monitorID": 5}"#,
        )
        .expect("snapshot with monitorID fallback");

        assert_eq!(
            snap.focused_output.as_ref().map(OutputId::as_str),
            Some("eDP-1")
        );
        assert_eq!(
            route_instruction_to_monitor(&snap, "type ls in kitty")
                .expect("kitty")
                .output
                .as_str(),
            "eDP-1"
        );
    }

    #[test]
    fn queries_mock_unix_listener_for_hyprland_snapshot() {
        let dir = unique_test_dir("wingsuit-hypr-ipc");
        fs::create_dir_all(&dir).expect("mkdir");
        let sock_path = dir.join(".socket.sock");
        let listener = UnixListener::bind(&sock_path).expect("bind mock socket");

        let server = thread::spawn(move || {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut req = String::new();
                stream.read_to_string(&mut req).expect("read request");
                let reply = match req.trim() {
                    "j/monitors" => MONITORS_FIXTURE,
                    "j/workspaces" => WORKSPACES_FIXTURE,
                    "j/clients" => CLIENTS_FIXTURE,
                    "j/activeworkspace" => ACTIVE_WORKSPACE_FIXTURE,
                    other => panic!("unexpected request: {other}"),
                };
                stream.write_all(reply.as_bytes()).expect("write reply");
            }
        });

        let snap = query_hyprland_snapshot(&sock_path).expect("query mock hyprland");
        server.join().expect("join server");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(snap.outputs.len(), 3);
        assert_eq!(snap.workspaces.len(), 3);
        assert_eq!(snap.windows.len(), 3);
        assert_eq!(
            snap.focused_output.as_ref().map(OutputId::as_str),
            Some("DP-2")
        );
    }
}
