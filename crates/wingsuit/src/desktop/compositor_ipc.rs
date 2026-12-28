//! Shared compositor-agnostic local IPC snapshot types and sub-millisecond
//! instruction-to-monitor routing across Niri and Hyprland.

use std::collections::HashMap;
use std::fmt;

use wingsuit_core::{MonitorGeometry, MonitorTarget, OutputId, PortError};

const REASON_EXPLICIT_OUTPUT: &str = "explicit output name";
const REASON_LEFT_MONITOR: &str = "left monitor";
const REASON_RIGHT_MONITOR: &str = "right monitor";
const REASON_CENTER_MONITOR: &str = "center monitor";
const REASON_TOP_MONITOR: &str = "top monitor";
const REASON_BOTTOM_MONITOR: &str = "bottom monitor";
const REASON_MATCHED_WINDOW: &str = "matched open window";
const REASON_FOCUSED_OUTPUT: &str = "focused output";

/// Supported Wayland compositors exposing local read-only IPC metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositorKind {
    Niri,
    Hyprland,
}

/// Detects the active compositor from `$NIRI_SOCKET`, then `$HYPRLAND_INSTANCE_SIGNATURE`.
pub fn detect_compositor() -> Option<CompositorKind> {
    detect_compositor_from_availability(
        super::niri_ipc::niri_socket_path().is_some(),
        super::hyprland_ipc::hyprland_socket_path().is_some(),
    )
}

const fn detect_compositor_from_availability(
    has_niri: bool,
    has_hyprland: bool,
) -> Option<CompositorKind> {
    if has_niri {
        Some(CompositorKind::Niri)
    } else if has_hyprland {
        Some(CompositorKind::Hyprland)
    } else {
        None
    }
}

/// Compositor-agnostic workspace metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositorWorkspace {
    pub id: u64,
    pub output: Option<OutputId>,
    pub is_active: bool,
    pub is_focused: bool,
}

/// Compositor-agnostic window metadata.
///
/// [`fmt::Debug`] redacts [`Self::title`] so arbitrary window titles do not leak into logs.
#[derive(Clone, PartialEq, Eq)]
pub struct CompositorWindow {
    pub id: u64,
    pub title: Option<String>,
    pub app_id: Option<String>,
    pub workspace_id: Option<u64>,
    pub is_focused: bool,
}

impl fmt::Debug for CompositorWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompositorWindow")
            .field("id", &self.id)
            .field("app_id", &self.app_id)
            .field("title", &self.title.as_ref().map(|_| "<redacted>"))
            .field("workspace_id", &self.workspace_id)
            .field("is_focused", &self.is_focused)
            .finish()
    }
}

/// Read-only snapshot of compositor outputs, workspaces, windows, and focused output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompositorSnapshot {
    pub outputs: Vec<MonitorGeometry>,
    pub workspaces: Vec<CompositorWorkspace>,
    pub windows: Vec<CompositorWindow>,
    pub focused_output: Option<OutputId>,
}

/// Queries the active compositor (`Niri` or `Hyprland`) when its IPC socket environment is set.
///
/// Returns `Ok(None)` if neither `$NIRI_SOCKET` nor `$HYPRLAND_INSTANCE_SIGNATURE` is set.
///
/// # Errors
///
/// Returns [`PortError`] if the active compositor socket fails I/O or returns malformed JSON.
pub fn query_active_compositor_snapshot() -> Result<Option<CompositorSnapshot>, PortError> {
    match detect_compositor() {
        Some(CompositorKind::Niri) => {
            let Some(path) = super::niri_ipc::niri_socket_path() else {
                return Ok(None);
            };
            super::niri_ipc::query_niri_snapshot(&path).map(|snap| Some(snap.into()))
        }
        Some(CompositorKind::Hyprland) => {
            let Some(path) = super::hyprland_ipc::hyprland_socket_path() else {
                return Ok(None);
            };
            super::hyprland_ipc::query_hyprland_snapshot(&path).map(Some)
        }
        None => Ok(None),
    }
}

/// Returns `true` when `target` came from a strong local match (`explicit output name`,
/// directional monitor hint, or `matched open window`) rather than fallback `focused output`.
pub fn is_strong_local_match(target: &MonitorTarget) -> bool {
    matches!(
        target.reason.as_str(),
        REASON_EXPLICIT_OUTPUT
            | REASON_LEFT_MONITOR
            | REASON_RIGHT_MONITOR
            | REASON_CENTER_MONITOR
            | REASON_TOP_MONITOR
            | REASON_BOTTOM_MONITOR
            | REASON_MATCHED_WINDOW
    )
}

#[derive(Clone, Copy)]
pub(crate) struct WorkspaceView<'a> {
    pub(crate) id: u64,
    pub(crate) output: Option<&'a OutputId>,
    pub(crate) is_active: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct WindowView<'a> {
    pub(crate) title: Option<&'a str>,
    pub(crate) app_id: Option<&'a str>,
    pub(crate) workspace_id: Option<u64>,
}

pub(crate) fn scale_to_milli(scale: f64) -> u32 {
    if !scale.is_finite() || scale <= 0.0 {
        return 1000;
    }
    let scaled = (scale * 1000.0).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scale clamped to [0.1, 10.0]"
    )]
    let clamped = scaled.clamp(100.0, 10_000.0) as u32;
    clamped
}

pub(crate) fn sort_monitors_by_layout(outputs: &mut [MonitorGeometry]) {
    outputs.sort_by(|a, b| {
        a.logical_x
            .cmp(&b.logical_x)
            .then_with(|| a.logical_y.cmp(&b.logical_y))
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// Routes a user instruction to the most likely target monitor using local compositor metadata.
///
/// Priority:
/// 1. Explicit connector name mentioned in instruction (e.g., `"DP-2"`, `"HDMI-A-1"`).
/// 2. Directional monitor hint (`"left monitor"`, `"right monitor"`, `"center monitor"`, etc.).
/// 3. Matching open window `app_id` or `title` mapped through its workspace to its output.
/// 4. Currently focused output.
pub fn route_instruction_to_monitor(
    snapshot: &CompositorSnapshot,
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

pub(crate) fn route_view_to_monitor<'a, W, N>(
    outputs: &[MonitorGeometry],
    workspaces: W,
    windows: N,
    focused_output: Option<&OutputId>,
    instruction: &str,
) -> Option<MonitorTarget>
where
    W: IntoIterator<Item = WorkspaceView<'a>>,
    N: IntoIterator<Item = WindowView<'a>>,
    N::IntoIter: Clone,
{
    let lowered = instruction.to_ascii_lowercase();
    if let Some(target) = match_explicit_output(outputs, &lowered) {
        return Some(target);
    }
    if let Some(target) = match_directional_output(outputs, &lowered) {
        return Some(target);
    }
    if let Some(target) = match_window_output(workspaces, windows, &lowered) {
        return Some(target);
    }
    focused_output.cloned().map(|output| MonitorTarget {
        output,
        reason: REASON_FOCUSED_OUTPUT.into(),
    })
}

fn match_explicit_output(outputs: &[MonitorGeometry], lowered: &str) -> Option<MonitorTarget> {
    let mut ordered: Vec<&MonitorGeometry> = outputs.iter().collect();
    ordered.sort_by_key(|a| std::cmp::Reverse(a.id.as_str().len()));
    ordered.into_iter().find_map(|out| {
        let needle = out.id.as_str().to_ascii_lowercase();
        contains_connector_token(lowered, &needle).then(|| MonitorTarget {
            output: out.id.clone(),
            reason: REASON_EXPLICIT_OUTPUT.into(),
        })
    })
}

fn contains_connector_token(haystack: &str, needle: &str) -> bool {
    haystack
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .any(|token| token == needle)
}

fn match_directional_output(outputs: &[MonitorGeometry], lowered: &str) -> Option<MonitorTarget> {
    if outputs.is_empty() {
        return None;
    }
    let mut by_x: Vec<&MonitorGeometry> = outputs.iter().collect();
    by_x.sort_by_key(|m| m.logical_x);
    let mut by_y: Vec<&MonitorGeometry> = outputs.iter().collect();
    by_y.sort_by_key(|m| m.logical_y);

    let candidates: [(&[&str], Option<&MonitorGeometry>, &str); 5] = [
        (
            &["left monitor", "left screen"],
            by_x.first().copied(),
            REASON_LEFT_MONITOR,
        ),
        (
            &["right monitor", "right screen"],
            by_x.last().copied(),
            REASON_RIGHT_MONITOR,
        ),
        (
            &["center monitor", "middle monitor"],
            by_x.get(by_x.len() / 2).copied(),
            REASON_CENTER_MONITOR,
        ),
        (
            &["top monitor", "upper monitor"],
            by_y.first().copied(),
            REASON_TOP_MONITOR,
        ),
        (
            &["bottom monitor", "lower monitor"],
            by_y.last().copied(),
            REASON_BOTTOM_MONITOR,
        ),
    ];

    candidates.into_iter().find_map(|(patterns, geom, label)| {
        let matched = patterns.iter().any(|pat| lowered.contains(pat));
        matched.then_some(())?;
        geom.map(|m| MonitorTarget {
            output: m.id.clone(),
            reason: label.into(),
        })
    })
}

const TITLE_STOPWORDS: &[&str] = &[
    "back",
    "click",
    "close",
    "copy",
    "down",
    "focus",
    "highlight",
    "left",
    "monitor",
    "open",
    "paste",
    "press",
    "right",
    "screen",
    "scroll",
    "settings",
    "switch",
    "type",
    "window",
];

fn match_window_output<'a, W, N>(workspaces: W, windows: N, lowered: &str) -> Option<MonitorTarget>
where
    W: IntoIterator<Item = WorkspaceView<'a>>,
    N: IntoIterator<Item = WindowView<'a>>,
    N::IntoIter: Clone,
{
    let ws_map: HashMap<u64, (&OutputId, bool)> = workspaces
        .into_iter()
        .filter_map(|ws| ws.output.map(|out| (ws.id, (out, ws.is_active))))
        .collect();

    let windows_iter = windows.into_iter();
    if let Some(target) = find_window_match(windows_iter.clone(), &ws_map, |win| {
        window_matches_app_id(win, lowered)
    }) {
        return Some(target);
    }
    find_window_match(windows_iter, &ws_map, |win| {
        window_matches_title(win, lowered)
    })
}

fn find_window_match<'a, I>(
    windows: I,
    ws_map: &HashMap<u64, (&OutputId, bool)>,
    predicate: impl Fn(WindowView<'a>) -> bool,
) -> Option<MonitorTarget>
where
    I: IntoIterator<Item = WindowView<'a>>,
{
    let mut fallback: Option<OutputId> = None;
    for (output, is_active) in windows
        .into_iter()
        .filter(|win| predicate(*win))
        .filter_map(|win| win.workspace_id.and_then(|id| ws_map.get(&id).copied()))
    {
        if is_active {
            return Some(MonitorTarget {
                output: output.clone(),
                reason: REASON_MATCHED_WINDOW.into(),
            });
        }
        fallback.get_or_insert_with(|| output.clone());
    }
    fallback.map(|output| MonitorTarget {
        output,
        reason: REASON_MATCHED_WINDOW.into(),
    })
}

fn window_matches_app_id(win: WindowView<'_>, lowered: &str) -> bool {
    let Some(app_id) = win.app_id else {
        return false;
    };
    let short = app_id
        .rsplit('.')
        .next()
        .unwrap_or(app_id)
        .to_ascii_lowercase();
    if short.len() >= 3 && contains_connector_token(lowered, &short) {
        return true;
    }
    short
        .split(['-', '_'])
        .filter(|part| part.len() >= 4 && !is_generic_app_part(part))
        .any(|part| contains_word(lowered, part))
}

fn is_generic_app_part(part: &str) -> bool {
    matches!(part, "browser" | "client" | "desktop" | "editor" | "viewer")
}

fn window_matches_title(win: WindowView<'_>, lowered: &str) -> bool {
    let Some(title) = win.title else {
        return false;
    };
    title
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 4)
        .map(str::to_ascii_lowercase)
        .filter(|w| !TITLE_STOPWORDS.contains(&w.as_str()))
        .any(|word| contains_word(lowered, &word))
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == needle)
}

#[cfg(test)]
mod tests {
    use wingsuit_core::OutputTransform;

    use super::*;

    fn sample_snapshot() -> CompositorSnapshot {
        CompositorSnapshot {
            outputs: vec![
                MonitorGeometry {
                    id: OutputId::new("DP-1").expect("id"),
                    logical_x: 0,
                    logical_y: 0,
                    logical_width: 1920,
                    logical_height: 1080,
                    physical_width: 1920,
                    physical_height: 1080,
                    scale_milli: 1000,
                    transform: OutputTransform::Normal,
                },
                MonitorGeometry {
                    id: OutputId::new("DP-2").expect("id"),
                    logical_x: 1920,
                    logical_y: 0,
                    logical_width: 3072,
                    logical_height: 1728,
                    physical_width: 3840,
                    physical_height: 2160,
                    scale_milli: 1250,
                    transform: OutputTransform::Normal,
                },
            ],
            workspaces: vec![
                CompositorWorkspace {
                    id: 1,
                    output: OutputId::new("DP-1"),
                    is_active: true,
                    is_focused: false,
                },
                CompositorWorkspace {
                    id: 2,
                    output: OutputId::new("DP-2"),
                    is_active: true,
                    is_focused: true,
                },
            ],
            windows: vec![CompositorWindow {
                id: 1,
                title: Some("Docs - Mozilla Firefox".into()),
                app_id: Some("org.mozilla.firefox".into()),
                workspace_id: Some(1),
                is_focused: false,
            }],
            focused_output: OutputId::new("DP-2"),
        }
    }

    #[test]
    fn detects_compositor_priority_niri_then_hyprland() {
        assert_eq!(
            detect_compositor_from_availability(true, true),
            Some(CompositorKind::Niri)
        );
        assert_eq!(
            detect_compositor_from_availability(false, true),
            Some(CompositorKind::Hyprland)
        );
        assert_eq!(detect_compositor_from_availability(false, false), None);
    }

    #[test]
    fn distinguishes_strong_local_match_from_focused_fallback() {
        let snap = sample_snapshot();
        let explicit = route_instruction_to_monitor(&snap, "click DP-1").expect("explicit");
        assert!(is_strong_local_match(&explicit));

        let directional =
            route_instruction_to_monitor(&snap, "look at right monitor").expect("right");
        assert!(is_strong_local_match(&directional));

        let window = route_instruction_to_monitor(&snap, "open tab in firefox").expect("firefox");
        assert!(is_strong_local_match(&window));

        let focused = route_instruction_to_monitor(&snap, "scroll down").expect("focused");
        assert_eq!(focused.reason, "focused output");
        assert!(!is_strong_local_match(&focused));
    }

    #[test]
    fn compositor_window_debug_redacts_title() {
        let win = CompositorWindow {
            id: 42,
            title: Some("Confidential Payroll".into()),
            app_id: Some("libreoffice".into()),
            workspace_id: Some(1),
            is_focused: true,
        };
        let dbg = format!("{win:?}");
        assert!(!dbg.contains("Confidential Payroll"));
        assert!(dbg.contains("<redacted>"));
    }
}
