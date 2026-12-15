//! Read-only environment diagnostics for `wingsuit doctor`.
//!
//! Probes Wayland compositor globals, `xdg-desktop-portal` `ScreenCast` metadata, Niri overlay
//! rules, runtime directory paths, and credential presence (names only — never secret values).
//! The evaluation logic is kept pure behind [`DoctorSnapshot`] so automated tests never touch
//! a live desktop.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use ashpd::desktop::screencast::{CursorMode, Screencast, SourceType};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::{Connection, Dispatch, QueueHandle, protocol::wl_registry};

use crate::cuda_compiled;
use crate::daemon::default_socket_path;
use crate::desktop::OVERLAY_NAMESPACE;

/// Severity outcome of a single diagnostic check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    /// Requirement is satisfied.
    Ok,
    /// Optional or degraded capability — Wingsuit can still run with reduced functionality.
    Warn,
    /// Blocking issue for live desktop execution.
    Fail,
}

impl CheckStatus {
    /// Short ASCII badge printed beside each check line.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Ok => "[ok]",
            Self::Warn => "[warn]",
            Self::Fail => "[fail]",
        }
    }
}

/// One diagnostic line produced by [`evaluate_report`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorCheck {
    pub name: &'static str,
    pub status: CheckStatus,
    pub detail: String,
    pub hint: Option<String>,
}

/// Complete report rendered by `wingsuit doctor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorReport {
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    /// Returns `true` when any check has [`CheckStatus::Fail`].
    #[must_use]
    pub fn has_failures(&self) -> bool {
        self.checks.iter().any(|c| c.status == CheckStatus::Fail)
    }

    /// Formats the report as a concise, human-readable terminal checklist.
    #[must_use]
    pub fn format_plain(&self) -> String {
        let mut out = String::new();
        for check in &self.checks {
            let _ = writeln!(
                out,
                "{} {}: {}",
                check.status.badge(),
                check.name,
                check.detail
            );
            if let Some(hint) = &check.hint {
                let _ = writeln!(out, "       fix: {hint}");
            }
        }
        out.trim_end().to_owned()
    }
}

/// Advertised Wayland global interfaces relevant to Wingsuit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WaylandGlobals {
    pub interfaces: BTreeSet<String>,
}

impl WaylandGlobals {
    /// Returns `true` if the compositor advertises `interface`.
    #[must_use]
    pub fn has(&self, interface: &str) -> bool {
        self.interfaces.contains(interface)
    }
}

/// Read-only probe summary of `org.freedesktop.portal.ScreenCast`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PortalProbe {
    pub supports_monitor: bool,
    pub supports_metadata_cursor: bool,
}

/// Read-only presence check for Gemini credentials (never holds secret values).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CredentialProbe {
    /// `GEMINI_API_KEY` environment variable is set and non-empty.
    EnvVarSet,
    /// `GEMINI_API_KEY_FILE` is set and the referenced file exists.
    KeyFileExists(PathBuf),
    /// `GEMINI_API_KEY_FILE` is set but the referenced file is missing.
    KeyFileMissing(PathBuf),
    /// Neither `GEMINI_API_KEY` nor `GEMINI_API_KEY_FILE` is set in this shell.
    NotSet,
}

/// Result of inspecting `~/.config/niri/config.kdl` when running under Niri.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NiriRuleProbe {
    /// Not running under Niri (`NIRI_SOCKET` unset and `XDG_CURRENT_DESKTOP` not Niri).
    NotNiri,
    /// Found a `block-out-from` rule referencing `wingsuit-overlay`.
    RuleFound(PathBuf),
    /// Config file exists but no `wingsuit-overlay` screencast block-out rule was found.
    RuleMissing(PathBuf),
    /// Running under Niri, but `~/.config/niri/config.kdl` was not found (e.g., Nix-managed).
    ConfigNotFound(PathBuf),
}

/// Collected environment observations evaluated purely by [`evaluate_report`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorSnapshot {
    pub cuda_compiled: bool,
    pub wayland_display: Option<String>,
    pub desktop_label: Option<String>,
    pub runtime_dir_exists: bool,
    pub socket_path: PathBuf,
    pub daemon_socket_present: bool,
    pub wayland_globals: Result<WaylandGlobals, String>,
    pub screencast_portal: Result<PortalProbe, String>,
    pub niri_rule: NiriRuleProbe,
    pub gemini_credential: CredentialProbe,
}

/// Purely evaluates a [`DoctorSnapshot`] into a structured [`DoctorReport`].
#[must_use]
pub fn evaluate_report(snapshot: &DoctorSnapshot) -> DoctorReport {
    let mut checks = vec![
        check_build(snapshot),
        check_wayland_session(snapshot),
        check_overlay_global(snapshot),
        check_virtual_input_globals(snapshot),
        check_screencast_portal(snapshot),
        check_runtime_socket(snapshot),
        check_gemini_credential(snapshot),
    ];
    if let Some(niri_check) = check_niri_rule(snapshot) {
        checks.push(niri_check);
    }
    DoctorReport { checks }
}

/// Collects live read-only diagnostics on the current host and evaluates them.
pub async fn run_live_doctor() -> DoctorReport {
    let snapshot = collect_live_snapshot().await;
    evaluate_report(&snapshot)
}

async fn collect_live_snapshot() -> DoctorSnapshot {
    let wayland_display = env::var("WAYLAND_DISPLAY").ok().filter(|v| !v.is_empty());
    let desktop_label = detect_desktop_label();
    let runtime_dir_exists = env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .is_some_and(|dir| dir.is_dir());
    let socket_path = default_socket_path();
    let daemon_socket_present = socket_path.exists();
    let wayland_globals = probe_wayland_globals();
    let screencast_portal = probe_screencast_portal().await;
    let niri_rule = probe_niri_rule(is_niri_session(desktop_label.as_deref()));
    let gemini_credential = probe_gemini_credential();

    DoctorSnapshot {
        cuda_compiled: cuda_compiled(),
        wayland_display,
        desktop_label,
        runtime_dir_exists,
        socket_path,
        daemon_socket_present,
        wayland_globals,
        screencast_portal,
        niri_rule,
        gemini_credential,
    }
}

fn check_build(snapshot: &DoctorSnapshot) -> DoctorCheck {
    let accel = if snapshot.cuda_compiled {
        "cuda"
    } else {
        "cpu"
    };
    DoctorCheck {
        name: "build",
        status: CheckStatus::Ok,
        detail: format!(
            "wingsuit {} (acceleration={accel})",
            env!("CARGO_PKG_VERSION")
        ),
        hint: None,
    }
}

fn check_wayland_session(snapshot: &DoctorSnapshot) -> DoctorCheck {
    let Some(display) = &snapshot.wayland_display else {
        return DoctorCheck {
            name: "wayland",
            status: CheckStatus::Fail,
            detail: "WAYLAND_DISPLAY is not set".into(),
            hint: Some("Run inside a Wayland compositor session (Niri or Hyprland).".into()),
        };
    };
    let desktop = snapshot.desktop_label.as_deref().unwrap_or("unknown");
    match &snapshot.wayland_globals {
        Ok(g) if g.has("wl_shm") && g.has("wl_seat") => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Ok,
            detail: format!("connected to {display} (compositor={desktop})"),
            hint: None,
        },
        Ok(_) => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Warn,
            detail: format!("connected to {display} but missing wl_shm or wl_seat"),
            hint: Some("Verify your compositor exposes wl_shm and wl_seat globals.".into()),
        },
        Err(err) => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Fail,
            detail: format!("failed to connect to {display}: {err}"),
            hint: Some("Verify WAYLAND_DISPLAY points to an active compositor socket.".into()),
        },
    }
}

fn check_overlay_global(snapshot: &DoctorSnapshot) -> DoctorCheck {
    match &snapshot.wayland_globals {
        Ok(g) if g.has("zwlr_layer_shell_v1") => DoctorCheck {
            name: "overlay",
            status: CheckStatus::Ok,
            detail: "zwlr_layer_shell_v1 advertised (click-through overlay available)".into(),
            hint: None,
        },
        Ok(_) => DoctorCheck {
            name: "overlay",
            status: CheckStatus::Warn,
            detail: "zwlr_layer_shell_v1 not advertised (will fall back to no-op overlay)".into(),
            hint: Some(
                "Use Niri, Hyprland, or another wlr-layer-shell compositor for HUD overlays."
                    .into(),
            ),
        },
        Err(_) => DoctorCheck {
            name: "overlay",
            status: CheckStatus::Warn,
            detail: "skipped (Wayland compositor unreachable)".into(),
            hint: None,
        },
    }
}

fn check_virtual_input_globals(snapshot: &DoctorSnapshot) -> DoctorCheck {
    let Ok(g) = &snapshot.wayland_globals else {
        return DoctorCheck {
            name: "virtual-input",
            status: CheckStatus::Warn,
            detail: "skipped (Wayland compositor unreachable)".into(),
            hint: None,
        };
    };
    let has_pointer = g.has("zwlr_virtual_pointer_manager_v1");
    let has_keyboard = g.has("zwp_virtual_keyboard_manager_v1");
    if has_pointer && has_keyboard {
        return DoctorCheck {
            name: "virtual-input",
            status: CheckStatus::Ok,
            detail: "zwlr_virtual_pointer_v1 + zwp_virtual_keyboard_v1 advertised (--armed ready)"
                .into(),
            hint: None,
        };
    }
    DoctorCheck {
        name: "virtual-input",
        status: CheckStatus::Warn,
        detail: format!(
            "virtual_pointer={has_pointer} virtual_keyboard={has_keyboard} (dry-run works; --armed unavailable)"
        ),
        hint: Some("Use Niri or Hyprland for native Wayland virtual input protocols.".into()),
    }
}

fn check_screencast_portal(snapshot: &DoctorSnapshot) -> DoctorCheck {
    match &snapshot.screencast_portal {
        Ok(p) if p.supports_monitor && p.supports_metadata_cursor => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Ok,
            detail: "org.freedesktop.portal.ScreenCast reachable (Monitor + CursorMode::Metadata)".into(),
            hint: None,
        },
        Ok(p) if p.supports_monitor => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Warn,
            detail: "ScreenCast portal reachable, but CursorMode::Metadata not advertised".into(),
            hint: Some("Ensure xdg-desktop-portal-gnome (for Niri) and PipeWire are up to date for cursor-drift takeover.".into()),
        },
        Ok(_) => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Fail,
            detail: "ScreenCast portal does not advertise Monitor capture".into(),
            hint: Some("Verify xdg-desktop-portal and its compositor backend are running.".into()),
        },
        Err(err) => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Fail,
            detail: format!("org.freedesktop.portal.ScreenCast unreachable: {err}"),
            hint: Some("Ensure xdg-desktop-portal and xdg-desktop-portal-gnome / -hyprland are running on your user D-Bus session.".into()),
        },
    }
}

fn check_runtime_socket(snapshot: &DoctorSnapshot) -> DoctorCheck {
    if !snapshot.runtime_dir_exists {
        return DoctorCheck {
            name: "control-socket",
            status: CheckStatus::Warn,
            detail: format!(
                "XDG_RUNTIME_DIR missing; falling back to {}",
                snapshot.socket_path.display()
            ),
            hint: Some("Set XDG_RUNTIME_DIR or pass --socket explicitly.".into()),
        };
    }
    let state = if snapshot.daemon_socket_present {
        "socket present"
    } else {
        "no daemon running"
    };
    DoctorCheck {
        name: "control-socket",
        status: CheckStatus::Ok,
        detail: format!("{} ({state})", snapshot.socket_path.display()),
        hint: None,
    }
}

fn check_gemini_credential(snapshot: &DoctorSnapshot) -> DoctorCheck {
    match &snapshot.gemini_credential {
        CredentialProbe::EnvVarSet => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Ok,
            detail: "GEMINI_API_KEY set in environment (value redacted)".into(),
            hint: None,
        },
        CredentialProbe::KeyFileExists(path) => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Ok,
            detail: format!("GEMINI_API_KEY_FILE found at {}", path.display()),
            hint: None,
        },
        CredentialProbe::KeyFileMissing(path) => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Fail,
            detail: format!("GEMINI_API_KEY_FILE points to missing file {}", path.display()),
            hint: Some("Fix GEMINI_API_KEY_FILE or run with --demo for offline smoke testing.".into()),
        },
        CredentialProbe::NotSet => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Warn,
            detail: "GEMINI_API_KEY not set in this shell (fine for `wingsuit run --demo`)".into(),
            hint: Some("Run `secretspec run --profile live -- wingsuit run` or export GEMINI_API_KEY / GEMINI_API_KEY_FILE for live Gemini.".into()),
        },
    }
}

fn check_niri_rule(snapshot: &DoctorSnapshot) -> Option<DoctorCheck> {
    match &snapshot.niri_rule {
        NiriRuleProbe::NotNiri => None,
        NiriRuleProbe::RuleFound(path) => Some(DoctorCheck {
            name: "niri-overlay-rule",
            status: CheckStatus::Ok,
            detail: format!(
                "found `{OVERLAY_NAMESPACE}` screencast hide rule in {}",
                path.display()
            ),
            hint: None,
        }),
        NiriRuleProbe::RuleMissing(path) => Some(DoctorCheck {
            name: "niri-overlay-rule",
            status: CheckStatus::Warn,
            detail: format!(
                "no `{OVERLAY_NAMESPACE}` block-out rule found in {}",
                path.display()
            ),
            hint: Some(format!(
                "Add `layer-rule {{ match namespace=\"^{OVERLAY_NAMESPACE}$\"; block-out-from \"screencast\" kind=\"hide\"; }}` to Niri config."
            )),
        }),
        NiriRuleProbe::ConfigNotFound(path) => Some(DoctorCheck {
            name: "niri-overlay-rule",
            status: CheckStatus::Warn,
            detail: format!(
                "Niri active, but {} not found (may be Nix-managed elsewhere)",
                path.display()
            ),
            hint: Some(format!(
                "Ensure your Niri config includes `layer-rule {{ match namespace=\"^{OVERLAY_NAMESPACE}$\"; block-out-from \"screencast\" kind=\"hide\"; }}`."
            )),
        }),
    }
}

fn detect_desktop_label() -> Option<String> {
    if let Ok(val) = env::var("XDG_CURRENT_DESKTOP")
        && !val.trim().is_empty()
    {
        return Some(val);
    }
    if env::var_os("NIRI_SOCKET").is_some() {
        return Some("niri".into());
    }
    None
}

fn is_niri_session(desktop_label: Option<&str>) -> bool {
    env::var_os("NIRI_SOCKET").is_some()
        || desktop_label.is_some_and(|d| d.to_ascii_lowercase().contains("niri"))
}

fn niri_config_path() -> PathBuf {
    if let Some(xdg) = env::var_os("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join("niri/config.kdl");
    }
    if let Some(home) = env::var_os("HOME") {
        return PathBuf::from(home).join(".config/niri/config.kdl");
    }
    PathBuf::from(".config/niri/config.kdl")
}

fn probe_niri_rule(is_niri: bool) -> NiriRuleProbe {
    if !is_niri {
        return NiriRuleProbe::NotNiri;
    }
    let path = niri_config_path();
    probe_niri_rule_at(&path)
}

fn probe_niri_rule_at(path: &Path) -> NiriRuleProbe {
    let Ok(contents) = fs::read_to_string(path) else {
        return NiriRuleProbe::ConfigNotFound(path.to_path_buf());
    };
    if contents.contains(OVERLAY_NAMESPACE) && contents.contains("block-out-from") {
        NiriRuleProbe::RuleFound(path.to_path_buf())
    } else {
        NiriRuleProbe::RuleMissing(path.to_path_buf())
    }
}

fn probe_gemini_credential() -> CredentialProbe {
    if env::var_os("GEMINI_API_KEY").is_some_and(|v| !v.is_empty()) {
        return CredentialProbe::EnvVarSet;
    }
    if let Some(path) = env::var_os("GEMINI_API_KEY_FILE").map(PathBuf::from) {
        if path.is_file() {
            return CredentialProbe::KeyFileExists(path);
        }
        return CredentialProbe::KeyFileMissing(path);
    }
    CredentialProbe::NotSet
}

struct RegistryProbeState;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for RegistryProbeState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        _event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

fn probe_wayland_globals() -> Result<WaylandGlobals, String> {
    let conn = Connection::connect_to_env().map_err(|err| err.to_string())?;
    let (globals, _queue) =
        registry_queue_init::<RegistryProbeState>(&conn).map_err(|err| err.to_string())?;
    let interfaces = globals
        .contents()
        .clone_list()
        .into_iter()
        .map(|g| g.interface)
        .collect();
    Ok(WaylandGlobals { interfaces })
}

async fn probe_screencast_portal() -> Result<PortalProbe, String> {
    let portal = Screencast::new().await.map_err(|err| err.to_string())?;
    let sources = portal
        .available_source_types()
        .await
        .map_err(|err| err.to_string())?;
    let cursors = portal
        .available_cursor_modes()
        .await
        .map_err(|err| err.to_string())?;
    Ok(PortalProbe {
        supports_monitor: sources.contains(SourceType::MONITOR),
        supports_metadata_cursor: cursors.contains(CursorMode::METADATA),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy_niri_snapshot() -> DoctorSnapshot {
        DoctorSnapshot {
            cuda_compiled: false,
            wayland_display: Some("wayland-1".into()),
            desktop_label: Some("niri".into()),
            runtime_dir_exists: true,
            socket_path: PathBuf::from("/run/user/1000/wingsuit/control.sock"),
            daemon_socket_present: false,
            wayland_globals: Ok(WaylandGlobals {
                interfaces: [
                    "zwlr_layer_shell_v1",
                    "zwlr_virtual_pointer_manager_v1",
                    "zwp_virtual_keyboard_manager_v1",
                    "wl_seat",
                    "wl_shm",
                ]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            }),
            screencast_portal: Ok(PortalProbe {
                supports_monitor: true,
                supports_metadata_cursor: true,
            }),
            niri_rule: NiriRuleProbe::RuleFound(PathBuf::from(
                "/home/user/.config/niri/config.kdl",
            )),
            gemini_credential: CredentialProbe::EnvVarSet,
        }
    }

    #[test]
    fn healthy_niri_snapshot_has_zero_failures_or_warnings() {
        let report = evaluate_report(&healthy_niri_snapshot());
        assert!(!report.has_failures());
        assert!(report.checks.iter().all(|c| c.status == CheckStatus::Ok));
        let rendered = report.format_plain();
        assert!(rendered.contains("zwlr_layer_shell_v1"));
        assert!(rendered.contains("wingsuit-overlay"));
    }

    #[test]
    fn missing_key_is_warning_so_demo_mode_remains_ready() {
        let mut snap = healthy_niri_snapshot();
        snap.gemini_credential = CredentialProbe::NotSet;
        let report = evaluate_report(&snap);

        assert!(!report.has_failures());
        let key_check = report
            .checks
            .iter()
            .find(|c| c.name == "gemini-key")
            .expect("gemini-key check");
        assert_eq!(key_check.status, CheckStatus::Warn);
        assert!(key_check.detail.contains("--demo"));
    }

    #[test]
    fn missing_wayland_and_portal_report_actionable_failures() {
        let mut snap = healthy_niri_snapshot();
        snap.wayland_display = None;
        snap.wayland_globals = Err("no display".into());
        snap.screencast_portal = Err("dbus unavailable".into());
        snap.niri_rule = NiriRuleProbe::NotNiri;

        let report = evaluate_report(&snap);
        assert!(report.has_failures());
        assert!(report.checks.iter().all(|c| c.name != "niri-overlay-rule"));
        let rendered = report.format_plain();
        assert!(rendered.contains("[fail] wayland"));
        assert!(rendered.contains("[fail] screencast-portal"));
    }

    #[test]
    fn missing_niri_overlay_rule_emits_fix_hint() {
        let mut snap = healthy_niri_snapshot();
        snap.niri_rule =
            NiriRuleProbe::RuleMissing(PathBuf::from("/home/u/.config/niri/config.kdl"));

        let report = evaluate_report(&snap);
        assert!(!report.has_failures());
        let rendered = report.format_plain();
        assert!(rendered.contains("block-out-from \"screencast\" kind=\"hide\""));
    }
}
