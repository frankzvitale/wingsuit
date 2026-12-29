//! Read-only environment diagnostics for `wingsuit doctor`.
//!
//! Probes Wayland compositor globals, `xdg-desktop-portal` `ScreenCast` metadata, Niri overlay
//! rules, control socket health, and credential presence (names only — never secret values).
//! Evaluation stays pure behind [`DoctorSnapshot`] so automated tests never touch a live desktop.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use ashpd::desktop::remote_desktop::{DeviceType, RemoteDesktop};
use ashpd::desktop::screencast::{CursorMode, Screencast, SourceType};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::{Connection, Dispatch, QueueHandle, protocol::wl_registry};

use crate::cuda_compiled;
use crate::daemon::{ControlRequest, send_control_request};
use crate::desktop::OVERLAY_NAMESPACE;
use crate::inference::{SecretKey, SecretPresence};
use crate::voice::{OrtRuntimeStatus, VoiceModelInventory, probe_onnx_runtime, resolve_model_dir};

const VOICE_MODELS_FETCH_HINT: &str =
    "Run `wingsuit models fetch` to download Silero VAD v5 + Parakeet TDT v3 ONNX models.";

const NIRI_OVERLAY_RULE_SNIPPET: &str = r#"layer-rule { match namespace="^wingsuit-overlay$"; block-out-from "screencast" kind="hide"; }"#;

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

/// Outcome of probing the active Wayland compositor registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaylandProbe {
    /// `WAYLAND_DISPLAY` is not set in this environment.
    NoDisplayEnv,
    /// Connected to `display` and listed advertised globals.
    Connected {
        display: String,
        desktop: Option<String>,
        globals: WaylandGlobals,
    },
    /// `WAYLAND_DISPLAY` was set, but connecting or listing globals failed.
    ConnectFailed { display: String, error: String },
}

/// Read-only probe outcome for `org.freedesktop.portal.ScreenCast`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortalProbe {
    /// Portal answered with advertised source types and cursor modes.
    Available {
        supports_monitor: bool,
        supports_metadata_cursor: bool,
    },
    /// Portal D-Bus proxy or properties were unreachable.
    Unavailable(String),
}

/// Read-only probe outcome for `org.freedesktop.portal.RemoteDesktop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteDesktopProbe {
    /// Portal answered with interface version and advertised device types.
    Available {
        version: u32,
        supports_keyboard: bool,
        supports_pointer: bool,
    },
    /// Portal D-Bus proxy or properties were unreachable.
    Unavailable(String),
}

/// Read-only status of the configured UNIX control socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlSocketProbe {
    /// A running Wingsuit daemon answered `Status` on this socket.
    Listening,
    /// Socket path exists on disk, but no daemon answered `Status`.
    StaleSocket,
    /// Socket path does not exist (no daemon currently running).
    NoDaemon,
}

/// Result of inspecting `~/.config/niri/config.kdl` when running under Niri.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NiriRuleProbe {
    /// Not running under Niri (`NIRI_SOCKET` unset and `XDG_CURRENT_DESKTOP` not Niri).
    NotNiri,
    /// Found a `layer-rule` hiding `wingsuit-overlay` from screencasts with `kind="hide"`.
    RuleFound(PathBuf),
    /// Config file exists, but no matching `layer-rule` with `kind="hide"` was found.
    RuleMissing(PathBuf),
    /// Running under Niri, but the standard config path was not found (e.g., Nix-managed).
    ConfigNotFound(PathBuf),
}

/// Read-only probe outcome for local ONNX voice models (`Silero VAD` + `Parakeet TDT`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceModelsProbe {
    /// Required Parakeet TDT files are present and non-empty in `dir`.
    Ready { dir: PathBuf, has_silero_vad: bool },
    /// Resolved directory (if any) is missing one or more local model files.
    Missing {
        dir: Option<PathBuf>,
        missing: Vec<&'static str>,
    },
}

/// Collected environment observations evaluated purely by [`evaluate_report`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoctorSnapshot {
    pub cuda_compiled: bool,
    pub runtime_dir_exists: bool,
    pub socket_path: PathBuf,
    pub socket_probe: ControlSocketProbe,
    pub wayland: WaylandProbe,
    pub screencast_portal: PortalProbe,
    pub remote_desktop_portal: RemoteDesktopProbe,
    pub niri_rule: NiriRuleProbe,
    pub gemini_credential: SecretPresence,
    pub ort_runtime: OrtRuntimeStatus,
    pub voice_models: VoiceModelsProbe,
}

/// Purely evaluates a [`DoctorSnapshot`] into a structured [`DoctorReport`].
#[must_use]
pub fn evaluate_report(snapshot: &DoctorSnapshot) -> DoctorReport {
    let mut checks = vec![
        check_build(snapshot),
        check_wayland_session(&snapshot.wayland),
        check_overlay_global(&snapshot.wayland),
        check_virtual_input_globals(&snapshot.wayland, &snapshot.remote_desktop_portal),
        check_remote_desktop_portal(&snapshot.wayland, &snapshot.remote_desktop_portal),
        check_screencast_portal(&snapshot.screencast_portal),
        check_runtime_socket(snapshot),
        check_gemini_credential(&snapshot.gemini_credential),
        check_onnx_runtime(&snapshot.ort_runtime),
        check_voice_models(&snapshot.voice_models),
    ];
    if let Some(niri_check) = check_niri_rule(&snapshot.niri_rule) {
        checks.push(niri_check);
    }
    DoctorReport { checks }
}

/// Collects live read-only diagnostics on the current host and evaluates them.
pub async fn run_live_doctor(socket_path: &Path) -> DoctorReport {
    let snapshot = collect_live_snapshot(socket_path).await;
    evaluate_report(&snapshot)
}

async fn collect_live_snapshot(socket_path: &Path) -> DoctorSnapshot {
    let desktop_label = detect_desktop_label();
    let runtime_dir_exists = env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .is_some_and(|dir| dir.is_dir());
    let socket_probe = probe_control_socket(socket_path).await;
    let wayland = probe_wayland(desktop_label.clone());
    let screencast_portal = probe_screencast_portal().await;
    let remote_desktop_portal = probe_remote_desktop_portal().await;
    let niri_rule = probe_niri_rule(is_niri_session(desktop_label.as_deref()));
    let gemini_credential = SecretKey::probe_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE");
    let ort_runtime = probe_onnx_runtime();
    let voice_models = probe_voice_models();

    DoctorSnapshot {
        cuda_compiled: cuda_compiled(),
        runtime_dir_exists,
        socket_path: socket_path.to_path_buf(),
        socket_probe,
        wayland,
        screencast_portal,
        remote_desktop_portal,
        niri_rule,
        gemini_credential,
        ort_runtime,
        voice_models,
    }
}

fn check_voice_models(probe: &VoiceModelsProbe) -> DoctorCheck {
    match probe {
        VoiceModelsProbe::Ready {
            dir,
            has_silero_vad: true,
        } => DoctorCheck {
            name: "voice-models",
            status: CheckStatus::Ok,
            detail: format!("Silero VAD v5 + Parakeet TDT v3 ready ({})", dir.display()),
            hint: None,
        },
        VoiceModelsProbe::Ready {
            dir,
            has_silero_vad: false,
        } => DoctorCheck {
            name: "voice-models",
            status: CheckStatus::Warn,
            detail: format!(
                "Parakeet TDT v3 ready in {}, but silero_vad.onnx missing (using RMS VAD fallback)",
                dir.display()
            ),
            hint: Some(VOICE_MODELS_FETCH_HINT.into()),
        },
        VoiceModelsProbe::Missing {
            dir: Some(dir),
            missing,
        } => DoctorCheck {
            name: "voice-models",
            status: CheckStatus::Warn,
            detail: format!(
                "missing local voice model(s) [{}] in {} (fine for text mode; needed for `--voice`)",
                missing.join(", "),
                dir.display()
            ),
            hint: Some(VOICE_MODELS_FETCH_HINT.into()),
        },
        VoiceModelsProbe::Missing { dir: None, missing } => DoctorCheck {
            name: "voice-models",
            status: CheckStatus::Warn,
            detail: format!(
                "unable to resolve voice model directory; missing [{}] (fine for text mode; needed for `--voice`)",
                missing.join(", ")
            ),
            hint: Some(VOICE_MODELS_FETCH_HINT.into()),
        },
    }
}

fn probe_voice_models() -> VoiceModelsProbe {
    probe_voice_models_for_dir(resolve_model_dir(None))
}

fn probe_voice_models_for_dir(dir: Option<PathBuf>) -> VoiceModelsProbe {
    let Some(dir) = dir else {
        return VoiceModelsProbe::Missing {
            dir: None,
            missing: vec![
                "encoder-model.onnx",
                "decoder_joint-model.onnx",
                "vocab.txt",
                "silero_vad.onnx",
            ],
        };
    };
    let inv = VoiceModelInventory::from_dir(&dir);
    let mut missing = Vec::new();
    if inv.encoder.is_none() {
        missing.push("encoder-model.onnx");
    }
    if inv.decoder_joint.is_none() {
        missing.push("decoder_joint-model.onnx");
    }
    if inv.vocab.is_none() {
        missing.push("vocab.txt");
    }
    if missing.is_empty() {
        return VoiceModelsProbe::Ready {
            dir,
            has_silero_vad: inv.silero_vad.is_some(),
        };
    }
    if inv.silero_vad.is_none() {
        missing.push("silero_vad.onnx");
    }
    VoiceModelsProbe::Missing {
        dir: Some(dir),
        missing,
    }
}

fn check_onnx_runtime(ort: &OrtRuntimeStatus) -> DoctorCheck {
    match ort {
        OrtRuntimeStatus::Configured(path) => DoctorCheck {
            name: "onnxruntime",
            status: CheckStatus::Ok,
            detail: format!("ORT_DYLIB_PATH ready ({})", path.display()),
            hint: None,
        },
        OrtRuntimeStatus::MissingPath(path) => DoctorCheck {
            name: "onnxruntime",
            status: CheckStatus::Warn,
            detail: format!(
                "ORT_DYLIB_PATH points to missing library ({})",
                path.display()
            ),
            hint: Some(
                "Run via `nix run .#default` or `devenv shell` so ORT_DYLIB_PATH points to libonnxruntime.so."
                    .into(),
            ),
        },
        OrtRuntimeStatus::Unset => DoctorCheck {
            name: "onnxruntime",
            status: CheckStatus::Warn,
            detail: "ORT_DYLIB_PATH unset (fine for text mode; needed for `--voice`)".into(),
            hint: Some(
                "Run via `nix run .#default` / `.#wingsuit-cuda` or set ORT_DYLIB_PATH for local voice ASR."
                    .into(),
            ),
        },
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

fn check_wayland_session(wayland: &WaylandProbe) -> DoctorCheck {
    match wayland {
        WaylandProbe::NoDisplayEnv => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Fail,
            detail: "WAYLAND_DISPLAY is not set".into(),
            hint: Some("Run inside a Wayland compositor session (Niri or Hyprland).".into()),
        },
        WaylandProbe::Connected {
            display,
            desktop,
            globals,
        } if globals.has("wl_shm") && globals.has("wl_seat") => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Ok,
            detail: format!(
                "connected to {display} (compositor={})",
                desktop.as_deref().unwrap_or("unknown")
            ),
            hint: None,
        },
        WaylandProbe::Connected { display, .. } => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Warn,
            detail: format!("connected to {display} but missing wl_shm or wl_seat"),
            hint: Some("Verify your compositor exposes wl_shm and wl_seat globals.".into()),
        },
        WaylandProbe::ConnectFailed { display, error } => DoctorCheck {
            name: "wayland",
            status: CheckStatus::Fail,
            detail: format!("failed to connect to {display}: {error}"),
            hint: Some("Verify WAYLAND_DISPLAY points to an active compositor socket.".into()),
        },
    }
}

fn check_overlay_global(wayland: &WaylandProbe) -> DoctorCheck {
    match wayland {
        WaylandProbe::Connected { globals, .. } if globals.has("zwlr_layer_shell_v1") => {
            DoctorCheck {
                name: "overlay",
                status: CheckStatus::Ok,
                detail: "zwlr_layer_shell_v1 advertised (click-through overlay available)".into(),
                hint: None,
            }
        }
        WaylandProbe::Connected { .. } => DoctorCheck {
            name: "overlay",
            status: CheckStatus::Warn,
            detail: "zwlr_layer_shell_v1 not advertised (will fall back to no-op overlay)".into(),
            hint: Some(
                "Use Niri, Hyprland, or another wlr-layer-shell compositor for click-through overlays."
                    .into(),
            ),
        },
        WaylandProbe::NoDisplayEnv | WaylandProbe::ConnectFailed { .. } => DoctorCheck {
            name: "overlay",
            status: CheckStatus::Warn,
            detail: "skipped (Wayland compositor unreachable)".into(),
            hint: None,
        },
    }
}

fn has_native_virtual_input(wayland: &WaylandProbe) -> bool {
    matches!(
        wayland,
        WaylandProbe::Connected { globals, .. }
            if globals.has("zwlr_virtual_pointer_manager_v1")
                && globals.has("zwp_virtual_keyboard_manager_v1")
    )
}

const fn remote_desktop_eis_ready(portal: &RemoteDesktopProbe) -> bool {
    matches!(
        portal,
        RemoteDesktopProbe::Available {
            version,
            supports_keyboard: true,
            supports_pointer: true,
        } if *version >= 2
    )
}

fn check_virtual_input_globals(
    wayland: &WaylandProbe,
    remote_desktop: &RemoteDesktopProbe,
) -> DoctorCheck {
    let WaylandProbe::Connected { globals, .. } = wayland else {
        return DoctorCheck {
            name: "virtual-input",
            status: CheckStatus::Warn,
            detail: "skipped (Wayland compositor unreachable)".into(),
            hint: None,
        };
    };
    let has_pointer = globals.has("zwlr_virtual_pointer_manager_v1");
    let has_keyboard = globals.has("zwp_virtual_keyboard_manager_v1");
    if has_pointer && has_keyboard {
        return DoctorCheck {
            name: "virtual-input",
            status: CheckStatus::Ok,
            detail: "zwlr_virtual_pointer_v1 + zwp_virtual_keyboard_v1 advertised (--armed ready)"
                .into(),
            hint: None,
        };
    }
    if remote_desktop_eis_ready(remote_desktop) {
        return DoctorCheck {
            name: "virtual-input",
            status: CheckStatus::Warn,
            detail: format!(
                "virtual_pointer={has_pointer} virtual_keyboard={has_keyboard} (native Wayland virtual-input absent; RemoteDesktop/EIS fallback ready for --armed)"
            ),
            hint: None,
        };
    }
    DoctorCheck {
        name: "virtual-input",
        status: CheckStatus::Warn,
        detail: format!(
            "virtual_pointer={has_pointer} virtual_keyboard={has_keyboard} (dry-run works; --armed unavailable)"
        ),
        hint: Some(
            "Use Niri or Hyprland for native Wayland virtual input, or xdg-desktop-portal RemoteDesktop v2+ (Plasma/GNOME) for EIS."
                .into(),
        ),
    }
}

fn check_remote_desktop_portal(wayland: &WaylandProbe, portal: &RemoteDesktopProbe) -> DoctorCheck {
    match portal {
        RemoteDesktopProbe::Available {
            version,
            supports_keyboard: true,
            supports_pointer: true,
        } if *version >= 2 => DoctorCheck {
            name: "remote-desktop",
            status: CheckStatus::Ok,
            detail: format!(
                "org.freedesktop.portal.RemoteDesktop v{version} reachable (Keyboard + Pointer + EIS)"
            ),
            hint: None,
        },
        RemoteDesktopProbe::Available {
            version,
            supports_keyboard,
            supports_pointer,
        } => DoctorCheck {
            name: "remote-desktop",
            status: CheckStatus::Warn,
            detail: format!(
                "org.freedesktop.portal.RemoteDesktop v{version} (keyboard={supports_keyboard} pointer={supports_pointer}; need v2+ with Keyboard + Pointer for EIS)"
            ),
            hint: Some(
                "Update xdg-desktop-portal and compositor backend (xdg-desktop-portal-kde / -gnome) for RemoteDesktop v2+ ConnectToEIS."
                    .into(),
            ),
        },
        RemoteDesktopProbe::Unavailable(_) if has_native_virtual_input(wayland) => DoctorCheck {
            name: "remote-desktop",
            status: CheckStatus::Ok,
            detail: "not required (native Wayland virtual-input available)".into(),
            hint: None,
        },
        RemoteDesktopProbe::Unavailable(err) => DoctorCheck {
            name: "remote-desktop",
            status: CheckStatus::Warn,
            detail: format!(
                "org.freedesktop.portal.RemoteDesktop unreachable: {err} (--dry-run works; --armed needs native virtual-input or RemoteDesktop v2+)"
            ),
            hint: Some(
                "Install and run xdg-desktop-portal-kde / xdg-desktop-portal-gnome (v2+) on Plasma/GNOME for --armed EIS input."
                    .into(),
            ),
        },
    }
}

fn check_screencast_portal(portal: &PortalProbe) -> DoctorCheck {
    match portal {
        PortalProbe::Available {
            supports_monitor: true,
            supports_metadata_cursor: true,
        } => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Ok,
            detail: "org.freedesktop.portal.ScreenCast reachable (Monitor + CursorMode::Metadata)"
                .into(),
            hint: None,
        },
        PortalProbe::Available {
            supports_monitor: true,
            supports_metadata_cursor: false,
        } => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Warn,
            detail: "ScreenCast portal reachable, but CursorMode::Metadata not advertised".into(),
            hint: Some(
                "Ensure xdg-desktop-portal-gnome (for Niri) and PipeWire are up to date for cursor-drift takeover."
                    .into(),
            ),
        },
        PortalProbe::Available {
            supports_monitor: false,
            ..
        } => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Fail,
            detail: "ScreenCast portal does not advertise Monitor capture".into(),
            hint: Some("Verify xdg-desktop-portal and its compositor backend are running.".into()),
        },
        PortalProbe::Unavailable(err) => DoctorCheck {
            name: "screencast-portal",
            status: CheckStatus::Fail,
            detail: format!("org.freedesktop.portal.ScreenCast unreachable: {err}"),
            hint: Some(
                "Ensure xdg-desktop-portal and xdg-desktop-portal-gnome / -hyprland are running on your user D-Bus session."
                    .into(),
            ),
        },
    }
}

fn check_runtime_socket(snapshot: &DoctorSnapshot) -> DoctorCheck {
    if !snapshot.runtime_dir_exists {
        return DoctorCheck {
            name: "control-socket",
            status: CheckStatus::Warn,
            detail: format!(
                "XDG_RUNTIME_DIR missing; using {}",
                snapshot.socket_path.display()
            ),
            hint: Some("Set XDG_RUNTIME_DIR or pass --socket explicitly.".into()),
        };
    }
    match snapshot.socket_probe {
        ControlSocketProbe::Listening => DoctorCheck {
            name: "control-socket",
            status: CheckStatus::Ok,
            detail: format!("{} (daemon listening)", snapshot.socket_path.display()),
            hint: None,
        },
        ControlSocketProbe::StaleSocket => DoctorCheck {
            name: "control-socket",
            status: CheckStatus::Warn,
            detail: format!(
                "{} (stale socket file; no daemon responded)",
                snapshot.socket_path.display()
            ),
            hint: Some(
                "Remove the stale socket or start `wingsuit run` (which replaces it).".into(),
            ),
        },
        ControlSocketProbe::NoDaemon => DoctorCheck {
            name: "control-socket",
            status: CheckStatus::Ok,
            detail: format!("{} (no daemon running)", snapshot.socket_path.display()),
            hint: None,
        },
    }
}

fn check_gemini_credential(credential: &SecretPresence) -> DoctorCheck {
    match credential {
        SecretPresence::EnvVarSet => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Ok,
            detail: "GEMINI_API_KEY set in environment (value redacted)".into(),
            hint: None,
        },
        SecretPresence::KeyFileExists(path) => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Ok,
            detail: format!("GEMINI_API_KEY_FILE found at {}", path.display()),
            hint: None,
        },
        SecretPresence::KeyFileMissing(path) => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Fail,
            detail: format!("GEMINI_API_KEY_FILE points to missing file {}", path.display()),
            hint: Some(
                "Fix GEMINI_API_KEY_FILE or run with --demo for offline smoke testing.".into(),
            ),
        },
        SecretPresence::NotSet => DoctorCheck {
            name: "gemini-key",
            status: CheckStatus::Warn,
            detail: "GEMINI_API_KEY not set in this shell (fine for `wingsuit run --demo`)".into(),
            hint: Some(
                "Run `secretspec run --profile live -- wingsuit run` or export GEMINI_API_KEY / GEMINI_API_KEY_FILE for live Gemini."
                    .into(),
            ),
        },
    }
}

fn check_niri_rule(niri_rule: &NiriRuleProbe) -> Option<DoctorCheck> {
    match niri_rule {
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
                "no `{OVERLAY_NAMESPACE}` `kind=\"hide\"` layer-rule found in {}",
                path.display()
            ),
            hint: Some(format!("Add `{NIRI_OVERLAY_RULE_SNIPPET}` to Niri config.")),
        }),
        NiriRuleProbe::ConfigNotFound(path) => Some(DoctorCheck {
            name: "niri-overlay-rule",
            status: CheckStatus::Warn,
            detail: format!(
                "Niri active, but {} not found (may be Nix-managed elsewhere)",
                path.display()
            ),
            hint: Some(format!(
                "Ensure your Niri config includes `{NIRI_OVERLAY_RULE_SNIPPET}`."
            )),
        }),
    }
}

async fn probe_control_socket(socket_path: &Path) -> ControlSocketProbe {
    if !socket_path.exists() {
        return ControlSocketProbe::NoDaemon;
    }
    if send_control_request(socket_path, &ControlRequest::Status)
        .await
        .is_ok()
    {
        ControlSocketProbe::Listening
    } else {
        ControlSocketProbe::StaleSocket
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
    if has_niri_hide_overlay_rule(&contents) {
        NiriRuleProbe::RuleFound(path.to_path_buf())
    } else {
        NiriRuleProbe::RuleMissing(path.to_path_buf())
    }
}

/// Checks whether `kdl` contains an uncommented `layer-rule { ... }` block matching
/// `wingsuit-overlay` with `block-out-from "screencast" kind="hide"`.
fn has_niri_hide_overlay_rule(kdl: &str) -> bool {
    let uncommented = strip_line_comments(kdl);
    let mut rest = uncommented.as_str();
    while let Some(idx) = rest.find("layer-rule") {
        let after = rest.get(idx + "layer-rule".len()..).unwrap_or("");
        let Some((block, tail)) = extract_braced_block(after) else {
            break;
        };
        if block_hides_overlay(block) {
            return true;
        }
        rest = tail;
    }
    false
}

fn strip_line_comments(kdl: &str) -> String {
    let mut out = String::with_capacity(kdl.len());
    for line in kdl.lines() {
        let active = line.split("//").next().unwrap_or("");
        out.push_str(active);
        out.push('\n');
    }
    out
}

fn extract_braced_block(text: &str) -> Option<(&str, &str)> {
    let open = text.find('{')?;
    let mut depth: usize = 0;
    for (offset, ch) in text.get(open..)?.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let block = text.get(open + 1..open + offset)?;
                    let tail = text.get(open + offset + 1..).unwrap_or("");
                    return Some((block, tail));
                }
            }
            _ => {}
        }
    }
    None
}

fn block_hides_overlay(block: &str) -> bool {
    block.contains(OVERLAY_NAMESPACE)
        && block.contains("block-out-from")
        && block.contains("\"screencast\"")
        && block.contains("kind=\"hide\"")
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

fn probe_wayland(desktop: Option<String>) -> WaylandProbe {
    let Some(display) = env::var("WAYLAND_DISPLAY").ok().filter(|v| !v.is_empty()) else {
        return WaylandProbe::NoDisplayEnv;
    };
    let conn = match Connection::connect_to_env() {
        Ok(conn) => conn,
        Err(err) => {
            return WaylandProbe::ConnectFailed {
                display,
                error: err.to_string(),
            };
        }
    };
    let (globals, _queue) = match registry_queue_init::<RegistryProbeState>(&conn) {
        Ok(pair) => pair,
        Err(err) => {
            return WaylandProbe::ConnectFailed {
                display,
                error: err.to_string(),
            };
        }
    };
    let interfaces = globals
        .contents()
        .clone_list()
        .into_iter()
        .map(|g| g.interface)
        .collect();
    WaylandProbe::Connected {
        display,
        desktop,
        globals: WaylandGlobals { interfaces },
    }
}

async fn probe_screencast_portal() -> PortalProbe {
    let portal = match Screencast::new().await {
        Ok(portal) => portal,
        Err(err) => return PortalProbe::Unavailable(err.to_string()),
    };
    let sources = match portal.available_source_types().await {
        Ok(sources) => sources,
        Err(err) => return PortalProbe::Unavailable(err.to_string()),
    };
    let cursors = match portal.available_cursor_modes().await {
        Ok(cursors) => cursors,
        Err(err) => return PortalProbe::Unavailable(err.to_string()),
    };
    PortalProbe::Available {
        supports_monitor: sources.contains(SourceType::MONITOR),
        supports_metadata_cursor: cursors.contains(CursorMode::METADATA),
    }
}

async fn probe_remote_desktop_portal() -> RemoteDesktopProbe {
    let portal = match RemoteDesktop::new().await {
        Ok(portal) => portal,
        Err(err) => return RemoteDesktopProbe::Unavailable(err.to_string()),
    };
    let version = portal.version();
    let devices = match portal.available_device_types().await {
        Ok(devices) => devices,
        Err(err) => return RemoteDesktopProbe::Unavailable(err.to_string()),
    };
    RemoteDesktopProbe::Available {
        version,
        supports_keyboard: devices.contains(DeviceType::KEYBOARD),
        supports_pointer: devices.contains(DeviceType::POINTER),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy_niri_snapshot() -> DoctorSnapshot {
        DoctorSnapshot {
            cuda_compiled: false,
            runtime_dir_exists: true,
            socket_path: PathBuf::from("/run/user/1000/wingsuit/control.sock"),
            socket_probe: ControlSocketProbe::NoDaemon,
            wayland: WaylandProbe::Connected {
                display: "wayland-1".into(),
                desktop: Some("niri".into()),
                globals: WaylandGlobals {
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
                },
            },
            screencast_portal: PortalProbe::Available {
                supports_monitor: true,
                supports_metadata_cursor: true,
            },
            remote_desktop_portal: RemoteDesktopProbe::Available {
                version: 2,
                supports_keyboard: true,
                supports_pointer: true,
            },
            niri_rule: NiriRuleProbe::RuleFound(PathBuf::from(
                "/home/user/.config/niri/config.kdl",
            )),
            gemini_credential: SecretPresence::EnvVarSet,
            ort_runtime: OrtRuntimeStatus::Configured(PathBuf::from(
                "/nix/store/onnxruntime/lib/libonnxruntime.so",
            )),
            voice_models: VoiceModelsProbe::Ready {
                dir: PathBuf::from("/home/user/.local/share/wingsuit/models"),
                has_silero_vad: true,
            },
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
        snap.gemini_credential = SecretPresence::NotSet;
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
        snap.wayland = WaylandProbe::NoDisplayEnv;
        snap.screencast_portal = PortalProbe::Unavailable("dbus unavailable".into());
        snap.niri_rule = NiriRuleProbe::NotNiri;

        let report = evaluate_report(&snap);
        assert!(report.has_failures());
        assert!(report.checks.iter().all(|c| c.name != "niri-overlay-rule"));
        let rendered = report.format_plain();
        assert!(rendered.contains("[fail] wayland"));
        assert!(rendered.contains("[fail] screencast-portal"));
    }

    #[test]
    fn stale_socket_reports_warning() {
        let mut snap = healthy_niri_snapshot();
        snap.socket_probe = ControlSocketProbe::StaleSocket;
        let report = evaluate_report(&snap);
        let socket_check = report
            .checks
            .iter()
            .find(|c| c.name == "control-socket")
            .expect("control-socket check");
        assert_eq!(socket_check.status, CheckStatus::Warn);
        assert!(socket_check.detail.contains("stale socket"));
    }

    #[test]
    fn onnxruntime_missing_and_unset_report_non_blocking_warnings() {
        for (ort_status, needle) in [
            (
                OrtRuntimeStatus::MissingPath(PathBuf::from("/missing/libonnxruntime.so")),
                "missing library",
            ),
            (OrtRuntimeStatus::Unset, "ORT_DYLIB_PATH unset"),
        ] {
            let mut snap = healthy_niri_snapshot();
            snap.ort_runtime = ort_status;
            let report = evaluate_report(&snap);
            assert!(!report.has_failures());
            let ort_check = report
                .checks
                .iter()
                .find(|c| c.name == "onnxruntime")
                .expect("onnxruntime check");
            assert_eq!(ort_check.status, CheckStatus::Warn);
            assert!(ort_check.detail.contains(needle));
        }
    }

    #[test]
    fn niri_rule_parser_requires_uncommented_layer_rule_with_hide_kind() {
        let valid = r#"
            layer-rule {
                match namespace="^wingsuit-overlay$"
                block-out-from "screencast" kind="hide"
            }
        "#;
        assert!(has_niri_hide_overlay_rule(valid));

        let missing_kind = r#"
            layer-rule {
                match namespace="^wingsuit-overlay$"
                block-out-from "screencast"
            }
        "#;
        assert!(!has_niri_hide_overlay_rule(missing_kind));

        let commented_and_window_rule = r#"
            // wingsuit-overlay reminder
            window-rule {
                match app-id="org.keepassxc.KeePassXC"
                block-out-from "screencast" kind="hide"
            }
        "#;
        assert!(!has_niri_hide_overlay_rule(commented_and_window_rule));
    }

    fn plasma_wayland_probe() -> WaylandProbe {
        WaylandProbe::Connected {
            display: "wayland-0".into(),
            desktop: Some("KDE".into()),
            globals: WaylandGlobals {
                interfaces: ["wl_seat", "wl_shm"]
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            },
        }
    }

    fn find_check(report: &DoctorReport, name: &str) -> DoctorCheck {
        report
            .checks
            .iter()
            .find(|c| c.name == name)
            .cloned()
            .expect("expected doctor check")
    }

    #[test]
    fn remote_desktop_v2_on_plasma_reports_ok_and_eis_fallback_readiness() {
        let mut snap = healthy_niri_snapshot();
        snap.wayland = plasma_wayland_probe();
        snap.niri_rule = NiriRuleProbe::NotNiri;
        snap.remote_desktop_portal = RemoteDesktopProbe::Available {
            version: 2,
            supports_keyboard: true,
            supports_pointer: true,
        };
        let report = evaluate_report(&snap);
        assert!(!report.has_failures());
        let rd = find_check(&report, "remote-desktop");
        assert_eq!(rd.status, CheckStatus::Ok);
        assert!(rd.detail.contains("v2"));
        let vi = find_check(&report, "virtual-input");
        assert_eq!(vi.status, CheckStatus::Warn);
        assert!(vi.detail.contains("RemoteDesktop/EIS fallback ready"));
    }

    #[test]
    fn remote_desktop_v1_and_missing_devices_report_warnings() {
        let mut snap = healthy_niri_snapshot();
        snap.wayland = plasma_wayland_probe();
        snap.niri_rule = NiriRuleProbe::NotNiri;

        snap.remote_desktop_portal = RemoteDesktopProbe::Available {
            version: 1,
            supports_keyboard: true,
            supports_pointer: true,
        };
        let rd_v1 = find_check(&evaluate_report(&snap), "remote-desktop");
        assert_eq!(rd_v1.status, CheckStatus::Warn);
        assert!(rd_v1.detail.contains("need v2+"));

        snap.remote_desktop_portal = RemoteDesktopProbe::Available {
            version: 2,
            supports_keyboard: true,
            supports_pointer: false,
        };
        let rd_no_ptr = find_check(&evaluate_report(&snap), "remote-desktop");
        assert_eq!(rd_no_ptr.status, CheckStatus::Warn);
        assert!(rd_no_ptr.detail.contains("pointer=false"));
    }

    #[test]
    fn remote_desktop_unavailable_depends_on_native_virtual_input() {
        let mut snap = healthy_niri_snapshot();
        snap.wayland = plasma_wayland_probe();
        snap.niri_rule = NiriRuleProbe::NotNiri;
        snap.remote_desktop_portal = RemoteDesktopProbe::Unavailable("dbus missing".into());
        let report = evaluate_report(&snap);
        let rd = find_check(&report, "remote-desktop");
        assert_eq!(rd.status, CheckStatus::Warn);
        assert!(rd.detail.contains("unreachable"));
        let vi = find_check(&report, "virtual-input");
        assert_eq!(vi.status, CheckStatus::Warn);
        assert!(vi.detail.contains("--armed unavailable"));

        let mut niri_snap = healthy_niri_snapshot();
        niri_snap.remote_desktop_portal = RemoteDesktopProbe::Unavailable("not installed".into());
        let niri_rd = find_check(&evaluate_report(&niri_snap), "remote-desktop");
        assert_eq!(niri_rd.status, CheckStatus::Ok);
        assert!(niri_rd.detail.contains("not required"));
    }

    fn assert_voice_models_warn(
        probe: VoiceModelsProbe,
        expected_detail: &str,
        expected_extra_detail: Option<&str>,
    ) {
        let mut snap = healthy_niri_snapshot();
        snap.voice_models = probe;
        let report = evaluate_report(&snap);
        assert!(!report.has_failures());
        let check = find_check(&report, "voice-models");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains(expected_detail));
        if let Some(extra) = expected_extra_detail {
            assert!(check.detail.contains(extra));
        }
        assert_eq!(check.hint.as_deref(), Some(VOICE_MODELS_FETCH_HINT));
    }

    #[test]
    fn voice_models_reports_ok_when_complete_and_warns_when_partial_or_missing() {
        let ok_report = evaluate_report(&healthy_niri_snapshot());
        let ok_check = find_check(&ok_report, "voice-models");
        assert_eq!(ok_check.status, CheckStatus::Ok);
        assert!(ok_check.hint.is_none());

        assert_voice_models_warn(
            VoiceModelsProbe::Ready {
                dir: PathBuf::from("/models"),
                has_silero_vad: false,
            },
            "RMS VAD fallback",
            None,
        );

        assert_voice_models_warn(
            VoiceModelsProbe::Missing {
                dir: Some(PathBuf::from("/home/user/.local/share/wingsuit/models")),
                missing: vec!["encoder-model.onnx", "silero_vad.onnx"],
            },
            "encoder-model.onnx",
            Some("/home/user/.local/share/wingsuit/models"),
        );

        assert_voice_models_warn(
            VoiceModelsProbe::Missing {
                dir: None,
                missing: vec![
                    "encoder-model.onnx",
                    "decoder_joint-model.onnx",
                    "vocab.txt",
                    "silero_vad.onnx",
                ],
            },
            "unable to resolve voice model directory",
            None,
        );
    }

    #[test]
    fn probe_voice_models_for_dir_detects_missing_partial_and_complete_files() {
        let missing_none = probe_voice_models_for_dir(None);
        assert!(matches!(
            missing_none,
            VoiceModelsProbe::Missing { dir: None, .. }
        ));

        let temp_dir = env::temp_dir().join(format!(
            "wingsuit-doctor-voice-models-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).expect("create temp dir");

        let write_non_empty = |name: &str| {
            #[expect(
                clippy::disallowed_methods,
                reason = "test fixture creates synthetic model file in temp dir"
            )]
            fs::write(temp_dir.join(name), b"model").expect("write model fixture");
        };

        let missing_all = probe_voice_models_for_dir(Some(temp_dir.clone()));
        assert!(matches!(
            missing_all,
            VoiceModelsProbe::Missing {
                dir: Some(_),
                ref missing
            } if missing.len() == 4
        ));

        write_non_empty("encoder-model.int8.onnx");
        write_non_empty("decoder_joint-model.int8.onnx");
        write_non_empty("vocab.txt");
        let partial = probe_voice_models_for_dir(Some(temp_dir.clone()));
        assert_eq!(
            partial,
            VoiceModelsProbe::Ready {
                dir: temp_dir.clone(),
                has_silero_vad: false,
            }
        );

        write_non_empty("silero_vad.onnx");
        let ready = probe_voice_models_for_dir(Some(temp_dir.clone()));
        assert_eq!(
            ready,
            VoiceModelsProbe::Ready {
                dir: temp_dir.clone(),
                has_silero_vad: true,
            }
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
