//! Command-line interface for running the Wingsuit daemon and sending control commands.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "interactive CLI prints daemon replies and confirmation prompts to the user terminal"
)]

use std::fmt::Write as _;
use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use clap::{Parser, Subcommand, ValueEnum};
use tokio::sync::{oneshot, watch};
use tracing::warn;
use wingsuit_core::{
    ArmingMode, DesktopAction, InferenceBackend, InputActuator, MonitorGeometry, OutputId,
    OutputTransform, OverlaySurface, PortError, SafetyGate, ScreenCapture, Session,
    TakeoverProfile, TurnRequest, TurnResponse, correlate_stream_output,
};

use crate::cuda_compiled;
use crate::daemon::control::{bind_control_socket, read_request, write_reply};
use crate::daemon::{
    ControlReply, ControlRequest, DaemonServer, DryRunNoopActuator, default_socket_path,
    send_control_request,
};
use crate::desktop::compositor_ipc::route_instruction_to_monitor;
use crate::desktop::{
    CapturedStreamHandle, CompositorSnapshot, EisInputActuator, OutputBinding,
    OutputCaptureOverlay, OutputPool, OutputPoolController, StreamGeometry, WaylandOverlay,
    WaylandScreenCapture, WaylandVirtualInput, bind_output_ids, is_strong_local_match,
    query_active_compositor_snapshot,
};
use crate::doctor::run_live_doctor;
use crate::inference::{
    DEFAULT_GEMINI_LIVE_MODEL, DEFAULT_LOCAL_VISION_MODEL, DEFAULT_OPENAI_COMPAT_BASE_URL,
    DecisionConfig, DemoInference, GeminiClient, GeminiConfig, GeminiDecisionMonitor,
    GeminiLiveClient, GeminiLiveConfig, GeminiToolMode, MonitoredInference, OpenAiCompatClient,
    OpenAiCompatConfig, SecretKey, ThinkingLevel, default_thinking_level_for_model,
    gemini::DEFAULT_GEMINI_MODEL,
};
use crate::mcp::{AbortSignal, McpServer};
use crate::voice::{
    DEFAULT_SPECULATIVE_FRAME_TTL, FetchReport, LocalVoicePipeline, ModelFileStatus,
    ModelStatusReport, ParakeetModelPaths, ParakeetTdtOrt, PipeWireMicCapture, RmsVad,
    SileroVadOrt, SpeculativeScreenCapture, SpeechSignal, VadConfig, VoiceDirectiveSource,
    WINGSUIT_MODEL_DIR_ENV, fetch_default_models, model_status, resolve_model_dir,
};

/// Inference provider backend selected via `--provider`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliProvider {
    /// Stateless Gemini `generateContent` HTTP adapter (default: ~1s Flash direct tools).
    Gemini,
    /// Persistent bidirectional Gemini Live WebSocket adapter (`gemini-4-live`).
    GeminiLive,
    /// OpenAI-compatible `/v1/chat/completions` adapter (Ollama, llama.cpp, vLLM, `OpenRouter`).
    OpenaiCompat,
    /// Offline scripted demo planner (zero API key or network calls).
    Demo,
}

/// CLI thinking-level flag mapping to [`ThinkingLevel`].
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl From<CliThinkingLevel> for ThinkingLevel {
    fn from(value: CliThinkingLevel) -> Self {
        match value {
            CliThinkingLevel::Minimal => Self::Minimal,
            CliThinkingLevel::Low => Self::Low,
            CliThinkingLevel::Medium => Self::Medium,
            CliThinkingLevel::High => Self::High,
            CliThinkingLevel::Xhigh => Self::XHigh,
        }
    }
}

/// Wingsuit — low-latency desktop control and overlay daemon for Wayland Linux.
#[derive(Debug, Parser)]
#[command(name = "wingsuit", version, about)]
pub struct Cli {
    /// Override the UNIX control socket path (default: `$XDG_RUNTIME_DIR/wingsuit/control.sock`).
    #[arg(long, global = true)]
    pub socket: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Option<Command>,
}

/// CLI takeover sensitivity profile mapping to [`TakeoverProfile`].
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliTakeoverProfile {
    Standard,
    Assistive,
}

impl From<CliTakeoverProfile> for TakeoverProfile {
    fn from(value: CliTakeoverProfile) -> Self {
        match value {
            CliTakeoverProfile::Standard => Self::Standard,
            CliTakeoverProfile::Assistive => Self::Assistive,
        }
    }
}

/// Subcommands for managing local ONNX voice models (`Silero VAD` + `Parakeet TDT`).
#[derive(Debug, Subcommand)]
pub enum ModelsCommand {
    /// Download pinned Silero VAD v5 + Parakeet TDT v3 ONNX models (`$XDG_DATA_HOME/wingsuit/models`).
    Fetch {
        /// Target directory (defaults to `$WINGSUIT_MODEL_DIR` or `$XDG_DATA_HOME/wingsuit/models`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Re-download and overwrite existing files even if SHA-256 already matches.
        #[arg(long)]
        force: bool,
    },
    /// Inspect local voice model presence, byte sizes, and optional SHA-256 integrity.
    Status {
        /// Model directory to inspect (defaults to `$WINGSUIT_MODEL_DIR` or `$XDG_DATA_HOME/wingsuit/models`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Verify SHA-256 checksums and fail if any required model file is missing or corrupt.
        #[arg(long)]
        verify: bool,
    },
}

/// Supported CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the Wayland capture, overlay, Gemini inference, and control-socket daemon.
    Run {
        /// Preview intended actions on the overlay without dispatching OS input (default).
        #[arg(long, conflicts_with_all = ["armed", "guide"])]
        dry_run: bool,

        /// Explain and annotate on the overlay while hard-refusing all OS actuation.
        #[arg(long, conflicts_with_all = ["dry_run", "armed"])]
        guide: bool,

        /// Arm live virtual pointer/keyboard actuation (explicit opt-in).
        #[arg(long, conflicts_with_all = ["dry_run", "guide"])]
        armed: bool,

        /// Pointer-drift sensitivity profile (`standard` for mouse/touchpad, `assistive` for trackpoint/gamepad).
        #[arg(long, value_enum, default_value_t = CliTakeoverProfile::Standard)]
        takeover_profile: CliTakeoverProfile,

        /// Maximum observe->act turns per instruction (defaults to 4 in `--armed`, 1 in dry-run/guide).
        #[arg(long)]
        max_turns: Option<usize>,

        /// Inference backend provider (`gemini`, `gemini-live`, `openai-compat`, `demo`).
        #[arg(long, value_enum, default_value_t = CliProvider::Gemini)]
        provider: CliProvider,

        /// Shorthand for `--provider demo` (no API key or network calls).
        #[arg(long)]
        demo: bool,

        /// Optional initial instruction to run immediately once connected.
        #[arg(long)]
        instruction: Option<String>,

        /// Model identifier (defaults per `--provider`: `gemini-3-flash-preview`, `gemini-4-live`, or `qwen3-vl:2b-instruct`).
        #[arg(long)]
        model: Option<String>,

        /// Override provider base URL (e.g., `http://127.0.0.1:11434/v1` for local Ollama/llama.cpp).
        #[arg(long)]
        base_url: Option<String>,

        /// Reasoning depth (`minimal`, `low`, `medium`, `high`, `xhigh`); defaults to fastest supported by `--model`.
        #[arg(long, value_enum)]
        thinking_level: Option<CliThinkingLevel>,

        /// Opt into Google's server-side `computerUse` tool instead of fast direct function declarations.
        #[arg(long)]
        computer_use: bool,

        /// Enable parallel System-1 `gemini-decision-2` visual safety & prompt-injection monitoring.
        #[arg(long)]
        decision_monitor: bool,

        /// Enable local RAM-only microphone capture, VAD, and Parakeet TDT ASR.
        #[arg(long)]
        voice: bool,

        /// Directory containing local ONNX voice models (`encoder-model.onnx`, `decoder_joint-model.onnx`, `vocab.txt`, optional `silero_vad.onnx`; falls back to `$WINGSUIT_MODEL_DIR`).
        #[arg(long)]
        asr_model_dir: Option<PathBuf>,

        /// Pin overlay and virtual pointer to a specific Wayland output (e.g., `DP-1`); auto-correlated via compositor IPC (Niri/Hyprland) when omitted.
        #[arg(long)]
        output: Option<String>,

        /// Disable the `wlr-layer-shell` overlay even when available.
        #[arg(long)]
        no_overlay: bool,
    },
    /// Run a `stdio` JSON-RPC 2.0 MCP server exposing desktop observation, overlay, and safety-gated actions.
    Mcp {
        /// Preview intended actions without dispatching OS input (default).
        #[arg(long, conflicts_with_all = ["armed", "guide"])]
        dry_run: bool,

        /// Render annotations while hard-refusing all OS actuation.
        #[arg(long, conflicts_with_all = ["dry_run", "armed"])]
        guide: bool,

        /// Arm live virtual pointer/keyboard actuation for MCP tool calls (explicit opt-in).
        #[arg(long, conflicts_with_all = ["dry_run", "guide"])]
        armed: bool,

        /// Pointer-drift sensitivity profile (`standard` or `assistive`).
        #[arg(long, value_enum, default_value_t = CliTakeoverProfile::Standard)]
        takeover_profile: CliTakeoverProfile,

        /// Pin overlay and virtual pointer to a specific Wayland output (e.g., `DP-1`).
        #[arg(long)]
        output: Option<String>,

        /// Disable the `wlr-layer-shell` overlay even when available.
        #[arg(long)]
        no_overlay: bool,
    },
    /// Inspect Wayland protocols, `ScreenCast` portal, Niri rules, and credentials (read-only).
    Doctor,
    /// Download or inspect local ONNX voice models (`Silero VAD` + `Parakeet TDT`).
    Models {
        #[command(subcommand)]
        action: ModelsCommand,
    },
    /// Immediately halt autonomous actuation via Takeover (bind to `Super+Escape` in Niri).
    Abort {
        /// Optional reason shown on the overlay banner.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Approve a pending high-risk action confirmation prompt.
    Confirm,
    /// Reject a pending high-risk action confirmation prompt.
    Deny,
    /// Resume a session paused by Takeover.
    Resume,
    /// Send a text instruction to the running daemon.
    Instruct {
        /// Instruction text to execute.
        instruction: String,
    },
    /// Show running daemon state (or static build acceleration/mode if no daemon is running).
    Status,
    /// Print the Wingsuit binary version.
    Version,
}

#[derive(Debug)]
enum LiveActuator<W = WaylandVirtualInput, E = EisInputActuator> {
    Wayland(W),
    Eis(E),
    DryRun(DryRunNoopActuator),
}

#[cfg(test)]
impl<W: PartialEq, E: PartialEq> PartialEq for LiveActuator<W, E> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Wayland(a), Self::Wayland(b)) => a == b,
            (Self::Eis(a), Self::Eis(b)) => a == b,
            (Self::DryRun(_), Self::DryRun(_)) => true,
            _ => false,
        }
    }
}

impl<W> LiveActuator<W, EisInputActuator> {
    fn set_target_geometry(&mut self, geometry: Option<MonitorGeometry>) {
        if let Self::Eis(inner) = self {
            inner.set_target_geometry(geometry);
        }
    }
}

impl<W: InputActuator, E: InputActuator> InputActuator for LiveActuator<W, E> {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        match self {
            Self::Wayland(inner) => inner.execute(action),
            Self::Eis(inner) => inner.execute(action),
            Self::DryRun(inner) => inner.execute(action),
        }
    }
}

#[derive(Debug)]
enum BaseInference {
    Gemini(GeminiClient),
    GeminiLive(Box<GeminiLiveClient>),
    OpenAiCompat(OpenAiCompatClient),
    Demo(DemoInference),
}

impl InferenceBackend for BaseInference {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        match self {
            Self::Gemini(inner) => inner.plan_turn(request),
            Self::GeminiLive(inner) => inner.plan_turn(request),
            Self::OpenAiCompat(inner) => inner.plan_turn(request),
            Self::Demo(inner) => inner.plan_turn(request),
        }
    }
}

#[derive(Debug)]
enum LiveInference {
    Direct(Box<BaseInference>),
    Monitored(Box<MonitoredInference<BaseInference>>),
}

impl InferenceBackend for LiveInference {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        match self {
            Self::Direct(inner) => inner.plan_turn(request),
            Self::Monitored(inner) => inner.plan_turn(request),
        }
    }
}

enum PlannerChoice {
    Demo,
    Gemini {
        model: String,
        base_url: Option<String>,
        tool_mode: GeminiToolMode,
        thinking_level: Option<ThinkingLevel>,
    },
    GeminiLive {
        model: String,
        ws_url: Option<String>,
    },
    OpenAiCompat {
        model: String,
        base_url: String,
    },
}

struct RunOptions {
    socket: PathBuf,
    arming: ArmingMode,
    takeover_profile: TakeoverProfile,
    max_turns: usize,
    planner: PlannerChoice,
    decision_monitor: bool,
    voice: bool,
    asr_model_dir: Option<PathBuf>,
    output: Option<String>,
    initial_instruction: Option<String>,
    enable_overlay: bool,
}

/// Executes a parsed [`Cli`] command and returns a user-facing status line on success.
///
/// # Errors
///
/// Returns [`PortError`] if daemon startup, doctor checks, or control-socket delivery fails.
pub async fn dispatch(cli: Cli) -> Result<String, PortError> {
    let socket = cli.socket.unwrap_or_else(default_socket_path);
    match cli.command {
        None | Some(Command::Version) => Ok(format!("wingsuit {}", env!("CARGO_PKG_VERSION"))),
        Some(cmd) => dispatch_subcommand(socket, cmd).await,
    }
}

async fn dispatch_subcommand(socket: PathBuf, command: Command) -> Result<String, PortError> {
    match command {
        Command::Status => query_status(&socket).await,
        Command::Doctor => run_doctor_command(&socket).await,
        Command::Models { action } => run_models_command(action).await,
        Command::Run {
            dry_run: _,
            guide,
            armed,
            takeover_profile,
            max_turns,
            provider,
            demo,
            instruction,
            model,
            base_url,
            thinking_level,
            computer_use,
            decision_monitor,
            voice,
            asr_model_dir,
            output,
            no_overlay,
        } => {
            let arming = resolve_arming_mode(armed, guide);
            run_live_daemon(RunOptions {
                socket,
                arming,
                takeover_profile: takeover_profile.into(),
                max_turns: max_turns.unwrap_or_else(|| default_max_turns(arming)),
                planner: resolve_planner(
                    provider,
                    demo,
                    model,
                    base_url,
                    thinking_level,
                    computer_use,
                ),
                decision_monitor,
                voice,
                asr_model_dir,
                output,
                initial_instruction: instruction,
                enable_overlay: !no_overlay,
            })
            .await
        }
        Command::Mcp {
            dry_run: _,
            guide,
            armed,
            takeover_profile,
            output,
            no_overlay,
        } => {
            run_mcp_server(
                socket,
                resolve_arming_mode(armed, guide),
                takeover_profile.into(),
                output,
                !no_overlay,
            )
            .await
        }
        cmd => send_and_format(&socket, &into_control_request(cmd)?).await,
    }
}

const fn default_max_turns(arming: ArmingMode) -> usize {
    if arming.allows_actuation() { 4 } else { 1 }
}

const fn resolve_arming_mode(armed: bool, guide: bool) -> ArmingMode {
    if armed {
        ArmingMode::Armed
    } else if guide {
        ArmingMode::Guide
    } else {
        ArmingMode::DryRun
    }
}

fn resolve_planner(
    provider: CliProvider,
    demo: bool,
    model: Option<String>,
    base_url: Option<String>,
    thinking_level: Option<CliThinkingLevel>,
    computer_use: bool,
) -> PlannerChoice {
    let effective = if demo { CliProvider::Demo } else { provider };
    match effective {
        CliProvider::Demo => PlannerChoice::Demo,
        CliProvider::Gemini => {
            let model = model.unwrap_or_else(|| DEFAULT_GEMINI_MODEL.into());
            let resolved_thinking = thinking_level
                .map(ThinkingLevel::from)
                .or_else(|| default_thinking_level_for_model(&model));
            let tool_mode = if computer_use {
                GeminiToolMode::ComputerUse
            } else {
                GeminiToolMode::DirectFunctions
            };
            PlannerChoice::Gemini {
                model,
                base_url,
                tool_mode,
                thinking_level: resolved_thinking,
            }
        }
        CliProvider::GeminiLive => PlannerChoice::GeminiLive {
            model: model.unwrap_or_else(|| DEFAULT_GEMINI_LIVE_MODEL.into()),
            ws_url: base_url,
        },
        CliProvider::OpenaiCompat => PlannerChoice::OpenAiCompat {
            model: model.unwrap_or_else(|| DEFAULT_LOCAL_VISION_MODEL.into()),
            base_url: base_url.unwrap_or_else(|| DEFAULT_OPENAI_COMPAT_BASE_URL.into()),
        },
    }
}

async fn run_doctor_command(socket: &Path) -> Result<String, PortError> {
    let report = run_live_doctor(socket).await;
    let formatted = report.format_plain();
    if report.has_failures() {
        println!("{formatted}");
        return Err(PortError::new(
            "doctor",
            "one or more blocking checks failed",
        ));
    }
    Ok(formatted)
}

async fn run_models_command(action: ModelsCommand) -> Result<String, PortError> {
    match action {
        ModelsCommand::Fetch { dir, force } => {
            let report = fetch_default_models(dir.as_deref(), force).await?;
            Ok(format_fetch_report(&report))
        }
        ModelsCommand::Status { dir, verify } => {
            let report = model_status(dir.as_deref(), verify)?;
            Ok(format_model_status_report(&report))
        }
    }
}

fn format_fetch_report(report: &FetchReport) -> String {
    let mut out = format!("models directory: {}", report.dir.display());
    for item in &report.artifacts {
        let verb = if item.downloaded {
            "downloaded"
        } else {
            "cached"
        };
        let _ = write!(
            out,
            "\n[ok] {} ({verb}, {} bytes)",
            item.filename, item.bytes
        );
    }
    out
}

fn format_model_status_report(report: &ModelStatusReport) -> String {
    let mut out = format!("models directory: {}", report.dir.display());
    let mut has_missing = false;
    for entry in &report.files {
        if !entry.present {
            has_missing = true;
        }
        let _ = write!(out, "\n{}", format_model_file_line(entry));
    }
    if has_missing {
        out.push_str("\nhint: run `wingsuit models fetch` to download missing models");
    }
    out
}

fn format_model_file_line(entry: &ModelFileStatus) -> String {
    if !entry.present {
        return format!("[missing] {}", entry.filename);
    }
    let bytes = entry.bytes.unwrap_or(0);
    match entry.sha256_matches {
        Some(true) => format!("[ok] {} ({bytes} bytes, sha256 verified)", entry.filename),
        Some(false) => format!("[fail] {} ({bytes} bytes, sha256 mismatch)", entry.filename),
        None => format!("[ok] {} ({bytes} bytes)", entry.filename),
    }
}

fn into_control_request(cmd: Command) -> Result<ControlRequest, PortError> {
    match cmd {
        Command::Abort { reason } => Ok(ControlRequest::Abort { reason }),
        Command::Confirm => Ok(ControlRequest::Confirm),
        Command::Deny => Ok(ControlRequest::Deny),
        Command::Resume => Ok(ControlRequest::Resume),
        Command::Instruct { instruction } => Ok(ControlRequest::Instruct { instruction }),
        Command::Status => Ok(ControlRequest::Status),
        Command::Doctor
        | Command::Models { .. }
        | Command::Version
        | Command::Run { .. }
        | Command::Mcp { .. } => Err(PortError::new(
            "cli",
            "command does not map to a control-socket request",
        )),
    }
}

async fn query_status(socket: &Path) -> Result<String, PortError> {
    if socket.exists()
        && let Ok(reply) = send_control_request(socket, &ControlRequest::Status).await
    {
        return Ok(format_reply(&reply));
    }

    let accel = if cuda_compiled() { "cuda" } else { "cpu" };
    let mode = ArmingMode::default();
    Ok(format!(
        "wingsuit {} (acceleration={accel}, default_mode={mode:?})",
        env!("CARGO_PKG_VERSION")
    ))
}

async fn send_and_format(socket: &Path, req: &ControlRequest) -> Result<String, PortError> {
    let reply = send_control_request(socket, req).await?;
    if !reply.ok {
        return Err(PortError::new("control", reply.message));
    }
    Ok(format_reply(&reply))
}

fn format_reply(reply: &ControlReply) -> String {
    format!(
        "[{} | {}] {}",
        reply.state, reply.arming_mode, reply.message
    )
}

fn build_base_inference(
    planner: PlannerChoice,
    runtime: tokio::runtime::Handle,
    cancel_rx: watch::Receiver<bool>,
) -> Result<BaseInference, PortError> {
    match planner {
        PlannerChoice::Demo => Ok(BaseInference::Demo(DemoInference::new())),
        PlannerChoice::Gemini {
            model,
            base_url,
            tool_mode,
            thinking_level,
        } => {
            let api_key = SecretKey::from_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE")?;
            let mut config = GeminiConfig {
                model,
                tool_mode,
                thinking_level,
                ..GeminiConfig::default()
            };
            if let Some(url) = base_url {
                config.base_url = url;
            }
            let client = GeminiClient::new(config, api_key, runtime)?.with_cancel(cancel_rx);
            Ok(BaseInference::Gemini(client))
        }
        PlannerChoice::GeminiLive { model, ws_url } => {
            let api_key = SecretKey::from_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE")?;
            let mut config = GeminiLiveConfig {
                model,
                ..GeminiLiveConfig::default()
            };
            if let Some(url) = ws_url {
                config.ws_url = url;
            }
            let client = GeminiLiveClient::new(config, api_key, runtime).with_cancel(cancel_rx);
            Ok(BaseInference::GeminiLive(Box::new(client)))
        }
        PlannerChoice::OpenAiCompat { model, base_url } => {
            let api_key =
                match SecretKey::probe_env_or_file("OPENAI_API_KEY", "OPENAI_API_KEY_FILE") {
                    crate::inference::SecretPresence::NotSet => None,
                    _ => Some(SecretKey::from_env_or_file(
                        "OPENAI_API_KEY",
                        "OPENAI_API_KEY_FILE",
                    )?),
                };
            let config = OpenAiCompatConfig {
                base_url,
                model,
                ..OpenAiCompatConfig::default()
            };
            let client = OpenAiCompatClient::new(config, api_key, runtime)?.with_cancel(cancel_rx);
            Ok(BaseInference::OpenAiCompat(client))
        }
    }
}

fn build_live_inference(
    planner: PlannerChoice,
    decision_monitor: bool,
    runtime: tokio::runtime::Handle,
    cancel_rx: watch::Receiver<bool>,
) -> Result<(LiveInference, Option<GeminiDecisionMonitor>), PortError> {
    let base = build_base_inference(planner, runtime.clone(), cancel_rx.clone())?;
    if !decision_monitor {
        return Ok((LiveInference::Direct(Box::new(base)), None));
    }
    let api_key = SecretKey::from_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE")?;
    let monitor = GeminiDecisionMonitor::new(DecisionConfig::default(), api_key, runtime)?
        .with_cancel(cancel_rx);
    Ok((
        LiveInference::Monitored(Box::new(MonitoredInference::new(base, monitor.clone()))),
        Some(monitor),
    ))
}

fn resolve_voice_model_paths(model_dir: Option<&Path>) -> Result<ParakeetModelPaths, PortError> {
    resolve_voice_model_paths_from(resolve_model_dir(model_dir))
}

fn resolve_voice_model_paths_from(
    resolved_dir: Option<PathBuf>,
) -> Result<ParakeetModelPaths, PortError> {
    let dir = resolved_dir.ok_or_else(|| {
        PortError::new(
            "voice",
            format!(
                "`--voice` could not resolve a model directory; pass `--asr-model-dir <DIR>`, set `{WINGSUIT_MODEL_DIR_ENV}`, or run `wingsuit models fetch`"
            ),
        )
    })?;
    ParakeetModelPaths::from_dir(&dir).map_err(|err| {
        PortError::new(
            "voice",
            format!(
                "{}; run `wingsuit models fetch` to download local voice models",
                err.message
            ),
        )
    })
}

fn build_live_voice(
    model_dir: Option<&Path>,
    speech_signal: Arc<SpeechSignal>,
) -> Result<Box<dyn VoiceDirectiveSource + Send>, PortError> {
    let paths = resolve_voice_model_paths(model_dir)?;
    let asr = ParakeetTdtOrt::from_paths(&paths)?;
    if let Some(silero_path) = paths.silero_vad.as_deref() {
        let vad = SileroVadOrt::from_file(silero_path)?;
        let mic = PipeWireMicCapture::connect()?;
        Ok(Box::new(LocalVoicePipeline::new(
            mic,
            vad,
            asr,
            VadConfig::default(),
            speech_signal,
        )))
    } else {
        let mic = PipeWireMicCapture::connect()?;
        Ok(Box::new(LocalVoicePipeline::new(
            mic,
            RmsVad::default(),
            asr,
            VadConfig::default(),
            speech_signal,
        )))
    }
}

fn query_active_snapshot_best_effort() -> Option<CompositorSnapshot> {
    match query_active_compositor_snapshot() {
        Ok(snapshot) => snapshot,
        Err(err) => {
            warn!(error = %err, "failed to query compositor IPC snapshot");
            None
        }
    }
}

fn synthesize_stream_geometry(
    name: &str,
    stream_geometry: StreamGeometry,
) -> Option<MonitorGeometry> {
    let (width, height) = stream_geometry.size.filter(|&(w, h)| w > 0 && h > 0)?;
    let id = OutputId::new(name).or_else(|| OutputId::new("output-0"))?;
    let (logical_x, logical_y) = stream_geometry.position.unwrap_or((0, 0));
    Some(MonitorGeometry {
        id,
        logical_x,
        logical_y,
        logical_width: width,
        logical_height: height,
        physical_width: width,
        physical_height: height,
        scale_milli: 1000,
        transform: OutputTransform::Normal,
    })
}

fn resolve_target_from_snapshot(
    explicit: Option<&str>,
    stream_geometry: StreamGeometry,
    snapshot: Option<&CompositorSnapshot>,
) -> (Option<String>, Option<MonitorGeometry>) {
    if let Some(name) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        let geom = snapshot
            .and_then(|snap| snap.outputs.iter().find(|o| o.id.as_str() == name).cloned())
            .or_else(|| synthesize_stream_geometry(name, stream_geometry));
        return (Some(name.to_owned()), geom);
    }
    let Some(snap) = snapshot else {
        return (
            None,
            synthesize_stream_geometry("output-0", stream_geometry),
        );
    };
    if let Some(geom) = correlate_stream_output(
        &snap.outputs,
        stream_geometry.position,
        stream_geometry.size,
    ) {
        return (Some(geom.id.as_str().to_owned()), Some(geom.clone()));
    }
    if let Some(focused) = snap.focused_output.as_ref() {
        warn!(
            fallback = focused.as_str(),
            "could not uniquely correlate ScreenCast stream to a compositor output; falling back to focused output"
        );
        let geom = snap
            .outputs
            .iter()
            .find(|o| &o.id == focused)
            .cloned()
            .or_else(|| synthesize_stream_geometry(focused.as_str(), stream_geometry));
        return (Some(focused.as_str().to_owned()), geom);
    }
    (
        None,
        synthesize_stream_geometry("output-0", stream_geometry),
    )
}

fn resolve_target_output_and_geometry(
    explicit: Option<&str>,
    stream_geometry: StreamGeometry,
) -> (Option<String>, Option<MonitorGeometry>) {
    let snapshot = query_active_snapshot_best_effort();
    resolve_target_from_snapshot(explicit, stream_geometry, snapshot.as_ref())
}

fn connect_overlay(enable_overlay: bool, target_output: Option<&str>) -> WaylandOverlay {
    if enable_overlay {
        WaylandOverlay::connect_for_output_or_noop(target_output)
    } else {
        WaylandOverlay::noop()
    }
}

async fn select_actuator_with<W, E, ConnectW, WFut, ConnectE, EFut>(
    arming: ArmingMode,
    connect_wayland: ConnectW,
    connect_eis: ConnectE,
) -> Result<LiveActuator<W, E>, PortError>
where
    ConnectW: FnOnce() -> WFut,
    WFut: std::future::Future<Output = Result<W, PortError>>,
    ConnectE: FnOnce() -> EFut,
    EFut: std::future::Future<Output = Result<E, PortError>>,
{
    if !arming.allows_actuation() {
        return Ok(LiveActuator::DryRun(DryRunNoopActuator));
    }
    match connect_wayland().await {
        Ok(wayland) => Ok(LiveActuator::Wayland(wayland)),
        Err(wl_err) => {
            warn!(
                error = %wl_err,
                "native Wayland virtual input unavailable; falling back to RemoteDesktop/EIS"
            );
            match connect_eis().await {
                Ok(eis) => Ok(LiveActuator::Eis(eis)),
                Err(eis_err) => Err(PortError::new(
                    "input",
                    format!(
                        "Wayland virtual input failed ({wl_err}); EIS fallback failed ({eis_err})"
                    ),
                )),
            }
        }
    }
}

async fn connect_actuator(
    arming: ArmingMode,
    runtime: tokio::runtime::Handle,
    target_output: Option<&str>,
    target_geometry: Option<MonitorGeometry>,
) -> Result<LiveActuator, PortError> {
    let runtime_for_wl = runtime.clone();
    select_actuator_with(
        arming,
        || async move { WaylandVirtualInput::connect_for_output(runtime_for_wl, target_output) },
        || EisInputActuator::connect(runtime, target_geometry),
    )
    .await
}

async fn run_mcp_server(
    socket_path: PathBuf,
    arming: ArmingMode,
    takeover_profile: TakeoverProfile,
    output: Option<String>,
    enable_overlay: bool,
) -> Result<String, PortError> {
    let runtime = tokio::runtime::Handle::current();
    let capture = WaylandScreenCapture::connect().await?;
    let (target_output, target_geometry) =
        resolve_target_output_and_geometry(output.as_deref(), capture.stream_geometry());
    let overlay = connect_overlay(enable_overlay, target_output.as_deref());
    let actuator =
        connect_actuator(arming, runtime, target_output.as_deref(), target_geometry).await?;
    let session =
        Session::with_takeover_profile(arming, SafetyGate::conservative(), takeover_profile);
    let abort_signal: AbortSignal = Arc::new(Mutex::new(None));
    let (stop_tx, stop_rx) = oneshot::channel();
    let abort_task =
        spawn_mcp_abort_listener(&socket_path, arming, Arc::clone(&abort_signal), stop_rx);

    let mut server =
        McpServer::new(session, capture, actuator, overlay).with_abort_signal(abort_signal);
    let serve_res = tokio::task::spawn_blocking(move || {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        server.serve_stdio(stdin.lock(), stdout.lock())
    })
    .await
    .map_err(|err| PortError::new("mcp", format!("MCP server thread failed: {err}")))?;

    let _ = stop_tx.send(());
    if let Some(handle) = abort_task {
        let _ = handle.await;
        let _ = std::fs::remove_file(&socket_path);
    }
    serve_res?;
    Ok(String::new())
}

fn spawn_mcp_abort_listener(
    socket_path: &Path,
    arming: ArmingMode,
    abort_signal: AbortSignal,
    mut stop_rx: oneshot::Receiver<()>,
) -> Option<tokio::task::JoinHandle<()>> {
    let listener = match bind_control_socket(socket_path) {
        Ok(listener) => listener,
        Err(err) => {
            warn!(error = %err, "could not bind MCP abort control socket");
            return None;
        }
    };
    Some(tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((mut stream, _)) = accepted else {
                        break;
                    };
                    if let Ok(req) = read_request(&mut stream).await {
                        let reply = handle_mcp_control_request(req, arming, &abort_signal);
                        let _ = write_reply(&mut stream, &reply).await;
                    }
                }
            }
        }
    }))
}

fn handle_mcp_control_request(
    req: ControlRequest,
    arming: ArmingMode,
    abort_signal: &AbortSignal,
) -> ControlReply {
    let mode = format!("{arming:?}");
    match req {
        ControlRequest::Abort { reason } => {
            let detail = reason.unwrap_or_else(|| "kill switch".into());
            if let Ok(mut guard) = abort_signal.lock() {
                *guard = Some(detail);
            }
            ControlReply {
                ok: true,
                state: "paused_by_takeover".into(),
                arming_mode: mode,
                message: "mcp session paused by takeover".into(),
            }
        }
        ControlRequest::Status => ControlReply {
            ok: true,
            state: "mcp".into(),
            arming_mode: mode,
            message: "wingsuit mcp server active".into(),
        },
        _ => ControlReply {
            ok: false,
            state: "mcp".into(),
            arming_mode: mode,
            message: "only abort and status are supported on MCP control socket".into(),
        },
    }
}

/// Routes an unpinned multi-monitor instruction turn on `pool_ctrl`:
/// 1. Sub-millisecond local compositor routing (`is_strong_local_match`) when matched in pool.
/// 2. Visual `GeminiDecisionMonitor::select_monitor_async` over captured thumbnails (no mutex held across `.await`).
/// 3. Fallback to compositor `focused_output` (if in pool) or keeping the current active output.
///
/// # Errors
///
/// Returns [`PortError`] if switching the active output on `pool_ctrl` fails.
pub fn route_output_pool_turn<C, A, O>(
    pool_ctrl: &OutputPoolController<C, A, O>,
    snapshot: Option<&CompositorSnapshot>,
    decision_monitor: Option<&GeminiDecisionMonitor>,
    runtime: &tokio::runtime::Handle,
    instruction: &str,
) -> Result<Option<OutputId>, PortError>
where
    C: ScreenCapture,
    O: OverlaySurface,
{
    if pool_ctrl.len() <= 1 {
        return Ok(pool_ctrl.active_output());
    }

    let available = pool_ctrl.output_ids();
    let local_target = snapshot.and_then(|snap| route_instruction_to_monitor(snap, instruction));
    if let Some(target) = local_target.as_ref()
        && is_strong_local_match(target)
        && available.contains(&target.output)
    {
        pool_ctrl.select_active(&target.output)?;
        return Ok(Some(target.output.clone()));
    }

    if let Some(monitor) = decision_monitor {
        return route_via_decision_monitor(
            pool_ctrl,
            monitor,
            runtime,
            instruction,
            snapshot,
            &available,
        );
    }

    select_focused_fallback(pool_ctrl, snapshot, &available)
}

fn route_via_decision_monitor<C, A, O>(
    pool_ctrl: &OutputPoolController<C, A, O>,
    monitor: &GeminiDecisionMonitor,
    runtime: &tokio::runtime::Handle,
    instruction: &str,
    snapshot: Option<&CompositorSnapshot>,
    available: &[OutputId],
) -> Result<Option<OutputId>, PortError>
where
    C: ScreenCapture,
    O: OverlaySurface,
{
    match capture_and_select_monitor(pool_ctrl, monitor, runtime, instruction, available) {
        Ok(Some(chosen)) => {
            pool_ctrl.select_active(&chosen)?;
            Ok(Some(chosen))
        }
        Ok(None) => select_focused_fallback(pool_ctrl, snapshot, available),
        Err(err) if is_cancellation_error(&err) => Err(err),
        Err(err) => {
            warn!(
                error = %err,
                "decision monitor output selection failed; falling back to focused output"
            );
            select_focused_fallback(pool_ctrl, snapshot, available)
        }
    }
}

fn is_cancellation_error(err: &PortError) -> bool {
    err.message == "cancelled" || err.message.contains("cancelled by takeover or shutdown")
}

fn capture_and_select_monitor<C, A, O>(
    pool_ctrl: &OutputPoolController<C, A, O>,
    monitor: &GeminiDecisionMonitor,
    runtime: &tokio::runtime::Handle,
    instruction: &str,
    available: &[OutputId],
) -> Result<Option<OutputId>, PortError>
where
    C: ScreenCapture,
{
    let mut candidates = pool_ctrl.capture_thumbnails()?;
    candidates.retain(|(id, _)| available.contains(id));
    if candidates.is_empty() {
        return Ok(None);
    }
    let target = runtime.block_on(monitor.select_monitor_async(&candidates, instruction))?;
    Ok(available.contains(&target.output).then_some(target.output))
}

fn select_focused_fallback<C, A, O>(
    pool_ctrl: &OutputPoolController<C, A, O>,
    snapshot: Option<&CompositorSnapshot>,
    available: &[OutputId],
) -> Result<Option<OutputId>, PortError>
where
    O: OverlaySurface,
{
    if let Some(focused) = snapshot.and_then(|snap| snap.focused_output.as_ref())
        && available.contains(focused)
    {
        pool_ctrl.select_active(focused)?;
        return Ok(Some(focused.clone()));
    }
    Ok(pool_ctrl.active_output())
}

fn resolve_pool_output_entries(
    outputs: &[MonitorGeometry],
    stream_geometries: &[StreamGeometry],
) -> Vec<(OutputId, Option<MonitorGeometry>)> {
    let bounds: Vec<_> = stream_geometries
        .iter()
        .map(|geom| (geom.position, geom.size))
        .collect();
    bind_output_ids(outputs, &bounds)
        .into_iter()
        .zip(stream_geometries)
        .map(|((id, geometry), stream_geom)| {
            let resolved =
                geometry.or_else(|| synthesize_stream_geometry(id.as_str(), *stream_geom));
            (id, resolved)
        })
        .collect()
}

fn build_capture_overlay_entries(
    enable_overlay: bool,
    streams: Vec<CapturedStreamHandle>,
    resolved_ids: Vec<(OutputId, Option<MonitorGeometry>)>,
) -> Vec<OutputCaptureOverlay<CapturedStreamHandle, WaylandOverlay>> {
    streams
        .into_iter()
        .zip(resolved_ids)
        .map(|(capture, (id, geometry))| {
            let overlay = connect_overlay(enable_overlay, Some(id.as_str()));
            OutputCaptureOverlay {
                id,
                geometry,
                capture,
                overlay,
            }
        })
        .collect()
}

fn build_wayland_output_pool(
    enable_overlay: bool,
    runtime: &tokio::runtime::Handle,
    first_entry: OutputBinding<CapturedStreamHandle, LiveActuator, WaylandOverlay>,
    remaining: impl Iterator<Item = (CapturedStreamHandle, (OutputId, Option<MonitorGeometry>))>,
) -> Result<OutputPool<CapturedStreamHandle, LiveActuator, WaylandOverlay>, PortError> {
    let mut bindings = vec![first_entry];
    for (capture, (id, geometry)) in remaining {
        let overlay = connect_overlay(enable_overlay, Some(id.as_str()));
        let actuator = LiveActuator::Wayland(WaylandVirtualInput::connect_for_output(
            runtime.clone(),
            Some(id.as_str()),
        )?);
        bindings.push(OutputBinding {
            id,
            geometry,
            capture,
            actuator,
            overlay,
        });
    }
    Ok(
        OutputPool::new(bindings).with_capture_switch_hook(|cap, shared_epoch| {
            cap.attach_shared_damage_epoch(shared_epoch);
        }),
    )
}

async fn build_armed_output_pool(
    enable_overlay: bool,
    runtime: &tokio::runtime::Handle,
    streams: Vec<CapturedStreamHandle>,
    resolved_ids: Vec<(OutputId, Option<MonitorGeometry>)>,
) -> Result<OutputPool<CapturedStreamHandle, LiveActuator, WaylandOverlay>, PortError> {
    let mut iter = streams.into_iter().zip(resolved_ids);
    let Some((first_cap, (first_id, first_geom))) = iter.next() else {
        return Err(PortError::new(
            "capture",
            "portal returned no PipeWire streams",
        ));
    };
    let first_actuator = connect_actuator(
        ArmingMode::Armed,
        runtime.clone(),
        Some(first_id.as_str()),
        first_geom.clone(),
    )
    .await?;
    let first_overlay = connect_overlay(enable_overlay, Some(first_id.as_str()));

    if matches!(first_actuator, LiveActuator::Wayland(_)) {
        let first_binding = OutputBinding {
            id: first_id,
            geometry: first_geom,
            capture: first_cap,
            actuator: first_actuator,
            overlay: first_overlay,
        };
        return build_wayland_output_pool(enable_overlay, runtime, first_binding, iter);
    }

    let mut entries = vec![OutputCaptureOverlay {
        id: first_id,
        geometry: first_geom,
        capture: first_cap,
        overlay: first_overlay,
    }];
    for (capture, (id, geometry)) in iter {
        let overlay = connect_overlay(enable_overlay, Some(id.as_str()));
        entries.push(OutputCaptureOverlay {
            id,
            geometry,
            capture,
            overlay,
        });
    }
    Ok(OutputPool::with_shared_actuator(entries, first_actuator)
        .with_capture_switch_hook(|cap, shared_epoch| {
            cap.attach_shared_damage_epoch(shared_epoch);
        })
        .with_actuator_switch_hook(|act, geom| {
            act.set_target_geometry(geom.cloned());
        }))
}

async fn build_output_pool(
    arming: ArmingMode,
    enable_overlay: bool,
    explicit_output: Option<&str>,
    runtime: &tokio::runtime::Handle,
    streams: Vec<CapturedStreamHandle>,
    snapshot: &CompositorSnapshot,
) -> Result<OutputPool<CapturedStreamHandle, LiveActuator, WaylandOverlay>, PortError> {
    if streams.is_empty() {
        return Err(PortError::new(
            "capture",
            "portal returned no PipeWire streams",
        ));
    }
    let stream_geometries: Vec<_> = streams
        .iter()
        .map(CapturedStreamHandle::stream_geometry)
        .collect();
    let resolved_ids = resolve_pool_output_entries(&snapshot.outputs, &stream_geometries);
    let pool = if arming == ArmingMode::Armed {
        build_armed_output_pool(enable_overlay, runtime, streams, resolved_ids).await?
    } else {
        let entries = build_capture_overlay_entries(enable_overlay, streams, resolved_ids);
        OutputPool::with_shared_actuator(entries, LiveActuator::DryRun(DryRunNoopActuator))
            .with_capture_switch_hook(|cap, shared_epoch| {
                cap.attach_shared_damage_epoch(shared_epoch);
            })
    };
    select_initial_output(&pool, explicit_output, snapshot.focused_output.as_ref())?;
    Ok(pool)
}

fn select_initial_output<C, A, O: OverlaySurface>(
    pool: &OutputPool<C, A, O>,
    explicit_output: Option<&str>,
    focused_output: Option<&OutputId>,
) -> Result<(), PortError> {
    if let Some(requested) = explicit_output.map(str::trim).filter(|s| !s.is_empty()) {
        let target_id = OutputId::new(requested).ok_or_else(|| {
            PortError::new("output", format!("invalid output identifier `{requested}`"))
        })?;
        return pool.select_active(&target_id).map_err(|_| {
            let available: Vec<_> = pool
                .output_ids()
                .into_iter()
                .map(|id| id.as_str().to_owned())
                .collect();
            PortError::new(
                "output",
                format!(
                    "requested output `{requested}` was not found among captured streams [{}]",
                    available.join(", ")
                ),
            )
        });
    }
    if let Some(focused) = focused_output
        && pool.output_ids().contains(focused)
    {
        pool.select_active(focused)?;
    }
    Ok(())
}

async fn run_live_daemon(options: RunOptions) -> Result<String, PortError> {
    let runtime = tokio::runtime::Handle::current();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let speech_signal = SpeechSignal::new();
    let voice_source = if options.voice {
        Some(build_live_voice(
            options.asr_model_dir.as_deref(),
            Arc::clone(&speech_signal),
        )?)
    } else {
        None
    };
    let (inference, decision_monitor) = build_live_inference(
        options.planner,
        options.decision_monitor,
        runtime.clone(),
        cancel_rx,
    )?;
    let streams = WaylandScreenCapture::connect_multi().await?;
    let snapshot = query_active_snapshot_best_effort().unwrap_or_default();
    let pinned_output = options
        .output
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let pool = build_output_pool(
        options.arming,
        options.enable_overlay,
        pinned_output,
        &runtime,
        streams,
        &snapshot,
    )
    .await?;
    let (pooled_capture, pooled_actuator, pooled_overlay, pool_ctrl) = pool.split();
    let capture = SpeculativeScreenCapture::new(
        pooled_capture,
        speech_signal,
        pool_ctrl.damage_epoch(),
        DEFAULT_SPECULATIVE_FRAME_TTL,
    );

    let session = Session::with_takeover_profile(
        options.arming,
        SafetyGate::conservative(),
        options.takeover_profile,
    );
    let mut daemon = DaemonServer::bind_with_cancel(
        options.socket,
        session,
        capture,
        inference,
        pooled_actuator,
        pooled_overlay,
        cancel_tx,
    )?
    .with_max_turns(options.max_turns)
    .with_speech_capture_hook(|cap, prefetch| {
        if prefetch {
            let _ = cap.maybe_prefetch_on_speech_onset();
        } else {
            cap.invalidate();
        }
    });
    if pinned_output.is_none() && pool_ctrl.len() > 1 {
        let hook_pool = pool_ctrl;
        let hook_monitor = decision_monitor.clone();
        let hook_runtime = runtime;
        daemon = daemon.with_before_instruction_hook(move |instruction| {
            let live_snap = query_active_snapshot_best_effort();
            let _ = route_output_pool_turn(
                &hook_pool,
                live_snap.as_ref(),
                hook_monitor.as_ref(),
                &hook_runtime,
                instruction,
            )?;
            Ok(())
        });
    }
    if let Some(monitor) = decision_monitor {
        daemon = daemon.with_goal_completion_hook(move |frame, instruction, history| {
            monitor.check_goal_completed(frame, instruction, history)
        });
    }
    if let Some(voice) = voice_source {
        daemon = daemon.with_voice_source(voice);
    }
    drive_daemon_interactive(&mut daemon, options.initial_instruction).await
}

async fn drive_daemon_interactive<C, I, A, O>(
    daemon: &mut DaemonServer<C, I, A, O>,
    initial_instruction: Option<String>,
) -> Result<String, PortError>
where
    C: wingsuit_core::ScreenCapture + Send + 'static,
    I: wingsuit_core::InferenceBackend + Send + 'static,
    A: wingsuit_core::InputActuator + Send + 'static,
    O: wingsuit_core::OverlaySurface + Send + 'static,
{
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let socket_for_initial = daemon.socket_path().to_path_buf();
    let socket_for_stdin = daemon.socket_path().to_path_buf();

    if let Some(instruction) = initial_instruction {
        tokio::spawn(async move {
            emit_control_result(
                send_control_request(
                    &socket_for_initial,
                    &ControlRequest::Instruct { instruction },
                )
                .await,
            );
        });
    }

    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        let _ = shutdown_tx.send(());
    });

    // Read stdin on a detached OS thread so `tokio::runtime::Runtime::drop` exits immediately on
    // Ctrl+C instead of blocking forever waiting for EOF on Tokio's blocking pool.
    let runtime = tokio::runtime::Handle::current();
    let _ = thread::Builder::new()
        .name("wingsuit-stdin".into())
        .spawn(move || forward_stdin_lines(&socket_for_stdin, &runtime));

    daemon.serve_until(shutdown_rx).await?;
    Ok("wingsuit daemon stopped".into())
}

fn forward_stdin_lines(socket: &Path, runtime: &tokio::runtime::Handle) {
    let stdin = std::io::stdin();
    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match trimmed {
            "/abort" => ControlRequest::Abort {
                reason: Some("stdin takeover".into()),
            },
            "/confirm" => ControlRequest::Confirm,
            "/deny" => ControlRequest::Deny,
            "/resume" => ControlRequest::Resume,
            "/status" => ControlRequest::Status,
            other => ControlRequest::Instruct {
                instruction: other.to_owned(),
            },
        };
        emit_control_result(runtime.block_on(send_control_request(socket, &req)));
    }
}

fn emit_control_result(result: Result<ControlReply, PortError>) {
    match result {
        Ok(reply) if reply.ok => println!("{}", format_reply(&reply)),
        Ok(reply) => eprintln!("error: {}", format_reply(&reply)),
        Err(err) => eprintln!("error: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    use super::{
        Cli, CliProvider, CliTakeoverProfile, CliThinkingLevel, Command, ModelsCommand,
        PlannerChoice, dispatch, resolve_arming_mode, resolve_planner,
        resolve_voice_model_paths_from,
    };
    use crate::inference::{GeminiToolMode, ThinkingLevel};
    use wingsuit_core::{ArmingMode, TakeoverProfile};

    #[test]
    fn parses_model_thinking_level_and_computer_use_flags() {
        let cli = Cli::try_parse_from([
            "wingsuit",
            "run",
            "--model",
            "gemini-4-hydrogen",
            "--thinking-level",
            "xhigh",
            "--computer-use",
            "--decision-monitor",
        ])
        .expect("valid CLI flags");

        let Some(Command::Run {
            provider,
            demo,
            model,
            base_url,
            thinking_level,
            computer_use,
            decision_monitor,
            ..
        }) = cli.command
        else {
            panic!("expected Run subcommand");
        };
        assert!(!demo);
        assert!(decision_monitor);
        assert!(matches!(thinking_level, Some(CliThinkingLevel::Xhigh)));

        let PlannerChoice::Gemini {
            model,
            tool_mode,
            thinking_level,
            ..
        } = resolve_planner(
            provider,
            demo,
            model,
            base_url,
            thinking_level,
            computer_use,
        )
        else {
            panic!("expected Gemini planner");
        };
        assert_eq!(model, "gemini-4-hydrogen");
        assert_eq!(tool_mode, GeminiToolMode::ComputerUse);
        assert_eq!(thinking_level, Some(ThinkingLevel::XHigh));
    }

    #[test]
    fn resolves_default_thinking_level_from_model_and_provider_choices() {
        let PlannerChoice::Gemini {
            tool_mode,
            thinking_level,
            ..
        } = resolve_planner(
            CliProvider::Gemini,
            false,
            Some("gemini-4-hydrogen".into()),
            None,
            None,
            false,
        )
        else {
            panic!("expected Gemini planner");
        };
        assert_eq!(tool_mode, GeminiToolMode::DirectFunctions);
        assert_eq!(thinking_level, Some(ThinkingLevel::Low));

        let PlannerChoice::OpenAiCompat { model, base_url } = resolve_planner(
            CliProvider::OpenaiCompat,
            false,
            None,
            Some("http://127.0.0.1:8080/v1".into()),
            None,
            false,
        ) else {
            panic!("expected OpenAiCompat planner");
        };
        assert_eq!(model, "qwen3-vl:2b-instruct");
        assert_eq!(base_url, "http://127.0.0.1:8080/v1");

        let PlannerChoice::GeminiLive { model, .. } =
            resolve_planner(CliProvider::GeminiLive, false, None, None, None, false)
        else {
            panic!("expected GeminiLive planner");
        };
        assert_eq!(model, "gemini-4-live");

        let PlannerChoice::Demo = resolve_planner(
            CliProvider::Gemini,
            true,
            Some("gemini-4-hydrogen".into()),
            None,
            Some(CliThinkingLevel::High),
            true,
        ) else {
            panic!("expected Demo planner");
        };
    }

    #[test]
    fn parses_guide_takeover_profile_and_max_turns_flags() {
        let cli = Cli::try_parse_from([
            "wingsuit",
            "run",
            "--guide",
            "--takeover-profile",
            "assistive",
            "--max-turns",
            "3",
        ])
        .expect("valid guide flags");
        let Some(Command::Run {
            guide,
            armed,
            takeover_profile,
            max_turns,
            ..
        }) = cli.command
        else {
            panic!("expected Run subcommand");
        };
        assert_eq!(resolve_arming_mode(armed, guide), ArmingMode::Guide);
        assert_eq!(
            TakeoverProfile::from(takeover_profile),
            TakeoverProfile::Assistive
        );
        assert_eq!(max_turns, Some(3));
        assert!(matches!(takeover_profile, CliTakeoverProfile::Assistive));

        assert!(Cli::try_parse_from(["wingsuit", "run", "--guide", "--armed"]).is_err());
        assert!(Cli::try_parse_from(["wingsuit", "run", "--guide", "--dry-run"]).is_err());
    }

    #[test]
    fn parses_voice_and_asr_model_dir_flags() {
        let cli = Cli::try_parse_from([
            "wingsuit",
            "run",
            "--voice",
            "--asr-model-dir",
            "/opt/models/parakeet",
        ])
        .expect("valid voice flags");
        let Some(Command::Run {
            voice,
            asr_model_dir,
            ..
        }) = cli.command
        else {
            panic!("expected Run subcommand");
        };
        assert!(voice);
        assert_eq!(
            asr_model_dir,
            Some(std::path::PathBuf::from("/opt/models/parakeet"))
        );
    }

    #[test]
    fn parses_mcp_subcommand_and_output_flag() {
        let default_cli = Cli::try_parse_from(["wingsuit", "mcp"]).expect("default mcp");
        let Some(Command::Mcp { armed, guide, .. }) = default_cli.command else {
            panic!("expected default Mcp subcommand");
        };
        assert_eq!(resolve_arming_mode(armed, guide), ArmingMode::DryRun);

        let cli = Cli::try_parse_from(["wingsuit", "mcp", "--armed", "--output", "DP-2"])
            .expect("valid mcp flags");
        let Some(Command::Mcp {
            armed,
            guide,
            output,
            ..
        }) = cli.command
        else {
            panic!("expected Mcp subcommand");
        };
        assert_eq!(resolve_arming_mode(armed, guide), ArmingMode::Armed);
        assert_eq!(output.as_deref(), Some("DP-2"));
        assert!(Cli::try_parse_from(["wingsuit", "mcp", "--armed", "--guide"]).is_err());
        assert!(Cli::try_parse_from(["wingsuit", "mcp", "--armed", "--dry-run"]).is_err());
    }

    #[test]
    fn parses_models_fetch_and_status_subcommands() {
        let fetch_cli = Cli::try_parse_from([
            "wingsuit",
            "models",
            "fetch",
            "--dir",
            "/tmp/wingsuit-models",
            "--force",
        ])
        .expect("valid models fetch flags");
        assert!(matches!(
            fetch_cli.command,
            Some(Command::Models {
                action: ModelsCommand::Fetch {
                    dir: Some(ref dir),
                    force: true,
                },
            }) if dir == std::path::Path::new("/tmp/wingsuit-models")
        ));

        let status_cli = Cli::try_parse_from([
            "wingsuit",
            "models",
            "status",
            "--dir",
            "/tmp/wingsuit-models",
            "--verify",
        ])
        .expect("valid models status flags");
        assert!(matches!(
            status_cli.command,
            Some(Command::Models {
                action: ModelsCommand::Status {
                    dir: Some(ref dir),
                    verify: true,
                },
            }) if dir == std::path::Path::new("/tmp/wingsuit-models")
        ));
    }

    #[test]
    fn models_status_dispatch_allows_missing_and_verify_fails_on_missing_or_corrupt() {
        let rt = tokio::runtime::Runtime::new().expect("rt");
        let dir =
            std::env::temp_dir().join(format!("wingsuit-cli-models-status-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let ok_missing = rt
            .block_on(dispatch(
                Cli::try_parse_from([
                    "wingsuit",
                    "models",
                    "status",
                    "--dir",
                    &dir.to_string_lossy(),
                ])
                .expect("parse status"),
            ))
            .expect("status without --verify succeeds even when missing");
        assert!(ok_missing.contains("[missing] silero_vad.onnx"));
        assert!(ok_missing.contains("wingsuit models fetch"));

        let verify_missing = rt
            .block_on(dispatch(
                Cli::try_parse_from([
                    "wingsuit",
                    "models",
                    "status",
                    "--dir",
                    &dir.to_string_lossy(),
                    "--verify",
                ])
                .expect("parse status --verify"),
            ))
            .expect_err("status --verify must fail when files are missing");
        assert!(verify_missing.to_string().contains("missing"));

        #[expect(
            clippy::disallowed_methods,
            reason = "test fixture creates synthetic model files in isolated temp dir"
        )]
        for name in [
            "silero_vad.onnx",
            "encoder-model.onnx",
            "decoder_joint-model.onnx",
            "vocab.txt",
        ] {
            std::fs::write(dir.join(name), b"corrupt").expect("write fixture");
        }
        let verify_corrupt = rt
            .block_on(dispatch(
                Cli::try_parse_from([
                    "wingsuit",
                    "models",
                    "status",
                    "--dir",
                    &dir.to_string_lossy(),
                    "--verify",
                ])
                .expect("parse status --verify"),
            ))
            .expect_err("status --verify must fail on sha256 mismatch");
        assert!(verify_corrupt.to_string().contains("SHA-256 mismatch"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_voice_model_paths_errors_with_fetch_hint_and_discovers_dir() {
        let none_err = resolve_voice_model_paths_from(None)
            .expect_err("missing resolution must provide fetch hint");
        assert!(none_err.to_string().contains("wingsuit models fetch"));

        let dir = std::env::temp_dir().join(format!(
            "wingsuit-cli-voice-discover-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let empty_err = resolve_voice_model_paths_from(Some(dir.clone()))
            .expect_err("empty dir must error with fetch hint");
        assert!(empty_err.to_string().contains("wingsuit models fetch"));

        #[expect(
            clippy::disallowed_methods,
            reason = "test fixture writes synthetic Parakeet model files in temp dir"
        )]
        for name in [
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
            "vocab.txt",
        ] {
            std::fs::write(dir.join(name), b"stub").expect("write fixture");
        }

        let resolved = resolve_voice_model_paths_from(Some(dir.clone()))
            .expect("auto-discovered files should resolve");
        assert_eq!(resolved.encoder, dir.join("encoder-model.int8.onnx"));
        assert_eq!(
            resolved.decoder_joint,
            dir.join("decoder_joint-model.int8.onnx")
        );
        assert_eq!(resolved.vocab, dir.join("vocab.txt"));
        assert_eq!(resolved.silero_vad, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    mod routing_tests {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;
        use tokio::sync::watch;
        use wingsuit_core::{
            Annotation, DesktopAction, Frame, InputActuator, MonitorGeometry, OutputId,
            OutputTransform, OverlaySurface, PortError, ScreenCapture,
        };

        use super::super::{
            DecisionConfig, GeminiDecisionMonitor, OutputBinding, OutputPool, SecretKey,
            route_output_pool_turn, select_initial_output,
        };
        use crate::desktop::compositor_ipc::{
            CompositorSnapshot, CompositorWindow, CompositorWorkspace,
        };

        struct FakeCapture {
            tag: &'static str,
        }

        impl ScreenCapture for FakeCapture {
            fn next_frame(&mut self) -> Result<Frame, PortError> {
                Ok(Frame {
                    width: 1920,
                    height: 1080,
                    timestamp_ms: 1,
                    encoded_bytes: self.tag.as_bytes().to_vec(),
                    mime_type: "image/jpeg".into(),
                    cursor: None,
                    damage: vec![],
                })
            }
        }

        #[derive(Default)]
        struct FakeActuator;

        impl InputActuator for FakeActuator {
            fn execute(&mut self, _action: &DesktopAction) -> Result<(), PortError> {
                Ok(())
            }
        }

        #[derive(Default)]
        struct FakeOverlay;

        impl OverlaySurface for FakeOverlay {
            fn render(&mut self, _annotations: &[Annotation]) -> Result<(), PortError> {
                Ok(())
            }

            fn clear(&mut self) -> Result<(), PortError> {
                Ok(())
            }
        }

        fn make_monitor(name: &str, x: i32) -> MonitorGeometry {
            MonitorGeometry {
                id: OutputId::new(name).expect("valid id"),
                logical_x: x,
                logical_y: 0,
                logical_width: 1920,
                logical_height: 1080,
                physical_width: 1920,
                physical_height: 1080,
                scale_milli: 1000,
                transform: OutputTransform::Normal,
            }
        }

        fn make_test_pool() -> OutputPool<FakeCapture, FakeActuator, FakeOverlay> {
            OutputPool::new(vec![
                OutputBinding {
                    id: OutputId::new("DP-1").expect("dp1"),
                    geometry: Some(make_monitor("DP-1", 0)),
                    capture: FakeCapture { tag: "DP-1" },
                    actuator: FakeActuator,
                    overlay: FakeOverlay,
                },
                OutputBinding {
                    id: OutputId::new("DP-2").expect("dp2"),
                    geometry: Some(make_monitor("DP-2", 1920)),
                    capture: FakeCapture { tag: "DP-2" },
                    actuator: FakeActuator,
                    overlay: FakeOverlay,
                },
            ])
        }

        fn make_snapshot() -> CompositorSnapshot {
            CompositorSnapshot {
                outputs: vec![make_monitor("DP-1", 0), make_monitor("DP-2", 1920)],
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
                    id: 10,
                    title: Some("Mozilla Firefox".into()),
                    app_id: Some("org.mozilla.firefox".into()),
                    workspace_id: Some(1),
                    is_focused: false,
                }],
                focused_output: OutputId::new("DP-2"),
            }
        }

        async fn spawn_mock_decision_server(
            replies: Vec<(&'static str, &'static str)>,
        ) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let addr = listener.local_addr().expect("addr");
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_srv = Arc::clone(&hits);
            let handle = tokio::spawn(async move {
                for (status, body) in replies {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    hits_srv.fetch_add(1, Ordering::SeqCst);
                    let mut buf = [0_u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let resp = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            });
            (format!("http://{addr}/v1beta"), hits, handle)
        }

        fn build_mock_monitor(
            base_url: String,
            handle: tokio::runtime::Handle,
        ) -> GeminiDecisionMonitor {
            let config = DecisionConfig {
                base_url,
                ..DecisionConfig::default()
            };
            GeminiDecisionMonitor::new(config, SecretKey::new("test-key").expect("key"), handle)
                .expect("monitor")
        }

        #[test]
        fn select_initial_output_pins_valid_rejects_unknown_and_defaults_to_focused() {
            let pool = make_test_pool();
            let dp2 = OutputId::new("DP-2").expect("dp2");

            select_initial_output(&pool, None, Some(&dp2)).expect("focused fallback");
            assert_eq!(pool.active_output(), Some(dp2));

            select_initial_output(&pool, Some("DP-1"), None).expect("pinned dp1");
            assert_eq!(
                pool.active_output().as_ref().map(OutputId::as_str),
                Some("DP-1")
            );

            let err = select_initial_output(&pool, Some("HDMI-A-9"), None)
                .expect_err("unknown output must fail");
            assert!(err.to_string().contains("HDMI-A-9"));
            assert!(err.to_string().contains("DP-1"));
        }

        #[test]
        fn route_output_pool_turn_prefers_local_ipc_then_decision_monitor_and_falls_back_on_error()
        {
            let rt = tokio::runtime::Runtime::new().expect("rt");
            let (base_url, hits, srv) = rt.block_on(spawn_mock_decision_server(vec![
                (
                    "200 OK",
                    r#"{"answers":{"target_monitor":{"choice":"DP-1"}}}"#,
                ),
                (
                    "503 Service Unavailable",
                    r#"{"error":{"message":"overloaded"}}"#,
                ),
            ]));
            let monitor = build_mock_monitor(base_url, rt.handle().clone());
            let pool = make_test_pool();
            let ctrl = pool.controller();
            let snap = make_snapshot();

            // 1. Strong local match routes in < 1 ms with zero Decision API HTTP calls.
            let chosen = route_output_pool_turn(
                &ctrl,
                Some(&snap),
                Some(&monitor),
                rt.handle(),
                "click in firefox",
            )
            .expect("local match");
            assert_eq!(chosen.as_ref().map(OutputId::as_str), Some("DP-1"));
            assert_eq!(hits.load(Ordering::SeqCst), 0);

            // 2. Weak focus fallback triggers Decision API visual selection -> switches to DP-1.
            ctrl.select_active(&OutputId::new("DP-2").expect("dp2"))
                .expect("reset dp2");
            let chosen = route_output_pool_turn(
                &ctrl,
                Some(&snap),
                Some(&monitor),
                rt.handle(),
                "scroll down",
            )
            .expect("visual selection");
            assert_eq!(chosen.as_ref().map(OutputId::as_str), Some("DP-1"));
            assert_eq!(hits.load(Ordering::SeqCst), 1);

            // 3. Decision API HTTP 503 warns and falls back to compositor focused_output (DP-2).
            let chosen = route_output_pool_turn(
                &ctrl,
                Some(&snap),
                Some(&monitor),
                rt.handle(),
                "scroll down",
            )
            .expect("fallback on error");
            assert_eq!(chosen.as_ref().map(OutputId::as_str), Some("DP-2"));
            assert_eq!(hits.load(Ordering::SeqCst), 2);
            srv.abort();
        }

        #[test]
        fn route_output_pool_turn_propagates_cancellation_without_switching() {
            let rt = tokio::runtime::Runtime::new().expect("rt");
            let (_cancel_tx, cancel_rx) = watch::channel(true);
            let monitor =
                build_mock_monitor("http://127.0.0.1:9/v1beta".into(), rt.handle().clone())
                    .with_cancel(cancel_rx);
            let pool = make_test_pool();
            let ctrl = pool.controller();
            let snap = make_snapshot();

            let err = route_output_pool_turn(
                &ctrl,
                Some(&snap),
                Some(&monitor),
                rt.handle(),
                "scroll down",
            )
            .expect_err("cancelled decision monitor must propagate");
            assert!(err.message.contains("cancelled"));
            assert_eq!(
                ctrl.active_output().as_ref().map(OutputId::as_str),
                Some("DP-1")
            );
        }

        #[test]
        fn select_actuator_with_skips_connectors_in_dry_run_and_guide() {
            use std::sync::atomic::{AtomicUsize, Ordering};

            use super::super::{LiveActuator, select_actuator_with};
            use wingsuit_core::{ArmingMode, PortError};

            let rt = tokio::runtime::Runtime::new().expect("rt");
            for mode in [ArmingMode::DryRun, ArmingMode::Guide] {
                let wl_calls = AtomicUsize::new(0);
                let eis_calls = AtomicUsize::new(0);
                let chosen = rt
                    .block_on(select_actuator_with(
                        mode,
                        || async {
                            wl_calls.fetch_add(1, Ordering::SeqCst);
                            Ok::<_, PortError>("wayland")
                        },
                        || async {
                            eis_calls.fetch_add(1, Ordering::SeqCst);
                            Ok::<_, PortError>("eis")
                        },
                    ))
                    .expect("dry-run/guide must succeed");
                assert!(matches!(chosen, LiveActuator::DryRun(_)));
                assert_eq!(
                    (
                        wl_calls.load(Ordering::SeqCst),
                        eis_calls.load(Ordering::SeqCst)
                    ),
                    (0, 0)
                );
            }
        }

        #[test]
        fn select_actuator_with_prefers_wayland_then_falls_back_to_eis() {
            use std::sync::atomic::{AtomicUsize, Ordering};

            use super::super::{LiveActuator, select_actuator_with};
            use wingsuit_core::{ArmingMode, PortError};

            let rt = tokio::runtime::Runtime::new().expect("rt");
            let wl_calls = AtomicUsize::new(0);
            let eis_calls = AtomicUsize::new(0);
            let chosen = rt
                .block_on(select_actuator_with(
                    ArmingMode::Armed,
                    || async {
                        wl_calls.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, PortError>("wayland")
                    },
                    || async {
                        eis_calls.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, PortError>("eis")
                    },
                ))
                .expect("wayland primary must succeed");
            assert_eq!(chosen, LiveActuator::Wayland("wayland"));
            assert_eq!(
                (
                    wl_calls.load(Ordering::SeqCst),
                    eis_calls.load(Ordering::SeqCst)
                ),
                (1, 0)
            );

            let chosen = rt
                .block_on(select_actuator_with(
                    ArmingMode::Armed,
                    || async {
                        wl_calls.fetch_add(1, Ordering::SeqCst);
                        Err::<&str, _>(PortError::new("input", "missing virtual-pointer global"))
                    },
                    || async {
                        eis_calls.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, PortError>("eis")
                    },
                ))
                .expect("eis fallback must succeed");
            assert_eq!(chosen, LiveActuator::Eis("eis"));
            assert_eq!(
                (
                    wl_calls.load(Ordering::SeqCst),
                    eis_calls.load(Ordering::SeqCst)
                ),
                (2, 1)
            );
        }

        #[test]
        fn select_actuator_with_reports_both_errors_when_wayland_and_eis_fail() {
            use super::super::select_actuator_with;
            use wingsuit_core::{ArmingMode, PortError};

            let rt = tokio::runtime::Runtime::new().expect("rt");
            let err = rt
                .block_on(select_actuator_with(
                    ArmingMode::Armed,
                    || async { Err::<&str, _>(PortError::new("input", "no wl protocol")) },
                    || async { Err::<&str, _>(PortError::new("eis_input", "portal denied")) },
                ))
                .expect_err("double failure must return Err");
            assert_eq!(err.context, "input");
            assert!(err.message.contains("no wl protocol"));
            assert!(err.message.contains("portal denied"));
        }

        #[test]
        fn synthesizes_fallback_stream_geometry_when_compositor_ipc_is_absent() {
            use super::super::resolve_pool_output_entries;
            use crate::desktop::StreamGeometry;

            let stream_geoms = [
                StreamGeometry {
                    position: Some((1920, 0)),
                    size: Some((2560, 1440)),
                },
                StreamGeometry {
                    position: None,
                    size: None,
                },
            ];

            let entries = resolve_pool_output_entries(&[], &stream_geoms);
            assert_eq!(entries.len(), 2);
            let synth = entries[0]
                .1
                .as_ref()
                .expect("StreamGeometry with size must synthesize MonitorGeometry");
            assert_eq!(
                (
                    entries[0].0.as_str(),
                    synth.logical_x,
                    synth.logical_y,
                    synth.logical_width,
                    synth.logical_height,
                    synth.scale_milli,
                    synth.transform,
                ),
                (
                    "output-0",
                    1920,
                    0,
                    2560,
                    1440,
                    1000,
                    OutputTransform::Normal
                )
            );
            assert_eq!(entries[1].0.as_str(), "output-1");
            assert!(entries[1].1.is_none());
        }

        #[test]
        fn compositor_ipc_match_wins_over_stream_geometry_synthesis_and_mcp_resolves_targets() {
            use super::super::{resolve_pool_output_entries, resolve_target_from_snapshot};
            use crate::desktop::StreamGeometry;

            let stream_geom = StreamGeometry {
                position: Some((1920, 0)),
                size: Some((2560, 1440)),
            };
            let ipc_outputs = [MonitorGeometry {
                id: OutputId::new("HDMI-A-1").expect("id"),
                logical_x: 1920,
                logical_y: 0,
                logical_width: 1280,
                logical_height: 720,
                physical_width: 2560,
                physical_height: 1440,
                scale_milli: 2000,
                transform: OutputTransform::Normal,
            }];
            let ipc_entries = resolve_pool_output_entries(&ipc_outputs, &[stream_geom]);
            let matched = ipc_entries[0].1.as_ref().expect("ipc match");
            assert_eq!(
                (
                    ipc_entries[0].0.as_str(),
                    matched.scale_milli,
                    matched.logical_width
                ),
                ("HDMI-A-1", 2000, 1280)
            );

            let (target_out, target_geom) = resolve_target_from_snapshot(None, stream_geom, None);
            assert!(target_out.is_none());
            let target_geom = target_geom.expect("fallback geometry for MCP");
            assert_eq!(
                (
                    target_geom.logical_x,
                    target_geom.logical_width,
                    target_geom.logical_height
                ),
                (1920, 2560, 1440)
            );

            let (explicit_out, explicit_geom) =
                resolve_target_from_snapshot(Some("DP-3"), stream_geom, None);
            assert_eq!(explicit_out.as_deref(), Some("DP-3"));
            assert_eq!(explicit_geom.expect("explicit synth").id.as_str(), "DP-3");
        }
    }
}
