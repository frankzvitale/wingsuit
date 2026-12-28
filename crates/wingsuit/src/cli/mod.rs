//! Command-line interface for running the Wingsuit daemon and sending control commands.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "interactive CLI prints daemon replies and confirmation prompts to the user terminal"
)]

use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use clap::{Parser, Subcommand, ValueEnum};
use tokio::sync::{oneshot, watch};
use tracing::warn;
use wingsuit_core::{
    ArmingMode, DesktopAction, InferenceBackend, InputActuator, OutputId, OverlaySurface,
    PortError, SafetyGate, ScreenCapture, Session, TakeoverProfile, TurnRequest, TurnResponse,
    correlate_stream_output,
};

use crate::cuda_compiled;
use crate::daemon::control::{bind_control_socket, read_request, write_reply};
use crate::daemon::{
    ControlReply, ControlRequest, DaemonServer, DryRunNoopActuator, default_socket_path,
    send_control_request,
};
use crate::desktop::compositor_ipc::route_instruction_to_monitor;
use crate::desktop::{
    CapturedStreamHandle, CompositorSnapshot, OutputBinding, OutputPool, OutputPoolController,
    StreamGeometry, WaylandOverlay, WaylandScreenCapture, WaylandVirtualInput, bind_output_ids,
    is_strong_local_match, query_active_compositor_snapshot,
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
    DEFAULT_SPECULATIVE_FRAME_TTL, LocalVoicePipeline, ParakeetModelPaths, ParakeetTdtOrt,
    PipeWireMicCapture, RmsVad, SileroVadOrt, SpeculativeScreenCapture, SpeechSignal, VadConfig,
    VoiceDirectiveSource, WINGSUIT_MODEL_DIR_ENV,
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
enum LiveActuator {
    Armed(WaylandVirtualInput),
    DryRun(DryRunNoopActuator),
}

impl InputActuator for LiveActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        match self {
            Self::Armed(inner) => inner.execute(action),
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
        Some(Command::Status) => query_status(&socket).await,
        Some(Command::Doctor) => run_doctor_command(&socket).await,
        Some(Command::Run {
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
        }) => {
            let arming = resolve_arming_mode(armed, guide);
            let resolved_turns = max_turns.unwrap_or(if arming.allows_actuation() { 4 } else { 1 });
            let planner = resolve_planner(
                provider,
                demo,
                model,
                base_url,
                thinking_level,
                computer_use,
            );
            run_live_daemon(RunOptions {
                socket,
                arming,
                takeover_profile: takeover_profile.into(),
                max_turns: resolved_turns,
                planner,
                decision_monitor,
                voice,
                asr_model_dir,
                output,
                initial_instruction: instruction,
                enable_overlay: !no_overlay,
            })
            .await
        }
        Some(Command::Mcp {
            dry_run: _,
            guide,
            armed,
            takeover_profile,
            output,
            no_overlay,
        }) => {
            run_mcp_server(
                socket,
                resolve_arming_mode(armed, guide),
                takeover_profile.into(),
                output,
                !no_overlay,
            )
            .await
        }
        Some(cmd) => send_and_format(&socket, &into_control_request(cmd)).await,
    }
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

fn into_control_request(cmd: Command) -> ControlRequest {
    match cmd {
        Command::Abort { reason } => ControlRequest::Abort { reason },
        Command::Confirm => ControlRequest::Confirm,
        Command::Deny => ControlRequest::Deny,
        Command::Resume => ControlRequest::Resume,
        Command::Instruct { instruction } => ControlRequest::Instruct { instruction },
        Command::Doctor
        | Command::Status
        | Command::Version
        | Command::Run { .. }
        | Command::Mcp { .. } => ControlRequest::Status,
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

fn build_live_voice(
    model_dir: Option<&Path>,
    speech_signal: Arc<SpeechSignal>,
) -> Result<Box<dyn VoiceDirectiveSource + Send>, PortError> {
    let resolved_dir = model_dir
        .map(Path::to_path_buf)
        .or_else(|| {
            std::env::var_os(WINGSUIT_MODEL_DIR_ENV)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .ok_or_else(|| {
            PortError::new(
                "voice",
                format!(
                    "`--voice` requires `--asr-model-dir <DIR>` or `{WINGSUIT_MODEL_DIR_ENV}` pointing to local Parakeet TDT ONNX models"
                ),
            )
        })?;
    let paths = ParakeetModelPaths::from_dir(&resolved_dir)?;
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

fn resolve_target_output(
    explicit: Option<&str>,
    stream_geometry: StreamGeometry,
) -> Option<String> {
    if let Some(name) = explicit.filter(|s| !s.trim().is_empty()) {
        return Some(name.trim().to_owned());
    }
    let snapshot = query_active_snapshot_best_effort()?;
    if let Some(geom) = correlate_stream_output(
        &snapshot.outputs,
        stream_geometry.position,
        stream_geometry.size,
    ) {
        return Some(geom.id.as_str().to_owned());
    }
    if let Some(focused) = snapshot.focused_output {
        warn!(
            fallback = focused.as_str(),
            "could not uniquely correlate ScreenCast stream to a compositor output; falling back to focused output"
        );
        return Some(focused.as_str().to_owned());
    }
    None
}

fn connect_overlay(enable_overlay: bool, target_output: Option<&str>) -> WaylandOverlay {
    if enable_overlay {
        WaylandOverlay::connect_for_output_or_noop(target_output)
    } else {
        WaylandOverlay::noop()
    }
}

fn connect_actuator(
    arming: ArmingMode,
    runtime: tokio::runtime::Handle,
    target_output: Option<&str>,
) -> Result<LiveActuator, PortError> {
    match arming {
        ArmingMode::Armed => Ok(LiveActuator::Armed(
            WaylandVirtualInput::connect_for_output(runtime, target_output)?,
        )),
        ArmingMode::DryRun | ArmingMode::Guide => Ok(LiveActuator::DryRun(DryRunNoopActuator)),
    }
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
    let target_output = resolve_target_output(output.as_deref(), capture.stream_geometry());
    let overlay = connect_overlay(enable_overlay, target_output.as_deref());
    let actuator = connect_actuator(arming, runtime, target_output.as_deref())?;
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

fn build_output_pool(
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
    let geometries: Vec<_> = streams
        .iter()
        .map(|stream| {
            let geom = stream.stream_geometry();
            (geom.position, geom.size)
        })
        .collect();
    let bound_ids = bind_output_ids(&snapshot.outputs, &geometries);
    let mut bindings = Vec::with_capacity(streams.len());
    for (capture, (id, geometry)) in streams.into_iter().zip(bound_ids) {
        let overlay = connect_overlay(enable_overlay, Some(id.as_str()));
        let actuator = connect_actuator(arming, runtime.clone(), Some(id.as_str()))?;
        bindings.push(OutputBinding {
            id,
            geometry,
            capture,
            actuator,
            overlay,
        });
    }
    let pool = OutputPool::new(bindings).with_capture_switch_hook(|cap, shared_epoch| {
        cap.attach_shared_damage_epoch(shared_epoch);
    });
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
    )?;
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
        let hook_monitor = decision_monitor;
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
        Cli, CliProvider, CliTakeoverProfile, CliThinkingLevel, Command, PlannerChoice,
        resolve_arming_mode, resolve_planner,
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
    }
}
