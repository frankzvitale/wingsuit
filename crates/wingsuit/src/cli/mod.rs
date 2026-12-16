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
    ArmingMode, DesktopAction, InferenceBackend, InputActuator, PortError, SafetyGate, Session,
    TakeoverProfile, TurnRequest, TurnResponse, correlate_stream_output,
};

use crate::cuda_compiled;
use crate::daemon::control::{bind_control_socket, read_request, write_reply};
use crate::daemon::{
    ControlReply, ControlRequest, DaemonServer, DryRunNoopActuator, default_socket_path,
    send_control_request,
};
use crate::desktop::{
    StreamGeometry, WaylandOverlay, WaylandScreenCapture, WaylandVirtualInput, niri_socket_path,
    query_niri_snapshot,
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

        /// Pin overlay and virtual pointer to a specific Wayland output (e.g., `DP-1`); auto-correlated via Niri IPC when omitted.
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
) -> Result<LiveInference, PortError> {
    let base = build_base_inference(planner, runtime.clone(), cancel_rx.clone())?;
    if !decision_monitor {
        return Ok(LiveInference::Direct(Box::new(base)));
    }
    let api_key = SecretKey::from_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE")?;
    let monitor = GeminiDecisionMonitor::new(DecisionConfig::default(), api_key, runtime)?
        .with_cancel(cancel_rx);
    Ok(LiveInference::Monitored(Box::new(MonitoredInference::new(
        base, monitor,
    ))))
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

fn resolve_target_output(
    explicit: Option<&str>,
    stream_geometry: StreamGeometry,
) -> Option<String> {
    if let Some(name) = explicit.filter(|s| !s.trim().is_empty()) {
        return Some(name.trim().to_owned());
    }
    let socket = niri_socket_path()?;
    let snapshot = query_niri_snapshot(&socket).ok()?;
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
            "could not uniquely correlate ScreenCast stream to a Niri output; falling back to focused output"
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
    let inference = build_live_inference(
        options.planner,
        options.decision_monitor,
        runtime.clone(),
        cancel_rx,
    )?;
    let raw_capture = WaylandScreenCapture::connect().await?;
    let target_output =
        resolve_target_output(options.output.as_deref(), raw_capture.stream_geometry());
    let damage_epoch = raw_capture.damage_epoch();
    let capture = SpeculativeScreenCapture::new(
        raw_capture,
        speech_signal,
        damage_epoch,
        DEFAULT_SPECULATIVE_FRAME_TTL,
    );
    let overlay = connect_overlay(options.enable_overlay, target_output.as_deref());
    let actuator = connect_actuator(options.arming, runtime, target_output.as_deref())?;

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
        actuator,
        overlay,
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
}
