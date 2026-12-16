//! Command-line interface for running the Wingsuit daemon and sending control commands.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "interactive CLI prints daemon replies and confirmation prompts to the user terminal"
)]

use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::thread;

use clap::{Parser, Subcommand, ValueEnum};
use tokio::sync::{oneshot, watch};
use wingsuit_core::{
    ArmingMode, DesktopAction, InferenceBackend, InputActuator, PortError, SafetyGate, Session,
    TakeoverProfile, TurnRequest, TurnResponse,
};

use crate::cuda_compiled;
use crate::daemon::{
    ControlReply, ControlRequest, DaemonServer, DryRunNoopActuator, default_socket_path,
    send_control_request,
};
use crate::desktop::{WaylandOverlay, WaylandScreenCapture, WaylandVirtualInput};
use crate::doctor::run_live_doctor;
use crate::inference::{
    DemoInference, GeminiClient, GeminiConfig, GeminiToolMode, SecretKey, ThinkingLevel,
    default_thinking_level_for_model, gemini::DEFAULT_GEMINI_MODEL,
};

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

        /// Use the offline scripted demo planner (no `GEMINI_API_KEY` or network calls).
        #[arg(long)]
        demo: bool,

        /// Optional initial instruction to run immediately once connected.
        #[arg(long)]
        instruction: Option<String>,

        /// Gemini model identifier (default: `gemini-3-flash-preview`).
        #[arg(long, default_value = DEFAULT_GEMINI_MODEL)]
        model: String,

        /// Reasoning depth (`minimal`, `low`, `medium`, `high`, `xhigh`); defaults to fastest supported by `--model`.
        #[arg(long, value_enum)]
        thinking_level: Option<CliThinkingLevel>,

        /// Opt into Google's server-side `computerUse` tool instead of fast direct function declarations.
        #[arg(long)]
        computer_use: bool,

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
enum LiveInference {
    Gemini(GeminiClient),
    Demo(DemoInference),
}

impl InferenceBackend for LiveInference {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        match self {
            Self::Gemini(inner) => inner.plan_turn(request),
            Self::Demo(inner) => inner.plan_turn(request),
        }
    }
}

enum PlannerChoice {
    Demo,
    Gemini {
        model: String,
        tool_mode: GeminiToolMode,
        thinking_level: Option<ThinkingLevel>,
    },
}

struct RunOptions {
    socket: PathBuf,
    arming: ArmingMode,
    takeover_profile: TakeoverProfile,
    max_turns: usize,
    planner: PlannerChoice,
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
            demo,
            instruction,
            model,
            thinking_level,
            computer_use,
            no_overlay,
        }) => {
            let arming = resolve_arming_mode(armed, guide);
            let resolved_turns = max_turns.unwrap_or(if arming.allows_actuation() { 4 } else { 1 });
            let planner = resolve_planner(demo, model, thinking_level, computer_use);
            run_live_daemon(RunOptions {
                socket,
                arming,
                takeover_profile: takeover_profile.into(),
                max_turns: resolved_turns,
                planner,
                initial_instruction: instruction,
                enable_overlay: !no_overlay,
            })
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
    demo: bool,
    model: String,
    thinking_level: Option<CliThinkingLevel>,
    computer_use: bool,
) -> PlannerChoice {
    if demo {
        return PlannerChoice::Demo;
    }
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
        tool_mode,
        thinking_level: resolved_thinking,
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
        Command::Doctor | Command::Status | Command::Version | Command::Run { .. } => {
            ControlRequest::Status
        }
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

fn build_live_inference(
    planner: PlannerChoice,
    runtime: tokio::runtime::Handle,
    cancel_rx: watch::Receiver<bool>,
) -> Result<LiveInference, PortError> {
    match planner {
        PlannerChoice::Demo => Ok(LiveInference::Demo(DemoInference::new())),
        PlannerChoice::Gemini {
            model,
            tool_mode,
            thinking_level,
        } => {
            let api_key = SecretKey::from_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE")?;
            let client = GeminiClient::new(
                GeminiConfig {
                    model,
                    tool_mode,
                    thinking_level,
                    ..GeminiConfig::default()
                },
                api_key,
                runtime,
            )?
            .with_cancel(cancel_rx);
            Ok(LiveInference::Gemini(client))
        }
    }
}

async fn run_live_daemon(options: RunOptions) -> Result<String, PortError> {
    let runtime = tokio::runtime::Handle::current();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let inference = build_live_inference(options.planner, runtime.clone(), cancel_rx)?;
    let capture = WaylandScreenCapture::connect().await?;
    let overlay = if options.enable_overlay {
        WaylandOverlay::connect_or_noop()
    } else {
        WaylandOverlay::noop()
    };
    let actuator = match options.arming {
        ArmingMode::Armed => LiveActuator::Armed(WaylandVirtualInput::connect(runtime)?),
        ArmingMode::DryRun | ArmingMode::Guide => LiveActuator::DryRun(DryRunNoopActuator),
    };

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
    .with_max_turns(options.max_turns);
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
        Cli, CliTakeoverProfile, CliThinkingLevel, Command, PlannerChoice, resolve_arming_mode,
        resolve_planner,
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
        ])
        .expect("valid CLI flags");

        let Some(Command::Run {
            demo,
            model,
            thinking_level,
            computer_use,
            ..
        }) = cli.command
        else {
            panic!("expected Run subcommand");
        };
        assert!(!demo);
        assert!(matches!(thinking_level, Some(CliThinkingLevel::Xhigh)));

        let PlannerChoice::Gemini {
            model,
            tool_mode,
            thinking_level,
        } = resolve_planner(demo, model, thinking_level, computer_use)
        else {
            panic!("expected Gemini planner");
        };
        assert_eq!(model, "gemini-4-hydrogen");
        assert_eq!(tool_mode, GeminiToolMode::ComputerUse);
        assert_eq!(thinking_level, Some(ThinkingLevel::XHigh));
    }

    #[test]
    fn resolves_default_thinking_level_from_model_and_honors_demo_flag() {
        let PlannerChoice::Gemini {
            tool_mode,
            thinking_level,
            ..
        } = resolve_planner(false, "gemini-4-hydrogen".into(), None, false)
        else {
            panic!("expected Gemini planner");
        };
        assert_eq!(tool_mode, GeminiToolMode::DirectFunctions);
        assert_eq!(thinking_level, Some(ThinkingLevel::Low));

        let PlannerChoice::Demo = resolve_planner(
            true,
            "gemini-4-hydrogen".into(),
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
}
