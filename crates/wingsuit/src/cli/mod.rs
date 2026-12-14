//! Command-line interface for running the Wingsuit daemon and sending control commands.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "interactive CLI prints daemon replies and confirmation prompts to the user terminal"
)]

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use tokio::io::{AsyncBufReadExt as _, BufReader};
use tokio::sync::oneshot;
use wingsuit_core::{ArmingMode, DesktopAction, InputActuator, PortError, SafetyGate, Session};

use crate::cuda_compiled;
use crate::daemon::{
    ControlReply, ControlRequest, DaemonServer, DryRunNoopActuator, default_socket_path,
    send_control_request,
};
use crate::desktop::{WaylandOverlay, WaylandScreenCapture, WaylandVirtualInput};
use crate::inference::{GeminiClient, GeminiConfig, SecretKey, gemini::DEFAULT_GEMINI_MODEL};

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

/// Supported CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the Wayland capture, overlay, Gemini inference, and control-socket daemon.
    Run {
        /// Preview intended actions on the overlay without dispatching OS input (default).
        #[arg(long, conflicts_with = "armed")]
        dry_run: bool,

        /// Arm live virtual pointer/keyboard actuation (explicit opt-in).
        #[arg(long, conflicts_with = "dry_run")]
        armed: bool,

        /// Optional initial instruction to run immediately once connected.
        #[arg(long)]
        instruction: Option<String>,

        /// Gemini model identifier (default: `gemini-4-hydrogen`).
        #[arg(long, default_value = DEFAULT_GEMINI_MODEL)]
        model: String,

        /// Disable the `wlr-layer-shell` overlay even when available.
        #[arg(long)]
        no_overlay: bool,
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

/// Executes a parsed [`Cli`] command and returns a user-facing status line on success.
///
/// # Errors
///
/// Returns [`PortError`] if daemon startup or control-socket delivery fails.
pub async fn dispatch(cli: Cli) -> Result<String, PortError> {
    let socket = cli.socket.unwrap_or_else(default_socket_path);
    match cli.command {
        None | Some(Command::Version) => Ok(format!("wingsuit {}", env!("CARGO_PKG_VERSION"))),
        Some(Command::Status) => query_status(&socket).await,
        Some(Command::Run {
            dry_run: _,
            armed,
            instruction,
            model,
            no_overlay,
        }) => run_live_daemon(socket, armed, instruction, model, no_overlay).await,
        Some(cmd) => send_and_format(&socket, &into_control_request(cmd)).await,
    }
}

fn into_control_request(cmd: Command) -> ControlRequest {
    match cmd {
        Command::Abort { reason } => ControlRequest::Abort { reason },
        Command::Confirm => ControlRequest::Confirm,
        Command::Deny => ControlRequest::Deny,
        Command::Resume => ControlRequest::Resume,
        Command::Instruct { instruction } => ControlRequest::Instruct { instruction },
        Command::Status | Command::Version | Command::Run { .. } => ControlRequest::Status,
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

async fn run_live_daemon(
    socket: PathBuf,
    armed: bool,
    initial_instruction: Option<String>,
    model: String,
    no_overlay: bool,
) -> Result<String, PortError> {
    let runtime = tokio::runtime::Handle::current();
    let api_key = SecretKey::from_env_or_file("GEMINI_API_KEY", "GEMINI_API_KEY_FILE")?;
    let inference = GeminiClient::new(
        GeminiConfig {
            model,
            ..GeminiConfig::default()
        },
        api_key,
        runtime.clone(),
    )?;

    let capture = WaylandScreenCapture::connect().await?;
    let overlay = if no_overlay {
        WaylandOverlay::noop()
    } else {
        WaylandOverlay::connect_or_noop()
    };
    let actuator = if armed {
        LiveActuator::Armed(WaylandVirtualInput::connect(runtime)?)
    } else {
        LiveActuator::DryRun(DryRunNoopActuator)
    };
    let arming = if armed {
        ArmingMode::Armed
    } else {
        ArmingMode::DryRun
    };

    let session = Session::new(arming, SafetyGate::conservative());
    let mut daemon = DaemonServer::bind(socket, session, capture, inference, actuator, overlay)?;
    drive_daemon_interactive(&mut daemon, initial_instruction).await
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

    tokio::spawn(async move {
        forward_stdin_lines(socket_for_stdin).await;
    });

    daemon.serve_until(shutdown_rx).await?;
    Ok("wingsuit daemon stopped".into())
}

async fn forward_stdin_lines(socket: PathBuf) {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Ok(Some(line)) = lines.next_line().await {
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
        emit_control_result(send_control_request(&socket, &req).await);
    }
}

fn emit_control_result(result: Result<ControlReply, PortError>) {
    match result {
        Ok(reply) if reply.ok => println!("{}", format_reply(&reply)),
        Ok(reply) => eprintln!("error: {}", format_reply(&reply)),
        Err(err) => eprintln!("error: {err}"),
    }
}
