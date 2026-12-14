//! Generic daemon loop driving `wingsuit-core`'s [`Session`] over a UNIX control socket.

use std::fs;
use std::path::{Path, PathBuf};

use tokio::net::UnixListener;
use tokio::sync::oneshot;
use tracing::{info, instrument, warn};
use wingsuit_core::{
    DesktopAction, InferenceBackend, InputActuator, OverlaySurface, PortError, ScreenCapture,
    Session, SessionOutcome,
};

use crate::daemon::control::{
    ControlReply, ControlRequest, bind_control_socket, read_request, write_reply,
};

/// Zero-privilege actuator used in dry-run mode so virtual input protocols are never bound.
#[derive(Debug, Default)]
pub struct DryRunNoopActuator;

impl InputActuator for DryRunNoopActuator {
    fn execute(&mut self, _action: &DesktopAction) -> Result<(), PortError> {
        Err(PortError::new(
            "input",
            "attempted OS actuation while dry-run actuator is active",
        ))
    }
}

/// Long-lived daemon serving [`ControlRequest`]s against concrete or fake ports.
pub struct DaemonServer<C, I, A, O> {
    session: Session,
    capture: C,
    inference: I,
    actuator: A,
    overlay: O,
    socket_path: PathBuf,
    listener: UnixListener,
}

impl<C, I, A, O> std::fmt::Debug for DaemonServer<C, I, A, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonServer")
            .field("state", &self.session.snapshot().state_label)
            .field("socket_path", &self.socket_path)
            .finish_non_exhaustive()
    }
}

impl<C, I, A, O> Drop for DaemonServer<C, I, A, O> {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.socket_path);
    }
}

impl<C, I, A, O> DaemonServer<C, I, A, O>
where
    C: ScreenCapture,
    I: InferenceBackend,
    A: InputActuator,
    O: OverlaySurface,
{
    /// Binds the control socket and prepares the daemon for serving.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the UNIX control socket cannot be bound.
    pub fn bind(
        socket_path: PathBuf,
        session: Session,
        capture: C,
        inference: I,
        actuator: A,
        overlay: O,
    ) -> Result<Self, PortError> {
        let listener = bind_control_socket(&socket_path)?;
        Ok(Self {
            session,
            capture,
            inference,
            actuator,
            overlay,
            socket_path,
            listener,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Processes a single [`ControlRequest`] directly and returns its [`ControlReply`].
    #[instrument(skip_all, fields(req = ?request))]
    pub fn handle_request(&mut self, request: ControlRequest) -> ControlReply {
        let result = match request {
            ControlRequest::Abort { reason } => self.handle_abort(reason),
            ControlRequest::Confirm => self.handle_confirm(true),
            ControlRequest::Deny => self.handle_confirm(false),
            ControlRequest::Resume => self.handle_resume(),
            ControlRequest::Status => Ok(self.format_status()),
            ControlRequest::Instruct { instruction } => self.handle_instruction(instruction),
        };

        let snapshot = self.session.snapshot();
        match result {
            Ok(message) => ControlReply {
                ok: true,
                state: snapshot.state_label.into(),
                arming_mode: format!("{:?}", snapshot.arming_mode),
                message,
            },
            Err(err) => ControlReply {
                ok: false,
                state: snapshot.state_label.into(),
                arming_mode: format!("{:?}", snapshot.arming_mode),
                message: err.to_string(),
            },
        }
    }

    /// Serves incoming UNIX control socket connections until `shutdown` resolves.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if accepting a socket connection fails fatally.
    #[instrument(skip_all, fields(socket = %self.socket_path.display()))]
    pub async fn serve_until(
        &mut self,
        mut shutdown: oneshot::Receiver<()>,
    ) -> Result<(), PortError> {
        info!(socket = %self.socket_path.display(), "wingsuit daemon listening");
        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    let _ = self.overlay.clear();
                    return Ok(());
                }
                accepted = self.listener.accept() => {
                    let (mut stream, _) = accepted
                        .map_err(|err| PortError::new("control", format!("accept failed: {err}")))?;
                    match read_request(&mut stream).await {
                        Ok(req) => {
                            let reply = self.handle_request(req);
                            if let Err(err) = write_reply(&mut stream, &reply).await {
                                warn!(error = %err, "failed writing control reply");
                            }
                        }
                        Err(err) => warn!(error = %err, "ignoring malformed control request"),
                    }
                }
            }
        }
    }

    fn handle_abort(&mut self, reason: Option<String>) -> Result<String, PortError> {
        let detail = reason.unwrap_or_else(|| "kill switch".into());
        self.session.trigger_takeover(detail, &mut self.overlay)?;
        Ok("session paused by takeover".into())
    }

    fn handle_confirm(&mut self, approved: bool) -> Result<String, PortError> {
        let outcome =
            self.session
                .confirm_pending(approved, &mut self.actuator, &mut self.overlay)?;
        Ok(format_outcome(&outcome))
    }

    fn handle_resume(&mut self) -> Result<String, PortError> {
        self.session.resume(&mut self.overlay)?;
        Ok("session resumed".into())
    }

    fn handle_instruction(&mut self, instruction: String) -> Result<String, PortError> {
        let outcome = self.session.run_instruction(
            instruction,
            &mut self.capture,
            &mut self.inference,
            &mut self.actuator,
            &mut self.overlay,
        )?;
        Ok(format_outcome(&outcome))
    }

    fn format_status(&self) -> String {
        let snap = self.session.snapshot();
        format!(
            "state={} mode={:?} history={}",
            snap.state_label, snap.arming_mode, snap.history_len
        )
    }
}

fn format_outcome(outcome: &SessionOutcome) -> String {
    match outcome {
        SessionOutcome::Executed { count } => format!("executed {count} action(s)"),
        SessionOutcome::Previewed { count } => format!("previewed {count} action(s) in dry-run"),
        SessionOutcome::AwaitingConfirmation { reason } => {
            format!("awaiting confirmation: {reason}")
        }
        SessionOutcome::Blocked { reason } => format!("blocked: {reason}"),
        SessionOutcome::PausedByTakeover { reason } => format!("paused by takeover: {reason}"),
    }
}
