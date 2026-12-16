//! Generic daemon loop driving `wingsuit-core`'s [`Session`] on a dedicated worker thread
//! while serving instant non-blocking `abort`/`status` commands over a UNIX control socket.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{oneshot, watch};
use tracing::{debug, info, instrument, warn};
use wingsuit_core::{
    Annotation, DesktopAction, InferenceBackend, InputActuator, MultiTurnBudget, OverlaySurface,
    PortError, ScreenCapture, Session, SessionActivity, SessionOutcome, SessionPhase,
    SessionSnapshot,
};

use crate::daemon::control::{
    ControlReply, ControlRequest, bind_control_socket, read_request, write_reply,
};
use crate::voice::{VoiceDirective, VoiceDirectiveSource};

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

struct CancelState {
    pending_abort_reason: Option<String>,
    shutdown: bool,
}

struct SharedState {
    snapshot: Mutex<SessionSnapshot>,
    cancel: Mutex<CancelState>,
    cancel_tx: watch::Sender<bool>,
}

impl SharedState {
    fn new(snapshot: SessionSnapshot, cancel_tx: watch::Sender<bool>) -> Self {
        Self {
            snapshot: Mutex::new(snapshot),
            cancel: Mutex::new(CancelState {
                pending_abort_reason: None,
                shutdown: false,
            }),
            cancel_tx,
        }
    }

    fn record_abort(&self, reason: String) -> ControlReply {
        if let Ok(mut cancel) = self.cancel.lock() {
            cancel.pending_abort_reason = Some(reason.clone());
        }
        let _ = self.cancel_tx.send(true);

        let arming_mode = if let Ok(mut snap) = self.snapshot.lock() {
            snap.phase = SessionPhase::PausedByTakeover;
            snap.pause_reason = Some(reason);
            format!("{:?}", snap.arming_mode)
        } else {
            "DryRun".into()
        };

        ControlReply {
            ok: true,
            state: SessionPhase::PausedByTakeover.as_str().into(),
            arming_mode,
            message: "session paused by takeover".into(),
        }
    }

    fn record_shutdown(&self) {
        if let Ok(mut cancel) = self.cancel.lock() {
            cancel.shutdown = true;
        }
        let _ = self.cancel_tx.send(true);
    }

    fn is_shutdown(&self) -> bool {
        self.cancel.lock().map_or(true, |cancel| cancel.shutdown)
    }

    fn take_abort_reason(&self) -> Option<String> {
        self.cancel
            .lock()
            .ok()
            .and_then(|mut cancel| cancel.pending_abort_reason.take())
    }

    fn clear_abort_for_resume(&self) {
        if let Ok(mut cancel) = self.cancel.lock() {
            cancel.pending_abort_reason = None;
            let _ = self.cancel_tx.send(cancel.shutdown);
        }
    }

    fn update_snapshot(&self, snapshot: SessionSnapshot) {
        if let Ok(mut guard) = self.snapshot.lock() {
            *guard = snapshot;
        }
    }

    fn status_reply(&self) -> ControlReply {
        let Ok(snap) = self.snapshot.lock() else {
            return ControlReply {
                ok: false,
                state: "unknown".into(),
                arming_mode: "DryRun".into(),
                message: "status lock poisoned".into(),
            };
        };
        ControlReply {
            ok: true,
            state: snap.phase.as_str().into(),
            arming_mode: format!("{:?}", snap.arming_mode),
            message: format!(
                "state={} mode={:?} history={}",
                snap.phase.as_str(),
                snap.arming_mode,
                snap.history_len
            ),
        }
    }
}

enum WorkerCommand {
    Request {
        request: ControlRequest,
        reply_tx: oneshot::Sender<ControlReply>,
    },
    SpeechOnset,
    SpeechEnded,
    Shutdown,
}

type SpeechCaptureHook<C> = Box<dyn FnMut(&mut C, bool) + Send>;

struct SessionWorker<C, I, A, O> {
    session: Session,
    capture: C,
    inference: I,
    actuator: A,
    overlay: O,
    on_speech_capture: Option<SpeechCaptureHook<C>>,
    max_turns: usize,
    started_at: Instant,
    shared: Arc<SharedState>,
}

impl<C, I, A, O> SessionWorker<C, I, A, O>
where
    C: ScreenCapture,
    I: InferenceBackend,
    A: InputActuator,
    O: OverlaySurface,
{
    fn run(mut self, rx: &mpsc::Receiver<WorkerCommand>) {
        while let Ok(cmd) = rx.recv() {
            if self.shared.is_shutdown() || matches!(cmd, WorkerCommand::Shutdown) {
                let _ = self.overlay.clear();
                break;
            }
            match cmd {
                WorkerCommand::Shutdown => {
                    let _ = self.overlay.clear();
                    break;
                }
                WorkerCommand::SpeechOnset => self.handle_speech_onset(),
                WorkerCommand::SpeechEnded => self.handle_speech_ended(),
                WorkerCommand::Request { request, reply_tx } => {
                    let reply = self.handle_request(request);
                    let _ = reply_tx.send(reply);
                }
            }
        }
    }

    fn handle_speech_onset(&mut self) {
        if self.session.snapshot().phase != SessionPhase::Idle {
            return;
        }
        let _ = self.overlay.render(&[Annotation::TextBanner {
            text: format!("[{}] listening...", SessionActivity::Listening.label()),
        }]);
        if let Some(hook) = self.on_speech_capture.as_mut() {
            hook(&mut self.capture, true);
        }
    }

    fn handle_speech_ended(&mut self) {
        if let Some(hook) = self.on_speech_capture.as_mut() {
            hook(&mut self.capture, false);
        }
        if self.session.snapshot().phase == SessionPhase::Idle {
            let _ = self.overlay.clear();
        }
    }

    fn invalidate_speculative_capture(&mut self) {
        if let Some(hook) = self.on_speech_capture.as_mut() {
            hook(&mut self.capture, false);
        }
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn handle_request(&mut self, request: ControlRequest) -> ControlReply {
        let result = match request {
            ControlRequest::Abort { reason } => self.handle_abort(reason),
            ControlRequest::Confirm => self.handle_confirm(true),
            ControlRequest::Deny => self.handle_confirm(false),
            ControlRequest::Resume => self.handle_resume(),
            ControlRequest::Status => Ok(self.shared.status_reply().message),
            ControlRequest::Instruct { instruction } => self.handle_instruction(instruction),
        };

        let snapshot = self.session.snapshot();
        self.shared.update_snapshot(snapshot.clone());
        match result {
            Ok(message) => ControlReply {
                ok: true,
                state: snapshot.phase.as_str().into(),
                arming_mode: format!("{:?}", snapshot.arming_mode),
                message,
            },
            Err(err) => ControlReply {
                ok: false,
                state: snapshot.phase.as_str().into(),
                arming_mode: format!("{:?}", snapshot.arming_mode),
                message: err.to_string(),
            },
        }
    }

    fn handle_abort(&mut self, reason: Option<String>) -> Result<String, PortError> {
        self.invalidate_speculative_capture();
        let _ = self.shared.take_abort_reason();
        let detail = reason.unwrap_or_else(|| "kill switch".into());
        self.session.trigger_takeover(detail, &mut self.overlay)?;
        Ok("session paused by takeover".into())
    }

    fn handle_confirm(&mut self, approved: bool) -> Result<String, PortError> {
        self.invalidate_speculative_capture();
        let now_ms = self.now_ms();
        let outcome = self.session.confirm_pending_at(
            approved,
            now_ms,
            &mut self.actuator,
            &mut self.overlay,
        )?;
        Ok(format_outcome(&outcome))
    }

    fn handle_resume(&mut self) -> Result<String, PortError> {
        self.invalidate_speculative_capture();
        self.shared.clear_abort_for_resume();
        self.session.resume(&mut self.overlay)?;
        Ok("session resumed".into())
    }

    fn handle_instruction(&mut self, instruction: String) -> Result<String, PortError> {
        if let Some(reason) = self.shared.take_abort_reason() {
            self.session
                .trigger_takeover(reason.clone(), &mut self.overlay)?;
            return Ok(format_outcome(&SessionOutcome::PausedByTakeover { reason }));
        }

        let turn_started = Instant::now();
        let shared = Arc::clone(&self.shared);
        let started_at = self.started_at;
        let result = self.session.run_multi_turn_with_hooks(
            instruction,
            MultiTurnBudget::new(self.max_turns),
            &mut self.capture,
            &mut self.inference,
            &mut self.actuator,
            &mut self.overlay,
            || shared.take_abort_reason(),
            |_| u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
            |_| Ok(!shared.is_shutdown()),
        );
        match result {
            Ok(report) => {
                let mut timings = report.timings;
                timings.total_ms =
                    u64::try_from(turn_started.elapsed().as_millis()).unwrap_or(u64::MAX);
                info!(
                    capture_ms = timings.capture_ms,
                    inference_ms = timings.inference_ms,
                    dispatch_ms = timings.dispatch_ms,
                    total_ms = timings.total_ms,
                    turns = timings.turns_executed,
                    total_actions = report.total_actions,
                    local_fast_path = timings.used_local_fast_path,
                    "completed session instruction"
                );
                Ok(format_multi_turn_report(&report))
            }
            Err(err) => {
                if let Some(reason) = self.shared.take_abort_reason() {
                    self.session
                        .trigger_takeover(reason.clone(), &mut self.overlay)?;
                    return Ok(format_outcome(&SessionOutcome::PausedByTakeover { reason }));
                }
                Err(err)
            }
        }
    }
}

/// Long-lived daemon serving [`ControlRequest`]s against concrete or fake ports.
pub struct DaemonServer<C, I, A, O> {
    session: Option<Session>,
    capture: Option<C>,
    inference: Option<I>,
    actuator: Option<A>,
    overlay: Option<O>,
    voice: Option<Box<dyn VoiceDirectiveSource + Send>>,
    on_speech_capture: Option<SpeechCaptureHook<C>>,
    max_turns: usize,
    socket_path: PathBuf,
    listener: UnixListener,
    shared: Arc<SharedState>,
}

impl<C, I, A, O> std::fmt::Debug for DaemonServer<C, I, A, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonServer")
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
    C: ScreenCapture + Send + 'static,
    I: InferenceBackend + Send + 'static,
    A: InputActuator + Send + 'static,
    O: OverlaySurface + Send + 'static,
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
        let (cancel_tx, _) = watch::channel(false);
        Self::bind_with_cancel(
            socket_path,
            session,
            capture,
            inference,
            actuator,
            overlay,
            cancel_tx,
        )
    }

    /// Binds the control socket with a caller-owned cancellation sender notified immediately on
    /// [`ControlRequest::Abort`] and daemon shutdown.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the UNIX control socket cannot be bound.
    pub fn bind_with_cancel(
        socket_path: PathBuf,
        session: Session,
        capture: C,
        inference: I,
        actuator: A,
        overlay: O,
        cancel_tx: watch::Sender<bool>,
    ) -> Result<Self, PortError> {
        let listener = bind_control_socket(&socket_path)?;
        let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
        Ok(Self {
            session: Some(session),
            capture: Some(capture),
            inference: Some(inference),
            actuator: Some(actuator),
            overlay: Some(overlay),
            voice: None,
            on_speech_capture: None,
            max_turns: 1,
            socket_path,
            listener,
            shared,
        })
    }

    /// Configures the maximum observe->act turns per instruction (clamped to at least 1).
    #[must_use]
    pub const fn with_max_turns(mut self, max_turns: usize) -> Self {
        self.max_turns = if max_turns == 0 { 1 } else { max_turns };
        self
    }

    /// Attaches an optional local voice directive source polled alongside the UNIX control socket.
    #[must_use]
    pub fn with_voice_source(mut self, voice: Box<dyn VoiceDirectiveSource + Send>) -> Self {
        self.voice = Some(voice);
        self
    }

    /// Registers an optional hook run on the session worker for voice speech capture lifecycle:
    /// `prefetch = true` on speech onset, `prefetch = false` to invalidate cached speculative frames.
    #[must_use]
    pub fn with_speech_capture_hook(
        mut self,
        hook: impl FnMut(&mut C, bool) + Send + 'static,
    ) -> Self {
        self.on_speech_capture = Some(Box::new(hook));
        self
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Spawns the dedicated session worker thread and serves incoming UNIX control socket
    /// connections until `shutdown` resolves.
    ///
    /// `Status` and `Abort` reply immediately without waiting for any in-flight inference turn.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the worker thread fails to spawn or accepting fails fatally.
    #[instrument(skip_all, fields(socket = %self.socket_path.display()))]
    pub async fn serve_until(
        &mut self,
        mut shutdown: oneshot::Receiver<()>,
    ) -> Result<(), PortError> {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let worker = self.take_worker()?;
        let worker_handle = thread::Builder::new()
            .name("wingsuit-session".into())
            .spawn(move || worker.run(&cmd_rx))
            .map_err(|err| PortError::new("daemon", format!("spawn session thread: {err}")))?;
        let voice_handle = self
            .voice
            .take()
            .map(|voice| spawn_voice_poller(voice, cmd_tx.clone(), Arc::clone(&self.shared)))
            .transpose()?;

        info!(socket = %self.socket_path.display(), "wingsuit daemon listening");
        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    self.shared.record_shutdown();
                    let _ = cmd_tx.send(WorkerCommand::Shutdown);
                    join_daemon_threads(worker_handle, voice_handle).await;
                    return Ok(());
                }
                accepted = self.listener.accept() => {
                    let (stream, _) = match accepted {
                        Ok(pair) => pair,
                        Err(err) => {
                            self.shared.record_shutdown();
                            let _ = cmd_tx.send(WorkerCommand::Shutdown);
                            join_daemon_threads(worker_handle, voice_handle).await;
                            return Err(PortError::new("control", format!("accept failed: {err}")));
                        }
                    };
                    let tx = cmd_tx.clone();
                    let shared = Arc::clone(&self.shared);
                    tokio::spawn(async move {
                        handle_client_connection(stream, tx, shared).await;
                    });
                }
            }
        }
    }

    fn take_worker(&mut self) -> Result<SessionWorker<C, I, A, O>, PortError> {
        let session = self
            .session
            .take()
            .ok_or_else(|| PortError::new("daemon", "daemon already started"))?;
        let capture = self
            .capture
            .take()
            .ok_or_else(|| PortError::new("daemon", "capture already moved"))?;
        let inference = self
            .inference
            .take()
            .ok_or_else(|| PortError::new("daemon", "inference already moved"))?;
        let actuator = self
            .actuator
            .take()
            .ok_or_else(|| PortError::new("daemon", "actuator already moved"))?;
        let overlay = self
            .overlay
            .take()
            .ok_or_else(|| PortError::new("daemon", "overlay already moved"))?;

        Ok(SessionWorker {
            session,
            capture,
            inference,
            actuator,
            overlay,
            on_speech_capture: self.on_speech_capture.take(),
            max_turns: self.max_turns,
            started_at: Instant::now(),
            shared: Arc::clone(&self.shared),
        })
    }
}

const VOICE_POLL_INTERVAL: Duration = Duration::from_millis(20);
const VOICE_ERROR_BACKOFF: Duration = Duration::from_secs(1);

struct VoicePollerHandle {
    stop_tx: mpsc::Sender<()>,
    join: thread::JoinHandle<()>,
}

fn spawn_voice_poller(
    mut voice: Box<dyn VoiceDirectiveSource + Send>,
    cmd_tx: mpsc::Sender<WorkerCommand>,
    shared: Arc<SharedState>,
) -> Result<VoicePollerHandle, PortError> {
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let join = thread::Builder::new()
        .name("wingsuit-voice".into())
        .spawn(move || {
            run_voice_poll_loop(voice.as_mut(), &cmd_tx, &shared, &stop_rx);
        })
        .map_err(|err| PortError::new("daemon", format!("spawn voice thread: {err}")))?;
    Ok(VoicePollerHandle { stop_tx, join })
}

fn run_voice_poll_loop(
    voice: &mut dyn VoiceDirectiveSource,
    cmd_tx: &mpsc::Sender<WorkerCommand>,
    shared: &Arc<SharedState>,
    stop_rx: &mpsc::Receiver<()>,
) {
    let mut was_speaking = false;
    let mut consecutive_errors: u32 = 0;
    while !shared.is_shutdown() {
        let had_error = poll_voice_once(
            voice,
            cmd_tx,
            shared,
            &mut was_speaking,
            &mut consecutive_errors,
        );
        let delay = if had_error {
            VOICE_ERROR_BACKOFF
        } else {
            VOICE_POLL_INTERVAL
        };
        if stop_rx.recv_timeout(delay).is_ok() {
            break;
        }
    }
}

fn record_voice_error(err: &PortError, consecutive_errors: &mut u32) {
    *consecutive_errors = consecutive_errors.saturating_add(1);
    if *consecutive_errors == 1 || (*consecutive_errors).is_multiple_of(30) {
        warn!(
            error = %err,
            consecutive = *consecutive_errors,
            "local voice pipeline error"
        );
    }
}

fn poll_voice_once(
    voice: &mut dyn VoiceDirectiveSource,
    cmd_tx: &mpsc::Sender<WorkerCommand>,
    shared: &Arc<SharedState>,
    was_speaking: &mut bool,
    consecutive_errors: &mut u32,
) -> bool {
    let directive = match voice.poll_directive() {
        Ok(dir) => {
            *consecutive_errors = 0;
            dir
        }
        Err(err) => {
            record_voice_error(&err, consecutive_errors);
            return true;
        }
    };
    let speaking = voice.is_speaking();
    if speaking && !*was_speaking {
        debug!("voice onset forwarded to session worker");
        let _ = cmd_tx.send(WorkerCommand::SpeechOnset);
    } else if !speaking && *was_speaking && directive.is_none() {
        debug!("voice ended without directive; clearing listening indicator");
        let _ = cmd_tx.send(WorkerCommand::SpeechEnded);
    }
    *was_speaking = speaking;

    if let Some(directive) = directive {
        dispatch_voice_directive(directive, cmd_tx, shared);
    }
    false
}

fn dispatch_voice_directive(
    directive: VoiceDirective,
    cmd_tx: &mpsc::Sender<WorkerCommand>,
    shared: &Arc<SharedState>,
) {
    let request = match directive {
        VoiceDirective::Abort => {
            let reason = "voice stop".to_owned();
            let _ = shared.record_abort(reason.clone());
            ControlRequest::Abort {
                reason: Some(reason),
            }
        }
        VoiceDirective::Confirm => ControlRequest::Confirm,
        VoiceDirective::Deny => ControlRequest::Deny,
        VoiceDirective::Resume => ControlRequest::Resume,
        VoiceDirective::Instruction(instruction) => ControlRequest::Instruct { instruction },
    };
    let (reply_tx, _ignored) = oneshot::channel();
    let _ = cmd_tx.send(WorkerCommand::Request { request, reply_tx });
}

async fn join_daemon_threads(worker: thread::JoinHandle<()>, voice: Option<VoicePollerHandle>) {
    if let Some(handle) = voice {
        let _ = handle.stop_tx.send(());
        let _ = tokio::task::spawn_blocking(move || handle.join.join()).await;
    }
    let _ = tokio::task::spawn_blocking(move || worker.join()).await;
}

async fn handle_client_connection(
    mut stream: UnixStream,
    cmd_tx: mpsc::Sender<WorkerCommand>,
    shared: Arc<SharedState>,
) {
    let request = match read_request(&mut stream).await {
        Ok(req) => req,
        Err(err) => {
            warn!(error = %err, "ignoring malformed control request");
            return;
        }
    };

    let reply = dispatch_socket_request(request, &cmd_tx, &shared).await;
    if let Err(err) = write_reply(&mut stream, &reply).await {
        warn!(error = %err, "failed writing control reply");
    }
}

async fn dispatch_socket_request(
    request: ControlRequest,
    cmd_tx: &mpsc::Sender<WorkerCommand>,
    shared: &Arc<SharedState>,
) -> ControlReply {
    match request {
        ControlRequest::Status => shared.status_reply(),
        ControlRequest::Abort { reason } => {
            let detail = reason.unwrap_or_else(|| "kill switch".into());
            let immediate = shared.record_abort(detail.clone());
            let (reply_tx, _ignored) = oneshot::channel();
            let _ = cmd_tx.send(WorkerCommand::Request {
                request: ControlRequest::Abort {
                    reason: Some(detail),
                },
                reply_tx,
            });
            immediate
        }
        other => {
            let (reply_tx, reply_rx) = oneshot::channel();
            if cmd_tx
                .send(WorkerCommand::Request {
                    request: other,
                    reply_tx,
                })
                .is_err()
            {
                return ControlReply {
                    ok: false,
                    state: "stopped".into(),
                    arming_mode: "DryRun".into(),
                    message: "session worker unavailable".into(),
                };
            }
            reply_rx.await.unwrap_or_else(|_| ControlReply {
                ok: false,
                state: "stopped".into(),
                arming_mode: "DryRun".into(),
                message: "session worker dropped reply".into(),
            })
        }
    }
}

fn format_multi_turn_report(report: &wingsuit_core::MultiTurnReport) -> String {
    let summary = format_outcome(&report.outcome);
    if report.turns > 1 {
        format!(
            "{summary} ({} turns, {} total action(s))",
            report.turns, report.total_actions
        )
    } else {
        summary
    }
}

fn format_outcome(outcome: &SessionOutcome) -> String {
    match outcome {
        SessionOutcome::Executed { count } => format!("executed {count} action(s)"),
        SessionOutcome::Previewed { count } => format!("previewed {count} action(s) in dry-run"),
        SessionOutcome::Guided { count } => format!("guided {count} action(s) without OS input"),
        SessionOutcome::AwaitingConfirmation { reason } => {
            format!("awaiting confirmation: {reason}")
        }
        SessionOutcome::Blocked { reason } => format!("blocked: {reason}"),
        SessionOutcome::PausedByTakeover { reason } => format!("paused by takeover: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::watch;
    use wingsuit_core::{ArmingMode, SafetyGate, Session};

    use super::SharedState;

    #[test]
    fn resume_clears_abort_cancel_but_preserves_sticky_shutdown() {
        let session = Session::new(ArmingMode::DryRun, SafetyGate::standard());
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let shared = SharedState::new(session.snapshot(), cancel_tx);

        let _ = shared.record_abort("Super+Escape".into());
        assert!(*cancel_rx.borrow());
        assert!(!shared.is_shutdown());

        shared.clear_abort_for_resume();
        assert!(!*cancel_rx.borrow());

        shared.record_shutdown();
        assert!(*cancel_rx.borrow());
        assert!(shared.is_shutdown());

        shared.clear_abort_for_resume();
        assert!(
            *cancel_rx.borrow(),
            "shutdown cancellation must stay sticky across resume"
        );
    }
}
