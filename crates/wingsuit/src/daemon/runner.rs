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
    ActionHistoryEntry, DesktopAction, Frame, InferenceBackend, InputActuator, MultiTurnBudget,
    MultiTurnProgress, OverlaySurface, PortError, ScreenCapture, Session, SessionActivity,
    SessionOutcome, SessionPhase, SessionSnapshot,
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

/// Hook invoked on the session worker before planning an instruction (e.g., monitor routing).
pub type BeforeInstructionHook = Box<dyn FnMut(&str) -> Result<(), PortError> + Send>;

/// Hook invoked after an actuating turn when budget remains to check whether the goal is complete.
pub type GoalCompletionHook =
    Box<dyn FnMut(&Frame, &str, &[ActionHistoryEntry]) -> Result<bool, PortError> + Send>;

struct SessionWorker<C, I, A, O> {
    session: Session,
    capture: C,
    inference: I,
    actuator: A,
    overlay: O,
    on_speech_capture: Option<SpeechCaptureHook<C>>,
    on_before_instruction: Option<BeforeInstructionHook>,
    on_goal_completed: Option<GoalCompletionHook>,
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
        let _ = self.overlay.set_activity(SessionActivity::Listening);
        if let Some(hook) = self.on_speech_capture.as_mut() {
            hook(&mut self.capture, true);
        }
    }

    fn handle_speech_ended(&mut self) {
        if let Some(hook) = self.on_speech_capture.as_mut() {
            hook(&mut self.capture, false);
        }
        if self.session.snapshot().phase == SessionPhase::Idle {
            let _ = self.overlay.set_activity(SessionActivity::Idle);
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

    fn handle_pending_takeover(&mut self) -> Result<Option<String>, PortError> {
        let Some(reason) = self.shared.take_abort_reason() else {
            return Ok(None);
        };
        self.session
            .trigger_takeover(reason.clone(), &mut self.overlay)?;
        Ok(Some(format_outcome(&SessionOutcome::PausedByTakeover {
            reason,
        })))
    }

    fn run_before_instruction(&mut self, instruction: &str) -> Result<Option<String>, PortError> {
        let hook_result = self
            .on_before_instruction
            .as_mut()
            .map_or(Ok(()), |hook| hook(instruction));
        if let Some(outcome) = self.handle_pending_takeover()? {
            return Ok(Some(outcome));
        }
        hook_result?;
        Ok(None)
    }

    fn handle_instruction(&mut self, instruction: String) -> Result<String, PortError> {
        if let Some(outcome) = self.handle_pending_takeover()? {
            return Ok(outcome);
        }
        let phase = self.session.snapshot().phase;
        if !matches!(
            phase,
            SessionPhase::PausedByTakeover | SessionPhase::AwaitingConfirmation
        ) && let Some(outcome) = self.run_before_instruction(&instruction)?
        {
            return Ok(outcome);
        }

        let turn_started = Instant::now();
        let shared = Arc::clone(&self.shared);
        let started_at = self.started_at;
        let on_goal_completed = &mut self.on_goal_completed;
        let result = self.session.run_multi_turn_with_hooks(
            instruction,
            MultiTurnBudget::new(self.max_turns),
            &mut self.capture,
            &mut self.inference,
            &mut self.actuator,
            &mut self.overlay,
            || shared.take_abort_reason(),
            |_| u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
            |progress, capture| {
                evaluate_goal_completion(&shared, on_goal_completed.as_mut(), progress, capture)
            },
        );
        match result {
            Ok(report) => {
                if let Some(outcome) = self.handle_pending_takeover()? {
                    return Ok(outcome);
                }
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
                if let Some(outcome) = self.handle_pending_takeover()? {
                    return Ok(outcome);
                }
                Err(err)
            }
        }
    }
}

fn evaluate_goal_completion<C: ScreenCapture>(
    shared: &SharedState,
    hook: Option<&mut GoalCompletionHook>,
    progress: &MultiTurnProgress<'_>,
    capture: &mut C,
) -> Result<bool, PortError> {
    if shared.is_shutdown() {
        return Ok(false);
    }
    let Some(check_goal) = hook else {
        return Ok(true);
    };
    let frame = capture.next_frame()?;
    match check_goal(&frame, progress.instruction, progress.history) {
        Ok(completed) => Ok(!completed),
        Err(err) if is_cancellation_error(&err) || shared.is_shutdown() => Err(err),
        Err(err) => {
            warn!(
                error = %err,
                turns_executed = progress.turns_executed,
                "goal completion check failed; continuing within turn budget"
            );
            Ok(true)
        }
    }
}

fn is_cancellation_error(err: &PortError) -> bool {
    err.message == "cancelled" || err.message.contains("cancelled by takeover or shutdown")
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
    on_before_instruction: Option<BeforeInstructionHook>,
    on_goal_completed: Option<GoalCompletionHook>,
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
            on_before_instruction: None,
            on_goal_completed: None,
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

    /// Registers an optional hook run on the session worker right before each instruction turn
    /// (e.g., to route multi-monitor selection before capture and planning).
    #[must_use]
    pub fn with_before_instruction_hook(
        mut self,
        hook: impl FnMut(&str) -> Result<(), PortError> + Send + 'static,
    ) -> Self {
        self.on_before_instruction = Some(Box::new(hook));
        self
    }

    /// Registers an optional hook run after an actuating turn when budget remains to check whether
    /// the user's goal is already completed (`Ok(true)` stops early).
    #[must_use]
    pub fn with_goal_completion_hook(
        mut self,
        hook: impl FnMut(&Frame, &str, &[ActionHistoryEntry]) -> Result<bool, PortError>
        + Send
        + 'static,
    ) -> Self {
        self.on_goal_completed = Some(Box::new(hook));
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
            on_before_instruction: self.on_before_instruction.take(),
            on_goal_completed: self.on_goal_completed.take(),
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
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Instant;

    use tokio::sync::watch;
    use wingsuit_core::{
        Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MouseButton,
        OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate, ScreenCapture,
        Session, SessionActivity, SessionPhase, TurnRequest, TurnResponse, ViewportPoint,
    };

    use super::{DryRunNoopActuator, SessionWorker, SharedState, WorkerCommand};
    use crate::daemon::control::ControlRequest;

    #[derive(Default)]
    struct DummyCapture {
        calls: Arc<AtomicUsize>,
    }

    impl ScreenCapture for DummyCapture {
        fn next_frame(&mut self) -> Result<Frame, PortError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Frame {
                width: 1280,
                height: 720,
                timestamp_ms: 1,
                encoded_bytes: vec![1, 2, 3],
                mime_type: "image/jpeg".into(),
                cursor: None,
                damage: vec![],
            })
        }
    }

    struct CountingInference {
        calls: Arc<AtomicUsize>,
    }

    impl InferenceBackend for CountingInference {
        fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(TurnResponse::default())
        }
    }

    #[derive(Default)]
    struct RecordingOverlay {
        renders: Vec<Vec<Annotation>>,
        activities: Vec<SessionActivity>,
    }

    impl OverlaySurface for RecordingOverlay {
        fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
            self.renders.push(annotations.to_vec());
            Ok(())
        }

        fn clear(&mut self) -> Result<(), PortError> {
            self.renders.push(Vec::new());
            self.activities.push(SessionActivity::Idle);
            Ok(())
        }

        fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
            self.activities.push(activity);
            Ok(())
        }
    }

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

    #[test]
    fn before_instruction_hook_runs_and_propagates_errors() {
        let session = Session::new(ArmingMode::DryRun, SafetyGate::standard());
        let (cancel_tx, _) = watch::channel(false);
        let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
        let inference_calls = Arc::new(AtomicUsize::new(0));
        let hook_calls = Arc::new(AtomicUsize::new(0));

        let hook_counter = Arc::clone(&hook_calls);
        let mut worker = SessionWorker {
            session,
            capture: DummyCapture::default(),
            inference: CountingInference {
                calls: Arc::clone(&inference_calls),
            },
            actuator: DryRunNoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: Some(Box::new(move |instr| {
                hook_counter.fetch_add(1, Ordering::SeqCst);
                if instr == "fail routing" {
                    return Err(PortError::new("routing", "boom"));
                }
                Ok(())
            })),
            on_goal_completed: None,
            max_turns: 1,
            started_at: Instant::now(),
            shared,
        };

        let ok_reply = worker.handle_request(ControlRequest::Instruct {
            instruction: "open terminal".into(),
        });
        assert!(ok_reply.ok);
        assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
        assert_eq!(inference_calls.load(Ordering::SeqCst), 1);

        let err_reply = worker.handle_request(ControlRequest::Instruct {
            instruction: "fail routing".into(),
        });
        assert!(!err_reply.ok);
        assert!(err_reply.message.contains("routing: boom"));
        assert_eq!(hook_calls.load(Ordering::SeqCst), 2);
        assert_eq!(inference_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn before_instruction_hook_handles_abort_fired_during_hook() {
        let session = Session::new(ArmingMode::DryRun, SafetyGate::standard());
        let (cancel_tx, _) = watch::channel(false);
        let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
        let inference_calls = Arc::new(AtomicUsize::new(0));

        let hook_shared = Arc::clone(&shared);
        let mut worker = SessionWorker {
            session,
            capture: DummyCapture::default(),
            inference: CountingInference {
                calls: Arc::clone(&inference_calls),
            },
            actuator: DryRunNoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: Some(Box::new(move |_| {
                let _ = hook_shared.record_abort("Super+Escape".into());
                Err(PortError::new("decision", "cancelled"))
            })),
            on_goal_completed: None,
            max_turns: 1,
            started_at: Instant::now(),
            shared,
        };

        let reply = worker.handle_request(ControlRequest::Instruct {
            instruction: "click button".into(),
        });
        assert!(reply.ok);
        assert_eq!(reply.state, SessionPhase::PausedByTakeover.as_str());
        assert!(reply.message.contains("paused by takeover: Super+Escape"));
        assert_eq!(inference_calls.load(Ordering::SeqCst), 0);
    }

    struct ConfirmInference {
        calls: Arc<AtomicUsize>,
    }

    impl InferenceBackend for ConfirmInference {
        fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(TurnResponse {
                steps: vec![ProposedStep {
                    call_id: None,
                    tool_name: None,
                    action: DesktopAction::Click {
                        at: ViewportPoint::CENTER,
                        button: MouseButton::Left,
                    },
                    intent: "confirm risky click".into(),
                    provider_safety: ProviderSafetyHint::RequireConfirmation {
                        explanation: "needs approval".into(),
                    },
                }],
                annotations: vec![],
                message: None,
            })
        }
    }

    #[test]
    fn paused_skips_before_instruction_hook_and_preserves_overlay() {
        let session = Session::new(ArmingMode::DryRun, SafetyGate::standard());
        let (cancel_tx, _) = watch::channel(false);
        let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
        let inference_calls = Arc::new(AtomicUsize::new(0));
        let hook_calls = Arc::new(AtomicUsize::new(0));

        let hook_counter = Arc::clone(&hook_calls);
        let mut paused_worker = SessionWorker {
            session,
            capture: DummyCapture::default(),
            inference: CountingInference {
                calls: Arc::clone(&inference_calls),
            },
            actuator: DryRunNoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: Some(Box::new(move |_| {
                hook_counter.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            on_goal_completed: None,
            max_turns: 1,
            started_at: Instant::now(),
            shared,
        };

        let abort_reply = paused_worker.handle_request(ControlRequest::Abort {
            reason: Some("Super+Escape".into()),
        });
        assert!(abort_reply.ok);
        let renders_after_abort = paused_worker.overlay.renders.len();

        let instruct_while_paused = paused_worker.handle_request(ControlRequest::Instruct {
            instruction: "click button".into(),
        });
        assert!(instruct_while_paused.ok);
        assert_eq!(
            (
                instruct_while_paused.state.as_str(),
                hook_calls.load(Ordering::SeqCst),
                inference_calls.load(Ordering::SeqCst),
                paused_worker.overlay.renders.len(),
            ),
            (
                SessionPhase::PausedByTakeover.as_str(),
                0,
                0,
                renders_after_abort,
            )
        );
    }

    #[test]
    fn awaiting_confirmation_skips_before_instruction_hook() {
        let confirm_session = Session::new(ArmingMode::Armed, SafetyGate::standard());
        let (confirm_cancel_tx, _) = watch::channel(false);
        let confirm_shared = Arc::new(SharedState::new(
            confirm_session.snapshot(),
            confirm_cancel_tx,
        ));
        let confirm_inference_calls = Arc::new(AtomicUsize::new(0));
        let confirm_hook_calls = Arc::new(AtomicUsize::new(0));
        let confirm_hook_counter = Arc::clone(&confirm_hook_calls);

        let mut confirm_worker = SessionWorker {
            session: confirm_session,
            capture: DummyCapture::default(),
            inference: ConfirmInference {
                calls: Arc::clone(&confirm_inference_calls),
            },
            actuator: DryRunNoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: Some(Box::new(move |_| {
                confirm_hook_counter.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            on_goal_completed: None,
            max_turns: 1,
            started_at: Instant::now(),
            shared: confirm_shared,
        };

        let first = confirm_worker.handle_request(ControlRequest::Instruct {
            instruction: "first instruction".into(),
        });
        assert!(first.ok);
        assert_eq!(first.state, SessionPhase::AwaitingConfirmation.as_str());
        assert_eq!(confirm_hook_calls.load(Ordering::SeqCst), 1);

        let second = confirm_worker.handle_request(ControlRequest::Instruct {
            instruction: "second instruction".into(),
        });
        assert_eq!(
            (
                second.state.as_str(),
                confirm_hook_calls.load(Ordering::SeqCst),
                confirm_inference_calls.load(Ordering::SeqCst),
            ),
            (SessionPhase::AwaitingConfirmation.as_str(), 1, 2)
        );
    }

    struct ClickInference {
        calls: Arc<AtomicUsize>,
    }

    impl InferenceBackend for ClickInference {
        fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(TurnResponse {
                steps: vec![ProposedStep {
                    call_id: Some("c1".into()),
                    tool_name: Some("click_at".into()),
                    action: DesktopAction::Click {
                        at: ViewportPoint::CENTER,
                        button: MouseButton::Left,
                    },
                    intent: "click center".into(),
                    provider_safety: ProviderSafetyHint::Regular,
                }],
                annotations: vec![],
                message: None,
            })
        }
    }

    #[derive(Default)]
    struct NoopActuator;

    impl InputActuator for NoopActuator {
        fn execute(&mut self, _action: &DesktopAction) -> Result<(), PortError> {
            Ok(())
        }
    }

    #[test]
    fn speech_onset_and_ended_drive_overlay_activity_without_center_banner() {
        let session = Session::new(ArmingMode::DryRun, SafetyGate::standard());
        let (cancel_tx, _) = watch::channel(false);
        let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(WorkerCommand::SpeechOnset).expect("send onset");
        tx.send(WorkerCommand::SpeechEnded).expect("send ended");
        tx.send(WorkerCommand::Shutdown).expect("send shutdown");

        let mut worker = SessionWorker {
            session,
            capture: DummyCapture::default(),
            inference: CountingInference {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            actuator: DryRunNoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: None,
            on_goal_completed: None,
            max_turns: 1,
            started_at: Instant::now(),
            shared,
        };

        // Call handlers directly so we can inspect overlay state after the run.
        worker.handle_speech_onset();
        worker.handle_speech_ended();
        assert_eq!(
            worker.overlay.activities,
            vec![SessionActivity::Listening, SessionActivity::Idle]
        );
        assert_eq!(worker.overlay.renders.len(), 0);
        drop(rx);
    }

    #[test]
    fn goal_completion_hook_skips_extra_capture_when_none() {
        let capture_calls_no_hook = Arc::new(AtomicUsize::new(0));
        let inference_calls_no_hook = Arc::new(AtomicUsize::new(0));
        let session_no_hook = Session::new(ArmingMode::Armed, SafetyGate::standard());
        let (cancel_tx, _) = watch::channel(false);
        let shared_no_hook = Arc::new(SharedState::new(session_no_hook.snapshot(), cancel_tx));
        let mut worker_no_hook = SessionWorker {
            session: session_no_hook,
            capture: DummyCapture {
                calls: Arc::clone(&capture_calls_no_hook),
            },
            inference: ClickInference {
                calls: Arc::clone(&inference_calls_no_hook),
            },
            actuator: NoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: None,
            on_goal_completed: None,
            max_turns: 3,
            started_at: Instant::now(),
            shared: shared_no_hook,
        };
        let reply_no_hook = worker_no_hook.handle_request(ControlRequest::Instruct {
            instruction: "click three times".into(),
        });
        assert!(reply_no_hook.ok);
        assert_eq!(inference_calls_no_hook.load(Ordering::SeqCst), 3);
        assert_eq!(capture_calls_no_hook.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn goal_completion_hook_stops_early_and_continues_on_transient_errors() {
        let capture_calls = Arc::new(AtomicUsize::new(0));
        let inference_calls = Arc::new(AtomicUsize::new(0));
        let hook_calls = Arc::new(AtomicUsize::new(0));
        let hook_counter = Arc::clone(&hook_calls);
        let session = Session::new(ArmingMode::Armed, SafetyGate::standard());
        let (cancel_tx, _) = watch::channel(false);
        let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
        let mut worker = SessionWorker {
            session,
            capture: DummyCapture {
                calls: Arc::clone(&capture_calls),
            },
            inference: ClickInference {
                calls: Arc::clone(&inference_calls),
            },
            actuator: NoopActuator,
            overlay: RecordingOverlay::default(),
            on_speech_capture: None,
            on_before_instruction: None,
            on_goal_completed: Some(Box::new(move |_frame, _instr, history| {
                let n = hook_counter.fetch_add(1, Ordering::SeqCst);
                assert_eq!(history.len(), n + 1);
                if n == 0 {
                    return Err(PortError::new("decision", "HTTP 503"));
                }
                Ok(true)
            })),
            max_turns: 4,
            started_at: Instant::now(),
            shared,
        };
        let reply = worker.handle_request(ControlRequest::Instruct {
            instruction: "open menu".into(),
        });
        assert!(reply.ok);
        assert_eq!(reply.state, SessionPhase::Idle.as_str());
        assert_eq!(inference_calls.load(Ordering::SeqCst), 2);
        assert_eq!(hook_calls.load(Ordering::SeqCst), 2);
        assert_eq!(capture_calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn abort_during_goal_completion_preserves_paused_by_takeover_on_ok_and_cancel() {
        for return_ok_true in [true, false] {
            let session = Session::new(ArmingMode::Armed, SafetyGate::standard());
            let (cancel_tx, _) = watch::channel(false);
            let shared = Arc::new(SharedState::new(session.snapshot(), cancel_tx));
            let hook_shared = Arc::clone(&shared);
            let inference_calls = Arc::new(AtomicUsize::new(0));
            let mut worker = SessionWorker {
                session,
                capture: DummyCapture::default(),
                inference: ClickInference {
                    calls: Arc::clone(&inference_calls),
                },
                actuator: NoopActuator,
                overlay: RecordingOverlay::default(),
                on_speech_capture: None,
                on_before_instruction: None,
                on_goal_completed: Some(Box::new(move |_frame, _instr, _history| {
                    let _ = hook_shared.record_abort("Super+Escape".into());
                    if return_ok_true {
                        Ok(true)
                    } else {
                        Err(PortError::new("decision", "cancelled"))
                    }
                })),
                max_turns: 4,
                started_at: Instant::now(),
                shared: Arc::clone(&shared),
            };

            let reply = worker.handle_request(ControlRequest::Instruct {
                instruction: "click repeatedly".into(),
            });
            assert!(reply.ok);
            assert_eq!(reply.state, SessionPhase::PausedByTakeover.as_str());
            assert!(reply.message.contains("paused by takeover: Super+Escape"));
            assert_eq!(
                shared.status_reply().state,
                SessionPhase::PausedByTakeover.as_str()
            );
            assert_eq!(inference_calls.load(Ordering::SeqCst), 1);
        }
    }
}
