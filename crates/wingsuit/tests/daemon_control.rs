//! End-to-end integration tests exercising `DaemonServer` over a real UNIX control socket
//! with fake ports (zero live desktop injection or live network calls).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{oneshot, watch};
use wingsuit::daemon::{ControlRequest, DaemonServer, send_control_request};
use wingsuit::inference::DemoInference;
use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MouseButton,
    OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate, ScreenCapture,
    Session, TurnRequest, TurnResponse, ViewportPoint,
};

static SOCKET_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_socket_path(label: &str) -> PathBuf {
    let seq = SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir()
        .join(format!("wingsuit-e2e-{}", std::process::id()))
        .join(format!("{label}-{seq}.sock"))
}

struct FakeCapture;

impl ScreenCapture for FakeCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        Ok(Frame {
            width: 1920,
            height: 1080,
            timestamp_ms: 100,
            encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
            mime_type: "image/jpeg".into(),
            cursor: None,
            damage: vec![],
        })
    }
}

#[derive(Clone, Default)]
struct SharedActuator {
    executed: Arc<Mutex<Vec<DesktopAction>>>,
}

impl InputActuator for SharedActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        self.executed
            .lock()
            .map_err(|_| PortError::new("fake", "actuator lock poisoned"))?
            .push(action.clone());
        Ok(())
    }
}

#[derive(Clone, Default)]
struct SharedOverlay {
    last: Arc<Mutex<Vec<Annotation>>>,
}

impl OverlaySurface for SharedOverlay {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        *self
            .last
            .lock()
            .map_err(|_| PortError::new("fake", "overlay lock poisoned"))? = annotations.to_vec();
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        self.last
            .lock()
            .map_err(|_| PortError::new("fake", "overlay lock poisoned"))?
            .clear();
        Ok(())
    }
}

struct StaticInference {
    response: TurnResponse,
}

impl InferenceBackend for StaticInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        Ok(self.response.clone())
    }
}

#[expect(clippy::expect_used, reason = "test fixture helper for valid point")]
fn sample_click_response(safety: ProviderSafetyHint) -> TurnResponse {
    TurnResponse {
        steps: vec![ProposedStep {
            call_id: Some("call_e2e_1".into()),
            tool_name: Some("click_at".into()),
            action: DesktopAction::Click {
                at: ViewportPoint::new(400, 300).expect("valid point"),
                button: MouseButton::Left,
            },
            intent: "Click button".into(),
            provider_safety: safety,
        }],
        annotations: vec![],
        message: None,
    }
}

#[tokio::test]
async fn dry_run_daemon_previews_via_unix_socket_without_actuating() {
    let socket = temp_socket_path("dry-run");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let mut daemon = DaemonServer::bind(
        socket.clone(),
        Session::new(ArmingMode::DryRun, SafetyGate::standard()),
        FakeCapture,
        StaticInference {
            response: sample_click_response(ProviderSafetyHint::Regular),
        },
        actuator.clone(),
        overlay.clone(),
    )
    .expect("bind daemon");

    let (tx, rx) = oneshot::channel();
    let task = tokio::spawn(async move { daemon.serve_until(rx).await });

    let reply = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "click the button".into(),
        },
    )
    .await
    .expect("instruct reply");

    assert!(reply.ok);
    assert_eq!(reply.arming_mode, "DryRun");
    assert!(actuator.executed.lock().expect("lock").is_empty());
    assert_eq!(overlay.last.lock().expect("lock").len(), 1);

    let _ = tx.send(());
    assert!(task.await.expect("join").is_ok());
}

#[tokio::test]
async fn armed_daemon_confirms_and_aborts_over_unix_socket() {
    let socket = temp_socket_path("armed-confirm-abort");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let mut daemon = DaemonServer::bind(
        socket.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        FakeCapture,
        StaticInference {
            response: sample_click_response(ProviderSafetyHint::RequireConfirmation {
                explanation: "External send".into(),
            }),
        },
        actuator.clone(),
        overlay,
    )
    .expect("bind daemon");

    let (tx, rx) = oneshot::channel();
    let task = tokio::spawn(async move { daemon.serve_until(rx).await });

    let pending = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "send email".into(),
        },
    )
    .await
    .expect("pending reply");
    assert_eq!(pending.state, "awaiting_confirmation");

    let confirmed = send_control_request(&socket, &ControlRequest::Confirm)
        .await
        .expect("confirm reply");
    assert_eq!(confirmed.state, "idle");
    assert_eq!(actuator.executed.lock().expect("lock").len(), 1);

    let aborted = send_control_request(
        &socket,
        &ControlRequest::Abort {
            reason: Some("Super+Escape".into()),
        },
    )
    .await
    .expect("abort reply");
    assert_eq!(aborted.state, "paused_by_takeover");

    let resumed = send_control_request(&socket, &ControlRequest::Resume)
        .await
        .expect("resume reply");
    assert_eq!(resumed.state, "idle");

    let _ = tx.send(());
    assert!(task.await.expect("join").is_ok());
}

struct BlockingInference {
    started_tx: Option<oneshot::Sender<()>>,
    release_rx: std::sync::mpsc::Receiver<()>,
    response: TurnResponse,
}

impl InferenceBackend for BlockingInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        if let Some(tx) = self.started_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.release_rx.recv();
        Ok(self.response.clone())
    }
}

#[tokio::test]
async fn abort_interrupts_inflight_inference_turn_immediately() {
    let socket = temp_socket_path("inflight-abort");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let (started_tx, started_rx) = oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    let mut daemon = DaemonServer::bind(
        socket.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        FakeCapture,
        BlockingInference {
            started_tx: Some(started_tx),
            release_rx,
            response: sample_click_response(ProviderSafetyHint::Regular),
        },
        actuator.clone(),
        overlay,
    )
    .expect("bind daemon");

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let instruct_socket = socket.clone();
    let instruct_task = tokio::spawn(async move {
        send_control_request(
            &instruct_socket,
            &ControlRequest::Instruct {
                instruction: "click the button".into(),
            },
        )
        .await
    });

    started_rx.await.expect("inference started");

    // Abort must reply immediately even while `BlockingInference::plan_turn` is still blocked.
    let abort_reply = send_control_request(
        &socket,
        &ControlRequest::Abort {
            reason: Some("Super+Escape".into()),
        },
    )
    .await
    .expect("abort reply");
    assert!(abort_reply.ok);
    assert_eq!(abort_reply.state, "paused_by_takeover");

    // Releasing the blocked inference turn must yield zero OS clicks because takeover was tripped.
    let _ = release_tx.send(());
    let instruct_reply = instruct_task
        .await
        .expect("instruct join")
        .expect("instruct reply");
    assert_eq!(instruct_reply.state, "paused_by_takeover");
    assert!(actuator.executed.lock().expect("lock").is_empty());

    let _ = shutdown_tx.send(());
    assert!(daemon_task.await.expect("daemon join").is_ok());
}

#[tokio::test]
async fn demo_inference_previews_and_gates_confirmations_over_unix_socket() {
    let socket = temp_socket_path("demo-mode");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let mut daemon = DaemonServer::bind(
        socket.clone(),
        Session::new(ArmingMode::DryRun, SafetyGate::conservative()),
        FakeCapture,
        DemoInference::new(),
        actuator.clone(),
        overlay.clone(),
    )
    .expect("bind demo daemon");

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let preview = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "highlight center".into(),
        },
    )
    .await
    .expect("preview reply");
    assert!(preview.ok);
    assert_eq!(preview.arming_mode, "DryRun");
    assert!(actuator.executed.lock().expect("lock").is_empty());
    assert!(overlay.last.lock().expect("lock").len() >= 3);

    let confirm_req = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "confirm sending message".into(),
        },
    )
    .await
    .expect("confirm prompt reply");
    assert_eq!(confirm_req.state, "awaiting_confirmation");

    let denied = send_control_request(&socket, &ControlRequest::Deny)
        .await
        .expect("deny reply");
    assert_eq!(denied.state, "idle");

    let _ = shutdown_tx.send(());
    assert!(daemon_task.await.expect("daemon join").is_ok());
}

struct CancellableInference {
    runtime: tokio::runtime::Handle,
    cancel_rx: watch::Receiver<bool>,
    started_tx: Option<oneshot::Sender<()>>,
    block_first_turn: bool,
    response: TurnResponse,
}

impl InferenceBackend for CancellableInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        if std::mem::replace(&mut self.block_first_turn, false) {
            if let Some(tx) = self.started_tx.take() {
                let _ = tx.send(());
            }
            let mut rx = self.cancel_rx.clone();
            let _ = self.runtime.block_on(rx.wait_for(|cancelled| *cancelled));
            return Err(PortError::new("fake", "request cancelled"));
        }
        if *self.cancel_rx.borrow() {
            return Err(PortError::new("fake", "cancel flag still set after resume"));
        }
        Ok(self.response.clone())
    }
}

#[tokio::test]
async fn shutdown_cancels_inflight_inference_immediately() {
    let socket = temp_socket_path("shutdown-cancel");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let (started_tx, started_rx) = oneshot::channel();

    let mut daemon = DaemonServer::bind_with_cancel(
        socket.clone(),
        Session::new(ArmingMode::DryRun, SafetyGate::standard()),
        FakeCapture,
        CancellableInference {
            runtime: tokio::runtime::Handle::current(),
            cancel_rx,
            started_tx: Some(started_tx),
            block_first_turn: true,
            response: sample_click_response(ProviderSafetyHint::Regular),
        },
        actuator,
        overlay,
        cancel_tx,
    )
    .expect("bind daemon");

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let instruct_socket = socket.clone();
    let instruct_task = tokio::spawn(async move {
        send_control_request(
            &instruct_socket,
            &ControlRequest::Instruct {
                instruction: "slow turn".into(),
            },
        )
        .await
    });

    started_rx.await.expect("inference started");
    let _ = shutdown_tx.send(());

    let daemon_res = tokio::time::timeout(Duration::from_secs(2), daemon_task)
        .await
        .expect("shutdown must cancel in-flight inference immediately")
        .expect("daemon join");
    assert!(daemon_res.is_ok());
    let _ = instruct_task.await;
}

#[tokio::test]
async fn abort_cancels_inflight_turn_and_resume_clears_cancel_for_next_turn() {
    let socket = temp_socket_path("abort-cancel-resume");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let (started_tx, started_rx) = oneshot::channel();

    let mut daemon = DaemonServer::bind_with_cancel(
        socket.clone(),
        Session::new(ArmingMode::DryRun, SafetyGate::standard()),
        FakeCapture,
        CancellableInference {
            runtime: tokio::runtime::Handle::current(),
            cancel_rx: cancel_rx.clone(),
            started_tx: Some(started_tx),
            block_first_turn: true,
            response: sample_click_response(ProviderSafetyHint::Regular),
        },
        actuator,
        overlay,
        cancel_tx,
    )
    .expect("bind daemon");

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let instruct_socket = socket.clone();
    let first_turn = tokio::spawn(async move {
        send_control_request(
            &instruct_socket,
            &ControlRequest::Instruct {
                instruction: "slow turn".into(),
            },
        )
        .await
    });

    started_rx.await.expect("first turn started");

    let abort_reply = send_control_request(
        &socket,
        &ControlRequest::Abort {
            reason: Some("Super+Escape".into()),
        },
    )
    .await
    .expect("abort reply");
    assert_eq!(abort_reply.state, "paused_by_takeover");

    let first_reply = tokio::time::timeout(Duration::from_secs(2), first_turn)
        .await
        .expect("abort must unblock in-flight turn immediately")
        .expect("join first turn")
        .expect("first turn reply");
    assert!(first_reply.ok);
    assert_eq!(first_reply.state, "paused_by_takeover");

    let resumed = send_control_request(&socket, &ControlRequest::Resume)
        .await
        .expect("resume reply");
    assert_eq!(resumed.state, "idle");
    assert!(!*cancel_rx.borrow());

    let second_reply = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "next turn".into(),
        },
    )
    .await
    .expect("second turn reply");
    assert!(second_reply.ok);
    assert_eq!(second_reply.state, "idle");

    let _ = shutdown_tx.send(());
    assert!(daemon_task.await.expect("daemon join").is_ok());
}

#[tokio::test]
async fn guide_daemon_and_local_fast_path_work_over_unix_socket() {
    let socket = temp_socket_path("guide-local-fast");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let mut daemon = DaemonServer::bind(
        socket.clone(),
        Session::new(ArmingMode::Guide, SafetyGate::standard()),
        FakeCapture,
        StaticInference {
            response: sample_click_response(ProviderSafetyHint::Regular),
        },
        actuator.clone(),
        overlay.clone(),
    )
    .expect("bind guide daemon");

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let guided = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "next tab".into(),
        },
    )
    .await
    .expect("guide reply");
    assert!(guided.ok);
    assert_eq!(guided.arming_mode, "Guide");
    assert!(guided.message.contains("guided 1 action(s)"));
    assert!(actuator.executed.lock().expect("lock").is_empty());
    assert!(!overlay.last.lock().expect("lock").is_empty());

    let _ = shutdown_tx.send(());
    assert!(daemon_task.await.expect("daemon join").is_ok());
}

#[tokio::test]
async fn armed_daemon_with_max_turns_runs_multiple_turns_until_budget() {
    let socket = temp_socket_path("multi-turn-budget");
    let actuator = SharedActuator::default();
    let overlay = SharedOverlay::default();
    let mut daemon = DaemonServer::bind(
        socket.clone(),
        Session::new(ArmingMode::Armed, SafetyGate::standard()),
        FakeCapture,
        StaticInference {
            response: sample_click_response(ProviderSafetyHint::Regular),
        },
        actuator.clone(),
        overlay,
    )
    .expect("bind multi-turn daemon")
    .with_max_turns(3);

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let daemon_task = tokio::spawn(async move { daemon.serve_until(shutdown_rx).await });

    let reply = send_control_request(
        &socket,
        &ControlRequest::Instruct {
            instruction: "keep clicking".into(),
        },
    )
    .await
    .expect("multi-turn reply");
    assert!(reply.ok);
    assert!(reply.message.contains("3 turns"));
    assert_eq!(actuator.executed.lock().expect("lock").len(), 3);

    let _ = shutdown_tx.send(());
    assert!(daemon_task.await.expect("daemon join").is_ok());
}
