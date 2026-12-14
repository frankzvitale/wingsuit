//! Integration tests exercising the `wingsuit-core` session loop across fake ports.

use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MouseButton,
    OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate, ScreenCapture,
    Session, SessionOutcome, SessionState, TurnRequest, TurnResponse, ViewportPoint, ViewportRect,
};

struct FakeCapture {
    frame: Frame,
}

impl ScreenCapture for FakeCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        Ok(self.frame.clone())
    }
}

#[derive(Default)]
struct FakeActuator {
    executed: Vec<DesktopAction>,
}

impl InputActuator for FakeActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        self.executed.push(action.clone());
        Ok(())
    }
}

#[derive(Default)]
struct FakeOverlay {
    last_rendered: Vec<Annotation>,
    cleared: bool,
}

impl OverlaySurface for FakeOverlay {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        self.last_rendered = annotations.to_vec();
        self.cleared = false;
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        self.last_rendered.clear();
        self.cleared = true;
        Ok(())
    }
}

struct FakeInference {
    response: TurnResponse,
    saw_store_remote_false: bool,
    last_history: Vec<wingsuit_core::ActionHistoryEntry>,
}

impl InferenceBackend for FakeInference {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.saw_store_remote_false = !request.store_remote;
        self.last_history.clone_from(&request.history);
        Ok(self.response.clone())
    }
}

struct FakeRig {
    session: Session,
    capture: FakeCapture,
    actuator: FakeActuator,
    overlay: FakeOverlay,
    inference: FakeInference,
}

impl FakeRig {
    fn new(arming: ArmingMode, response: TurnResponse) -> Self {
        Self {
            session: Session::new(arming, SafetyGate::standard()),
            capture: FakeCapture {
                frame: Frame {
                    width: 1920,
                    height: 1080,
                    timestamp_ms: 42,
                    encoded_bytes: vec![0xFF, 0xD8, 0xFF],
                    mime_type: "image/jpeg".into(),
                    cursor: None,
                    damage: vec![],
                },
            },
            actuator: FakeActuator::default(),
            overlay: FakeOverlay::default(),
            inference: FakeInference {
                response,
                saw_store_remote_false: false,
                last_history: Vec::new(),
            },
        }
    }

    fn run(&mut self, instruction: &str) -> Result<SessionOutcome, PortError> {
        self.session.run_instruction(
            instruction,
            &mut self.capture,
            &mut self.inference,
            &mut self.actuator,
            &mut self.overlay,
        )
    }
}

#[expect(clippy::expect_used, reason = "test fixture helper for valid points")]
fn point(x: u16, y: u16) -> ViewportPoint {
    ViewportPoint::new(x, y).expect("valid test point")
}

#[expect(clippy::expect_used, reason = "test fixture helper for valid rects")]
fn rect(left: u16, top: u16, right: u16, bottom: u16) -> ViewportRect {
    ViewportRect::new(left, top, right, bottom).expect("valid test rect")
}

fn click_step(at: ViewportPoint, intent: &str, safety: ProviderSafetyHint) -> ProposedStep {
    ProposedStep {
        call_id: Some("call_click_1".into()),
        tool_name: Some("click_at".into()),
        action: DesktopAction::Click {
            at,
            button: MouseButton::Left,
        },
        intent: intent.into(),
        provider_safety: safety,
    }
}

#[test]
fn dry_run_previews_actions_without_os_actuation_and_requests_stateless_turn() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(500, 500),
            "Click submit",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![Annotation::HighlightBox {
            region: rect(450, 450, 550, 550),
            label: Some("Submit".into()),
        }],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::DryRun, response);

    assert_eq!(
        rig.run("submit the form"),
        Ok(SessionOutcome::Previewed { count: 1 })
    );
    assert!(rig.inference.saw_store_remote_false);
    assert_eq!(rig.actuator.executed.len(), 0);
    assert_eq!(rig.overlay.last_rendered.len(), 2);
}

#[test]
fn armed_session_gates_confirmation_then_executes_on_approval() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(300, 400),
            "Send email",
            ProviderSafetyHint::RequireConfirmation {
                explanation: "External message".into(),
            },
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);

    assert_eq!(
        rig.run("send the draft"),
        Ok(SessionOutcome::AwaitingConfirmation {
            reason: "External message".into(),
        })
    );
    assert_eq!(rig.actuator.executed.len(), 0);
    assert!(matches!(
        rig.overlay.last_rendered.last(),
        Some(Annotation::QuestionPrompt { .. })
    ));

    let confirmed = rig
        .session
        .confirm_pending(true, &mut rig.actuator, &mut rig.overlay);
    assert_eq!(confirmed, Ok(SessionOutcome::Executed { count: 1 }));
    assert_eq!(rig.actuator.executed.len(), 1);
    assert!(rig.overlay.cleared);
}

#[test]
fn takeover_blocks_execution_while_paused() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(100, 100),
            "Click menu",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);

    assert_eq!(
        rig.session
            .trigger_takeover("physical mouse moved", &mut rig.overlay),
        Ok(())
    );
    assert_eq!(
        rig.session.state(),
        &SessionState::PausedByTakeover {
            reason: "physical mouse moved".into(),
        }
    );
    assert_eq!(
        rig.run("open menu"),
        Ok(SessionOutcome::PausedByTakeover {
            reason: "physical mouse moved".into(),
        })
    );
    assert_eq!(rig.actuator.executed.len(), 0);
}

#[test]
fn resume_restores_execution_after_takeover() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(100, 100),
            "Click menu",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);

    assert_eq!(
        rig.session
            .trigger_takeover("kill switch", &mut rig.overlay),
        Ok(())
    );
    assert_eq!(rig.session.resume(&mut rig.overlay), Ok(()));
    assert_eq!(
        rig.run("open menu"),
        Ok(SessionOutcome::Executed { count: 1 })
    );
    assert_eq!(rig.actuator.executed.len(), 1);
}

#[test]
fn safety_acknowledgement_propagates_to_next_turn_history() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(300, 400),
            "Send email",
            ProviderSafetyHint::RequireConfirmation {
                explanation: "External message".into(),
            },
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);

    assert!(matches!(
        rig.run("send draft"),
        Ok(SessionOutcome::AwaitingConfirmation { .. })
    ));
    assert_eq!(
        rig.session
            .confirm_pending(true, &mut rig.actuator, &mut rig.overlay),
        Ok(SessionOutcome::Executed { count: 1 })
    );

    rig.inference.response = TurnResponse::default();
    assert_eq!(rig.run("done"), Ok(SessionOutcome::Executed { count: 0 }));
    assert_eq!(rig.inference.last_history.len(), 1);
    assert!(rig.inference.last_history[0].safety_acknowledged);
}

#[test]
fn cursor_drift_in_incoming_frame_triggers_automatic_takeover() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(500, 500),
            "Click target",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);
    rig.capture.frame.timestamp_ms = 1_000;
    rig.capture.frame.cursor = Some(point(500, 500));
    assert_eq!(
        rig.run("step one"),
        Ok(SessionOutcome::Executed { count: 1 })
    );

    rig.capture.frame.timestamp_ms = 1_400;
    rig.capture.frame.cursor = Some(point(750, 500));
    assert!(matches!(
        rig.run("step two"),
        Ok(SessionOutcome::PausedByTakeover { .. })
    ));
    assert_eq!(rig.actuator.executed.len(), 1);
}
