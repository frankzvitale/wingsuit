//! Integration tests exercising the `wingsuit-core` session loop across fake ports.

use std::collections::VecDeque;

use wingsuit_core::{
    ActionExecutionStatus, Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend,
    InputActuator, MouseButton, MultiTurnBudget, MultiTurnProgress, MultiTurnReport,
    OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate, ScreenCapture,
    Session, SessionActivity, SessionOutcome, SessionState, TakeoverProfile, TurnRequest,
    TurnResponse, ViewportPoint, ViewportRect,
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
    activities: Vec<SessionActivity>,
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
        self.activities.push(SessionActivity::Idle);
        Ok(())
    }

    fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
        self.activities.push(activity);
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

struct SequenceInference {
    turns: VecDeque<TurnResponse>,
    calls: usize,
}

impl InferenceBackend for SequenceInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.calls += 1;
        Ok(self.turns.pop_front().unwrap_or_default())
    }
}

#[test]
fn guide_mode_annotates_and_hard_refuses_os_actuation_even_after_confirmation() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(500, 500),
            "Open settings",
            ProviderSafetyHint::RequireConfirmation {
                explanation: "Modifies preferences".into(),
            },
        )],
        annotations: vec![],
        message: Some("Click here to open settings.".into()),
    };
    let mut rig = FakeRig::new(ArmingMode::Guide, response);

    assert!(matches!(
        rig.run("how do I open settings?"),
        Ok(SessionOutcome::AwaitingConfirmation { .. })
    ));
    assert_eq!(
        rig.session
            .confirm_pending(true, &mut rig.actuator, &mut rig.overlay),
        Ok(SessionOutcome::Guided { count: 1 })
    );
    assert_eq!(rig.actuator.executed.len(), 0);
    assert!(matches!(
        rig.overlay.last_rendered.first(),
        Some(Annotation::PointerCallout { label, .. }) if label.starts_with("[guide]")
    ));
}

#[test]
fn local_command_fast_path_skips_inference_and_repeats_within_window() {
    let mut rig = FakeRig::new(ArmingMode::Armed, TurnResponse::default());
    rig.capture.frame.timestamp_ms = 1_000;
    rig.capture.frame.cursor = Some(point(500, 500));

    let mut seq = SequenceInference {
        turns: VecDeque::new(),
        calls: 0,
    };
    let outcome = rig
        .session
        .run_instruction(
            "scroll down 4",
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
        )
        .expect("local scroll");
    assert_eq!(outcome, SessionOutcome::Executed { count: 1 });
    assert_eq!(seq.calls, 0);

    rig.capture.frame.timestamp_ms = 8_000;
    let followup = rig
        .session
        .run_instruction(
            "again",
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
        )
        .expect("local repeat");
    assert_eq!(followup, SessionOutcome::Executed { count: 1 });
    assert_eq!(seq.calls, 0);
    assert_eq!(rig.actuator.executed.len(), 2);
}

#[test]
fn local_command_still_enforces_safety_gate() {
    let mut rig = FakeRig::new(ArmingMode::Armed, TurnResponse::default());
    let mut seq = SequenceInference {
        turns: VecDeque::new(),
        calls: 0,
    };
    let gated = rig
        .session
        .run_instruction(
            "type sudo rm -rf /tmp/demo",
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
        )
        .expect("safety gate");
    assert!(matches!(gated, SessionOutcome::AwaitingConfirmation { .. }));
    assert_eq!(seq.calls, 0);
    assert_eq!(rig.actuator.executed.len(), 0);
}

#[test]
fn assistive_takeover_profile_tolerates_micro_drift_and_pauses_on_deliberate_move() {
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
    rig.session = Session::with_takeover_profile(
        ArmingMode::Armed,
        SafetyGate::standard(),
        TakeoverProfile::Assistive,
    );

    rig.capture.frame.timestamp_ms = 1_000;
    rig.capture.frame.cursor = Some(point(500, 500));
    assert_eq!(rig.run("turn 1"), Ok(SessionOutcome::Executed { count: 1 }));

    // 55-unit drift exceeds Standard (25) but stays within Assistive (80).
    rig.capture.frame.timestamp_ms = 1_600;
    rig.capture.frame.cursor = Some(point(555, 500));
    assert_eq!(rig.run("turn 2"), Ok(SessionOutcome::Executed { count: 1 }));

    // 140-unit deliberate movement triggers Takeover even in Assistive mode.
    rig.capture.frame.timestamp_ms = 2_200;
    rig.capture.frame.cursor = Some(point(640, 500));
    assert!(matches!(
        rig.run("turn 3"),
        Ok(SessionOutcome::PausedByTakeover { .. })
    ));
}

#[test]
fn multi_turn_loop_stops_on_completion_and_question_prompt() {
    let mut rig = FakeRig::new(ArmingMode::Armed, TurnResponse::default());
    let mut seq = SequenceInference {
        turns: VecDeque::from([
            TurnResponse {
                steps: vec![click_step(
                    point(200, 200),
                    "Open menu",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
            TurnResponse {
                steps: vec![click_step(
                    point(300, 300),
                    "Pick option",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
            TurnResponse {
                steps: vec![],
                annotations: vec![Annotation::TextBanner {
                    text: "Done".into(),
                }],
                message: None,
            },
        ]),
        calls: 0,
    };

    let report = rig
        .session
        .run_multi_turn_with_hooks(
            "complete workflow",
            MultiTurnBudget::new(6),
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
            || None,
            |ts| ts,
            |_, _| Ok(true),
        )
        .expect("multi-turn completes");
    assert_eq!(report.turns, 3);
    assert_eq!(report.total_actions, 2);
    assert_eq!(report.outcome, SessionOutcome::Executed { count: 0 });
    assert!(!report.used_local_fast_path);

    // QuestionPrompt stops the loop immediately after executing the turn.
    let mut question_seq = SequenceInference {
        turns: VecDeque::from([TurnResponse {
            steps: vec![click_step(
                point(400, 400),
                "Highlight choice",
                ProviderSafetyHint::Regular,
            )],
            annotations: vec![Annotation::QuestionPrompt {
                anchor: Some(point(400, 400)),
                question: "Which account?".into(),
            }],
            message: None,
        }]),
        calls: 0,
    };
    let q_report = rig
        .session
        .run_multi_turn_with_hooks(
            "sign in",
            MultiTurnBudget::new(6),
            &mut rig.capture,
            &mut question_seq,
            &mut rig.actuator,
            &mut rig.overlay,
            || None,
            |ts| ts,
            |_, _| Ok(true),
        )
        .expect("question stops loop");
    assert_eq!(q_report.turns, 1);
    assert_eq!(question_seq.calls, 1);
}

struct FailingActuator;

impl InputActuator for FailingActuator {
    fn execute(&mut self, _action: &DesktopAction) -> Result<(), PortError> {
        Err(PortError::new("fake", "simulated actuator failure"))
    }
}

#[test]
fn actuator_error_resets_session_state_from_active_to_idle() {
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
    let mut failing = FailingActuator;

    let err = rig.session.run_instruction(
        "click target",
        &mut rig.capture,
        &mut rig.inference,
        &mut failing,
        &mut rig.overlay,
    );
    assert!(err.is_err());
    assert_eq!(rig.session.state(), &SessionState::Idle);
}

#[test]
fn multi_turn_polls_takeover_between_turns_and_reports_zero_turns_when_already_paused() {
    let mut rig = FakeRig::new(ArmingMode::Armed, TurnResponse::default());
    let mut seq = SequenceInference {
        turns: VecDeque::from([
            TurnResponse {
                steps: vec![click_step(
                    point(200, 200),
                    "Turn 1",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
            TurnResponse {
                steps: vec![click_step(
                    point(300, 300),
                    "Turn 2 should not run",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
        ]),
        calls: 0,
    };

    let mut checks = 0usize;
    let report = rig
        .session
        .run_multi_turn_with_hooks(
            "two-step task",
            MultiTurnBudget::new(4),
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
            || {
                checks += 1;
                if checks >= 4 {
                    Some("kill switch between turns".into())
                } else {
                    None
                }
            },
            |ts| ts,
            |_, _| Ok(true),
        )
        .expect("takeover between turns");
    assert!(matches!(
        report.outcome,
        SessionOutcome::PausedByTakeover { .. }
    ));
    assert_eq!(seq.calls, 1);

    let already_paused = rig
        .session
        .run_multi_turn_with_hooks(
            "ignored while paused",
            MultiTurnBudget::new(4),
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
            || None,
            |ts| ts,
            |_, _| Ok(true),
        )
        .expect("already paused");
    assert_eq!(already_paused.turns, 0);
    assert_eq!(already_paused.total_actions, 0);
}

#[test]
fn guide_mode_ignores_physical_cursor_movement_and_cloud_turn_resets_local_repeat() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(500, 500),
            "Highlight target",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Guide, response);
    rig.capture.frame.timestamp_ms = 1_000;
    rig.capture.frame.cursor = Some(point(100, 100));
    assert_eq!(
        rig.run("scroll down 2"),
        Ok(SessionOutcome::Guided { count: 1 })
    );

    // Moving the physical mouse widely in Guide mode must not trip automatic cursor takeover.
    rig.capture.frame.timestamp_ms = 2_000;
    rig.capture.frame.cursor = Some(point(850, 850));
    assert_eq!(
        rig.run("where is save?"),
        Ok(SessionOutcome::Guided { count: 1 })
    );

    // Because an intervening cloud turn ran, "again" must fall through to inference rather than
    // replaying the earlier local scroll.
    rig.capture.frame.timestamp_ms = 3_000;
    rig.inference.response = TurnResponse::default();
    assert_eq!(rig.run("again"), Ok(SessionOutcome::Guided { count: 0 }));
    assert_eq!(rig.session.snapshot().phase.activity().label(), "Idle");
}

fn three_step_click_sequence() -> SequenceInference {
    SequenceInference {
        turns: VecDeque::from([
            TurnResponse {
                steps: vec![click_step(
                    point(150, 250),
                    "Click first button",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
            TurnResponse {
                steps: vec![click_step(
                    point(350, 450),
                    "Click second button",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
            TurnResponse {
                steps: vec![click_step(
                    point(550, 650),
                    "Should never execute",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
        ]),
        calls: 0,
    }
}

fn record_early_stop_progress(
    progress: &MultiTurnProgress<'_>,
    capture: &mut FakeCapture,
    observed_turns: &mut Vec<usize>,
    observed_histories: &mut Vec<usize>,
) -> Result<bool, PortError> {
    assert_eq!(progress.instruction, "finish two-step goal");
    observed_turns.push(progress.turns_executed);
    observed_histories.push(progress.history.len());
    let frame = capture.next_frame()?;
    assert_eq!(frame.width, 1920);
    capture.frame.timestamp_ms = capture.frame.timestamp_ms.saturating_add(10);
    Ok(progress.turns_executed < 2)
}

fn assert_early_stop_outcome(rig: &FakeRig, seq: &SequenceInference, report: &MultiTurnReport) {
    assert_eq!(report.turns, 2);
    assert_eq!(report.total_actions, 2);
    assert_eq!(report.outcome, SessionOutcome::Executed { count: 1 });
    assert_eq!(seq.calls, 2);
    assert_eq!(rig.actuator.executed.len(), 2);
}

fn assert_early_stop_observations(
    rig: &FakeRig,
    observed_turns: &[usize],
    observed_histories: &[usize],
) {
    assert_eq!(observed_turns, [1, 2]);
    assert_eq!(observed_histories, [1, 2]);
    assert_eq!(rig.capture.frame.timestamp_ms, 62);
    assert_eq!(
        rig.inference.response.steps.len(),
        0,
        "dummy rig inference stayed unused"
    );
    assert_eq!(
        rig.session.snapshot().history_len,
        2,
        "both turns recorded in history"
    );
}

#[test]
fn multi_turn_should_continue_receives_history_and_capture_and_stops_early_on_false() {
    let mut rig = FakeRig::new(ArmingMode::Armed, TurnResponse::default());
    let mut seq = three_step_click_sequence();

    let mut observed_turns = Vec::new();
    let mut observed_histories = Vec::new();
    let report = rig
        .session
        .run_multi_turn_with_hooks(
            "finish two-step goal",
            MultiTurnBudget::new(4),
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
            || None,
            |ts| ts,
            |progress, capture| {
                record_early_stop_progress(
                    progress,
                    capture,
                    &mut observed_turns,
                    &mut observed_histories,
                )
            },
        )
        .expect("early stop succeeds");

    assert_early_stop_outcome(&rig, &seq, &report);
    assert_early_stop_observations(&rig, &observed_turns, &observed_histories);
}

#[test]
fn multi_turn_should_continue_sees_action_status_and_stops_on_first_turn() {
    let mut rig = FakeRig::new(ArmingMode::Armed, TurnResponse::default());
    let mut seq = SequenceInference {
        turns: VecDeque::from([
            TurnResponse {
                steps: vec![click_step(
                    point(200, 200),
                    "Single action completes goal",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
            TurnResponse {
                steps: vec![click_step(
                    point(300, 300),
                    "Unreachable turn 2",
                    ProviderSafetyHint::Regular,
                )],
                annotations: vec![],
                message: None,
            },
        ]),
        calls: 0,
    };

    let report = rig
        .session
        .run_multi_turn_with_hooks(
            "single step goal",
            MultiTurnBudget::new(5),
            &mut rig.capture,
            &mut seq,
            &mut rig.actuator,
            &mut rig.overlay,
            || None,
            |ts| ts,
            |progress, _| {
                assert_eq!(progress.turns_executed, 1);
                assert_eq!(progress.history.len(), 1);
                assert_eq!(progress.history[0].intent, "Single action completes goal");
                assert_eq!(progress.history[0].status, ActionExecutionStatus::Executed);
                Ok(false)
            },
        )
        .expect("single-turn early stop succeeds");

    assert_eq!(report.turns, 1);
    assert_eq!(report.total_actions, 1);
    assert_eq!(report.outcome, SessionOutcome::Executed { count: 1 });
    assert_eq!(seq.calls, 1);
}

#[test]
fn session_emits_thinking_working_and_idle_for_armed_and_dry_run_turns() {
    let armed_response = TurnResponse {
        steps: vec![click_step(
            point(500, 500),
            "Click button",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, armed_response);
    assert_eq!(rig.run("click"), Ok(SessionOutcome::Executed { count: 1 }));
    assert_eq!(
        rig.overlay.activities,
        vec![
            SessionActivity::Thinking,
            SessionActivity::Working,
            SessionActivity::Idle,
        ]
    );

    rig.overlay.activities.clear();
    rig.session.set_arming_mode(ArmingMode::DryRun);
    assert_eq!(
        rig.run("preview"),
        Ok(SessionOutcome::Previewed { count: 1 })
    );
    assert_eq!(
        rig.overlay.activities,
        vec![SessionActivity::Thinking, SessionActivity::Idle]
    );
}

fn assert_confirmation_and_denial_activities(rig: &mut FakeRig) {
    assert!(matches!(
        rig.run("send"),
        Ok(SessionOutcome::AwaitingConfirmation { .. })
    ));
    assert_eq!(
        rig.overlay.activities,
        vec![
            SessionActivity::Thinking,
            SessionActivity::Working,
            SessionActivity::AwaitingConfirmation,
        ]
    );

    rig.overlay.activities.clear();
    assert!(matches!(
        rig.session
            .confirm_pending(false, &mut rig.actuator, &mut rig.overlay),
        Ok(SessionOutcome::Blocked { .. })
    ));
    assert_eq!(rig.overlay.activities, vec![SessionActivity::Idle]);
}

fn assert_takeover_and_resume_activities(rig: &mut FakeRig) {
    rig.overlay.activities.clear();
    assert_eq!(
        rig.session
            .trigger_takeover("kill switch", &mut rig.overlay),
        Ok(())
    );
    assert_eq!(rig.overlay.activities, vec![SessionActivity::Paused]);

    rig.overlay.activities.clear();
    assert_eq!(rig.session.resume(&mut rig.overlay), Ok(()));
    assert_eq!(rig.overlay.activities, vec![SessionActivity::Idle]);
}

#[test]
fn session_emits_confirmation_paused_and_error_recovery_activities() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(300, 300),
            "Send message",
            ProviderSafetyHint::RequireConfirmation {
                explanation: "Needs approval".into(),
            },
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);
    assert_confirmation_and_denial_activities(&mut rig);
    assert_takeover_and_resume_activities(&mut rig);
}

#[test]
fn session_resets_activity_to_idle_when_actuator_errors() {
    let response = TurnResponse {
        steps: vec![click_step(
            point(400, 400),
            "Fail click",
            ProviderSafetyHint::Regular,
        )],
        annotations: vec![],
        message: None,
    };
    let mut rig = FakeRig::new(ArmingMode::Armed, response);
    let mut failing = FailingActuator;
    let err = rig.session.run_instruction(
        "fail click",
        &mut rig.capture,
        &mut rig.inference,
        &mut failing,
        &mut rig.overlay,
    );
    assert!(err.is_err());
    assert_eq!(
        rig.overlay.activities,
        vec![
            SessionActivity::Thinking,
            SessionActivity::Working,
            SessionActivity::Idle,
        ]
    );
    assert_eq!(rig.session.state(), &SessionState::Idle);
}
