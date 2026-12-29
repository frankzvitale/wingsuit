//! Property-based tests for `wingsuit-core` domain geometry, transforms,
//! safety gate precedence, and session state-machine invariants.

use std::collections::{HashSet, VecDeque};

use proptest::prelude::*;
use wingsuit_core::monitor::{MonitorGeometry, OutputId, OutputTransform, correlate_stream_output};
use wingsuit_core::viewport::{
    NORMALIZED_MAX, PhysicalPoint, ViewportError, ViewportPoint, ViewportRect,
};
use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MouseButton,
    MultiTurnBudget, OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate,
    SafetyVerdict, ScreenCapture, ScrollDelta, Session, SessionOutcome, SessionState,
    TakeoverReason, TurnRequest, TurnResponse,
};

struct FakeCapture {
    cursor: Option<ViewportPoint>,
    timestamp_ms: u64,
}

impl FakeCapture {
    fn new(cursor: Option<ViewportPoint>, timestamp_ms: u64) -> Self {
        Self {
            cursor,
            timestamp_ms,
        }
    }
}

impl ScreenCapture for FakeCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        let ts = self.timestamp_ms;
        self.timestamp_ms = self.timestamp_ms.saturating_add(16);
        Ok(Frame {
            width: 1920,
            height: 1080,
            timestamp_ms: ts,
            encoded_bytes: vec![0xff, 0xd8, 0xff],
            mime_type: "image/jpeg".to_owned(),
            cursor: self.cursor,
            damage: Vec::new(),
        })
    }
}

struct FakeInference {
    turns: VecDeque<TurnResponse>,
    fallback: TurnResponse,
}

impl FakeInference {
    fn single(steps: Vec<ProposedStep>) -> Self {
        Self {
            turns: VecDeque::new(),
            fallback: TurnResponse {
                steps,
                annotations: Vec::new(),
                message: None,
            },
        }
    }

    fn scripted(turns: Vec<TurnResponse>) -> Self {
        Self {
            turns: turns.into(),
            fallback: TurnResponse::default(),
        }
    }
}

impl InferenceBackend for FakeInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        Ok(self
            .turns
            .pop_front()
            .unwrap_or_else(|| self.fallback.clone()))
    }
}

#[derive(Default)]
struct FakeActuator {
    calls: Vec<DesktopAction>,
}

impl InputActuator for FakeActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        self.calls.push(action.clone());
        Ok(())
    }
}

#[derive(Default)]
struct FakeOverlay {
    clears: usize,
    renders: usize,
}

impl OverlaySurface for FakeOverlay {
    fn render(&mut self, _annotations: &[Annotation]) -> Result<(), PortError> {
        self.renders += 1;
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        self.clears += 1;
        Ok(())
    }
}

fn arb_viewport_point() -> impl Strategy<Value = ViewportPoint> {
    (0..=NORMALIZED_MAX, 0..=NORMALIZED_MAX)
        .prop_map(|(x, y)| ViewportPoint::new(x, y).unwrap_or(ViewportPoint::CENTER))
}

fn arb_dimension() -> impl Strategy<Value = u32> {
    prop_oneof![
        1 => Just(0u32),
        1 => Just(1u32),
        1 => Just(u32::MAX),
        7 => 1u32..=16_384u32,
    ]
}

fn arb_output_transform() -> impl Strategy<Value = OutputTransform> {
    prop_oneof![
        Just(OutputTransform::Normal),
        Just(OutputTransform::Rotate90),
        Just(OutputTransform::Rotate180),
        Just(OutputTransform::Rotate270),
        Just(OutputTransform::Flipped),
        Just(OutputTransform::Flipped90),
        Just(OutputTransform::Flipped180),
        Just(OutputTransform::Flipped270),
    ]
}

fn arb_output_id() -> impl Strategy<Value = OutputId> {
    "[A-Z]{2,4}-[0-9]{1,2}".prop_filter_map("valid output id", OutputId::new)
}

fn arb_monitor_geometry() -> impl Strategy<Value = MonitorGeometry> {
    (
        arb_output_id(),
        -1_000_000i32..=1_000_000i32,
        -1_000_000i32..=1_000_000i32,
        1u32..=16_384u32,
        1u32..=16_384u32,
        1u32..=16_384u32,
        1u32..=16_384u32,
        500u32..=4_000u32,
        arb_output_transform(),
    )
        .prop_map(
            |(
                id,
                logical_x,
                logical_y,
                logical_width,
                logical_height,
                physical_width,
                physical_height,
                scale_milli,
                transform,
            )| MonitorGeometry {
                id,
                logical_x,
                logical_y,
                logical_width,
                logical_height,
                physical_width,
                physical_height,
                scale_milli,
                transform,
            },
        )
}

fn arb_arming_mode() -> impl Strategy<Value = ArmingMode> {
    prop_oneof![
        Just(ArmingMode::DryRun),
        Just(ArmingMode::Guide),
        Just(ArmingMode::Armed),
    ]
}

fn arb_gate_kind() -> impl Strategy<Value = bool> {
    any::<bool>()
}

fn make_gate(conservative: bool) -> SafetyGate {
    if conservative {
        SafetyGate::conservative()
    } else {
        SafetyGate::standard()
    }
}

fn arb_mouse_button() -> impl Strategy<Value = MouseButton> {
    prop_oneof![
        Just(MouseButton::Left),
        Just(MouseButton::Middle),
        Just(MouseButton::Right),
    ]
}

fn arb_provider_safety() -> impl Strategy<Value = ProviderSafetyHint> {
    prop_oneof![
        Just(ProviderSafetyHint::Regular),
        "[a-z ]{3,20}"
            .prop_map(|explanation| ProviderSafetyHint::RequireConfirmation { explanation }),
        "[a-z ]{3,20}".prop_map(|explanation| ProviderSafetyHint::Blocked { explanation }),
    ]
}

fn arb_key_combo() -> impl Strategy<Value = Vec<String>> {
    prop_oneof![
        Just(vec!["Control".into(), "c".into()]),
        Just(vec!["Control".into(), "Alt".into(), "Delete".into()]),
        Just(vec!["Super".into(), "q".into()]),
        prop::collection::vec("[A-Za-z0-9]{1,8}", 1..=3),
    ]
}

fn arb_type_text() -> impl Strategy<Value = (String, bool)> {
    let text_strat = prop_oneof![
        Just("hello world".to_owned()),
        Just("sudo apt update".to_owned()),
        Just("rm -rf /tmp/demo".to_owned()),
        Just("dd if=/dev/zero".to_owned()),
        "[a-zA-Z0-9 _-]{1,24}",
    ];
    (text_strat, any::<bool>())
}

fn arb_desktop_action() -> impl Strategy<Value = DesktopAction> {
    prop_oneof![
        (arb_viewport_point(), arb_mouse_button())
            .prop_map(|(at, button)| DesktopAction::Click { at, button }),
        (arb_viewport_point(), arb_mouse_button())
            .prop_map(|(at, button)| DesktopAction::DoubleClick { at, button }),
        arb_viewport_point().prop_map(|to| DesktopAction::Move { to }),
        (
            arb_viewport_point(),
            arb_viewport_point(),
            arb_mouse_button(),
        )
            .prop_map(|(from, to, button)| DesktopAction::Drag { from, to, button }),
        (arb_viewport_point(), -20i32..=20i32, -20i32..=20i32).prop_map(|(at, dx, dy)| {
            DesktopAction::Scroll {
                at,
                delta: ScrollDelta { dx, dy },
            }
        }),
        arb_type_text()
            .prop_map(|(text, press_enter)| DesktopAction::TypeText { text, press_enter }),
        arb_key_combo().prop_map(|keys| DesktopAction::KeyCombination { keys }),
        (0u32..=500u32).prop_map(|millis| DesktopAction::Wait { millis }),
    ]
}

fn arb_proposed_step_with_hint(
    hint_strategy: impl Strategy<Value = ProviderSafetyHint>,
) -> impl Strategy<Value = ProposedStep> {
    (
        prop::option::of("call_[0-9]{1,3}"),
        prop::option::of("[a-z_]{3,12}"),
        arb_desktop_action(),
        "[a-z ]{3,20}",
        hint_strategy,
    )
        .prop_map(
            |(call_id, tool_name, action, intent, provider_safety)| ProposedStep {
                call_id,
                tool_name,
                action,
                intent,
                provider_safety,
            },
        )
}

fn arb_proposed_step() -> impl Strategy<Value = ProposedStep> {
    arb_proposed_step_with_hint(arb_provider_safety())
}

#[derive(Debug, Clone)]
enum SessionOp {
    RunInstruction {
        instruction: String,
        steps: Vec<ProposedStep>,
        hook_takeover: Option<String>,
        cursor: Option<ViewportPoint>,
    },
    RunMultiTurn {
        instruction: String,
        max_turns: usize,
        turns_steps: Vec<Vec<ProposedStep>>,
        hook_takeover: Option<String>,
        cursor: Option<ViewportPoint>,
    },
    ConfirmPending {
        approved: bool,
        now_ms: u64,
    },
    ObserveCursor {
        cursor: ViewportPoint,
        timestamp_ms: u64,
    },
    TriggerTakeover {
        reason: String,
    },
    Resume,
    SetMode {
        mode: ArmingMode,
    },
}

fn arb_instruction() -> impl Strategy<Value = String> {
    prop_oneof![
        4 => "[a-z ]{4,16}".prop_map(|s| format!("inspect {s}")),
        1 => Just("scroll down 2".to_owned()),
        1 => Just("next tab".to_owned()),
    ]
}

fn arb_session_op() -> impl Strategy<Value = SessionOp> {
    prop_oneof![
        (
            arb_instruction(),
            prop::collection::vec(arb_proposed_step(), 0..=4),
            prop::option::of(Just("hook takeover".to_owned())),
            prop::option::of(arb_viewport_point()),
        )
            .prop_map(|(instruction, steps, hook_takeover, cursor)| {
                SessionOp::RunInstruction {
                    instruction,
                    steps,
                    hook_takeover,
                    cursor,
                }
            }),
        (
            arb_instruction(),
            1usize..=4usize,
            prop::collection::vec(prop::collection::vec(arb_proposed_step(), 0..=3), 1..=4),
            prop::option::of(Just("hook takeover".to_owned())),
            prop::option::of(arb_viewport_point()),
        )
            .prop_map(
                |(instruction, max_turns, turns_steps, hook_takeover, cursor)| {
                    SessionOp::RunMultiTurn {
                        instruction,
                        max_turns,
                        turns_steps,
                        hook_takeover,
                        cursor,
                    }
                }
            ),
        (any::<bool>(), 0u64..=10_000u64)
            .prop_map(|(approved, now_ms)| SessionOp::ConfirmPending { approved, now_ms }),
        (arb_viewport_point(), 0u64..=10_000u64).prop_map(|(cursor, timestamp_ms)| {
            SessionOp::ObserveCursor {
                cursor,
                timestamp_ms,
            }
        }),
        Just(SessionOp::TriggerTakeover {
            reason: "hotkey".to_owned(),
        }),
        Just(SessionOp::Resume),
        arb_arming_mode().prop_map(|mode| SessionOp::SetMode { mode }),
    ]
}

fn verify_viewport_point_construction(x: u16, y: u16) -> Result<(), TestCaseError> {
    let valid = x <= NORMALIZED_MAX && y <= NORMALIZED_MAX;
    let res = ViewportPoint::new(x, y);
    prop_assert_eq!(res.is_ok(), valid);
    match res {
        Ok(pt) => {
            prop_assert_eq!(pt.x(), x);
            prop_assert_eq!(pt.y(), y);
        }
        Err(ViewportError::OutOfRange { axis, value }) => {
            prop_assert!(axis == "x" || axis == "y");
            prop_assert!(value > NORMALIZED_MAX);
        }
        Err(other) => prop_assert!(false, "unexpected error: {other}"),
    }
    Ok(())
}

fn verify_viewport_to_physical(
    pt: ViewportPoint,
    width: u32,
    height: u32,
) -> Result<(), TestCaseError> {
    let phys = pt.to_physical(width, height);
    if width == 0 || height == 0 {
        prop_assert_eq!(phys, PhysicalPoint { x: 0, y: 0 });
    } else {
        prop_assert!(phys.x < width);
        prop_assert!(phys.y < height);
    }
    Ok(())
}

fn verify_viewport_rect_construction(l: u16, t: u16, r: u16, b: u16) -> Result<(), TestCaseError> {
    let within_grid = [l, t, r, b].into_iter().all(|v| v <= NORMALIZED_MAX);
    let ordered = l < r && t < b;
    let res = ViewportRect::new(l, t, r, b);
    prop_assert_eq!(res.is_ok(), within_grid && ordered);
    if let Ok(rect) = res {
        prop_assert_eq!(rect.left(), l);
        prop_assert_eq!(rect.top(), t);
        prop_assert_eq!(rect.right(), r);
        prop_assert_eq!(rect.bottom(), b);
    }
    Ok(())
}

fn verify_viewport_rect_contains(
    rect: ViewportRect,
    pt: ViewportPoint,
) -> Result<(), TestCaseError> {
    let expected = pt.x() >= rect.left()
        && pt.x() <= rect.right()
        && pt.y() >= rect.top()
        && pt.y() <= rect.bottom();
    prop_assert_eq!(rect.contains(pt), expected);
    Ok(())
}

fn apply_transform_n(transform: OutputTransform, pt: ViewportPoint, times: usize) -> ViewportPoint {
    let mut cur = pt;
    for _ in 0..times {
        cur = transform.visual_to_buffer_normalized(cur);
    }
    cur
}

fn verify_transform_bounds_and_group(pt: ViewportPoint) -> Result<(), TestCaseError> {
    let all = [
        OutputTransform::Normal,
        OutputTransform::Rotate90,
        OutputTransform::Rotate180,
        OutputTransform::Rotate270,
        OutputTransform::Flipped,
        OutputTransform::Flipped90,
        OutputTransform::Flipped180,
        OutputTransform::Flipped270,
    ];
    for t in all {
        let mapped = t.visual_to_buffer_normalized(pt);
        prop_assert!(mapped.x() <= NORMALIZED_MAX);
        prop_assert!(mapped.y() <= NORMALIZED_MAX);
    }
    prop_assert_eq!(apply_transform_n(OutputTransform::Rotate90, pt, 4), pt);
    prop_assert_eq!(apply_transform_n(OutputTransform::Rotate180, pt, 2), pt);
    prop_assert_eq!(apply_transform_n(OutputTransform::Flipped, pt, 2), pt);
    let r90_then_r270 = OutputTransform::Rotate270
        .visual_to_buffer_normalized(OutputTransform::Rotate90.visual_to_buffer_normalized(pt));
    prop_assert_eq!(r90_then_r270, pt);
    Ok(())
}

fn verify_monitor_geometry(
    monitor: &MonitorGeometry,
    pt: ViewportPoint,
) -> Result<(), TestCaseError> {
    let logical = monitor.normalized_to_logical(pt);
    prop_assert!(monitor.contains_logical(logical.x, logical.y));

    let physical = monitor.normalized_to_physical(pt);
    prop_assert!(physical.x < monitor.physical_width);
    prop_assert!(physical.y < monitor.physical_height);

    let vis = monitor.visual_physical_size();
    let expected_vis = if monitor.transform.swaps_axes() {
        (monitor.physical_height, monitor.physical_width)
    } else {
        (monitor.physical_width, monitor.physical_height)
    };
    prop_assert_eq!(vis, expected_vis);
    prop_assert!(monitor.matches_size(vis));
    prop_assert!(monitor.matches_size((monitor.logical_width, monitor.logical_height)));
    Ok(())
}

fn deduplicate_positions(monitors: Vec<MonitorGeometry>) -> Vec<MonitorGeometry> {
    let mut seen = HashSet::new();
    let mut unique = Vec::with_capacity(monitors.len());
    for monitor in monitors {
        if seen.insert((monitor.logical_x, monitor.logical_y)) {
            unique.push(monitor);
        }
    }
    unique
}

fn verify_correlate_invariants(
    outputs: &[MonitorGeometry],
    pos: Option<(i32, i32)>,
    size: Option<(u32, u32)>,
    target_idx: usize,
) -> Result<(), TestCaseError> {
    let result = correlate_stream_output(outputs, pos, size);
    if let Some(matched) = result {
        prop_assert!(outputs.contains(matched));
    }
    let unique = deduplicate_positions(outputs.to_vec());
    if let Some(target) = unique.get(target_idx % unique.len().max(1)) {
        let by_vis = correlate_stream_output(
            &unique,
            Some((target.logical_x, target.logical_y)),
            Some(target.visual_physical_size()),
        );
        prop_assert_eq!(by_vis, Some(target));
        let by_log = correlate_stream_output(
            &unique,
            Some((target.logical_x, target.logical_y)),
            Some((target.logical_width, target.logical_height)),
        );
        prop_assert_eq!(by_log, Some(target));
    }
    Ok(())
}

struct MultiTurnOpArgs {
    instruction: String,
    max_turns: usize,
    turns_steps: Vec<Vec<ProposedStep>>,
    hook_takeover: Option<String>,
    cursor: Option<ViewportPoint>,
}

fn run_multi_turn_op(
    session: &mut Session,
    args: MultiTurnOpArgs,
    actuator: &mut FakeActuator,
    overlay: &mut FakeOverlay,
) -> Result<SessionOutcome, PortError> {
    let mut capture = FakeCapture::new(args.cursor, 1_000);
    let turns = args
        .turns_steps
        .into_iter()
        .map(|steps| TurnResponse {
            steps,
            annotations: Vec::new(),
            message: None,
        })
        .collect();
    let mut inference = FakeInference::scripted(turns);
    let hook = args.hook_takeover;
    let report = session.run_multi_turn_with_hooks(
        args.instruction,
        MultiTurnBudget::new(args.max_turns),
        &mut capture,
        &mut inference,
        actuator,
        overlay,
        || hook.clone(),
        |ts| ts,
        |_, _| Ok(true),
    )?;
    Ok(report.outcome)
}

fn dispatch_op(
    session: &mut Session,
    op: SessionOp,
    actuator: &mut FakeActuator,
    overlay: &mut FakeOverlay,
) -> Result<Option<SessionOutcome>, PortError> {
    match op {
        SessionOp::RunInstruction {
            instruction,
            steps,
            hook_takeover,
            cursor,
        } => {
            let mut capture = FakeCapture::new(cursor, 1_000);
            let mut inference = FakeInference::single(steps);
            let out = session.run_instruction_with_hooks(
                instruction,
                &mut capture,
                &mut inference,
                actuator,
                overlay,
                || hook_takeover.clone(),
                |ts| ts,
            )?;
            Ok(Some(out))
        }
        SessionOp::RunMultiTurn {
            instruction,
            max_turns,
            turns_steps,
            hook_takeover,
            cursor,
        } => run_multi_turn_op(
            session,
            MultiTurnOpArgs {
                instruction,
                max_turns,
                turns_steps,
                hook_takeover,
                cursor,
            },
            actuator,
            overlay,
        )
        .map(Some),
        SessionOp::ConfirmPending { approved, now_ms } => session
            .confirm_pending_at(approved, now_ms, actuator, overlay)
            .map(Some),
        SessionOp::ObserveCursor {
            cursor,
            timestamp_ms,
        } => {
            session.observe_cursor(cursor, timestamp_ms, overlay)?;
            Ok(None)
        }
        SessionOp::TriggerTakeover { reason } => {
            session.trigger_takeover(reason, overlay)?;
            Ok(None)
        }
        SessionOp::Resume => {
            session.resume(overlay)?;
            Ok(None)
        }
        SessionOp::SetMode { mode } => {
            session.set_arming_mode(mode);
            Ok(None)
        }
    }
}

fn is_paused_blocking_op(op: &SessionOp) -> bool {
    matches!(
        op,
        SessionOp::RunInstruction { .. }
            | SessionOp::RunMultiTurn { .. }
            | SessionOp::ConfirmPending { .. }
    )
}

fn assert_paused_invariants(
    session: &Session,
    outcome: Option<&SessionOutcome>,
    before_count: usize,
    after_count: usize,
    checks_paused_outcome: bool,
) -> Result<(), TestCaseError> {
    if checks_paused_outcome {
        prop_assert_eq!(after_count, before_count);
        prop_assert!(
            matches!(outcome, Some(SessionOutcome::PausedByTakeover { .. })),
            "expected PausedByTakeover outcome, got {outcome:?}"
        );
    }
    prop_assert!(
        matches!(session.state(), SessionState::PausedByTakeover { .. }),
        "expected session to remain paused, got {:?}",
        session.state()
    );
    Ok(())
}

fn step_and_check_invariants(
    session: &mut Session,
    op: SessionOp,
    actuator: &mut FakeActuator,
    overlay: &mut FakeOverlay,
) -> Result<(), TestCaseError> {
    let was_paused = matches!(session.state(), SessionState::PausedByTakeover { .. });
    let is_resume = matches!(op, SessionOp::Resume);
    let checks_paused_outcome = was_paused && is_paused_blocking_op(&op);
    let before_count = actuator.calls.len();

    let outcome = dispatch_op(session, op, actuator, overlay)
        .map_err(|err| TestCaseError::fail(format!("unexpected port error: {err}")))?;

    if matches!(
        session.arming_mode(),
        ArmingMode::DryRun | ArmingMode::Guide
    ) {
        prop_assert_eq!(actuator.calls.len(), before_count);
    }
    if was_paused && !is_resume {
        assert_paused_invariants(
            session,
            outcome.as_ref(),
            before_count,
            actuator.calls.len(),
            checks_paused_outcome,
        )?;
    }
    Ok(())
}

fn run_paused_sequence(
    session: &mut Session,
    ops: Vec<SessionOp>,
    actuator: &mut FakeActuator,
    overlay: &mut FakeOverlay,
) -> Result<(), TestCaseError> {
    for op in ops {
        if matches!(op, SessionOp::Resume) {
            continue;
        }
        step_and_check_invariants(session, op, actuator, overlay)?;
    }
    Ok(())
}

fn enter_paused_via_cursor_drift(
    session: &mut Session,
    overlay: &mut FakeOverlay,
    settle_overrun_ms: u64,
) -> Result<(), TestCaseError> {
    let mut capture = FakeCapture::new(None, 1_000);
    let mut actuator = FakeActuator::default();
    let step = ProposedStep {
        call_id: None,
        tool_name: Some("move".to_owned()),
        action: DesktopAction::Move {
            to: ViewportPoint::CENTER,
        },
        intent: "center".to_owned(),
        provider_safety: ProviderSafetyHint::Regular,
    };
    let mut inference = FakeInference::single(vec![step]);
    session
        .run_instruction(
            "perform visual step",
            &mut capture,
            &mut inference,
            &mut actuator,
            overlay,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;

    let drifted =
        ViewportPoint::new(100, 100).map_err(|err| TestCaseError::fail(err.to_string()))?;
    let reason = session
        .observe_cursor(drifted, 1_000 + 251 + settle_overrun_ms, overlay)
        .map_err(|err| TestCaseError::fail(err.to_string()))?;
    prop_assert!(
        matches!(reason, Some(TakeoverReason::CursorDrift { .. })),
        "expected CursorDrift takeover reason, got {reason:?}"
    );
    Ok(())
}

fn verify_blocked_step_never_actuates(
    conservative: bool,
    step: ProposedStep,
) -> Result<(), TestCaseError> {
    let gate = make_gate(conservative);
    let verdict = gate.evaluate(&step);
    prop_assert!(
        matches!(verdict, SafetyVerdict::Block { .. }),
        "expected Block verdict, got {verdict:?}"
    );

    let mut session = Session::new(ArmingMode::Armed, gate);
    let mut capture = FakeCapture::new(None, 1_000);
    let mut inference = FakeInference::single(vec![step]);
    let mut actuator = FakeActuator::default();
    let mut overlay = FakeOverlay::default();

    let outcome = session
        .run_instruction(
            "perform visual step",
            &mut capture,
            &mut inference,
            &mut actuator,
            &mut overlay,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;

    prop_assert!(
        matches!(outcome, SessionOutcome::Blocked { .. }),
        "expected Blocked outcome, got {outcome:?}"
    );
    prop_assert_eq!(actuator.calls.len(), 0);
    prop_assert_eq!(session.state(), &SessionState::Idle);
    Ok(())
}

fn verify_confirmation_step_flow(
    conservative: bool,
    step: ProposedStep,
    approve: bool,
) -> Result<(), TestCaseError> {
    let gate = make_gate(conservative);
    let verdict = gate.evaluate(&step);
    prop_assert!(
        matches!(verdict, SafetyVerdict::RequireConfirmation { .. }),
        "expected RequireConfirmation verdict, got {verdict:?}"
    );

    let mut session = Session::new(ArmingMode::Armed, gate);
    let mut capture = FakeCapture::new(None, 1_000);
    let mut inference = FakeInference::single(vec![step]);
    let mut actuator = FakeActuator::default();
    let mut overlay = FakeOverlay::default();

    let outcome = session
        .run_instruction(
            "perform visual step",
            &mut capture,
            &mut inference,
            &mut actuator,
            &mut overlay,
        )
        .map_err(|err| TestCaseError::fail(err.to_string()))?;

    prop_assert!(
        matches!(outcome, SessionOutcome::AwaitingConfirmation { .. }),
        "expected AwaitingConfirmation outcome, got {outcome:?}"
    );
    prop_assert_eq!(actuator.calls.len(), 0);
    prop_assert!(
        matches!(session.state(), SessionState::AwaitingConfirmation { .. }),
        "expected AwaitingConfirmation state, got {:?}",
        session.state()
    );

    let confirm_outcome = session
        .confirm_pending_at(approve, 1_050, &mut actuator, &mut overlay)
        .map_err(|err| TestCaseError::fail(err.to_string()))?;

    if approve {
        prop_assert_eq!(confirm_outcome, SessionOutcome::Executed { count: 1 });
        prop_assert_eq!(actuator.calls.len(), 1);
    } else {
        prop_assert!(
            matches!(confirm_outcome, SessionOutcome::Blocked { .. }),
            "expected Blocked outcome on denial, got {confirm_outcome:?}"
        );
        prop_assert_eq!(actuator.calls.len(), 0);
    }
    Ok(())
}

proptest! {
    #[test]
    fn viewport_point_new_enforces_normalized_bounds(x in 0u16..=2000u16, y in 0u16..=2000u16) {
        verify_viewport_point_construction(x, y)?;
    }

    #[test]
    fn viewport_point_to_physical_stays_within_display(
        pt in arb_viewport_point(),
        width in arb_dimension(),
        height in arb_dimension(),
    ) {
        verify_viewport_to_physical(pt, width, height)?;
    }

    #[test]
    fn viewport_rect_new_enforces_bounds_and_ordering(
        l in 0u16..=1200u16,
        t in 0u16..=1200u16,
        r in 0u16..=1200u16,
        b in 0u16..=1200u16,
    ) {
        verify_viewport_rect_construction(l, t, r, b)?;
    }

    #[test]
    fn viewport_rect_contains_matches_inclusive_bounds(
        x0 in 0u16..NORMALIZED_MAX,
        y0 in 0u16..NORMALIZED_MAX,
        dx in 1u16..=NORMALIZED_MAX,
        dy in 1u16..=NORMALIZED_MAX,
        pt in arb_viewport_point(),
    ) {
        let r = x0.saturating_add(dx).min(NORMALIZED_MAX);
        let b = y0.saturating_add(dy).min(NORMALIZED_MAX);
        prop_assume!(x0 < r && y0 < b);
        let rect = ViewportRect::new(x0, y0, r, b).expect("valid rect");
        verify_viewport_rect_contains(rect, pt)?;
    }

    #[test]
    fn output_transform_preserves_bounds_and_group_identities(pt in arb_viewport_point()) {
        verify_transform_bounds_and_group(pt)?;
    }

    #[test]
    fn monitor_geometry_coordinate_mappings_stay_in_bounds(
        monitor in arb_monitor_geometry(),
        pt in arb_viewport_point(),
    ) {
        verify_monitor_geometry(&monitor, pt)?;
    }

    #[test]
    fn correlate_stream_output_resolves_elements_and_unique_positions(
        outputs in prop::collection::vec(arb_monitor_geometry(), 0..=6),
        pos in prop::option::of((-2_000_000i32..=2_000_000i32, -2_000_000i32..=2_000_000i32)),
        size in prop::option::of((0u32..=20_000u32, 0u32..=20_000u32)),
        target_idx in 0usize..=10usize,
    ) {
        verify_correlate_invariants(&outputs, pos, size, target_idx)?;
    }

    #[test]
    fn session_arbitrary_sequences_enforce_dry_run_guide_and_takeover(
        initial_mode in arb_arming_mode(),
        conservative in arb_gate_kind(),
        ops in prop::collection::vec(arb_session_op(), 1..=12),
    ) {
        let mut session = Session::new(initial_mode, make_gate(conservative));
        let mut actuator = FakeActuator::default();
        let mut overlay = FakeOverlay::default();
        for op in ops {
            step_and_check_invariants(&mut session, op, &mut actuator, &mut overlay)?;
        }
    }

    #[test]
    fn paused_by_takeover_via_trigger_or_cursor_never_actuates(
        conservative in arb_gate_kind(),
        via_cursor in any::<bool>(),
        settle_overrun_ms in 0u64..=5_000u64,
        ops in prop::collection::vec(arb_session_op(), 1..=8),
    ) {
        let mut session = Session::new(ArmingMode::Armed, make_gate(conservative));
        let mut actuator = FakeActuator::default();
        let mut overlay = FakeOverlay::default();
        if via_cursor {
            enter_paused_via_cursor_drift(&mut session, &mut overlay, settle_overrun_ms)?;
        } else {
            session
                .trigger_takeover("manual pause", &mut overlay)
                .map_err(|err| TestCaseError::fail(err.to_string()))?;
        }
        run_paused_sequence(&mut session, ops, &mut actuator, &mut overlay)?;
    }

    #[test]
    fn paused_by_takeover_via_hook_never_actuates(
        conservative in arb_gate_kind(),
        step in arb_proposed_step(),
        ops in prop::collection::vec(arb_session_op(), 1..=8),
    ) {
        let mut session = Session::new(ArmingMode::Armed, make_gate(conservative));
        let mut capture = FakeCapture::new(None, 1_000);
        let mut inference = FakeInference::single(vec![step]);
        let mut actuator = FakeActuator::default();
        let mut overlay = FakeOverlay::default();

        let outcome = session
            .run_instruction_with_hooks(
                "perform visual step",
                &mut capture,
                &mut inference,
                &mut actuator,
                &mut overlay,
                || Some("hook pause".to_owned()),
                |ts| ts,
            )
            .map_err(|err| TestCaseError::fail(err.to_string()))?;

        prop_assert!(
            matches!(outcome, SessionOutcome::PausedByTakeover { .. }),
            "expected PausedByTakeover from hook, got {outcome:?}"
        );
        prop_assert_eq!(actuator.calls.len(), 0);
        run_paused_sequence(&mut session, ops, &mut actuator, &mut overlay)?;
    }

    #[test]
    fn safety_gate_blocked_precedence_never_actuates_even_when_armed(
        conservative in arb_gate_kind(),
        step in arb_proposed_step_with_hint(
            "[a-z ]{3,20}".prop_map(|explanation| ProviderSafetyHint::Blocked { explanation })
        ),
    ) {
        verify_blocked_step_never_actuates(conservative, step)?;
    }

    #[test]
    fn safety_gate_require_confirmation_awaits_explicit_approval(
        conservative in arb_gate_kind(),
        approve in any::<bool>(),
        step in arb_proposed_step_with_hint(
            "[a-z ]{3,20}".prop_map(|explanation| ProviderSafetyHint::RequireConfirmation {
                explanation,
            })
        ),
    ) {
        verify_confirmation_step_flow(conservative, step, approve)?;
    }
}
