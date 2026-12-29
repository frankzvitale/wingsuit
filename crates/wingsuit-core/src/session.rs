//! Session state machine coordinating capture, inference, safety gating, overlay, and takeover.

use std::collections::VecDeque;

use crate::action::{Annotation, DesktopAction, ProposedStep};
use crate::local_command::LocalCommandParser;
use crate::ports::{
    ActionExecutionStatus, ActionHistoryEntry, InferenceBackend, InputActuator, OverlaySurface,
    PortError, ScreenCapture, TurnRequest,
};
use crate::safety::{ArmingMode, ProviderSafetyHint, SafetyGate, SafetyVerdict};
use crate::takeover::{CursorTakeoverDetector, TakeoverProfile, TakeoverReason};
use crate::telemetry::{SessionActivity, TurnTimings};
use crate::viewport::ViewportPoint;

/// Maximum number of ephemeral action summaries retained in local RAM history.
pub const MAX_HISTORY_ENTRIES: usize = 16;

/// Default maximum observe->act turns allowed in one continuous multi-turn execution.
pub const DEFAULT_MAX_MULTI_TURNS: usize = 8;

/// Bounded step budget governing [`Session::run_multi_turn_with_hooks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiTurnBudget {
    /// Maximum observe->plan->act turns before stopping safely (clamped to at least 1).
    pub max_turns: usize,
}

impl MultiTurnBudget {
    /// Budget permitting exactly one turn.
    pub const fn single_turn() -> Self {
        Self { max_turns: 1 }
    }

    /// Budget permitting up to `max_turns` turns (clamped to at least 1).
    pub const fn new(max_turns: usize) -> Self {
        Self {
            max_turns: if max_turns == 0 { 1 } else { max_turns },
        }
    }
}

impl Default for MultiTurnBudget {
    fn default() -> Self {
        Self {
            max_turns: DEFAULT_MAX_MULTI_TURNS,
        }
    }
}

/// Summary returned by [`Session::run_multi_turn_with_hooks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiTurnReport {
    /// Final outcome that concluded the multi-turn run.
    pub outcome: SessionOutcome,
    /// Number of turns executed (at least 1 unless already paused by takeover).
    pub turns: usize,
    /// Total actions executed/previewed/guided across all turns.
    pub total_actions: usize,
    /// True when the instruction was handled by the local command grammar without cloud inference.
    pub used_local_fast_path: bool,
    /// Numeric-only stage timings accumulated across the executed turns.
    pub timings: TurnTimings,
}

/// Read-only progress snapshot passed to the continuation hook of [`Session::run_multi_turn_with_hooks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiTurnProgress<'a> {
    /// Number of turns executed so far in this multi-turn run.
    pub turns_executed: usize,
    /// User instruction driving the multi-turn run.
    pub instruction: &'a str,
    /// Ephemeral local action history accumulated so far.
    pub history: &'a [ActionHistoryEntry],
}

/// Typed lifecycle phase of a [`Session`] without carrying pending payload details.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPhase {
    Idle,
    Active,
    AwaitingConfirmation,
    PausedByTakeover,
}

impl SessionPhase {
    /// Stable lowercase identifier for wire serialization and CLI status output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Active => "active",
            Self::AwaitingConfirmation => "awaiting_confirmation",
            Self::PausedByTakeover => "paused_by_takeover",
        }
    }

    /// Maps this lifecycle phase to the compact overlay [`SessionActivity`] indicator.
    pub const fn activity(self) -> SessionActivity {
        match self {
            Self::Idle => SessionActivity::Idle,
            Self::Active => SessionActivity::Working,
            Self::AwaitingConfirmation => SessionActivity::AwaitingConfirmation,
            Self::PausedByTakeover => SessionActivity::Paused,
        }
    }
}

/// Lifecycle state of a Wingsuit [`Session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    Active,
    AwaitingConfirmation { step: ProposedStep, reason: String },
    PausedByTakeover { reason: String },
}

/// Observable summary produced by running one turn or confirmation decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionOutcome {
    Executed { count: usize },
    Previewed { count: usize },
    Guided { count: usize },
    AwaitingConfirmation { reason: String },
    Blocked { reason: String },
    PausedByTakeover { reason: String },
}

/// Read-only status summary exposed to CLI/socket callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSnapshot {
    pub phase: SessionPhase,
    pub arming_mode: ArmingMode,
    pub pending_confirmation: Option<String>,
    pub pause_reason: Option<String>,
    pub history_len: usize,
}

/// Stateful coordinator enforcing [`ArmingMode`], [`SafetyGate`], cursor takeover, and local history.
#[derive(Debug, Clone)]
pub struct Session {
    state: SessionState,
    arming_mode: ArmingMode,
    safety_gate: SafetyGate,
    takeover: CursorTakeoverDetector,
    local_commands: LocalCommandParser,
    local_commands_enabled: bool,
    history: VecDeque<ActionHistoryEntry>,
}

impl Session {
    pub fn new(arming_mode: ArmingMode, safety_gate: SafetyGate) -> Self {
        Self::with_takeover_profile(arming_mode, safety_gate, TakeoverProfile::Standard)
    }

    /// Creates a session using an explicit [`TakeoverProfile`] (e.g., standard mouse vs. assistive).
    pub fn with_takeover_profile(
        arming_mode: ArmingMode,
        safety_gate: SafetyGate,
        profile: TakeoverProfile,
    ) -> Self {
        Self {
            state: SessionState::Idle,
            arming_mode,
            safety_gate,
            takeover: CursorTakeoverDetector::from_profile(profile),
            local_commands: LocalCommandParser::default(),
            local_commands_enabled: true,
            history: VecDeque::with_capacity(MAX_HISTORY_ENTRIES),
        }
    }

    /// Enables or disables the ~1 ms local command fast path before model inference.
    #[must_use]
    pub const fn with_local_commands(mut self, enabled: bool) -> Self {
        self.local_commands_enabled = enabled;
        self
    }

    pub fn state(&self) -> &SessionState {
        &self.state
    }

    pub fn arming_mode(&self) -> ArmingMode {
        self.arming_mode
    }

    pub fn set_arming_mode(&mut self, mode: ArmingMode) {
        self.arming_mode = mode;
    }

    /// Returns a typed snapshot of the current session state.
    pub fn snapshot(&self) -> SessionSnapshot {
        match &self.state {
            SessionState::Idle => SessionSnapshot {
                phase: SessionPhase::Idle,
                arming_mode: self.arming_mode,
                pending_confirmation: None,
                pause_reason: None,
                history_len: self.history.len(),
            },
            SessionState::Active => SessionSnapshot {
                phase: SessionPhase::Active,
                arming_mode: self.arming_mode,
                pending_confirmation: None,
                pause_reason: None,
                history_len: self.history.len(),
            },
            SessionState::AwaitingConfirmation { reason, .. } => SessionSnapshot {
                phase: SessionPhase::AwaitingConfirmation,
                arming_mode: self.arming_mode,
                pending_confirmation: Some(reason.clone()),
                pause_reason: None,
                history_len: self.history.len(),
            },
            SessionState::PausedByTakeover { reason } => SessionSnapshot {
                phase: SessionPhase::PausedByTakeover,
                arming_mode: self.arming_mode,
                pending_confirmation: None,
                pause_reason: Some(reason.clone()),
                history_len: self.history.len(),
            },
        }
    }

    /// Immediately suspends autonomous actuation due to physical user input or kill-switch hotkey.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if updating the overlay banner fails.
    pub fn trigger_takeover(
        &mut self,
        reason: impl Into<String>,
        overlay: &mut impl OverlaySurface,
    ) -> Result<(), PortError> {
        let reason = reason.into();
        self.state = SessionState::PausedByTakeover {
            reason: reason.clone(),
        };
        overlay.render_with_activity(
            &[Annotation::TextBanner {
                text: format!("Paused: {reason}"),
            }],
            SessionActivity::Paused,
        )
    }

    /// Checks a live cursor observation and triggers takeover if physical drift is detected.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if rendering the paused banner fails.
    pub fn observe_cursor(
        &mut self,
        cursor: ViewportPoint,
        timestamp_ms: u64,
        overlay: &mut impl OverlaySurface,
    ) -> Result<Option<TakeoverReason>, PortError> {
        let Some(reason) = self.takeover.observe(cursor, timestamp_ms) else {
            return Ok(None);
        };
        self.trigger_takeover(reason.summary(), overlay)?;
        Ok(Some(reason))
    }

    /// Resumes a session after [`Session::trigger_takeover`] once the user hands control back.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if clearing the overlay fails.
    pub fn resume(&mut self, overlay: &mut impl OverlaySurface) -> Result<(), PortError> {
        self.takeover.reset();
        self.local_commands.reset();
        self.state = SessionState::Idle;
        overlay.clear()
    }

    /// Executes one capture -> takeover check -> inference -> safety -> overlay/actuation cycle.
    ///
    /// Uses `now_ms` at actuation time so the cursor-drift settle window begins when OS input is
    /// actually dispatched rather than before inference latency.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if capture, inference, overlay rendering, or actuation fails.
    pub fn run_instruction(
        &mut self,
        instruction: impl Into<String>,
        capture: &mut impl ScreenCapture,
        inference: &mut impl InferenceBackend,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
    ) -> Result<SessionOutcome, PortError> {
        self.run_instruction_with_hooks(
            instruction,
            capture,
            inference,
            actuator,
            overlay,
            || None,
            |frame_ts| frame_ts,
        )
    }

    /// Executes one turn while polling `check_takeover` between inference and every action step,
    /// and stamping pointer injections via `clock_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if capture, inference, overlay rendering, or actuation fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "keeps pure core decoupled from clocks and async abort atomics"
    )]
    pub fn run_instruction_with_hooks(
        &mut self,
        instruction: impl Into<String>,
        capture: &mut impl ScreenCapture,
        inference: &mut impl InferenceBackend,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
        mut check_takeover: impl FnMut() -> Option<String>,
        mut clock_ms: impl FnMut(u64) -> u64,
    ) -> Result<SessionOutcome, PortError> {
        let instruction = instruction.into();
        let turn = self.run_single_turn(
            &instruction,
            capture,
            inference,
            actuator,
            overlay,
            &mut check_takeover,
            &mut clock_ms,
        )?;
        Ok(turn.outcome)
    }

    /// Executes a bounded continuous observe->plan->act loop for one user instruction.
    ///
    /// Stops immediately on local fast-path commands, [`Annotation::QuestionPrompt`],
    /// [`SessionOutcome::AwaitingConfirmation`], [`SessionOutcome::Blocked`],
    /// [`SessionOutcome::PausedByTakeover`], non-actuating modes (`DryRun`/`Guide`),
    /// zero-action completion turns, or when `should_continue` returns `false`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if capture, inference, overlay rendering, actuation, or continuation
    /// checking fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "keeps pure core decoupled from clocks, async abort atomics, and verifiers"
    )]
    pub fn run_multi_turn_with_hooks<C: ScreenCapture>(
        &mut self,
        instruction: impl Into<String>,
        budget: MultiTurnBudget,
        capture: &mut C,
        inference: &mut impl InferenceBackend,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
        mut check_takeover: impl FnMut() -> Option<String>,
        mut clock_ms: impl FnMut(u64) -> u64,
        mut should_continue: impl FnMut(&MultiTurnProgress<'_>, &mut C) -> Result<bool, PortError>,
    ) -> Result<MultiTurnReport, PortError> {
        if let SessionState::PausedByTakeover { reason } = &self.state {
            return Ok(MultiTurnReport {
                outcome: SessionOutcome::PausedByTakeover {
                    reason: reason.clone(),
                },
                turns: 0,
                total_actions: 0,
                used_local_fast_path: false,
                timings: TurnTimings::default(),
            });
        }

        let instruction = instruction.into();
        let max_turns = budget.max_turns.max(1);
        let mut turns = 0usize;
        let mut total_actions = 0usize;
        let mut timings = TurnTimings::default();

        for turn_idx in 0..max_turns {
            let turn = self.run_single_turn(
                &instruction,
                capture,
                inference,
                actuator,
                overlay,
                &mut check_takeover,
                &mut clock_ms,
            )?;
            turns += 1;
            total_actions += outcome_action_count(&turn.outcome);
            timings.capture_ms = timings.capture_ms.saturating_add(turn.capture_ms);
            timings.inference_ms = timings.inference_ms.saturating_add(turn.inference_ms);
            timings.dispatch_ms = timings.dispatch_ms.saturating_add(turn.dispatch_ms);
            timings.turns_executed = turns;
            timings.used_local_fast_path = turn.used_local_fast_path;

            if !can_continue_multi_turn(&turn, turn_idx, max_turns) {
                return Ok(turn.into_report(turns, total_actions, timings));
            }
            let history = self.history.make_contiguous();
            let progress = MultiTurnProgress {
                turns_executed: turns,
                instruction: &instruction,
                history,
            };
            if !should_continue(&progress, capture)? {
                return Ok(turn.into_report(turns, total_actions, timings));
            }
        }

        Ok(MultiTurnReport {
            outcome: SessionOutcome::Executed { count: 0 },
            turns,
            total_actions,
            used_local_fast_path: false,
            timings,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal turn driver forwards injected hooks without allocating a context"
    )]
    fn run_single_turn(
        &mut self,
        instruction: &str,
        capture: &mut impl ScreenCapture,
        inference: &mut impl InferenceBackend,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
        check_takeover: &mut impl FnMut() -> Option<String>,
        clock_ms: &mut impl FnMut(u64) -> u64,
    ) -> Result<SingleTurnResult, PortError> {
        if let SessionState::PausedByTakeover { reason } = &self.state {
            return Ok(SingleTurnResult::terminal(
                SessionOutcome::PausedByTakeover {
                    reason: reason.clone(),
                },
            ));
        }

        if let Some(reason) = check_takeover() {
            self.trigger_takeover(reason.clone(), overlay)?;
            return Ok(SingleTurnResult::terminal(
                SessionOutcome::PausedByTakeover { reason },
            ));
        }

        self.state = SessionState::Active;
        let result = self.run_active_turn(
            instruction,
            capture,
            inference,
            actuator,
            overlay,
            check_takeover,
            clock_ms,
        );
        if result.is_err() && matches!(self.state, SessionState::Active) {
            self.state = SessionState::Idle;
            let _ = overlay.set_activity(SessionActivity::Idle);
        }
        result
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal active-turn helper isolates state recovery on PortError"
    )]
    fn run_active_turn(
        &mut self,
        instruction: &str,
        capture: &mut impl ScreenCapture,
        inference: &mut impl InferenceBackend,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
        check_takeover: &mut impl FnMut() -> Option<String>,
        clock_ms: &mut impl FnMut(u64) -> u64,
    ) -> Result<SingleTurnResult, PortError> {
        let t_capture_start = clock_ms(0);
        let frame = capture.next_frame()?;
        let frame_ts = frame.timestamp_ms;
        let t_capture_end = clock_ms(frame_ts);
        let capture_ms = t_capture_end.saturating_sub(t_capture_start);

        if self.arming_mode.allows_actuation()
            && let Some(cursor) = frame.cursor
            && let Some(reason) = self.observe_cursor(cursor, frame_ts, overlay)?
        {
            return Ok(SingleTurnResult::terminal(
                SessionOutcome::PausedByTakeover {
                    reason: reason.summary(),
                },
            ));
        }

        overlay.set_activity(SessionActivity::Thinking)?;
        let (steps, mut annotations, used_local_fast_path) =
            self.plan_turn_or_local(instruction, frame, t_capture_end, inference)?;
        let t_infer_end = clock_ms(frame_ts);
        let inference_ms = t_infer_end.saturating_sub(t_capture_end);

        let has_question_prompt = annotations
            .iter()
            .any(|ann| matches!(ann, Annotation::QuestionPrompt { .. }));

        let outcome = self.process_steps(
            steps,
            frame_ts,
            &mut annotations,
            actuator,
            overlay,
            check_takeover,
            clock_ms,
        )?;
        let dispatch_ms = clock_ms(frame_ts).saturating_sub(t_infer_end);
        Ok(SingleTurnResult {
            outcome,
            used_local_fast_path,
            has_question_prompt,
            capture_ms,
            inference_ms,
            dispatch_ms,
        })
    }

    fn plan_turn_or_local(
        &mut self,
        instruction: &str,
        frame: crate::ports::Frame,
        now_ms: u64,
        inference: &mut impl InferenceBackend,
    ) -> Result<(Vec<ProposedStep>, Vec<Annotation>, bool), PortError> {
        if self.local_commands_enabled
            && let Some(plan) = self.local_commands.parse(instruction, frame.cursor, now_ms)
        {
            return Ok((plan.steps, plan.annotations, true));
        }

        // Clear any remembered local follow-up so "again" after a cloud turn never replays stale local input.
        self.local_commands.reset();

        let request = TurnRequest {
            instruction: instruction.to_owned(),
            frame,
            history: self.history.iter().cloned().collect(),
            store_remote: false,
        };
        let response = inference.plan_turn(&request)?;

        let mut annotations = response.annotations;
        if let Some(message) = response.message {
            annotations.push(Annotation::TextBanner { text: message });
        }
        Ok((response.steps, annotations, false))
    }

    /// Resolves a pending [`SessionState::AwaitingConfirmation`] prompt, recording any pointer
    /// injection at `now_ms` for cursor-drift takeover tracking.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if actuation or overlay update fails.
    pub fn confirm_pending_at(
        &mut self,
        approved: bool,
        now_ms: u64,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
    ) -> Result<SessionOutcome, PortError> {
        if let SessionState::PausedByTakeover { reason } = &self.state {
            return Ok(SessionOutcome::PausedByTakeover {
                reason: reason.clone(),
            });
        }
        if !matches!(self.state, SessionState::AwaitingConfirmation { .. }) {
            return Ok(SessionOutcome::Executed { count: 0 });
        }
        let SessionState::AwaitingConfirmation { step, reason } =
            std::mem::replace(&mut self.state, SessionState::Idle)
        else {
            return Ok(SessionOutcome::Executed { count: 0 });
        };

        let provider_requested = matches!(
            step.provider_safety,
            ProviderSafetyHint::RequireConfirmation { .. }
        );

        if !approved {
            self.push_history(&step, ActionExecutionStatus::Denied, false);
            overlay.render_with_activity(
                &[Annotation::TextBanner {
                    text: format!("Denied: {reason}"),
                }],
                SessionActivity::Idle,
            )?;
            return Ok(SessionOutcome::Blocked { reason });
        }

        self.dispatch_confirmed(&step, provider_requested, now_ms, actuator, overlay)
    }

    /// Convenience wrapper around [`Self::confirm_pending_at`] using timestamp `0`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if actuation or overlay update fails.
    pub fn confirm_pending(
        &mut self,
        approved: bool,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
    ) -> Result<SessionOutcome, PortError> {
        self.confirm_pending_at(approved, 0, actuator, overlay)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal step dispatcher forwards injected hooks without allocating a context"
    )]
    fn process_steps(
        &mut self,
        steps: Vec<ProposedStep>,
        frame_ts: u64,
        annotations: &mut Vec<Annotation>,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
        check_takeover: &mut impl FnMut() -> Option<String>,
        clock_ms: &mut impl FnMut(u64) -> u64,
    ) -> Result<SessionOutcome, PortError> {
        let mut count = 0usize;

        if !steps.is_empty() && self.arming_mode.allows_actuation() {
            overlay.set_activity(SessionActivity::Working)?;
        }

        for step in steps {
            if let Some(reason) = check_takeover() {
                self.trigger_takeover(reason.clone(), overlay)?;
                return Ok(SessionOutcome::PausedByTakeover { reason });
            }

            match self.safety_gate.evaluate(&step) {
                SafetyVerdict::Block { reason } => {
                    annotations.push(Annotation::TextBanner {
                        text: format!("Blocked: {reason}"),
                    });
                    overlay.render_with_activity(annotations, SessionActivity::Idle)?;
                    self.state = SessionState::Idle;
                    return Ok(SessionOutcome::Blocked { reason });
                }
                SafetyVerdict::RequireConfirmation { reason } => {
                    annotations.push(confirmation_prompt(&step, &reason));
                    overlay
                        .render_with_activity(annotations, SessionActivity::AwaitingConfirmation)?;
                    self.state = SessionState::AwaitingConfirmation {
                        step,
                        reason: reason.clone(),
                    };
                    return Ok(SessionOutcome::AwaitingConfirmation { reason });
                }
                SafetyVerdict::Allow => {
                    let now_ms = clock_ms(frame_ts);
                    self.dispatch_allowed(&step, now_ms, annotations, actuator)?;
                    count += 1;
                }
            }
        }

        if let Some(reason) = check_takeover() {
            self.trigger_takeover(reason.clone(), overlay)?;
            return Ok(SessionOutcome::PausedByTakeover { reason });
        }

        overlay.render_with_activity(annotations, SessionActivity::Idle)?;
        self.state = SessionState::Idle;

        Ok(outcome_for_mode(self.arming_mode, count))
    }

    fn dispatch_allowed(
        &mut self,
        step: &ProposedStep,
        now_ms: u64,
        annotations: &mut Vec<Annotation>,
        actuator: &mut impl InputActuator,
    ) -> Result<(), PortError> {
        match self.arming_mode {
            ArmingMode::DryRun => {
                annotations.push(preview_annotation(step, "[dry-run]"));
                self.push_history(step, ActionExecutionStatus::Previewed, false);
                Ok(())
            }
            ArmingMode::Guide => {
                annotations.push(preview_annotation(step, "[guide]"));
                self.push_history(step, ActionExecutionStatus::Previewed, false);
                Ok(())
            }
            ArmingMode::Armed => {
                if let Some(target) = action_anchor(&step.action) {
                    self.takeover.record_injection(target, now_ms);
                }
                actuator.execute(&step.action)?;
                self.push_history(step, ActionExecutionStatus::Executed, false);
                Ok(())
            }
        }
    }

    fn dispatch_confirmed(
        &mut self,
        step: &ProposedStep,
        provider_requested: bool,
        now_ms: u64,
        actuator: &mut impl InputActuator,
        overlay: &mut impl OverlaySurface,
    ) -> Result<SessionOutcome, PortError> {
        match self.arming_mode {
            ArmingMode::DryRun => {
                self.push_history(step, ActionExecutionStatus::Previewed, provider_requested);
                overlay.render_with_activity(
                    &[preview_annotation(step, "[dry-run]")],
                    SessionActivity::Idle,
                )?;
                Ok(SessionOutcome::Previewed { count: 1 })
            }
            ArmingMode::Guide => {
                self.push_history(step, ActionExecutionStatus::Previewed, provider_requested);
                overlay.render_with_activity(
                    &[preview_annotation(step, "[guide]")],
                    SessionActivity::Idle,
                )?;
                Ok(SessionOutcome::Guided { count: 1 })
            }
            ArmingMode::Armed => {
                if let Some(target) = action_anchor(&step.action) {
                    self.takeover.record_injection(target, now_ms);
                }
                if let Err(err) = actuator.execute(&step.action) {
                    let _ = overlay.set_activity(SessionActivity::Idle);
                    return Err(err);
                }
                self.push_history(step, ActionExecutionStatus::Executed, provider_requested);
                overlay.clear()?;
                Ok(SessionOutcome::Executed { count: 1 })
            }
        }
    }

    fn push_history(
        &mut self,
        step: &ProposedStep,
        status: ActionExecutionStatus,
        safety_acknowledged: bool,
    ) {
        if self.history.len() >= MAX_HISTORY_ENTRIES {
            self.history.pop_front();
        }
        self.history.push_back(ActionHistoryEntry {
            call_id: step.call_id.clone(),
            tool_name: step.tool_name.clone(),
            intent: step.intent.clone(),
            status,
            safety_acknowledged,
        });
    }
}

fn confirmation_prompt(step: &ProposedStep, reason: &str) -> Annotation {
    Annotation::QuestionPrompt {
        anchor: action_anchor(&step.action),
        question: format!("Confirm action ({})? {reason}", step.intent),
    }
}

fn action_anchor(action: &DesktopAction) -> Option<ViewportPoint> {
    match action {
        DesktopAction::Click { at, .. }
        | DesktopAction::DoubleClick { at, .. }
        | DesktopAction::Scroll { at, .. } => Some(*at),
        DesktopAction::Move { to } | DesktopAction::Drag { to, .. } => Some(*to),
        DesktopAction::TypeText { .. }
        | DesktopAction::KeyCombination { .. }
        | DesktopAction::Wait { .. } => None,
    }
}

struct SingleTurnResult {
    outcome: SessionOutcome,
    used_local_fast_path: bool,
    has_question_prompt: bool,
    capture_ms: u64,
    inference_ms: u64,
    dispatch_ms: u64,
}

impl SingleTurnResult {
    const fn terminal(outcome: SessionOutcome) -> Self {
        Self {
            outcome,
            used_local_fast_path: false,
            has_question_prompt: false,
            capture_ms: 0,
            inference_ms: 0,
            dispatch_ms: 0,
        }
    }

    fn into_report(
        self,
        turns: usize,
        total_actions: usize,
        timings: TurnTimings,
    ) -> MultiTurnReport {
        MultiTurnReport {
            outcome: self.outcome,
            turns,
            total_actions,
            used_local_fast_path: self.used_local_fast_path,
            timings,
        }
    }
}

const fn can_continue_multi_turn(
    turn: &SingleTurnResult,
    turn_idx: usize,
    max_turns: usize,
) -> bool {
    turn_idx + 1 < max_turns
        && !turn.used_local_fast_path
        && !turn.has_question_prompt
        && matches!(turn.outcome, SessionOutcome::Executed { count } if count > 0)
}

const fn outcome_for_mode(mode: ArmingMode, count: usize) -> SessionOutcome {
    match mode {
        ArmingMode::DryRun => SessionOutcome::Previewed { count },
        ArmingMode::Guide => SessionOutcome::Guided { count },
        ArmingMode::Armed => SessionOutcome::Executed { count },
    }
}

const fn outcome_action_count(outcome: &SessionOutcome) -> usize {
    match outcome {
        SessionOutcome::Executed { count }
        | SessionOutcome::Previewed { count }
        | SessionOutcome::Guided { count } => *count,
        SessionOutcome::AwaitingConfirmation { .. }
        | SessionOutcome::Blocked { .. }
        | SessionOutcome::PausedByTakeover { .. } => 0,
    }
}

fn preview_annotation(step: &ProposedStep, prefix: &str) -> Annotation {
    if let Some(at) = action_anchor(&step.action) {
        Annotation::PointerCallout {
            at,
            label: format!("{prefix} {}", step.intent),
        }
    } else {
        Annotation::TextBanner {
            text: format!("{prefix} {}", step.intent),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::MouseButton;
    use crate::ports::{Frame, TurnResponse};

    struct TestCapture {
        timestamp_ms: u64,
    }

    impl ScreenCapture for TestCapture {
        fn next_frame(&mut self) -> Result<Frame, PortError> {
            let ts = self.timestamp_ms;
            self.timestamp_ms = self.timestamp_ms.saturating_add(10);
            Ok(Frame {
                width: 1280,
                height: 720,
                timestamp_ms: ts,
                encoded_bytes: vec![0xFF, 0xD8, 0xFF],
                mime_type: "image/jpeg".into(),
                cursor: None,
                damage: vec![],
            })
        }
    }

    #[derive(Default)]
    struct TestActuator {
        fail: bool,
        executed: usize,
    }

    impl InputActuator for TestActuator {
        fn execute(&mut self, _action: &DesktopAction) -> Result<(), PortError> {
            if self.fail {
                return Err(PortError::new("test", "actuation error"));
            }
            self.executed += 1;
            Ok(())
        }
    }

    #[derive(Default)]
    struct TestOverlay {
        activities: Vec<SessionActivity>,
        clears: usize,
    }

    impl OverlaySurface for TestOverlay {
        fn render(&mut self, _annotations: &[Annotation]) -> Result<(), PortError> {
            Ok(())
        }

        fn clear(&mut self) -> Result<(), PortError> {
            self.clears += 1;
            self.activities.push(SessionActivity::Idle);
            Ok(())
        }

        fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
            self.activities.push(activity);
            Ok(())
        }
    }

    struct TestInference {
        turns: VecDeque<Result<TurnResponse, PortError>>,
    }

    impl InferenceBackend for TestInference {
        fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
            self.turns
                .pop_front()
                .unwrap_or_else(|| Ok(TurnResponse::default()))
        }
    }

    fn click(intent: &str, safety: ProviderSafetyHint) -> ProposedStep {
        ProposedStep {
            call_id: None,
            tool_name: Some("click_at".into()),
            action: DesktopAction::Click {
                at: ViewportPoint::CENTER,
                button: MouseButton::Left,
            },
            intent: intent.into(),
            provider_safety: safety,
        }
    }

    #[test]
    fn multi_turn_hook_receives_progress_and_capture_and_stops_on_false() {
        let mut session = Session::new(ArmingMode::Armed, SafetyGate::standard());
        let mut capture = TestCapture { timestamp_ms: 100 };
        let mut actuator = TestActuator::default();
        let mut overlay = TestOverlay::default();
        let mut inference = TestInference {
            turns: VecDeque::from([
                Ok(TurnResponse {
                    steps: vec![click("step 1", ProviderSafetyHint::Regular)],
                    annotations: vec![],
                    message: None,
                }),
                Ok(TurnResponse {
                    steps: vec![click("step 2", ProviderSafetyHint::Regular)],
                    annotations: vec![],
                    message: None,
                }),
            ]),
        };

        let report = session
            .run_multi_turn_with_hooks(
                "goal",
                MultiTurnBudget::new(4),
                &mut capture,
                &mut inference,
                &mut actuator,
                &mut overlay,
                || None,
                |ts| ts,
                |progress, cap| {
                    assert_eq!(progress.turns_executed, 1);
                    assert_eq!(progress.instruction, "goal");
                    assert_eq!(progress.history.len(), 1);
                    assert_eq!(progress.history[0].intent, "step 1");
                    let frame = cap.next_frame()?;
                    assert_eq!(frame.timestamp_ms, 110);
                    Ok(false)
                },
            )
            .expect("multi-turn stops cleanly");

        assert_eq!(report.turns, 1);
        assert_eq!(report.total_actions, 1);
        assert_eq!(report.outcome, SessionOutcome::Executed { count: 1 });
        assert_eq!(actuator.executed, 1);
        assert_eq!(capture.timestamp_ms, 120);
    }

    #[test]
    fn session_activity_resets_to_idle_on_thinking_and_working_errors() {
        let mut session = Session::new(ArmingMode::Armed, SafetyGate::standard());
        let mut capture = TestCapture { timestamp_ms: 10 };
        let mut actuator = TestActuator {
            fail: true,
            executed: 0,
        };
        let mut overlay = TestOverlay::default();
        let mut inference = TestInference {
            turns: VecDeque::from([
                Err(PortError::new("inference", "network down")),
                Ok(TurnResponse {
                    steps: vec![click("will fail", ProviderSafetyHint::Regular)],
                    annotations: vec![],
                    message: None,
                }),
            ]),
        };

        assert!(
            session
                .run_instruction(
                    "infer fail",
                    &mut capture,
                    &mut inference,
                    &mut actuator,
                    &mut overlay
                )
                .is_err()
        );
        assert_eq!(
            overlay.activities,
            vec![SessionActivity::Thinking, SessionActivity::Idle]
        );
        assert_eq!(session.state(), &SessionState::Idle);

        overlay.activities.clear();
        assert!(
            session
                .run_instruction(
                    "actuate fail",
                    &mut capture,
                    &mut inference,
                    &mut actuator,
                    &mut overlay
                )
                .is_err()
        );
        assert_eq!(
            overlay.activities,
            vec![
                SessionActivity::Thinking,
                SessionActivity::Working,
                SessionActivity::Idle,
            ]
        );
    }

    #[test]
    fn session_activity_tracks_confirmation_and_takeover() {
        let mut session = Session::new(ArmingMode::Armed, SafetyGate::standard());
        let mut capture = TestCapture { timestamp_ms: 10 };
        let mut actuator = TestActuator::default();
        let mut overlay = TestOverlay::default();
        let mut inference = TestInference {
            turns: VecDeque::from([Ok(TurnResponse {
                steps: vec![click(
                    "needs confirm",
                    ProviderSafetyHint::RequireConfirmation {
                        explanation: "risky".into(),
                    },
                )],
                annotations: vec![],
                message: None,
            })]),
        };

        let outcome = session
            .run_instruction(
                "confirm me",
                &mut capture,
                &mut inference,
                &mut actuator,
                &mut overlay,
            )
            .expect("awaiting confirmation");
        assert!(matches!(
            outcome,
            SessionOutcome::AwaitingConfirmation { .. }
        ));
        assert_eq!(
            overlay.activities,
            vec![
                SessionActivity::Thinking,
                SessionActivity::Working,
                SessionActivity::AwaitingConfirmation,
            ]
        );

        overlay.activities.clear();
        session
            .trigger_takeover("abort", &mut overlay)
            .expect("takeover");
        assert_eq!(overlay.activities, vec![SessionActivity::Paused]);
    }
}
