//! Session state machine coordinating capture, inference, safety gating, overlay, and takeover.

use std::collections::VecDeque;

use crate::action::{Annotation, DesktopAction, ProposedStep};
use crate::ports::{
    ActionExecutionStatus, ActionHistoryEntry, InferenceBackend, InputActuator, OverlaySurface,
    PortError, ScreenCapture, TurnRequest,
};
use crate::safety::{ArmingMode, ProviderSafetyHint, SafetyGate, SafetyVerdict};
use crate::takeover::{CursorTakeoverDetector, TakeoverReason};
use crate::viewport::ViewportPoint;

/// Maximum number of ephemeral action summaries retained in local RAM history.
pub const MAX_HISTORY_ENTRIES: usize = 16;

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
    history: VecDeque<ActionHistoryEntry>,
}

impl Session {
    pub fn new(arming_mode: ArmingMode, safety_gate: SafetyGate) -> Self {
        Self {
            state: SessionState::Idle,
            arming_mode,
            safety_gate,
            takeover: CursorTakeoverDetector::default(),
            history: VecDeque::with_capacity(MAX_HISTORY_ENTRIES),
        }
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
        overlay.render(&[Annotation::TextBanner {
            text: format!("Paused: {reason}"),
        }])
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
        if let SessionState::PausedByTakeover { reason } = &self.state {
            return Ok(SessionOutcome::PausedByTakeover {
                reason: reason.clone(),
            });
        }

        self.state = SessionState::Active;
        let frame = capture.next_frame()?;
        let frame_ts = frame.timestamp_ms;
        if let Some(cursor) = frame.cursor
            && let Some(reason) = self.observe_cursor(cursor, frame_ts, overlay)?
        {
            return Ok(SessionOutcome::PausedByTakeover {
                reason: reason.summary(),
            });
        }

        let request = TurnRequest {
            instruction: instruction.into(),
            frame,
            history: self.history.iter().cloned().collect(),
            store_remote: false,
        };
        let response = inference.plan_turn(&request)?;

        let mut annotations = response.annotations;
        if let Some(message) = response.message {
            annotations.push(Annotation::TextBanner { text: message });
        }

        self.process_steps(
            response.steps,
            frame_ts,
            &mut annotations,
            actuator,
            overlay,
            &mut check_takeover,
            &mut clock_ms,
        )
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
            overlay.render(&[Annotation::TextBanner {
                text: format!("Denied: {reason}"),
            }])?;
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
                    overlay.render(annotations)?;
                    self.state = SessionState::Idle;
                    return Ok(SessionOutcome::Blocked { reason });
                }
                SafetyVerdict::RequireConfirmation { reason } => {
                    annotations.push(confirmation_prompt(&step, &reason));
                    overlay.render(annotations)?;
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

        overlay.render(annotations)?;
        self.state = SessionState::Idle;

        Ok(match self.arming_mode {
            ArmingMode::DryRun => SessionOutcome::Previewed { count },
            ArmingMode::Armed => SessionOutcome::Executed { count },
        })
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
                annotations.push(preview_annotation(step));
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
                overlay.render(&[preview_annotation(step)])?;
                Ok(SessionOutcome::Previewed { count: 1 })
            }
            ArmingMode::Armed => {
                if let Some(target) = action_anchor(&step.action) {
                    self.takeover.record_injection(target, now_ms);
                }
                actuator.execute(&step.action)?;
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

fn preview_annotation(step: &ProposedStep) -> Annotation {
    if let Some(at) = action_anchor(&step.action) {
        Annotation::PointerCallout {
            at,
            label: format!("[dry-run] {}", step.intent),
        }
    } else {
        Annotation::TextBanner {
            text: format!("[dry-run] {}", step.intent),
        }
    }
}
