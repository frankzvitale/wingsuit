//! Session state machine coordinating capture, inference, safety gating, overlay, and takeover.

use crate::action::{Annotation, DesktopAction, ProposedStep};
use crate::ports::{
    InferenceBackend, InputActuator, OverlaySurface, PortError, ScreenCapture, TurnRequest,
};
use crate::safety::{ArmingMode, SafetyGate, SafetyVerdict};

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

/// Stateful coordinator enforcing [`ArmingMode`], [`SafetyGate`], and [`SessionState`] invariants.
#[derive(Debug, Clone)]
pub struct Session {
    state: SessionState,
    arming_mode: ArmingMode,
    safety_gate: SafetyGate,
}

impl Session {
    pub fn new(arming_mode: ArmingMode, safety_gate: SafetyGate) -> Self {
        Self {
            state: SessionState::Idle,
            arming_mode,
            safety_gate,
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

    /// Resumes a session after [`Session::trigger_takeover`] once the user hands control back.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if clearing the overlay fails.
    pub fn resume(&mut self, overlay: &mut impl OverlaySurface) -> Result<(), PortError> {
        self.state = SessionState::Idle;
        overlay.clear()
    }

    /// Executes one capture -> inference -> safety -> overlay/actuation cycle for an instruction.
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
        if let SessionState::PausedByTakeover { reason } = &self.state {
            return Ok(SessionOutcome::PausedByTakeover {
                reason: reason.clone(),
            });
        }

        self.state = SessionState::Active;
        let frame = capture.next_frame()?;
        let request = TurnRequest {
            instruction: instruction.into(),
            frame,
            store_remote: false,
        };
        let response = inference.plan_turn(&request)?;

        let mut annotations = response.annotations;
        if let Some(message) = response.message {
            annotations.push(Annotation::TextBanner { text: message });
        }

        let mut executed = 0usize;
        let mut previewed = 0usize;

        for step in response.steps {
            match self.safety_gate.evaluate(&step) {
                SafetyVerdict::Block { reason } => {
                    annotations.push(Annotation::TextBanner {
                        text: format!("Blocked: {reason}"),
                    });
                    overlay.render(&annotations)?;
                    self.state = SessionState::Idle;
                    return Ok(SessionOutcome::Blocked { reason });
                }
                SafetyVerdict::RequireConfirmation { reason } => {
                    annotations.push(Annotation::QuestionPrompt {
                        anchor: action_anchor(&step.action),
                        question: format!("Confirm action ({})? {reason}", step.intent),
                    });
                    overlay.render(&annotations)?;
                    self.state = SessionState::AwaitingConfirmation {
                        step,
                        reason: reason.clone(),
                    };
                    return Ok(SessionOutcome::AwaitingConfirmation { reason });
                }
                SafetyVerdict::Allow => match self.arming_mode {
                    ArmingMode::DryRun => {
                        annotations.push(preview_annotation(&step));
                        previewed += 1;
                    }
                    ArmingMode::Armed => {
                        actuator.execute(&step.action)?;
                        executed += 1;
                    }
                },
            }
        }

        overlay.render(&annotations)?;
        self.state = SessionState::Idle;

        if self.arming_mode == ArmingMode::DryRun {
            Ok(SessionOutcome::Previewed { count: previewed })
        } else {
            Ok(SessionOutcome::Executed { count: executed })
        }
    }

    /// Resolves a pending [`SessionState::AwaitingConfirmation`] prompt.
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
        let SessionState::AwaitingConfirmation { step, reason } =
            std::mem::replace(&mut self.state, SessionState::Idle)
        else {
            return Ok(SessionOutcome::Executed { count: 0 });
        };

        if !approved {
            overlay.render(&[Annotation::TextBanner {
                text: format!("Cancelled: {reason}"),
            }])?;
            return Ok(SessionOutcome::Blocked { reason });
        }

        match self.arming_mode {
            ArmingMode::DryRun => {
                overlay.render(&[preview_annotation(&step)])?;
                Ok(SessionOutcome::Previewed { count: 1 })
            }
            ArmingMode::Armed => {
                actuator.execute(&step.action)?;
                overlay.clear()?;
                Ok(SessionOutcome::Executed { count: 1 })
            }
        }
    }
}

fn action_anchor(action: &DesktopAction) -> Option<crate::viewport::ViewportPoint> {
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
