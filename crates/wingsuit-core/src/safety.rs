//! Safety gate classifying every proposed [`DesktopAction`] before OS actuation.

use crate::action::{DesktopAction, ProposedStep};

/// Controls whether Wingsuit previews actions, guides visually only, or dispatches real OS input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArmingMode {
    /// Renders intended actions as overlay annotations without calling the OS actuator.
    #[default]
    DryRun,
    /// Explain-and-annotate-only mode that renders visual guidance and hard-refuses all OS input.
    Guide,
    /// Dispatches allowed and user-confirmed actions to the OS actuator.
    Armed,
}

impl ArmingMode {
    /// Returns `true` only when real OS input actuation is permitted.
    pub const fn allows_actuation(self) -> bool {
        matches!(self, Self::Armed)
    }
}

/// Safety classification emitted alongside a proposed step by an upstream model provider.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ProviderSafetyHint {
    #[default]
    Regular,
    RequireConfirmation {
        explanation: String,
    },
    Blocked {
        explanation: String,
    },
}

/// Verdict returned by [`SafetyGate::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyVerdict {
    Allow,
    RequireConfirmation { reason: String },
    Block { reason: String },
}

/// Policy evaluator guarding every OS actuation path.
#[derive(Debug, Clone, Default)]
pub struct SafetyGate {
    confirm_enter_submission: bool,
}

impl SafetyGate {
    /// Creates a safety gate with conservative defaults (confirms Enter submissions).
    pub fn conservative() -> Self {
        Self {
            confirm_enter_submission: true,
        }
    }

    /// Creates a safety gate that allows routine Enter submissions unless flagged by policy.
    pub fn standard() -> Self {
        Self {
            confirm_enter_submission: false,
        }
    }

    /// Evaluates a proposed step before any OS input is dispatched.
    pub fn evaluate(&self, step: &ProposedStep) -> SafetyVerdict {
        match &step.provider_safety {
            ProviderSafetyHint::Blocked { explanation } => {
                return SafetyVerdict::Block {
                    reason: explanation.clone(),
                };
            }
            ProviderSafetyHint::RequireConfirmation { explanation } => {
                return SafetyVerdict::RequireConfirmation {
                    reason: explanation.clone(),
                };
            }
            ProviderSafetyHint::Regular => {}
        }

        if let Some(reason) = detect_high_risk_action(&step.action, self.confirm_enter_submission) {
            return SafetyVerdict::RequireConfirmation { reason };
        }

        SafetyVerdict::Allow
    }
}

fn detect_high_risk_action(action: &DesktopAction, confirm_enter: bool) -> Option<String> {
    match action {
        DesktopAction::TypeText { text, press_enter } => {
            let lower = text.to_ascii_lowercase();
            if lower.contains("rm -rf") || lower.contains("sudo ") || lower.contains("dd if=") {
                return Some(format!(
                    "Text contains potentially destructive shell command: {text}"
                ));
            }
            if *press_enter && confirm_enter {
                return Some("Typing with automatic Enter submission requires confirmation".into());
            }
            None
        }
        DesktopAction::KeyCombination { keys } => {
            let normalized: Vec<String> = keys.iter().map(|k| k.to_ascii_lowercase()).collect();
            let has_super = normalized
                .iter()
                .any(|k| k == "super" || k == "meta" || k == "logo");
            let has_ctrl = normalized.iter().any(|k| k == "ctrl" || k == "control");
            let has_alt = normalized.iter().any(|k| k == "alt");

            if has_ctrl && has_alt && normalized.iter().any(|k| k == "delete" || k == "backspace") {
                return Some("System-level shortcut requires confirmation".into());
            }
            if has_super && normalized.iter().any(|k| k == "q" || k == "e") {
                return Some("Window/session close shortcut requires confirmation".into());
            }
            None
        }
        DesktopAction::Click { .. }
        | DesktopAction::DoubleClick { .. }
        | DesktopAction::Move { .. }
        | DesktopAction::Drag { .. }
        | DesktopAction::Scroll { .. }
        | DesktopAction::Wait { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::MouseButton;
    use crate::viewport::ViewportPoint;

    #[test]
    fn provider_confirmation_and_block_take_precedence() {
        let gate = SafetyGate::standard();
        let point = ViewportPoint::new(100, 200).ok();
        assert!(point.is_some());
        if let Some(at) = point {
            let blocked = ProposedStep {
                call_id: None,
                tool_name: Some("click_at".into()),
                action: DesktopAction::Click {
                    at,
                    button: MouseButton::Left,
                },
                intent: "click button".into(),
                provider_safety: ProviderSafetyHint::Blocked {
                    explanation: "prohibited action".into(),
                },
            };
            assert_eq!(
                gate.evaluate(&blocked),
                SafetyVerdict::Block {
                    reason: "prohibited action".into()
                }
            );

            let confirm = ProposedStep {
                provider_safety: ProviderSafetyHint::RequireConfirmation {
                    explanation: "submitting payment".into(),
                },
                ..blocked
            };
            assert_eq!(
                gate.evaluate(&confirm),
                SafetyVerdict::RequireConfirmation {
                    reason: "submitting payment".into()
                }
            );
        }
    }

    #[test]
    fn destructive_shell_text_requires_confirmation() {
        let gate = SafetyGate::standard();
        let step = ProposedStep {
            call_id: None,
            tool_name: Some("type_text_at".into()),
            action: DesktopAction::TypeText {
                text: "sudo rm -rf /tmp/test".into(),
                press_enter: false,
            },
            intent: "clean temp".into(),
            provider_safety: ProviderSafetyHint::Regular,
        };
        assert!(matches!(
            gate.evaluate(&step),
            SafetyVerdict::RequireConfirmation { .. }
        ));
    }
}
