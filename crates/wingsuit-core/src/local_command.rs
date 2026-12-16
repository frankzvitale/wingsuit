//! Deterministic ~1 ms local command grammar and 15-second follow-up window.
//!
//! Intercepts routine desktop intents (scrolling, tabs, zoom, clipboard, explicit keys/typing,
//! overlay labels) inside `wingsuit-core` with zero cloud calls while routing every emitted
//! [`ProposedStep`] through the exact same [`crate::SafetyGate`] and [`crate::ArmingMode`].

use crate::action::{Annotation, DesktopAction, ProposedStep, ScrollDelta};
use crate::safety::ProviderSafetyHint;
use crate::viewport::ViewportPoint;

/// Default monotonic window during which `"again"` / `"more"` repeats the last local command.
pub const DEFAULT_FOLLOWUP_WINDOW_MS: u64 = 15_000;

const DEFAULT_SCROLL_MAGNITUDE: i32 = 3;
const MAX_SCROLL_MAGNITUDE: i32 = 20;

/// Output of matching a deterministic local command before calling an inference backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalCommandPlan {
    pub steps: Vec<ProposedStep>,
    pub annotations: Vec<Annotation>,
}

#[derive(Debug, Clone)]
struct LastLocalCommand {
    plan: LocalCommandPlan,
    timestamp_ms: u64,
}

/// Stateful deterministic command matcher supporting short follow-up repeats (`"again"`).
#[derive(Debug, Clone)]
pub struct LocalCommandParser {
    followup_window_ms: u64,
    last: Option<LastLocalCommand>,
}

impl Default for LocalCommandParser {
    fn default() -> Self {
        Self::new(DEFAULT_FOLLOWUP_WINDOW_MS)
    }
}

impl LocalCommandParser {
    /// Creates a parser with an explicit follow-up repeat window in milliseconds.
    pub fn new(followup_window_ms: u64) -> Self {
        Self {
            followup_window_ms,
            last: None,
        }
    }

    /// Clears remembered follow-up state (for example on session reset or takeover resume).
    pub fn reset(&mut self) {
        self.last = None;
    }

    /// Attempts to resolve `instruction` deterministically without invoking model inference.
    ///
    /// Returns [`None`] when the instruction requires visual grounding or model planning.
    pub fn parse(
        &mut self,
        instruction: &str,
        cursor: Option<ViewportPoint>,
        now_ms: u64,
    ) -> Option<LocalCommandPlan> {
        let trimmed = instruction.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();
        let normalized = normalize_phrase(&lower);

        if is_followup_phrase(&normalized) {
            return self.repeat_last(cursor, now_ms);
        }

        let plan = parse_scroll_command(&normalized, cursor)
            .or_else(|| parse_shortcut_command(&normalized))
            .or_else(|| parse_press_command(trimmed, &lower))
            .or_else(|| parse_type_command(trimmed, &lower))
            .or_else(|| parse_label_command(trimmed, &lower))?;

        self.last = Some(LastLocalCommand {
            plan: plan.clone(),
            timestamp_ms: now_ms,
        });
        Some(plan)
    }

    fn repeat_last(
        &mut self,
        cursor: Option<ViewportPoint>,
        now_ms: u64,
    ) -> Option<LocalCommandPlan> {
        let last = self.last.as_mut()?;
        if now_ms.saturating_sub(last.timestamp_ms) > self.followup_window_ms {
            self.last = None;
            return None;
        }
        last.timestamp_ms = now_ms;
        let mut plan = last.plan.clone();
        if let Some(fresh_cursor) = cursor {
            for step in &mut plan.steps {
                if let DesktopAction::Scroll { at, .. } = &mut step.action {
                    *at = fresh_cursor;
                }
            }
        }
        Some(plan)
    }
}

fn normalize_phrase(lower: &str) -> String {
    lower
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ")
        .trim_end_matches(['.', '!', '?'])
        .to_owned()
}

fn is_followup_phrase(normalized: &str) -> bool {
    matches!(
        normalized,
        "again" | "repeat" | "more" | "a little more" | "keep going"
    )
}

fn parse_scroll_command(
    normalized: &str,
    cursor: Option<ViewportPoint>,
) -> Option<LocalCommandPlan> {
    let rest = normalized.strip_prefix("scroll ")?;
    let mut parts = rest.split_whitespace();
    let direction = parts.next()?;
    let magnitude = match parts.next() {
        Some(raw) => {
            let parsed = raw.parse::<i32>().ok()?;
            if parsed <= 0 {
                return None;
            }
            parsed.min(MAX_SCROLL_MAGNITUDE)
        }
        None => DEFAULT_SCROLL_MAGNITUDE,
    };
    if parts.next().is_some() {
        return None;
    }

    let delta = match direction {
        "up" => ScrollDelta {
            dx: 0,
            dy: -magnitude,
        },
        "down" => ScrollDelta {
            dx: 0,
            dy: magnitude,
        },
        "left" => ScrollDelta {
            dx: -magnitude,
            dy: 0,
        },
        "right" => ScrollDelta {
            dx: magnitude,
            dy: 0,
        },
        _ => return None,
    };
    let at = cursor.unwrap_or_else(default_center);
    let step = local_step(
        DesktopAction::Scroll { at, delta },
        format!("Scroll {direction} by {magnitude}"),
    );
    Some(LocalCommandPlan {
        steps: vec![step],
        annotations: vec![],
    })
}

fn parse_shortcut_command(normalized: &str) -> Option<LocalCommandPlan> {
    let (keys, intent): (&[&str], &str) = match normalized {
        "next tab" => (&["Control", "Tab"], "Switch to next tab"),
        "previous tab" | "prev tab" => (&["Control", "Shift", "Tab"], "Switch to previous tab"),
        "new tab" => (&["Control", "t"], "Open new tab"),
        "close tab" => (&["Control", "w"], "Close active tab"),
        "reopen tab" => (&["Control", "Shift", "t"], "Reopen closed tab"),
        "go back" | "back" => (&["Alt", "Left"], "Navigate back"),
        "go forward" | "forward" => (&["Alt", "Right"], "Navigate forward"),
        "zoom in" => (&["Control", "plus"], "Zoom in"),
        "zoom out" => (&["Control", "minus"], "Zoom out"),
        "reset zoom" | "zoom reset" => (&["Control", "0"], "Reset zoom"),
        "copy" => (&["Control", "c"], "Copy selection"),
        "paste" => (&["Control", "v"], "Paste clipboard"),
        "undo" => (&["Control", "z"], "Undo last action"),
        "redo" => (&["Control", "Shift", "z"], "Redo last action"),
        _ => return None,
    };
    let step = local_step(
        DesktopAction::KeyCombination {
            keys: keys.iter().map(|key| (*key).to_owned()).collect(),
        },
        intent,
    );
    Some(LocalCommandPlan {
        steps: vec![step],
        annotations: vec![],
    })
}

fn parse_press_command(original: &str, lower: &str) -> Option<LocalCommandPlan> {
    if !lower.starts_with("press ") {
        return None;
    }
    let payload = original.get("press ".len()..)?.trim();
    if payload.is_empty() {
        return None;
    }
    let keys: Vec<String> = payload
        .split('+')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if keys.is_empty() {
        return None;
    }
    let intent = format!("Press {}", keys.join("+"));
    Some(LocalCommandPlan {
        steps: vec![local_step(DesktopAction::KeyCombination { keys }, intent)],
        annotations: vec![],
    })
}

fn parse_type_command(original: &str, lower: &str) -> Option<LocalCommandPlan> {
    if matches!(lower, "type and submit" | "type and enter") {
        return None;
    }
    let (prefix_len, press_enter) = if lower.starts_with("type and submit ") {
        ("type and submit ".len(), true)
    } else if lower.starts_with("type and enter ") {
        ("type and enter ".len(), true)
    } else if lower.starts_with("type ") {
        ("type ".len(), false)
    } else {
        return None;
    };

    let text = original.get(prefix_len..)?.trim();
    if text.is_empty() {
        return None;
    }
    let intent = if press_enter {
        "Type text and press Enter"
    } else {
        "Type text"
    };
    Some(LocalCommandPlan {
        steps: vec![local_step(
            DesktopAction::TypeText {
                text: text.to_owned(),
                press_enter,
            },
            intent,
        )],
        annotations: vec![],
    })
}

fn parse_label_command(original: &str, lower: &str) -> Option<LocalCommandPlan> {
    if !lower.starts_with("label ") {
        return None;
    }
    let text = original.get("label ".len()..)?.trim();
    if text.is_empty() {
        return None;
    }
    Some(LocalCommandPlan {
        steps: vec![],
        annotations: vec![Annotation::TextBanner {
            text: text.to_owned(),
        }],
    })
}

fn local_step(action: DesktopAction, intent: impl Into<String>) -> ProposedStep {
    ProposedStep {
        call_id: None,
        tool_name: Some("local_command".into()),
        action,
        intent: intent.into(),
        provider_safety: ProviderSafetyHint::Regular,
    }
}

const fn default_center() -> ViewportPoint {
    ViewportPoint::CENTER
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scroll_with_cursor_and_repeat_window() {
        let mut parser = LocalCommandParser::new(15_000);
        let cursor = ViewportPoint::new(320, 480).ok();

        let first = parser.parse("Scroll down 5", cursor, 1_000);
        assert!(first.is_some());
        if let Some(plan) = first {
            assert_eq!(
                plan.steps[0].action,
                DesktopAction::Scroll {
                    at: cursor.unwrap_or_default(),
                    delta: ScrollDelta { dx: 0, dy: 5 },
                }
            );
        }

        let fresh_cursor = ViewportPoint::new(700, 200).ok();
        let repeated = parser.parse("a little more", fresh_cursor, 10_000);
        assert_eq!(
            repeated.map(|p| p.steps[0].action.clone()),
            Some(DesktopAction::Scroll {
                at: fresh_cursor.unwrap_or_default(),
                delta: ScrollDelta { dx: 0, dy: 5 },
            })
        );
        assert!(parser.parse("again", None, 30_000).is_none());
    }

    #[test]
    fn parses_shortcuts_and_explicit_press_deterministically() {
        let mut parser = LocalCommandParser::default();

        let tab = parser.parse("next tab.", None, 100);
        assert_eq!(
            tab.map(|p| p.steps[0].action.clone()),
            Some(DesktopAction::KeyCombination {
                keys: vec!["Control".into(), "Tab".into()],
            })
        );

        let key = parser.parse("press Control+l", None, 200);
        assert_eq!(
            key.map(|p| p.steps[0].action.clone()),
            Some(DesktopAction::KeyCombination {
                keys: vec!["Control".into(), "l".into()],
            })
        );
    }

    #[test]
    fn parses_type_and_label_deterministically() {
        let mut parser = LocalCommandParser::default();

        let typed = parser.parse("type Hello World", None, 300);
        assert_eq!(
            typed.map(|p| p.steps[0].action.clone()),
            Some(DesktopAction::TypeText {
                text: "Hello World".into(),
                press_enter: false,
            })
        );

        let submitted = parser.parse("type and submit ls -la", None, 400);
        assert_eq!(
            submitted.map(|p| p.steps[0].action.clone()),
            Some(DesktopAction::TypeText {
                text: "ls -la".into(),
                press_enter: true,
            })
        );

        let label = parser.parse("label Focus here", None, 500);
        assert_eq!(
            label.map(|p| (p.steps, p.annotations)),
            Some((
                vec![],
                vec![Annotation::TextBanner {
                    text: "Focus here".into(),
                }],
            ))
        );
    }

    #[test]
    fn falls_through_to_inference_for_visual_instructions() {
        let mut parser = LocalCommandParser::default();
        assert!(
            parser
                .parse("click the submit button on the right", None, 1_000)
                .is_none()
        );
        assert!(
            parser
                .parse("scroll down the email list", None, 1_000)
                .is_none()
        );
        assert!(parser.parse("scroll down 0", None, 1_000).is_none());
        assert!(parser.parse("scroll down -3", None, 1_000).is_none());
        assert!(parser.parse("type and submit", None, 1_000).is_none());
        assert!(parser.parse("type and enter", None, 1_000).is_none());
    }
}
