//! Scripted offline [`InferenceBackend`] for `--demo` smoke testing without an API key.
//!
//! Exercises the real Wayland capture, click-through overlay renderer, safety gate, and
//! control-socket loop with zero network requests and zero cloud spend.

use wingsuit_core::{
    Annotation, DesktopAction, InferenceBackend, MouseButton, PortError, ProposedStep,
    ProviderSafetyHint, TurnRequest, TurnResponse, ViewportPoint, ViewportRect,
};

const MAX_BANNER_PREVIEW_CHARS: usize = 48;

/// Deterministic local planner used by `wingsuit run --demo`.
#[derive(Debug, Default)]
pub struct DemoInference {
    turn_seq: u64,
}

impl DemoInference {
    /// Creates a new scripted demo backend starting at turn 1.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn next_call_id(&mut self) -> String {
        self.turn_seq = self.turn_seq.saturating_add(1);
        format!("demo_call_{}", self.turn_seq)
    }
}

impl InferenceBackend for DemoInference {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        let call_id = self.next_call_id();
        let target = demo_target_point(request)?;
        if requests_confirmation(&request.instruction) {
            return build_confirmation_plan(call_id, target, &request.instruction);
        }
        build_regular_plan(call_id, target, &request.instruction)
    }
}

fn requests_confirmation(instruction: &str) -> bool {
    let lower = instruction.to_ascii_lowercase();
    lower.contains("confirm") || lower.contains("send") || lower.contains("delete")
}

fn demo_target_point(request: &TurnRequest) -> Result<ViewportPoint, PortError> {
    if let Some(cursor) = request.frame.cursor {
        return Ok(cursor);
    }
    ViewportPoint::new(500, 500)
        .map_err(|err| PortError::new("demo", format!("invalid default demo point: {err}")))
}

fn highlight_around(center: ViewportPoint, half_extent: u16) -> Result<ViewportRect, PortError> {
    let left = center.x().saturating_sub(half_extent);
    let top = center.y().saturating_sub(half_extent);
    let right = center.x().saturating_add(half_extent).min(999);
    let bottom = center.y().saturating_add(half_extent).min(999);
    ViewportRect::new(left, top, right, bottom)
        .map_err(|err| PortError::new("demo", format!("invalid demo highlight rect: {err}")))
}

fn preview_text(instruction: &str) -> String {
    let trimmed = instruction.trim();
    if trimmed.is_empty() {
        return "interactive demo".into();
    }
    let truncated: String = trimmed.chars().take(MAX_BANNER_PREVIEW_CHARS).collect();
    if trimmed.chars().count() > MAX_BANNER_PREVIEW_CHARS {
        format!("{truncated}...")
    } else {
        truncated
    }
}

fn build_regular_plan(
    call_id: String,
    target: ViewportPoint,
    instruction: &str,
) -> Result<TurnResponse, PortError> {
    let region = highlight_around(target, 90)?;
    let preview = preview_text(instruction);
    Ok(TurnResponse {
        steps: vec![ProposedStep {
            call_id: Some(call_id),
            tool_name: Some("click_at".into()),
            action: DesktopAction::Click {
                at: target,
                button: MouseButton::Left,
            },
            intent: format!("Demo click for \"{preview}\""),
            provider_safety: ProviderSafetyHint::Regular,
        }],
        annotations: vec![
            Annotation::TextBanner {
                text: format!("Demo: {preview}"),
            },
            Annotation::HighlightBox {
                region,
                label: Some("Demo target".into()),
            },
            Annotation::PointerCallout {
                at: target,
                label: "Demo click".into(),
            },
        ],
        message: Some(format!("Demo plan for \"{preview}\" (offline, no API key)")),
    })
}

fn build_confirmation_plan(
    call_id: String,
    target: ViewportPoint,
    instruction: &str,
) -> Result<TurnResponse, PortError> {
    let region = highlight_around(target, 80)?;
    let preview = preview_text(instruction);
    let explanation = "Demo confirmation — run `wingsuit confirm` or `wingsuit deny`.".to_owned();
    Ok(TurnResponse {
        steps: vec![ProposedStep {
            call_id: Some(call_id),
            tool_name: Some("click_at".into()),
            action: DesktopAction::Click {
                at: target,
                button: MouseButton::Left,
            },
            intent: format!("Confirm demo action for \"{preview}\""),
            provider_safety: ProviderSafetyHint::RequireConfirmation {
                explanation: explanation.clone(),
            },
        }],
        annotations: vec![
            Annotation::HighlightBox {
                region,
                label: Some("Confirmation target".into()),
            },
            Annotation::QuestionPrompt {
                anchor: Some(target),
                question: explanation,
            },
        ],
        message: Some(format!(
            "Demo confirmation plan for \"{preview}\" (offline, no API key)"
        )),
    })
}

#[cfg(test)]
mod tests {
    use wingsuit_core::{Frame, ProviderSafetyHint};

    use super::*;

    fn sample_request(instruction: &str, cursor: Option<ViewportPoint>) -> TurnRequest {
        TurnRequest {
            instruction: instruction.into(),
            frame: Frame {
                width: 1920,
                height: 1080,
                timestamp_ms: 100,
                encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                mime_type: "image/jpeg".into(),
                cursor,
                damage: vec![],
            },
            history: vec![],
            store_remote: false,
        }
    }

    #[test]
    fn regular_demo_turn_emits_annotations_and_click_at_center() {
        let mut demo = DemoInference::new();
        let req = sample_request("highlight active window", None);
        let res = demo.plan_turn(&req).expect("demo plan");

        assert_eq!(res.steps.len(), 1);
        assert_eq!(res.steps[0].call_id.as_deref(), Some("demo_call_1"));
        assert_eq!(res.steps[0].tool_name.as_deref(), Some("click_at"));
        assert_eq!(res.steps[0].provider_safety, ProviderSafetyHint::Regular);
        assert_eq!(res.annotations.len(), 3);
    }

    #[test]
    fn confirm_keyword_emits_confirmation_step_and_question_prompt() {
        let mut demo = DemoInference::new();
        let cursor = ViewportPoint::new(240, 360).expect("valid cursor");
        let req = sample_request("confirm sending message", Some(cursor));
        let res = demo.plan_turn(&req).expect("demo confirmation plan");

        assert!(matches!(
            res.steps[0].provider_safety,
            ProviderSafetyHint::RequireConfirmation { .. }
        ));
        assert!(
            res.annotations
                .iter()
                .any(|ann| matches!(ann, Annotation::QuestionPrompt { .. }))
        );
    }
}
