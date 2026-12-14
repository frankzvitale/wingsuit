//! Wire-protocol fixture tests for the Gemini Computer Use adapter.

use wingsuit::inference::gemini::build_gemini_request_body;
use wingsuit::inference::gemini_parser::parse_gemini_response;
use wingsuit_core::{
    ActionExecutionStatus, ActionHistoryEntry, Annotation, DesktopAction, Frame, MouseButton,
    ProviderSafetyHint, TurnRequest, ViewportPoint, ViewportRect,
};

const FIXTURE_CLICK_AND_ANNOTATE: &str = include_str!("fixtures/gemini_click_and_annotate.json");
const FIXTURE_SAFETY_CONFIRM: &str = include_str!("fixtures/gemini_safety_confirmation.json");

#[test]
fn parses_click_type_and_highlight_box_from_recorded_fixture() {
    let response = parse_gemini_response(FIXTURE_CLICK_AND_ANNOTATE).expect("valid fixture");

    assert_eq!(
        response.message.as_deref(),
        Some("Highlighting and clicking the search input.")
    );
    assert_eq!(
        response.annotations,
        vec![Annotation::HighlightBox {
            region: ViewportRect::new(200, 120, 780, 180).expect("valid rect"),
            label: Some("Search bar".into()),
        }]
    );
    assert_eq!(response.steps.len(), 2);
    assert_eq!(response.steps[0].tool_name.as_deref(), Some("type_text_at"));
    assert_eq!(
        response.steps[0].action,
        DesktopAction::Click {
            at: ViewportPoint::new(490, 150).expect("valid point"),
            button: MouseButton::Left,
        }
    );
    assert_eq!(
        response.steps[1].action,
        DesktopAction::TypeText {
            text: "wingsuit wayland".into(),
            press_enter: true,
        }
    );
}

#[test]
fn parses_safety_confirmation_and_question_prompt_from_recorded_fixture() {
    let response = parse_gemini_response(FIXTURE_SAFETY_CONFIRM).expect("valid fixture");

    assert_eq!(
        response.annotations,
        vec![Annotation::QuestionPrompt {
            anchor: Some(ViewportPoint::new(820, 640).expect("valid point")),
            question: "Send this message to the external recipient?".into(),
        }]
    );
    assert_eq!(response.steps.len(), 1);
    assert_eq!(
        response.steps[0].provider_safety,
        ProviderSafetyHint::RequireConfirmation {
            explanation: "Sending an external email cannot be undone.".into(),
        }
    );
}

#[test]
fn request_body_uses_inline_jpeg_and_includes_safety_acknowledgement() {
    let request = TurnRequest {
        instruction: "finish sending".into(),
        frame: Frame {
            width: 1920,
            height: 1080,
            timestamp_ms: 10,
            encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
            mime_type: "image/jpeg".into(),
            cursor: None,
            damage: vec![],
        },
        history: vec![ActionHistoryEntry {
            call_id: Some("call_send_1".into()),
            tool_name: Some("click_at".into()),
            intent: "Click Send button".into(),
            status: ActionExecutionStatus::Executed,
            safety_acknowledged: true,
        }],
        store_remote: false,
    };

    let body = build_gemini_request_body(&request);
    let serialized = body.to_string();
    for expected in [
        "\"inlineData\"",
        "\"image/jpeg\"",
        "\"functionResponse\"",
        "\"id\":\"call_send_1\"",
        "\"name\":\"click_at\"",
        "\"safety_acknowledgement\":true",
        "\"annotate_screen\"",
    ] {
        assert!(serialized.contains(expected), "missing {expected}");
    }
    assert!(!serialized.contains("fileUri"));
}
