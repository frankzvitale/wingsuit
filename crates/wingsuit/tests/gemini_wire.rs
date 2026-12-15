//! Wire-protocol fixture tests for the Gemini Computer Use adapter.

use std::time::Duration;

use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use wingsuit::inference::SecretKey;
use wingsuit::inference::gemini::{
    GeminiClient, GeminiConfig, GeminiToolMode, ThinkingLevel, build_gemini_request_body,
    build_gemini_request_body_with_config, default_thinking_level_for_model,
    extract_gemini_error_message,
};
use wingsuit::inference::gemini_parser::parse_gemini_response;
use wingsuit_core::{
    ActionExecutionStatus, ActionHistoryEntry, Annotation, DesktopAction, Frame, MouseButton,
    ProviderSafetyHint, ScrollDelta, TurnRequest, ViewportPoint, ViewportRect,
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
        "\"thinkingLevel\":\"minimal\"",
    ] {
        assert!(serialized.contains(expected), "missing {expected}");
    }
    assert!(!serialized.contains("fileUri"));
    assert!(!serialized.contains("\"computerUse\""));

    let declarations = body["tools"][0]["functionDeclarations"]
        .as_array()
        .expect("direct function declarations array");
    let names: Vec<&str> = declarations
        .iter()
        .filter_map(|decl| decl["name"].as_str())
        .collect();
    for expected in [
        "click_at",
        "double_click_at",
        "hover_at",
        "drag_and_drop",
        "scroll_at",
        "type_text_at",
        "key_combination",
        "wait",
        "annotate_screen",
    ] {
        assert!(
            names.contains(&expected),
            "missing tool declaration {expected}"
        );
    }
}

#[test]
fn omits_generation_config_when_thinking_level_is_none() {
    let config = GeminiConfig {
        model: "gemini-2.5-computer-use-preview-10-2025".into(),
        thinking_level: None,
        ..GeminiConfig::default()
    };
    let body = build_gemini_request_body_with_config(&sample_turn_request(), &config);
    assert!(body.get("generationConfig").is_none());
}

#[test]
fn computer_use_mode_includes_server_tool_and_configured_thinking_level() {
    let config = GeminiConfig {
        model: "gemini-4-hydrogen".into(),
        tool_mode: GeminiToolMode::ComputerUse,
        thinking_level: default_thinking_level_for_model("gemini-4-hydrogen"),
        ..GeminiConfig::default()
    };
    let serialized =
        build_gemini_request_body_with_config(&sample_turn_request(), &config).to_string();
    assert!(serialized.contains("\"computerUse\""));
    assert!(serialized.contains("\"ENVIRONMENT_DESKTOP\""));
    assert!(serialized.contains("\"thinkingLevel\":\"low\""));
    assert!(serialized.contains("\"annotate_screen\""));
}

#[test]
fn selects_fastest_supported_thinking_level_per_model_family() {
    let cases = [
        ("gemini-3-flash-preview", Some(ThinkingLevel::Minimal)),
        ("gemini-3.6-flash", Some(ThinkingLevel::Minimal)),
        ("gemini-4-hydrogen", Some(ThinkingLevel::Low)),
        ("gemini-3.7-flash", Some(ThinkingLevel::Low)),
        ("gemini-3.8-flash", Some(ThinkingLevel::Low)),
        ("gemini-3.1-pro-preview", Some(ThinkingLevel::Low)),
        ("gemini-2.5-computer-use-preview-10-2025", None),
        ("gemini-2.0-flash", None),
    ];
    for (model, expected) in cases {
        assert_eq!(default_thinking_level_for_model(model), expected, "{model}");
    }
}

#[test]
fn parses_gemini_4_pointer_and_drag_actions() {
    let raw = r#"{
        "candidates": [{
            "content": {
                "parts": [
                    {"functionCall": {"name": "click", "args": {"x": 500, "y": 500, "button": "RIGHT", "intent": "Context click"}}},
                    {"functionCall": {"name": "left_click", "args": {"x": 400, "y": 400, "button": "right", "intent": "Forced left click"}}},
                    {"functionCall": {"name": "middle_click", "args": {"x": 200, "y": 300, "intent": "Middle click"}}},
                    {"functionCall": {"name": "double_click", "args": {"x": 250, "y": 350, "intent": "Open item"}}},
                    {"functionCall": {"name": "move", "args": {"x": 100, "y": 100, "intent": "Hover corner"}}},
                    {"functionCall": {"name": "drag", "args": {"start_x": 100, "start_y": 200, "end_x": 600, "end_y": 700, "intent": "Drag window"}}},
                    {"functionCall": {"name": "left_click_drag", "args": {"from_x": 10, "from_y": 20, "to_x": 30, "to_y": 40, "button": "right", "intent": "Select text"}}}
                ]
            }
        }]
    }"#;
    let parsed = parse_gemini_response(raw).expect("valid gemini 4 pointer response");
    let actions: Vec<DesktopAction> = parsed.steps.into_iter().map(|step| step.action).collect();
    assert_eq!(
        actions,
        vec![
            DesktopAction::Click {
                at: ViewportPoint::new(500, 500).expect("point"),
                button: MouseButton::Right,
            },
            DesktopAction::Click {
                at: ViewportPoint::new(400, 400).expect("point"),
                button: MouseButton::Left,
            },
            DesktopAction::Click {
                at: ViewportPoint::new(200, 300).expect("point"),
                button: MouseButton::Middle,
            },
            DesktopAction::DoubleClick {
                at: ViewportPoint::new(250, 350).expect("point"),
                button: MouseButton::Left,
            },
            DesktopAction::Move {
                to: ViewportPoint::new(100, 100).expect("point"),
            },
            DesktopAction::Drag {
                from: ViewportPoint::new(100, 200).expect("point"),
                to: ViewportPoint::new(600, 700).expect("point"),
                button: MouseButton::Left,
            },
            DesktopAction::Drag {
                from: ViewportPoint::new(10, 20).expect("point"),
                to: ViewportPoint::new(30, 40).expect("point"),
                button: MouseButton::Left,
            },
        ]
    );
}

#[test]
fn parses_gemini_4_scroll_type_and_hotkey_actions() {
    let raw = r#"{
        "candidates": [{
            "content": {
                "parts": [
                    {"functionCall": {"name": "scroll", "args": {"x": 500, "y": 500, "scroll_direction": "UP", "amount": 5, "intent": "Scroll up"}}},
                    {"functionCall": {"name": "scroll", "args": {"x": 500, "y": 500, "delta_x": -2, "delta_y": 4, "intent": "Scroll delta"}}},
                    {"functionCall": {"name": "type_text", "args": {"content": "hello", "enter": true, "intent": "Type greeting"}}},
                    {"functionCall": {"name": "hotkey", "args": {"keys": ["Control", "Shift", "t"], "intent": "Reopen tab"}}},
                    {"functionCall": {"name": "press_key", "args": {"key": "Return", "intent": "Submit"}}}
                ]
            }
        }]
    }"#;
    let parsed = parse_gemini_response(raw).expect("valid gemini 4 keyboard/scroll response");
    let actions: Vec<DesktopAction> = parsed.steps.into_iter().map(|step| step.action).collect();
    assert_eq!(
        actions,
        vec![
            DesktopAction::Scroll {
                at: ViewportPoint::new(500, 500).expect("point"),
                delta: ScrollDelta { dx: 0, dy: -5 },
            },
            DesktopAction::Scroll {
                at: ViewportPoint::new(500, 500).expect("point"),
                delta: ScrollDelta { dx: -2, dy: 4 },
            },
            DesktopAction::TypeText {
                text: "hello".into(),
                press_enter: true,
            },
            DesktopAction::KeyCombination {
                keys: vec!["Control".into(), "Shift".into(), "t".into()],
            },
            DesktopAction::KeyCombination {
                keys: vec!["Return".into()],
            },
        ]
    );
}

#[test]
fn highlight_box_falls_back_to_centered_xy_when_bounds_omitted() {
    let raw = r#"{
        "candidates": [{
            "content": {
                "parts": [
                    {"functionCall": {"name": "annotate_screen", "args": {"kind": "highlight_box", "x": 500, "y": 500, "label": "Center"}}}
                ]
            }
        }]
    }"#;
    let parsed = parse_gemini_response(raw).expect("valid centered highlight box");
    assert_eq!(
        parsed.annotations,
        vec![Annotation::HighlightBox {
            region: ViewportRect::new(440, 460, 560, 540).expect("rect"),
            label: Some("Center".into()),
        }]
    );
}

fn sample_turn_request() -> TurnRequest {
    TurnRequest {
        instruction: "highlight center".into(),
        frame: Frame {
            width: 1280,
            height: 720,
            timestamp_ms: 42,
            encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
            mime_type: "image/jpeg".into(),
            cursor: None,
            damage: vec![],
        },
        history: vec![],
        store_remote: false,
    }
}

#[test]
fn extracts_and_sanitizes_gemini_error_message() {
    let raw = r#"{"error":{"code":404,"message":"models/gemini-4-hydrogen is not found\nfor API version v1beta"}}"#;
    assert_eq!(
        extract_gemini_error_message(raw).as_deref(),
        Some("models/gemini-4-hydrogen is not found for API version v1beta")
    );

    let long_msg = "x".repeat(300);
    let long_json = format!(r#"{{"error":{{"message":"{long_msg}"}}}}"#);
    let truncated = extract_gemini_error_message(&long_json).expect("extracted");
    assert!(truncated.ends_with("..."));
    assert_eq!(truncated.chars().count(), 243);

    assert!(extract_gemini_error_message("not json").is_none());
    assert!(extract_gemini_error_message(r#"{"error":{"message":"   "}}"#).is_none());
}

#[tokio::test]
async fn plan_turn_surfaces_api_error_message_without_leaking_key() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let secret_value = "secret-test-key-never-leak";

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buf = [0_u8; 4096];
        let _ = stream.read(&mut buf).await;
        let body = format!(
            r#"{{"error":{{"code":404,"message":"models/gemini-4-hydrogen is not found (echo {secret_value})"}}}}"#
        );
        let response = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    });

    let client = GeminiClient::new(
        GeminiConfig {
            base_url: format!("http://{addr}/v1beta"),
            ..GeminiConfig::default()
        },
        SecretKey::new(secret_value).expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .expect("build client");

    let err = client
        .plan_turn_async(&sample_turn_request())
        .await
        .expect_err("404 must fail");
    let text = err.to_string();
    assert!(
        text.contains(
            "HTTP 404 from Gemini API: models/gemini-4-hydrogen is not found (echo [REDACTED])"
        ),
        "unexpected error text: {text}"
    );
    assert!(!text.contains(secret_value));
    let _ = server.await;
}

#[tokio::test]
async fn plan_turn_cancels_inflight_request_immediately() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (accepted_tx, accepted_rx) = oneshot::channel();

    let server = tokio::spawn(async move {
        let (_stream, _) = listener.accept().await.expect("accept");
        let _ = accepted_tx.send(());
        tokio::time::sleep(Duration::from_secs(30)).await;
    });

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let client = GeminiClient::new(
        GeminiConfig {
            base_url: format!("http://{addr}/v1beta"),
            timeout: Duration::from_secs(30),
            ..GeminiConfig::default()
        },
        SecretKey::new("test-key").expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .expect("build client")
    .with_cancel(cancel_rx);

    let request = sample_turn_request();
    let cancel_task = tokio::spawn(async move {
        accepted_rx.await.expect("accepted");
        let _ = cancel_tx.send(true);
    });

    let result = tokio::time::timeout(Duration::from_secs(2), client.plan_turn_async(&request))
        .await
        .expect("cancellation must complete promptly instead of waiting 30s");
    let err = result.expect_err("cancelled turn must fail");
    assert!(
        err.to_string().contains("cancelled"),
        "unexpected error: {err}"
    );
    cancel_task.await.expect("cancel task");
    server.abort();
}

#[test]
fn default_gemini_config_uses_expected_timeouts() {
    let config = GeminiConfig::default();
    assert_eq!(config.connect_timeout, Duration::from_secs(10));
    assert_eq!(config.timeout, Duration::from_secs(60));
}

#[tokio::test]
async fn plan_turn_surfaces_timeout_root_cause() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let server = tokio::spawn(async move {
        let (_stream, _) = listener.accept().await.expect("accept");
        tokio::time::sleep(Duration::from_secs(10)).await;
    });

    let client = GeminiClient::new(
        GeminiConfig {
            base_url: format!("http://{addr}/v1beta"),
            timeout: Duration::from_millis(80),
            ..GeminiConfig::default()
        },
        SecretKey::new("test-key").expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .expect("build client");

    let err = client
        .plan_turn_async(&sample_turn_request())
        .await
        .expect_err("stalled server must time out");
    let text = err.to_string();
    assert!(
        text.contains("(timed out)"),
        "timeout classification must be surfaced: {text}"
    );
    assert!(
        text.matches(": ").count() >= 3,
        "underlying error source chain must be appended: {text}"
    );
    server.abort();
}

#[tokio::test]
async fn plan_turn_surfaces_connect_failure_and_strips_url_secrets() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    drop(listener);

    let url_secret = "url-secret-never-leak";
    let client = GeminiClient::new(
        GeminiConfig {
            base_url: format!("http://{addr}/?key={url_secret}#"),
            connect_timeout: Duration::from_secs(2),
            timeout: Duration::from_secs(2),
            ..GeminiConfig::default()
        },
        SecretKey::new("header-secret-never-leak").expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .expect("build client");

    let err = client
        .plan_turn_async(&sample_turn_request())
        .await
        .expect_err("closed loopback port must fail connect");
    let text = err.to_string();
    assert!(
        text.contains("(connect failed)"),
        "connect classification must be surfaced: {text}"
    );
    assert!(
        text.matches(": ").count() >= 3,
        "underlying connect cause chain must be appended: {text}"
    );
    assert!(!text.contains(url_secret));
    assert!(!text.contains("header-secret-never-leak"));
}
