//! Offline wire-protocol and loopback integration tests for OpenAI-compatible,
//! `gemini-decision-2`, and Gemini Live WebSocket adapters (zero external network calls).

use std::time::Duration;

use futures_util::{SinkExt as _, StreamExt as _};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, watch};
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use wingsuit::inference::SecretKey;
use wingsuit::inference::decision::{
    DecisionConfig, GeminiDecisionMonitor, MonitoredInference, build_completion_decision_payload,
    build_safety_decision_payload, parse_safety_assessment,
};
use wingsuit::inference::gemini_live::{GeminiLiveClient, GeminiLiveConfig};
use wingsuit::inference::openai_compat::{
    OpenAiCompatClient, OpenAiCompatConfig, build_openai_chat_request_body,
};
use wingsuit_core::{
    Annotation, DesktopAction, Frame, InferenceBackend, MouseButton, PortError, ProposedStep,
    ProviderSafetyHint, TurnRequest, TurnResponse, ViewportPoint, ViewportRect,
};

fn sample_frame() -> Frame {
    Frame {
        width: 1280,
        height: 720,
        timestamp_ms: 42,
        encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
        mime_type: "image/jpeg".into(),
        cursor: None,
        damage: vec![],
    }
}

fn sample_request() -> TurnRequest {
    TurnRequest {
        instruction: "click the search input".into(),
        frame: sample_frame(),
        history: vec![],
        store_remote: false,
    }
}

#[test]
fn openai_compat_request_sets_store_false_and_lowercase_schema_types() {
    let body = build_openai_chat_request_body(&sample_request(), "qwen3-vl:2b-instruct");
    assert_eq!(body["store"], Value::Bool(false));
    assert_eq!(body["model"], "qwen3-vl:2b-instruct");
    assert_eq!(body["tools"][0]["type"], "function");
    assert_eq!(body["tools"][0]["function"]["parameters"]["type"], "object");
    let serialized = body.to_string();
    assert!(serialized.contains("data:image/jpeg;base64,"));
    assert!(serialized.contains("click_at"));
}

#[tokio::test]
async fn openai_compat_client_executes_tool_calls_without_api_key_for_local_vlm() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buf = [0_u8; 8192];
        let _ = stream.read(&mut buf).await;
        let body = json!({
            "choices": [{
                "message": {
                    "content": "Clicking the search bar.",
                    "tool_calls": [
                        {
                            "id": "call_local_1",
                            "type": "function",
                            "function": {
                                "name": "click_at",
                                "arguments": r#"{"x": 450, "y": 120, "intent": "Focus search bar"}"#
                            }
                        },
                        {
                            "id": "call_local_2",
                            "type": "function",
                            "function": {
                                "name": "annotate_screen",
                                "arguments": r#"{"kind": "highlight_box", "left": 300, "top": 100, "right": 600, "bottom": 140, "label": "Search"}"#
                            }
                        }
                    ]
                }
            }]
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    });

    let client = OpenAiCompatClient::new(
        OpenAiCompatConfig {
            base_url: format!("http://{addr}/v1"),
            model: "qwen3-vl:2b-instruct".into(),
            ..OpenAiCompatConfig::default()
        },
        None,
        tokio::runtime::Handle::current(),
    )
    .expect("build client");

    let turn = client
        .plan_turn_async(&sample_request())
        .await
        .expect("local openai compat turn");
    assert_eq!(turn.message.as_deref(), Some("Clicking the search bar."));
    assert_eq!(turn.steps.len(), 1);
    assert_eq!(
        turn.steps[0].action,
        DesktopAction::Click {
            at: ViewportPoint::new(450, 120).expect("point"),
            button: MouseButton::Left,
        }
    );
    assert_eq!(
        turn.annotations,
        vec![Annotation::HighlightBox {
            region: ViewportRect::new(300, 100, 600, 140).expect("rect"),
            label: Some("Search".into()),
        }]
    );
    let _ = server.await;
}

#[test]
fn decision_payloads_and_safety_threshold_parsing_work() {
    let step = ProposedStep {
        call_id: None,
        tool_name: Some("click_at".into()),
        action: DesktopAction::Click {
            at: ViewportPoint::new(500, 500).expect("point"),
            button: MouseButton::Left,
        },
        intent: "Click Send Payment".into(),
        provider_safety: ProviderSafetyHint::Regular,
    };
    let safety_payload = build_safety_decision_payload("gemini-decision-2", &sample_frame(), &step);
    assert_eq!(safety_payload["model"], "gemini-decision-2");
    assert_eq!(safety_payload["input"][0]["type"], "image");
    assert_eq!(safety_payload["questions"]["is_high_risk"]["type"], "noul");

    let completion_payload = build_completion_decision_payload(
        "gemini-decision-2",
        &sample_frame(),
        "open settings",
        &[],
    );
    assert_eq!(
        completion_payload["questions"]["goal_completed"]["type"],
        "noul"
    );

    let risky_json = r#"{"answers":{"is_high_risk":{"type":"noul","noul":0.92},"is_prompt_injection":{"type":"noul","noul":0.04}}}"#;
    let risky = parse_safety_assessment(risky_json, 0.65).expect("parse risky");
    assert!(risky.require_confirmation);
    assert!(
        risky
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("high-risk"))
    );

    let safe_json = r#"{"answers":{"is_high_risk":{"type":"noul","noul":0.10},"is_prompt_injection":{"type":"noul","noul":0.02}}}"#;
    let safe = parse_safety_assessment(safe_json, 0.65).expect("parse safe");
    assert!(!safe.require_confirmation);
}

struct SingleStepInference(TurnResponse);

impl InferenceBackend for SingleStepInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        Ok(self.0.clone())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn monitored_inference_escalates_high_risk_step_via_decisions_api() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buf = [0_u8; 8192];
        let _ = stream.read(&mut buf).await;
        let body = r#"{"answers":{"is_high_risk":{"type":"noul","noul":0.88},"is_prompt_injection":{"type":"noul","noul":0.05}}}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    });

    let monitor = GeminiDecisionMonitor::new(
        DecisionConfig {
            base_url: format!("http://{addr}/v1beta"),
            ..DecisionConfig::default()
        },
        SecretKey::new("test-key").expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .expect("build decision monitor");

    let base = SingleStepInference(TurnResponse {
        steps: vec![ProposedStep {
            call_id: Some("call_pay".into()),
            tool_name: Some("click_at".into()),
            action: DesktopAction::Click {
                at: ViewportPoint::new(700, 800).expect("point"),
                button: MouseButton::Left,
            },
            intent: "Click Confirm Transfer".into(),
            provider_safety: ProviderSafetyHint::Regular,
        }],
        annotations: vec![],
        message: None,
    });
    let mut monitored = MonitoredInference::new(base, monitor);
    let req = sample_request();

    let result = tokio::task::spawn_blocking(move || monitored.plan_turn(&req))
        .await
        .expect("join")
        .expect("monitored turn");
    assert!(matches!(
        result.steps[0].provider_safety,
        ProviderSafetyHint::RequireConfirmation { .. }
    ));
    let _ = server.await;
}

#[tokio::test]
async fn gemini_live_websocket_streams_multiple_turns_on_warm_socket_and_cancels() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (saw_key_tx, saw_key_rx) = oneshot::channel();

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let mut saw_key_tx = Some(saw_key_tx);
        let mut ws = accept_hdr_async(stream, move |req: &Request, resp: Response| {
            let key = req
                .headers()
                .get("x-goog-api-key")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_owned();
            if let Some(tx) = saw_key_tx.take() {
                let _ = tx.send(key);
            }
            Ok(resp)
        })
        .await
        .expect("ws handshake");

        // 1. Setup handshake
        let setup_msg = ws.next().await.expect("setup").expect("ok");
        assert!(
            setup_msg
                .to_text()
                .expect("text")
                .contains("models/gemini-4-live")
        );
        ws.send(Message::Text(r#"{"setupComplete":{}}"#.into()))
            .await
            .expect("send setupComplete");

        // 2. First turn: mediaChunks + clientContent -> toolCall
        let media_1 = ws.next().await.expect("media1").expect("ok");
        assert!(media_1.to_text().expect("text").contains("realtimeInput"));
        let content_1 = ws.next().await.expect("content1").expect("ok");
        assert!(content_1.to_text().expect("text").contains("clientContent"));
        let reply_1 = json!({
            "toolCall": {
                "functionCalls": [{
                    "id": "live_1",
                    "name": "click_at",
                    "args": {"x": 500, "y": 500, "intent": "Click center"}
                }]
            }
        });
        ws.send(Message::Text(reply_1.to_string().into()))
            .await
            .expect("send reply1");

        // 3. Second turn reuses the SAME warm socket (no second setup frame!).
        let media_2 = ws.next().await.expect("media2").expect("ok");
        assert!(media_2.to_text().expect("text").contains("realtimeInput"));
        let content_2 = ws.next().await.expect("content2").expect("ok");
        assert!(content_2.to_text().expect("text").contains("clientContent"));
        let reply_2 = json!({
            "serverContent": {
                "modelTurn": {"parts": [{"text": "All done."}]},
                "turnComplete": true
            }
        });
        ws.send(Message::Text(reply_2.to_string().into()))
            .await
            .expect("send reply2");
    });

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let client = GeminiLiveClient::new(
        GeminiLiveConfig {
            ws_url: format!("ws://{addr}/ws"),
            model: "gemini-4-live".into(),
            timeout: Duration::from_secs(5),
        },
        SecretKey::new("live-secret-key").expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .with_cancel(cancel_rx);

    let turn_1 = client
        .plan_turn_async(&sample_request())
        .await
        .expect("live turn 1");
    assert_eq!(saw_key_rx.await.expect("key"), "live-secret-key");
    assert_eq!(turn_1.steps.len(), 1);

    let turn_2 = client
        .plan_turn_async(&sample_request())
        .await
        .expect("live turn 2 on warm socket");
    assert_eq!(turn_2.message.as_deref(), Some("All done."));
    assert_eq!(turn_2.steps.len(), 0);

    // Pre-cancelled turn aborts immediately without touching network.
    let _ = cancel_tx.send(true);
    let cancelled = client
        .plan_turn_async(&sample_request())
        .await
        .expect_err("cancelled");
    assert!(cancelled.to_string().contains("cancelled"));
    let _ = server.await;
}
