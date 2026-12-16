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
    Annotation, DesktopAction, Frame, InferenceBackend, MouseButton, OutputId, PortError,
    ProposedStep, ProviderSafetyHint, TurnRequest, TurnResponse, ViewportPoint, ViewportRect,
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

#[tokio::test]
async fn openai_compat_handles_null_tool_calls_rejects_store_remote_and_redacts_errors() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let secret = "test-openai-dummy-token-00000";

    let server = tokio::spawn(async move {
        // Request 1: 200 OK with `"tool_calls": null`
        let (mut stream, _) = listener.accept().await.expect("accept 1");
        let mut buf = [0_u8; 8192];
        let _ = stream.read(&mut buf).await;
        let body = json!({
            "choices": [{
                "message": {
                    "content": "No tool calls needed.",
                    "tool_calls": null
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

        // Request 2: 500 with secret straddling the 240-char truncation boundary
        let (mut stream, _) = listener.accept().await.expect("accept 2");
        let _ = stream.read(&mut buf).await;
        let padding = "x".repeat(230);
        let err_body = json!({
            "error": {
                "message": format!("{padding}{secret}")
            }
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_body}",
            err_body.len()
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
        Some(SecretKey::new(secret).expect("secret")),
        tokio::runtime::Handle::current(),
    )
    .expect("build client");

    let mut stateful_req = sample_request();
    stateful_req.store_remote = true;
    let err = client
        .plan_turn_async(&stateful_req)
        .await
        .expect_err("must reject store_remote=true");
    assert!(err.to_string().contains("store_remote = true"));

    let turn = client
        .plan_turn_async(&sample_request())
        .await
        .expect("null tool_calls turn");
    assert_eq!(turn.message.as_deref(), Some("No tool calls needed."));
    assert_eq!(turn.steps.len(), 0);

    let http_err = client
        .plan_turn_async(&sample_request())
        .await
        .expect_err("500 error");
    let rendered = http_err.to_string();
    assert!(!rendered.contains("test-openai-dummy"));
    assert!(!rendered.contains("00000"));
    assert!(rendered.contains("REDACTED") || rendered.contains("..."));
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
async fn decision_monitor_checks_goal_completion_and_redacts_boundary_secrets() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let secret = "test-decision-dummy-token-00000";

    let server = tokio::spawn(async move {
        // Request 1: goal completed
        let (mut stream, _) = listener.accept().await.expect("accept 1");
        let mut buf = [0_u8; 8192];
        let _ = stream.read(&mut buf).await;
        let body = r#"{"answers":{"goal_completed":{"type":"noul","noul":0.95}}}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;

        // Request 2: 500 error containing secret across the 240-char truncation point
        let (mut stream, _) = listener.accept().await.expect("accept 2");
        let _ = stream.read(&mut buf).await;
        let padding = "y".repeat(230);
        let err_body = json!({
            "error": {
                "message": format!("{padding}{secret}")
            }
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_body}",
            err_body.len()
        );
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    });

    let monitor = GeminiDecisionMonitor::new(
        DecisionConfig {
            base_url: format!("http://{addr}/v1beta"),
            ..DecisionConfig::default()
        },
        SecretKey::new(secret).expect("valid key"),
        tokio::runtime::Handle::current(),
    )
    .expect("build decision monitor");

    let completed = monitor
        .check_goal_completed_async(&sample_frame(), "open settings", &[])
        .await
        .expect("completion check");
    assert!(completed);

    let err = monitor
        .check_goal_completed_async(&sample_frame(), "open settings", &[])
        .await
        .expect_err("500 error");
    let rendered = err.to_string();
    assert!(!rendered.contains("test-decision-dummy"));
    assert!(!rendered.contains("00000"));
    let _ = server.await;
}

#[tokio::test]
async fn decision_monitor_selects_target_monitor_from_labeled_thumbnails() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (req_tx, req_rx) = oneshot::channel::<String>();

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buf = [0_u8; 16384];
        let n = stream.read(&mut buf).await.unwrap_or(0);
        let _ = req_tx.send(String::from_utf8_lossy(&buf[..n]).into_owned());
        let body = r#"{"answers":{"target_monitor":{"type":"choice","choice":"HDMI-A-1"}}}"#;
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

    assert!(monitor.select_monitor_async(&[], "click").await.is_err());

    let single = vec![(OutputId::new("DP-1").expect("id"), sample_frame())];
    assert_eq!(
        monitor
            .select_monitor_async(&single, "click")
            .await
            .expect("single")
            .output
            .as_str(),
        "DP-1"
    );

    let candidates = vec![
        (OutputId::new("DP-1").expect("id"), sample_frame()),
        (OutputId::new("HDMI-A-1").expect("id"), sample_frame()),
    ];
    let target = monitor
        .select_monitor_async(&candidates, "reply to the Slack thread")
        .await
        .expect("select monitor");
    assert_eq!(target.output.as_str(), "HDMI-A-1");

    let raw_req = req_rx.await.expect("captured request");
    assert!(raw_req.contains("\"type\":\"choice\"") || raw_req.contains("\"type\": \"choice\""));
    assert!(raw_req.contains("HDMI-A-1") && raw_req.contains("DP-1"));
    assert!(
        wingsuit::inference::decision::parse_monitor_selection(
            r#"{"answers":{"target_monitor":{"type":"choice","choice":"VGA-9"}}}"#,
            &candidates,
        )
        .is_err()
    );
    let _ = server.await;
}

type MockWs = tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>;

async fn recv_text(ws: &mut MockWs) -> Result<String, String> {
    let msg = ws
        .next()
        .await
        .ok_or_else(|| "unexpected ws EOF".to_owned())?
        .map_err(|err| err.to_string())?;
    msg.to_text().map(str::to_owned).map_err(|e| e.to_string())
}

async fn expect_contains(ws: &mut MockWs, needle: &str) -> Result<String, String> {
    let text = recv_text(ws).await?;
    if !text.contains(needle) {
        return Err(format!("expected `{needle}` in `{text}`"));
    }
    Ok(text)
}

async fn send_json(ws: &mut MockWs, payload: &Value) -> Result<(), String> {
    ws.send(Message::Text(payload.to_string().into()))
        .await
        .map_err(|err| err.to_string())
}

async fn accept_and_setup(
    listener: &TcpListener,
    saw_key_tx: Option<oneshot::Sender<String>>,
) -> Result<MockWs, String> {
    let (stream, _) = listener.accept().await.map_err(|e| e.to_string())?;
    let mut saw_key_tx = saw_key_tx;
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
    .map_err(|e| e.to_string())?;
    let _ = expect_contains(&mut ws, "models/gemini-4-live").await?;
    send_json(&mut ws, &json!({"setupComplete": {}})).await?;
    Ok(ws)
}

async fn serve_turn_one(ws: &mut MockWs) -> Result<(), String> {
    let _ = expect_contains(ws, "realtimeInput").await?;
    let _ = expect_contains(ws, "clientContent").await?;
    send_json(
        ws,
        &json!({
            "toolCall": {
                "functionCalls": [{
                    "id": "live_1",
                    "name": "click_at",
                    "args": {"x": 500, "y": 500, "intent": "Click center"}
                }]
            }
        }),
    )
    .await
}

async fn serve_turn_two(ws: &mut MockWs) -> Result<(), String> {
    let tool_resp = expect_contains(ws, "toolResponse").await?;
    if !tool_resp.contains("live_1") {
        return Err(format!("missing live_1 in `{tool_resp}`"));
    }
    let _ = expect_contains(ws, "realtimeInput").await?;
    let _ = expect_contains(ws, "clientContent").await?;
    for (chunk, done) in [("All ", false), ("do", false), ("ne.", true)] {
        send_json(
            ws,
            &json!({
                "serverContent": {
                    "modelTurn": {"parts": [{"text": chunk}]},
                    "turnComplete": done
                }
            }),
        )
        .await?;
    }
    Ok(())
}

async fn run_live_session_one(
    listener: &TcpListener,
    saw_key_tx: oneshot::Sender<String>,
    turn3_started_tx: oneshot::Sender<()>,
) -> Result<(), String> {
    let mut ws = accept_and_setup(listener, Some(saw_key_tx)).await?;
    serve_turn_one(&mut ws).await?;
    serve_turn_two(&mut ws).await?;
    let _ = recv_text(&mut ws).await?;
    let _ = recv_text(&mut ws).await?;
    let _ = turn3_started_tx.send(());
    let _ = ws.next().await;
    Ok(())
}

async fn run_live_session_two(listener: &TcpListener) -> Result<(), String> {
    let mut ws = accept_and_setup(listener, None).await?;
    let _ = recv_text(&mut ws).await?;
    let _ = recv_text(&mut ws).await?;
    send_json(
        &mut ws,
        &json!({
            "serverContent": {
                "modelTurn": {"parts": [{"text": "Reconnected cleanly."}]},
                "turnComplete": true
            }
        }),
    )
    .await
}

async fn spawn_mock_live_server(
    listener: TcpListener,
    saw_key_tx: oneshot::Sender<String>,
    turn3_started_tx: oneshot::Sender<()>,
) -> Result<(), String> {
    run_live_session_one(&listener, saw_key_tx, turn3_started_tx).await?;
    run_live_session_two(&listener).await
}

#[tokio::test]
async fn gemini_live_websocket_streams_multiple_turns_on_warm_socket_and_cancels() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (saw_key_tx, saw_key_rx) = oneshot::channel();
    let (turn3_started_tx, turn3_started_rx) = oneshot::channel();
    let server = tokio::spawn(spawn_mock_live_server(
        listener,
        saw_key_tx,
        turn3_started_tx,
    ));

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

    // Mid-flight cancel drops the dirty socket instead of leaving unread frames behind.
    let cancel_trigger = tokio::spawn(async move {
        let _ = turn3_started_rx.await;
        let _ = cancel_tx.send(true);
        cancel_tx
    });
    let cancelled = client
        .plan_turn_async(&sample_request())
        .await
        .expect_err("mid-flight cancelled");
    assert!(cancelled.to_string().contains("cancelled"));
    let cancel_tx = cancel_trigger.await.expect("join cancel task");

    // Resetting cancel lets turn 4 cleanly reconnect with a fresh setup handshake.
    let _ = cancel_tx.send(false);
    let turn_4 = client
        .plan_turn_async(&sample_request())
        .await
        .expect("live turn 4 after reconnect");
    assert_eq!(turn_4.message.as_deref(), Some("Reconnected cleanly."));
    server.await.expect("join").expect("mock live server");
}
