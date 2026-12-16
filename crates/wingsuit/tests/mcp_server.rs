//! Offline integration tests for the `wingsuit mcp` stdio JSON-RPC 2.0 server against fake ports.

use std::io::Cursor;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use wingsuit::mcp::McpServer;
use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InputActuator, MouseButton, OverlaySurface,
    PortError, SafetyGate, ScreenCapture, Session, ViewportPoint,
};

struct FakeCapture;

impl ScreenCapture for FakeCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        Ok(Frame {
            width: 1280,
            height: 720,
            timestamp_ms: 100,
            encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
            mime_type: "image/jpeg".into(),
            cursor: Some(ViewportPoint::CENTER),
            damage: vec![],
        })
    }
}

struct FakeActuator(Arc<Mutex<Vec<DesktopAction>>>);

impl InputActuator for FakeActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        if let Ok(mut guard) = self.0.lock() {
            guard.push(action.clone());
        }
        Ok(())
    }
}

struct FakeOverlay {
    rendered: Arc<Mutex<Vec<Vec<Annotation>>>>,
    clears: Arc<Mutex<usize>>,
}

impl OverlaySurface for FakeOverlay {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        if let Ok(mut guard) = self.rendered.lock() {
            guard.push(annotations.to_vec());
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        if let Ok(mut guard) = self.clears.lock() {
            *guard += 1;
        }
        Ok(())
    }
}

struct McpHarness {
    server: McpServer<FakeCapture, FakeActuator, FakeOverlay>,
    actions: Arc<Mutex<Vec<DesktopAction>>>,
    rendered: Arc<Mutex<Vec<Vec<Annotation>>>>,
    clears: Arc<Mutex<usize>>,
}

impl McpHarness {
    fn new(mode: ArmingMode) -> Self {
        let actions = Arc::new(Mutex::new(Vec::new()));
        let rendered = Arc::new(Mutex::new(Vec::new()));
        let clears = Arc::new(Mutex::new(0));
        let session = Session::new(mode, SafetyGate::conservative());
        let server = McpServer::new(
            session,
            FakeCapture,
            FakeActuator(Arc::clone(&actions)),
            FakeOverlay {
                rendered: Arc::clone(&rendered),
                clears: Arc::clone(&clears),
            },
        );
        Self {
            server,
            actions,
            rendered,
            clears,
        }
    }

    fn call_tool(&mut self, id: u64, name: &str, arguments: &Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        })
        .to_string();
        self.server.handle_line(&req).unwrap_or(Value::Null)
    }

    fn action_count(&self) -> usize {
        self.actions.lock().map_or(0, |g| g.len())
    }
}

fn parse_text_payload(reply: &Value) -> Value {
    let text = reply
        .pointer("/result/content/0/text")
        .and_then(Value::as_str)
        .unwrap_or("{}");
    serde_json::from_str(text).unwrap_or(Value::Null)
}

#[test]
fn mcp_stdio_handles_initialize_list_observe_and_dry_run_preview() {
    let mut h = McpHarness::new(ArmingMode::DryRun);
    let input = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).to_string(),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "observe_screen", "arguments": {}}}).to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "propose_action",
                "arguments": {"action": "click_at", "x": 400, "y": 300, "intent": "Click Search"}
            }
        })
        .to_string(),
    ]
    .join("\n");

    let mut out = Vec::new();
    h.server
        .serve_stdio(Cursor::new(input.as_bytes()), &mut out)
        .expect("serve_stdio");

    let replies: Vec<Value> = String::from_utf8(out)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid json"))
        .collect();
    assert_eq!(replies.len(), 4);
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "wingsuit");
    assert_eq!(
        replies[1]["result"]["tools"].as_array().map(Vec::len),
        Some(8)
    );
    assert_eq!(replies[2]["result"]["content"][0]["mimeType"], "image/jpeg");
    assert_eq!(
        parse_text_payload(&replies[3])["outcome"]["kind"],
        "previewed"
    );
    assert_eq!(
        (h.action_count(), h.clears.lock().map_or(0, |g| *g)),
        (0, 1)
    );
}

#[test]
fn mcp_armed_executes_safe_clicks_and_gates_high_risk_confirm_and_deny() {
    let mut h = McpHarness::new(ArmingMode::Armed);

    let safe = h.call_tool(
        10,
        "propose_action",
        &json!({"action": "click_at", "x": 250, "y": 500, "intent": "Focus input"}),
    );
    assert_eq!(safe["result"]["isError"], Value::Bool(false));
    assert_eq!(
        h.actions.lock().expect("actions").as_slice(),
        &[DesktopAction::Click {
            at: ViewportPoint::new(250, 500).expect("pt"),
            button: MouseButton::Left,
        }]
    );

    let risky = h.call_tool(
        11,
        "propose_action",
        &json!({
            "action": "click_at",
            "x": 600,
            "y": 600,
            "intent": "Delete repository permanently",
            "safety_decision": {"decision": "require_confirmation", "explanation": "Irreversible delete"}
        }),
    );
    let confirmed = h.call_tool(12, "confirm", &json!({}));
    assert_eq!(
        (
            parse_text_payload(&risky)["outcome"]["kind"].as_str(),
            parse_text_payload(&confirmed)["outcome"]["kind"].as_str(),
            h.action_count()
        ),
        (Some("awaiting_confirmation"), Some("executed"), 2)
    );

    let risky_2 = h.call_tool(
        13,
        "propose_action",
        &json!({
            "action": "click_at",
            "x": 610,
            "y": 610,
            "intent": "Send payment",
            "safety_decision": {"decision": "require_confirmation", "explanation": "Financial transfer"}
        }),
    );
    let denied = h.call_tool(14, "deny", &json!({}));
    assert_eq!(
        (
            parse_text_payload(&risky_2)["outcome"]["kind"].as_str(),
            parse_text_payload(&denied)["outcome"]["kind"].as_str(),
            h.action_count()
        ),
        (Some("awaiting_confirmation"), Some("blocked"), 2)
    );
}

#[test]
fn mcp_abort_pauses_until_resume_and_annotate_renders_and_clears() {
    let mut h = McpHarness::new(ArmingMode::Armed);

    let _ = h.call_tool(20, "abort", &json!({"reason": "user interrupt"}));
    let paused = h.call_tool(
        21,
        "propose_action",
        &json!({"action": "click_at", "x": 100, "y": 100, "intent": "Should not click"}),
    );
    assert_eq!(
        (
            parse_text_payload(&paused)["outcome"]["kind"].as_str(),
            h.action_count()
        ),
        (Some("paused_by_takeover"), 0)
    );

    let resumed = h.call_tool(22, "resume", &json!({}));
    assert_eq!(parse_text_payload(&resumed)["phase"], "idle");

    let _ = h.call_tool(
        23,
        "annotate_screen",
        &json!({"kind": "highlight_box", "left": 100, "top": 100, "right": 400, "bottom": 300, "label": "Target"}),
    );
    let _ = h.call_tool(24, "annotate_screen", &json!({"clear": true}));
    assert!(h.rendered.lock().map_or(0, |g| g.len()) >= 1);
    assert!(h.clears.lock().map_or(0, |g| *g) >= 1);
}

#[test]
fn mcp_disables_local_command_hijack_and_preserves_takeover_across_confirm_deny() {
    let abort_signal = Arc::new(Mutex::new(None));
    let mut h = McpHarness::new(ArmingMode::Armed);
    h.server = h.server.with_abort_signal(Arc::clone(&abort_signal));

    // LocalCommandParser keyword ("close tab") must NOT hijack structured click_at or bypass SafetyGate.
    let gated = h.call_tool(
        30,
        "propose_action",
        &json!({
            "action": "click_at",
            "x": 500,
            "y": 500,
            "intent": "close tab",
            "safety_decision": {"decision": "require_confirmation", "explanation": "Confirm close"}
        }),
    );
    assert_eq!(
        (
            parse_text_payload(&gated)["outcome"]["kind"].as_str(),
            h.action_count()
        ),
        (Some("awaiting_confirmation"), 0)
    );

    // Out-of-band kill switch (Super+Escape -> wingsuit abort) pauses session immediately,
    // and neither `confirm` nor `deny` may silently unpause Takeover!
    if let Ok(mut guard) = abort_signal.lock() {
        *guard = Some("Super+Escape".into());
    }
    let after_confirm = h.call_tool(31, "confirm", &json!({}));
    let after_deny = h.call_tool(32, "deny", &json!({}));
    let status = h.call_tool(33, "session_status", &json!({}));
    assert_eq!(
        (
            parse_text_payload(&after_confirm)["outcome"]["kind"].as_str(),
            parse_text_payload(&after_deny)["outcome"]["kind"].as_str(),
            parse_text_payload(&status)["phase"].as_str(),
            h.action_count()
        ),
        (
            Some("paused_by_takeover"),
            Some("paused_by_takeover"),
            Some("paused_by_takeover"),
            0
        )
    );
}

#[test]
fn mcp_guide_mode_question_prompt_and_jsonrpc_error_codes() {
    let mut h = McpHarness::new(ArmingMode::Guide);

    let guided = h.call_tool(
        40,
        "propose_action",
        &json!({"action": "click_at", "x": 300, "y": 400, "intent": "Point at Save"}),
    );
    assert_eq!(
        (
            parse_text_payload(&guided)["outcome"]["kind"].as_str(),
            h.action_count()
        ),
        (Some("guided"), 0)
    );

    let prompt = h.call_tool(
        41,
        "annotate_screen",
        &json!({"kind": "question_prompt", "question": "Proceed with deploy?"}),
    );
    assert_eq!(parse_text_payload(&prompt)["rendered"], json!(1));

    let error_cases = [
        ("{not json", -32700),
        (r#"{"jsonrpc":"2.0","id":1}"#, -32600),
        (r#"{"jsonrpc":"1.0","method":"ping"}"#, -32600),
        (r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#, -32600),
        (
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"observe_screen","arguments":"bad"}}"#,
            -32602,
        ),
        (
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"no_such_tool"}}"#,
            -32602,
        ),
    ];
    for (line, expected_code) in error_cases {
        let reply = h.server.handle_line(line).expect("error reply");
        assert_eq!(reply["error"]["code"], json!(expected_code));
    }
}
