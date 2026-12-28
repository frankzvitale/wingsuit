//! Wire-format JSON snapshot tests (`insta`) for Gemini, Gemini Live, OpenAI-compat,
//! Decisions, and MCP JSON-RPC 2.0 payloads.

use serde_json::{Value, json};
use wingsuit::inference::decision::{
    build_completion_decision_payload, build_monitor_selection_payload,
    build_safety_decision_payload,
};
use wingsuit::inference::gemini::{
    GeminiConfig, GeminiToolMode, ThinkingLevel, build_gemini_request_body,
    build_gemini_request_body_with_config,
};
use wingsuit::inference::gemini_live::{
    build_live_client_content_message, build_live_media_chunk_message, build_live_setup_message,
};
use wingsuit::inference::openai_compat::build_openai_chat_request_body;
use wingsuit::mcp::{McpServer, mcp_tool_definitions};
use wingsuit_core::{
    ActionExecutionStatus, ActionHistoryEntry, Annotation, ArmingMode, DesktopAction, Frame,
    InputActuator, MouseButton, OutputId, OverlaySurface, PortError, ProposedStep,
    ProviderSafetyHint, SafetyGate, ScreenCapture, Session, TurnRequest, ViewportPoint,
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

fn sample_history() -> Vec<ActionHistoryEntry> {
    vec![ActionHistoryEntry {
        call_id: Some("call_send_1".into()),
        tool_name: Some("click_at".into()),
        intent: "Click Send button".into(),
        status: ActionExecutionStatus::Executed,
        safety_acknowledged: true,
    }]
}

fn sample_request(instruction: &str, history: Vec<ActionHistoryEntry>) -> TurnRequest {
    TurnRequest {
        instruction: instruction.into(),
        frame: sample_frame(),
        history,
        store_remote: false,
    }
}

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

struct FakeActuator;

impl InputActuator for FakeActuator {
    fn execute(&mut self, _action: &DesktopAction) -> Result<(), PortError> {
        Ok(())
    }
}

struct FakeOverlay;

impl OverlaySurface for FakeOverlay {
    fn render(&mut self, _annotations: &[Annotation]) -> Result<(), PortError> {
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        Ok(())
    }
}

fn new_mcp_server(mode: ArmingMode) -> McpServer<FakeCapture, FakeActuator, FakeOverlay> {
    let session = Session::new(mode, SafetyGate::conservative());
    McpServer::new(session, FakeCapture, FakeActuator, FakeOverlay)
}

fn call_mcp_tool(
    server: &mut McpServer<FakeCapture, FakeActuator, FakeOverlay>,
    id: u64,
    name: &str,
    arguments: &Value,
) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments },
    })
    .to_string();
    server.handle_line(&req).unwrap_or(Value::Null)
}

fn call_mcp_raw(
    server: &mut McpServer<FakeCapture, FakeActuator, FakeOverlay>,
    payload: &Value,
) -> Value {
    server
        .handle_line(&payload.to_string())
        .unwrap_or(Value::Null)
}

#[test]
fn snapshot_gemini_direct_functions_minimal_with_history() {
    let request = sample_request("finish sending", sample_history());
    let body = build_gemini_request_body(&request);
    assert_eq!(
        body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "minimal"
    );
    assert_eq!(
        body["contents"][0]["parts"][1]["functionResponse"]["response"]["safety_acknowledgement"],
        Value::Bool(true)
    );
    assert_eq!(
        body["contents"][0]["parts"][2]["inlineData"]["mimeType"],
        "image/jpeg"
    );
    insta::assert_json_snapshot!("gemini_direct_functions_minimal_with_history", body);
}

#[test]
fn snapshot_gemini_computer_use_low() {
    let config = GeminiConfig {
        model: "gemini-4-hydrogen".into(),
        tool_mode: GeminiToolMode::ComputerUse,
        thinking_level: Some(ThinkingLevel::Low),
        ..GeminiConfig::default()
    };
    let body =
        build_gemini_request_body_with_config(&sample_request("highlight center", vec![]), &config);
    assert_eq!(
        body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "low"
    );
    assert_eq!(
        body["tools"][0]["computerUse"]["environment"],
        "ENVIRONMENT_DESKTOP"
    );
    insta::assert_json_snapshot!("gemini_computer_use_low", body);
}

#[test]
fn snapshot_gemini_thinking_level_none_omits_generation_config() {
    let config = GeminiConfig {
        model: "gemini-2.5-computer-use-preview-10-2025".into(),
        thinking_level: None,
        ..GeminiConfig::default()
    };
    let body =
        build_gemini_request_body_with_config(&sample_request("highlight center", vec![]), &config);
    assert!(body.get("generationConfig").is_none());
    insta::assert_json_snapshot!("gemini_thinking_none", body);
}

#[test]
fn snapshot_gemini_live_frames() {
    let setup = build_live_setup_message("gemini-4-live");
    let media = build_live_media_chunk_message(&sample_request("click center", vec![]));
    let client_content =
        build_live_client_content_message(&sample_request("finish sending", sample_history()));

    insta::assert_json_snapshot!("gemini_live_setup", setup);
    insta::assert_json_snapshot!("gemini_live_media_chunks", media);
    insta::assert_json_snapshot!("gemini_live_client_content", client_content);
}

#[test]
fn snapshot_openai_compat_chat_request() {
    let request = sample_request("click the search input", vec![]);
    let body = build_openai_chat_request_body(&request, "qwen3-vl:2b-instruct");
    assert_eq!(body["store"], Value::Bool(false));
    assert_eq!(body["tool_choice"], "auto");
    assert_eq!(body["tools"][0]["function"]["parameters"]["type"], "object");
    let image_url = body["messages"][1]["content"][1]["image_url"]["url"]
        .as_str()
        .expect("image url");
    assert!(image_url.starts_with("data:image/jpeg;base64,"));
    insta::assert_json_snapshot!("openai_compat_chat_request", body);
}

#[test]
fn snapshot_decision_payloads() {
    let frame = sample_frame();
    let step = ProposedStep {
        call_id: None,
        tool_name: Some("click_at".into()),
        action: DesktopAction::Click {
            at: ViewportPoint::new(500, 500).expect("valid point"),
            button: MouseButton::Left,
        },
        intent: "Click Send Payment".into(),
        provider_safety: ProviderSafetyHint::Regular,
    };
    let safety = build_safety_decision_payload("gemini-decision-2", &frame, &step);
    let completion = build_completion_decision_payload(
        "gemini-decision-2",
        &frame,
        "open settings",
        &sample_history(),
    );
    let candidates = vec![
        (OutputId::new("DP-1").expect("valid output"), sample_frame()),
        (
            OutputId::new("HDMI-A-1").expect("valid output"),
            sample_frame(),
        ),
    ];
    let monitor = build_monitor_selection_payload(
        "gemini-decision-2",
        &candidates,
        "reply to the Slack thread",
    );

    insta::assert_json_snapshot!("decision_safety_noul", safety);
    insta::assert_json_snapshot!("decision_completion_noul", completion);
    insta::assert_json_snapshot!("decision_monitor_selection_choice", monitor);
}

#[test]
fn snapshot_mcp_tool_definitions_catalog() {
    insta::assert_json_snapshot!("mcp_tool_definitions", mcp_tool_definitions());
}

#[test]
fn snapshot_mcp_initialize_and_observe_screen() {
    let mut server = new_mcp_server(ArmingMode::DryRun);
    let init_reply = call_mcp_raw(
        &mut server,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
    );
    let observe_reply = call_mcp_tool(&mut server, 2, "observe_screen", &json!({}));

    insta::assert_json_snapshot!("mcp_initialize", init_reply);
    insta::assert_json_snapshot!("mcp_observe_screen", observe_reply);
}

#[test]
fn snapshot_mcp_propose_action_dry_run_and_armed_confirm_deny() {
    let mut dry_server = new_mcp_server(ArmingMode::DryRun);
    let dry_preview = call_mcp_tool(
        &mut dry_server,
        10,
        "propose_action",
        &json!({"action": "click_at", "x": 400, "y": 300, "intent": "Click Search"}),
    );
    insta::assert_json_snapshot!("mcp_propose_action_dry_run", dry_preview);

    let mut armed_server = new_mcp_server(ArmingMode::Armed);
    let require_confirm = call_mcp_tool(
        &mut armed_server,
        11,
        "propose_action",
        &json!({
            "action": "click_at",
            "x": 600,
            "y": 600,
            "intent": "Delete repository permanently",
            "safety_decision": {
                "decision": "require_confirmation",
                "explanation": "Irreversible delete"
            }
        }),
    );
    let confirmed = call_mcp_tool(&mut armed_server, 12, "confirm", &json!({}));
    let second_confirm = call_mcp_tool(
        &mut armed_server,
        13,
        "propose_action",
        &json!({
            "action": "click_at",
            "x": 610,
            "y": 610,
            "intent": "Send payment",
            "safety_decision": {
                "decision": "require_confirmation",
                "explanation": "Financial transfer"
            }
        }),
    );
    let denied = call_mcp_tool(&mut armed_server, 14, "deny", &json!({}));
    assert_eq!(second_confirm["result"]["isError"], Value::Bool(false));

    insta::assert_json_snapshot!(
        "mcp_propose_action_armed_require_confirmation",
        require_confirm
    );
    insta::assert_json_snapshot!("mcp_confirm", confirmed);
    insta::assert_json_snapshot!("mcp_deny", denied);
}

#[test]
fn snapshot_mcp_annotate_status_abort_resume() {
    let mut server = new_mcp_server(ArmingMode::Armed);
    let annotate = call_mcp_tool(
        &mut server,
        20,
        "annotate_screen",
        &json!({
            "kind": "highlight_box",
            "left": 100,
            "top": 100,
            "right": 400,
            "bottom": 300,
            "label": "Target"
        }),
    );
    let annotate_clear = call_mcp_tool(&mut server, 21, "annotate_screen", &json!({"clear": true}));
    let status = call_mcp_tool(&mut server, 22, "session_status", &json!({}));
    let abort = call_mcp_tool(
        &mut server,
        23,
        "abort",
        &json!({"reason": "user interrupt"}),
    );
    let resume = call_mcp_tool(&mut server, 24, "resume", &json!({}));

    insta::assert_json_snapshot!("mcp_annotate_screen", annotate);
    insta::assert_json_snapshot!("mcp_annotate_screen_clear", annotate_clear);
    insta::assert_json_snapshot!("mcp_session_status", status);
    insta::assert_json_snapshot!("mcp_abort", abort);
    insta::assert_json_snapshot!("mcp_resume", resume);
}

#[test]
fn snapshot_mcp_jsonrpc_errors() {
    let mut server = new_mcp_server(ArmingMode::DryRun);
    let parse_error = server.handle_line("{not json").expect("parse error reply");
    let invalid_request = call_mcp_raw(
        &mut server,
        &json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}),
    );
    let method_not_found = call_mcp_raw(
        &mut server,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "unknown/method"}),
    );
    let invalid_params = call_mcp_raw(
        &mut server,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "no_such_tool"}
        }),
    );

    insta::assert_json_snapshot!(
        "mcp_jsonrpc_errors",
        json!({
            "parse_error": parse_error,
            "invalid_request": invalid_request,
            "method_not_found": method_not_found,
            "invalid_params": invalid_params,
        })
    );
}
