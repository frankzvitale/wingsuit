//! Optional `stdio` JSON-RPC 2.0 Model Context Protocol (MCP) server (`wingsuit mcp`).
//!
//! Exposes Wingsuit's Wayland desktop observation, click-through overlay annotations, and
//! safety-gated input actuation to external MCP clients (Claude, Codex CLI, `OpenClaw`) while
//! routing every action strictly through `wingsuit-core`'s [`Session`], [`ArmingMode`], and
//! [`SafetyGate`].

use std::fmt;
use std::io::{BufRead, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};
use wingsuit_core::{
    InferenceBackend, InputActuator, OverlaySurface, PortError, ScreenCapture, Session,
    SessionOutcome, SessionSnapshot, TurnRequest, TurnResponse,
};

use crate::inference::gemini_parser::apply_tool_call;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;

struct ParsedRequest {
    id: Option<Value>,
    method: String,
    params: Value,
}

struct SingleTurnBackend(Option<TurnResponse>);

impl InferenceBackend for SingleTurnBackend {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.0
            .take()
            .ok_or_else(|| PortError::new("mcp", "internal one-shot backend exhausted"))
    }
}

/// Shared out-of-band kill-switch slot written by the UNIX control socket (`wingsuit abort`)
/// and polled by [`McpServer`] so Niri's `Super+Escape` halts `wingsuit mcp --armed`.
pub type AbortSignal = Arc<Mutex<Option<String>>>;

/// Stateful JSON-RPC 2.0 MCP server driving `wingsuit-core`'s [`Session`] over any reader/writer.
pub struct McpServer<C, A, O> {
    session: Session,
    capture: C,
    actuator: A,
    overlay: O,
    started_at: Instant,
    abort_signal: AbortSignal,
}

impl<C, A, O> fmt::Debug for McpServer<C, A, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpServer")
            .field("snapshot", &self.session.snapshot())
            .finish_non_exhaustive()
    }
}

impl<C, A, O> McpServer<C, A, O>
where
    C: ScreenCapture,
    A: InputActuator,
    O: OverlaySurface,
{
    /// Creates a new MCP server wrapping `session` and the desktop ports.
    ///
    /// Local text-command shortcuts are explicitly disabled so an MCP client's `intent`
    /// string can never hijack a structured `propose_action` or bypass `SafetyGate`.
    pub fn new(session: Session, capture: C, actuator: A, overlay: O) -> Self {
        Self {
            session: session.with_local_commands(false),
            capture,
            actuator,
            overlay,
            started_at: Instant::now(),
            abort_signal: Arc::new(Mutex::new(None)),
        }
    }

    /// Attaches a shared out-of-band abort signal (e.g., from the UNIX control socket).
    #[must_use]
    pub fn with_abort_signal(mut self, abort_signal: AbortSignal) -> Self {
        self.abort_signal = abort_signal;
        self
    }

    /// Serves newline-delimited JSON-RPC 2.0 messages until `reader` reaches EOF.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] on fatal reader/writer I/O failure.
    pub fn serve_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> Result<(), PortError> {
        let mut line = String::new();
        loop {
            line.clear();
            let bytes = reader
                .read_line(&mut line)
                .map_err(|err| PortError::new("mcp", format!("stdin read failed: {err}")))?;
            if bytes == 0 {
                let _ = self.overlay.clear();
                return Ok(());
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(reply) = self.handle_line(trimmed) {
                writeln!(writer, "{reply}")
                    .and_then(|()| writer.flush())
                    .map_err(|err| PortError::new("mcp", format!("stdout write failed: {err}")))?;
            }
        }
    }

    /// Processes one JSON-RPC 2.0 line, returning `None` for notifications that expect no reply.
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let req = match parse_jsonrpc_frame(line) {
            Ok(parsed) => parsed,
            Err(error_reply) => return Some(error_reply),
        };
        let id = req.id?;
        Some(self.dispatch_request(&id, &req.method, &req.params))
    }

    fn dispatch_request(&mut self, id: &Value, method: &str, params: &Value) -> Value {
        match method {
            "initialize" => jsonrpc_ok(
                id,
                &json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "wingsuit",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            ),
            "ping" => jsonrpc_ok(id, &json!({})),
            "tools/list" => jsonrpc_ok(id, &json!({ "tools": mcp_tool_definitions() })),
            "tools/call" => self.handle_tool_call(id, params),
            _ => jsonrpc_error(
                id,
                JSONRPC_METHOD_NOT_FOUND,
                &format!("unknown MCP method `{method}`"),
            ),
        }
    }

    fn handle_tool_call(&mut self, id: &Value, params: &Value) -> Value {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, "tools/call missing `name`");
        };
        let args = match extract_tool_arguments(params) {
            Ok(map) => map,
            Err(msg) => return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, msg),
        };

        let result = match name {
            "observe_screen" => self.tool_observe_screen(),
            "propose_action" => self.tool_propose_action(&args),
            "annotate_screen" => self.tool_annotate_screen(&args),
            "session_status" => self.tool_session_status(),
            "confirm" => self.tool_confirm(true),
            "deny" => self.tool_confirm(false),
            "abort" => self.tool_abort(&args),
            "resume" => self.tool_resume(),
            _ => {
                return jsonrpc_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    &format!("unknown tool `{name}`"),
                );
            }
        };

        match result {
            Ok(payload) => jsonrpc_ok(id, &payload),
            Err(err) => jsonrpc_ok(id, &tool_error(&err.to_string())),
        }
    }

    fn take_pending_abort(&self) -> Option<String> {
        self.abort_signal
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
    }

    fn sync_pending_abort(&mut self) -> Result<Option<String>, PortError> {
        let Some(reason) = self.take_pending_abort() else {
            return Ok(None);
        };
        self.session
            .trigger_takeover(reason.clone(), &mut self.overlay)?;
        Ok(Some(reason))
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn tool_session_status(&mut self) -> Result<Value, PortError> {
        let _ = self.sync_pending_abort()?;
        Ok(tool_text_json(&snapshot_json(&self.session.snapshot())))
    }

    fn tool_observe_screen(&mut self) -> Result<Value, PortError> {
        let _ = self.sync_pending_abort()?;
        let frame = self.capture.next_frame()?;
        let encoded = STANDARD.encode(&frame.encoded_bytes);
        let meta = json!({
            "width": frame.width,
            "height": frame.height,
            "timestamp_ms": frame.timestamp_ms,
            "cursor": frame.cursor.map(|c| json!({"x": c.x(), "y": c.y()})),
            "session": snapshot_json(&self.session.snapshot()),
        });
        Ok(json!({
            "content": [
                {
                    "type": "image",
                    "data": encoded,
                    "mimeType": frame.mime_type,
                },
                {
                    "type": "text",
                    "text": meta.to_string(),
                }
            ],
            "isError": false,
        }))
    }

    fn tool_propose_action(&mut self, args: &Map<String, Value>) -> Result<Value, PortError> {
        let action_name = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| PortError::new("mcp", "propose_action requires `action` string"))?;
        let args_val = Value::Object(args.clone());
        let mut parsed = TurnResponse::default();
        apply_tool_call(None, action_name, &args_val, &mut parsed)?;
        if parsed.steps.is_empty() {
            return Err(PortError::new(
                "mcp",
                format!("invalid or unsupported desktop action `{action_name}`"),
            ));
        }

        let intent = parsed
            .steps
            .first()
            .map_or_else(|| action_name.to_owned(), |s| s.intent.clone());
        let mut backend = SingleTurnBackend(Some(parsed));
        let abort_signal = Arc::clone(&self.abort_signal);
        let started_at = self.started_at;
        let outcome = self.session.run_instruction_with_hooks(
            intent,
            &mut self.capture,
            &mut backend,
            &mut self.actuator,
            &mut self.overlay,
            || abort_signal.lock().ok().and_then(|mut g| g.take()),
            |_| u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
        )?;
        Ok(tool_text_json(&json!({
            "outcome": outcome_json(&outcome),
            "session": snapshot_json(&self.session.snapshot()),
        })))
    }

    fn tool_annotate_screen(&mut self, args: &Map<String, Value>) -> Result<Value, PortError> {
        if args.get("clear").and_then(Value::as_bool).unwrap_or(false) {
            self.overlay.clear()?;
            return Ok(tool_text_json(&json!({ "cleared": true })));
        }
        let args_val = Value::Object(args.clone());
        let mut parsed = TurnResponse::default();
        apply_tool_call(None, "annotate_screen", &args_val, &mut parsed)?;
        if parsed.annotations.is_empty() {
            return Err(PortError::new(
                "mcp",
                "annotate_screen requires a valid `kind` (`highlight_box`, `pointer_callout`, `text_banner`, or `question_prompt`)",
            ));
        }
        self.overlay.render(&parsed.annotations)?;
        Ok(tool_text_json(
            &json!({ "rendered": parsed.annotations.len() }),
        ))
    }

    fn tool_confirm(&mut self, approved: bool) -> Result<Value, PortError> {
        if let Some(reason) = self.sync_pending_abort()? {
            return Ok(tool_text_json(&json!({
                "outcome": outcome_json(&SessionOutcome::PausedByTakeover { reason }),
                "session": snapshot_json(&self.session.snapshot()),
            })));
        }
        let now = self.now_ms();
        let outcome = self.session.confirm_pending_at(
            approved,
            now,
            &mut self.actuator,
            &mut self.overlay,
        )?;
        Ok(tool_text_json(&json!({
            "outcome": outcome_json(&outcome),
            "session": snapshot_json(&self.session.snapshot()),
        })))
    }

    fn tool_abort(&mut self, args: &Map<String, Value>) -> Result<Value, PortError> {
        let _ = self.take_pending_abort();
        let reason = args
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("mcp abort")
            .to_owned();
        self.session.trigger_takeover(reason, &mut self.overlay)?;
        Ok(tool_text_json(&snapshot_json(&self.session.snapshot())))
    }

    fn tool_resume(&mut self) -> Result<Value, PortError> {
        let _ = self.take_pending_abort();
        self.session.resume(&mut self.overlay)?;
        Ok(tool_text_json(&snapshot_json(&self.session.snapshot())))
    }
}

fn parse_jsonrpc_frame(line: &str) -> Result<ParsedRequest, Value> {
    let raw: Value = serde_json::from_str(line).map_err(|err| {
        jsonrpc_error(
            &Value::Null,
            JSONRPC_PARSE_ERROR,
            &format!("invalid JSON: {err}"),
        )
    })?;
    let Some(obj) = raw.as_object() else {
        return Err(jsonrpc_error(
            &Value::Null,
            JSONRPC_INVALID_REQUEST,
            "JSON-RPC request must be an object",
        ));
    };
    let id = match obj.get("id") {
        Some(Value::Null) => {
            return Err(jsonrpc_error(
                &Value::Null,
                JSONRPC_INVALID_REQUEST,
                "JSON-RPC `id` must not be null",
            ));
        }
        Some(val) => Some(val.clone()),
        None => None,
    };
    let reply_id = id.as_ref().unwrap_or(&Value::Null);
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(jsonrpc_error(
            reply_id,
            JSONRPC_INVALID_REQUEST,
            "jsonrpc field must be \"2.0\"",
        ));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Err(jsonrpc_error(
            reply_id,
            JSONRPC_INVALID_REQUEST,
            "JSON-RPC request missing string `method`",
        ));
    };
    Ok(ParsedRequest {
        id,
        method: method.to_owned(),
        params: obj.get("params").cloned().unwrap_or(Value::Null),
    })
}

fn extract_tool_arguments(params: &Value) -> Result<Map<String, Value>, &'static str> {
    match params.get("arguments") {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        Some(_) => Err("tools/call `arguments` must be an object"),
    }
}

fn jsonrpc_ok(id: &Value, result: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: &Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn tool_text_json(value: &Value) -> Value {
    json!({
        "content": [{ "type": "text", "text": value.to_string() }],
        "isError": false,
    })
}

fn tool_error(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true,
    })
}

fn snapshot_json(snap: &SessionSnapshot) -> Value {
    json!({
        "phase": snap.phase.as_str(),
        "arming_mode": format!("{:?}", snap.arming_mode),
        "history_len": snap.history_len,
        "pending_confirmation": snap.pending_confirmation,
        "pause_reason": snap.pause_reason,
    })
}

fn outcome_json(outcome: &SessionOutcome) -> Value {
    match outcome {
        SessionOutcome::Executed { count } => json!({ "kind": "executed", "count": count }),
        SessionOutcome::Previewed { count } => json!({ "kind": "previewed", "count": count }),
        SessionOutcome::Guided { count } => json!({ "kind": "guided", "count": count }),
        SessionOutcome::AwaitingConfirmation { reason } => {
            json!({ "kind": "awaiting_confirmation", "reason": reason })
        }
        SessionOutcome::Blocked { reason } => json!({ "kind": "blocked", "reason": reason }),
        SessionOutcome::PausedByTakeover { reason } => {
            json!({ "kind": "paused_by_takeover", "reason": reason })
        }
    }
}

/// Returns the JSON Schema tool catalog advertised by MCP `tools/list`.
pub fn mcp_tool_definitions() -> Value {
    json!([
        {
            "name": "observe_screen",
            "description": "Capture one RAM-only JPEG frame of the active Wayland monitor (never persisted to disk).",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "propose_action",
            "description": "Propose one desktop action on a 0..=999 normalized grid, strictly gated by Wingsuit ArmingMode (default DryRun), SafetyGate, and Takeover.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "click_at",
                            "double_click_at",
                            "move_mouse",
                            "drag_and_drop",
                            "scroll_at",
                            "type_text_at",
                            "key_combination",
                            "wait_5_seconds"
                        ]
                    },
                    "x": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "y": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "destination_x": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "destination_y": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "button": { "type": "string", "enum": ["left", "middle", "right"] },
                    "text": { "type": "string" },
                    "keys": { "type": "string" },
                    "direction": { "type": "string", "enum": ["up", "down", "left", "right"] },
                    "magnitude": { "type": "integer" },
                    "press_enter": { "type": "boolean" },
                    "intent": { "type": "string" },
                    "safety_decision": { "type": "object" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "annotate_screen",
            "description": "Render or clear click-through visual annotations on the Wayland overlay.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clear": { "type": "boolean" },
                    "kind": { "type": "string", "enum": ["highlight_box", "pointer_callout", "text_banner", "question_prompt"] },
                    "left": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "top": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "right": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "bottom": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "x": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "y": { "type": "integer", "minimum": 0, "maximum": 999 },
                    "label": { "type": "string" },
                    "text": { "type": "string" },
                    "question": { "type": "string" }
                }
            }
        },
        {
            "name": "session_status",
            "description": "Inspect current Wingsuit session phase, arming mode, pending confirmation, and pause state.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "confirm",
            "description": "Approve a pending high-risk SafetyGate confirmation prompt.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "deny",
            "description": "Reject a pending high-risk SafetyGate confirmation prompt.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "abort",
            "description": "Immediately trigger Takeover pause and halt all autonomous actuation.",
            "inputSchema": {
                "type": "object",
                "properties": { "reason": { "type": "string" } }
            }
        },
        {
            "name": "resume",
            "description": "Resume a session paused by Takeover.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }
    ])
}
