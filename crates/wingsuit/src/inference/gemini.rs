//! Stateless Gemini Computer Use adapter implementing [`wingsuit_core::InferenceBackend`].

use std::error::Error as _;
use std::fmt::Write as _;
use std::future::Future;
use std::sync::Once;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use tokio::runtime::Handle;
use tokio::sync::watch;
use tracing::{debug, instrument};
use wingsuit_core::{
    ActionExecutionStatus, ActionHistoryEntry, InferenceBackend, PortError, TurnRequest,
    TurnResponse,
};

use crate::inference::gemini_parser::parse_gemini_response;
use crate::inference::secret::SecretKey;

/// Default Google Generative Language API base URL.
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Default Gemini model balancing sub-second latency and accurate `0..=999` GUI grounding.
pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3-flash-preview";

const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_API_ERROR_CHARS: usize = 240;

/// Reasoning depth sent via `generationConfig.thinkingConfig.thinkingLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingLevel {
    /// Zero/minimal reasoning tokens for lowest desktop control latency (Flash models).
    Minimal,
    /// Low reasoning depth (lowest level supported by `gemini-4-*` and `gemini-3.7/3.8-flash`).
    Low,
    /// Balanced reasoning depth.
    Medium,
    /// Deep reasoning depth (higher latency).
    High,
    /// Maximum reasoning depth (`gemini-4-*`).
    XHigh,
}

impl ThinkingLevel {
    /// Returns the wire string accepted by Gemini's `thinkingLevel` field.
    pub const fn as_api_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

/// Tool schema mode used with Gemini `generateContent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GeminiToolMode {
    /// Declare desktop action tools directly via `functionDeclarations` (~1s with Flash + minimal thinking).
    #[default]
    DirectFunctions,
    /// Use Google's built-in server-side `computerUse` tool alongside `annotate_screen`.
    ComputerUse,
}

/// Selects the fastest supported [`ThinkingLevel`] for a given Gemini model slug.
pub fn default_thinking_level_for_model(model: &str) -> Option<ThinkingLevel> {
    if model.starts_with("gemini-2.") || model.starts_with("gemini-1.") {
        None
    } else if model.starts_with("gemini-4")
        || model.starts_with("gemini-3.7")
        || model.starts_with("gemini-3.8")
        || model.contains("-pro")
    {
        Some(ThinkingLevel::Low)
    } else {
        Some(ThinkingLevel::Minimal)
    }
}

static RUSTLS_INIT: Once = Once::new();

pub(crate) fn ensure_rustls_provider() {
    RUSTLS_INIT.call_once(|| {
        #[expect(
            deprecated,
            reason = "ring provider keeps TLS builds free of CMake/aws-lc-sys overhead"
        )]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// Configuration for [`GeminiClient`].
#[derive(Debug, Clone)]
pub struct GeminiConfig {
    /// API base URL (overridable for local mock/wire tests).
    pub base_url: String,
    /// Model identifier (e.g., `gemini-3-flash-preview` or `gemini-4-hydrogen`).
    pub model: String,
    /// Whether to declare desktop tools directly (fastest) or invoke built-in `computerUse`.
    pub tool_mode: GeminiToolMode,
    /// Optional `thinkingLevel` override (`None` omits `thinkingConfig`).
    pub thinking_level: Option<ThinkingLevel>,
    /// TCP/TLS connect timeout for each request.
    pub connect_timeout: Duration,
    /// Total request timeout for one planning turn.
    pub timeout: Duration,
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_GEMINI_BASE_URL.into(),
            model: DEFAULT_GEMINI_MODEL.into(),
            tool_mode: GeminiToolMode::DirectFunctions,
            thinking_level: default_thinking_level_for_model(DEFAULT_GEMINI_MODEL),
            connect_timeout: Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }
}

/// Stateless Gemini Computer Use HTTP client.
///
/// Sends inline JPEG frames without using the Files API, passes credentials only via the
/// `x-goog-api-key` header, and manages ephemeral turn history locally in RAM.
#[derive(Debug)]
pub struct GeminiClient {
    config: GeminiConfig,
    api_key: SecretKey,
    http: reqwest::Client,
    runtime: Handle,
    cancel: Option<watch::Receiver<bool>>,
}

impl GeminiClient {
    /// Constructs a Gemini client bound to an active Tokio runtime handle.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the HTTP client cannot be initialized.
    pub fn new(
        config: GeminiConfig,
        api_key: SecretKey,
        runtime: Handle,
    ) -> Result<Self, PortError> {
        ensure_rustls_provider();
        let http = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.timeout)
            .build()
            .map_err(|err| {
                PortError::new(
                    "gemini",
                    format_reqwest_error("failed to build HTTP client", err),
                )
            })?;
        Ok(Self {
            config,
            api_key,
            http,
            runtime,
            cancel: None,
        })
    }

    /// Attaches a cancellation watch channel so takeover or daemon shutdown aborts in-flight
    /// requests immediately.
    #[must_use]
    pub fn with_cancel(mut self, cancel: watch::Receiver<bool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Executes one stateless planning turn asynchronously.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] on cancellation, network failure, non-2xx HTTP status, or invalid schema.
    #[instrument(skip_all, fields(model = %self.config.model, history_len = request.history.len()))]
    pub async fn plan_turn_async(&self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        if request.store_remote {
            return Err(PortError::new(
                "gemini",
                "stateless privacy policy forbids store_remote = true",
            ));
        }

        let endpoint = format!(
            "{}/models/{}:generateContent",
            self.config.base_url.trim_end_matches('/'),
            self.config.model
        );
        let payload = build_gemini_request_body_with_config(request, &self.config);
        let started = Instant::now();
        debug!(
            model = %self.config.model,
            tool_mode = ?self.config.tool_mode,
            thinking_level = ?self.config.thinking_level,
            frame_bytes = request.frame.encoded_bytes.len(),
            width = request.frame.width,
            height = request.frame.height,
            history_len = request.history.len(),
            timeout_secs = self.config.timeout.as_secs(),
            "sending Gemini generateContent turn"
        );

        let (status, body) = race_cancel(
            "gemini",
            self.cancel.as_ref(),
            self.send_and_read(&endpoint, &payload),
        )
        .await?;
        debug!(
            status = status.as_u16(),
            elapsed_ms = started.elapsed().as_millis(),
            response_bytes = body.len(),
            "received Gemini generateContent response"
        );

        if !status.is_success() {
            return Err(format_http_status_error(
                status,
                &body,
                self.api_key.expose(),
            ));
        }

        parse_gemini_response(&body)
    }

    async fn send_and_read(
        &self,
        endpoint: &str,
        payload: &Value,
    ) -> Result<(reqwest::StatusCode, String), PortError> {
        let response = self
            .http
            .post(endpoint)
            .header("x-goog-api-key", self.api_key.expose())
            .json(payload)
            .send()
            .await
            .map_err(|err| {
                PortError::new("gemini", format_reqwest_error("HTTP request failed", err))
            })?;

        let status = response.status();
        let body = response.text().await.map_err(|err| {
            PortError::new(
                "gemini",
                format_reqwest_error("failed reading response body", err),
            )
        })?;
        Ok((status, body))
    }
}

pub(crate) async fn race_cancel<T, F>(
    context: &'static str,
    cancel: Option<&watch::Receiver<bool>>,
    future: F,
) -> Result<T, PortError>
where
    F: Future<Output = Result<T, PortError>>,
{
    let Some(rx) = cancel else {
        return future.await;
    };
    let mut rx = rx.clone();
    tokio::select! {
        biased;
        () = wait_until_cancelled(&mut rx) => Err(PortError::new(
            context,
            "request cancelled by takeover or shutdown",
        )),
        result = future => result,
    }
}

async fn wait_until_cancelled(rx: &mut watch::Receiver<bool>) {
    if rx.wait_for(|cancelled| *cancelled).await.is_err() {
        std::future::pending::<()>().await;
    }
}

pub(crate) fn format_reqwest_error(action: &str, err: reqwest::Error) -> String {
    let qualifier = if err.is_timeout() {
        " (timed out)"
    } else if err.is_connect() {
        " (connect failed)"
    } else {
        ""
    };
    let sanitized = err.without_url();
    let mut out = format!("{action}{qualifier}: {sanitized}");
    let mut source = sanitized.source();
    while let Some(cause) = source {
        let _ = write!(out, ": {cause}");
        source = cause.source();
    }
    out
}

fn format_http_status_error(status: reqwest::StatusCode, body: &str, api_key: &str) -> PortError {
    let code = status.as_u16();
    match extract_gemini_error_message_redacted(body, api_key) {
        Some(detail) => PortError::new("gemini", format!("HTTP {code} from Gemini API: {detail}")),
        None => PortError::new("gemini", format!("HTTP {code} from Gemini API")),
    }
}

pub(crate) fn redact_secret(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        return text.to_owned();
    }
    text.replace(secret, "[REDACTED]")
}

/// Extracts a sanitized, bounded `error.message` summary from a Gemini JSON error response.
pub fn extract_gemini_error_message(body: &str) -> Option<String> {
    extract_gemini_error_message_redacted(body, "")
}

pub(crate) fn extract_gemini_error_message_redacted(body: &str, secret: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(body).ok()?;
    let raw = parsed.pointer("/error/message")?.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let redacted = redact_secret(raw, secret);
    let single_line: String = redacted
        .chars()
        .map(sanitize_error_char)
        .take(MAX_API_ERROR_CHARS)
        .collect();
    if redacted.chars().count() > MAX_API_ERROR_CHARS {
        Some(format!("{single_line}..."))
    } else {
        Some(single_line)
    }
}

const fn sanitize_error_char(ch: char) -> char {
    if ch.is_control() { ' ' } else { ch }
}

impl InferenceBackend for GeminiClient {
    /// Executes one turn by driving [`Self::plan_turn_async`] from a dedicated non-Tokio thread.
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.runtime.block_on(self.plan_turn_async(request))
    }
}

/// Builds the stateless JSON payload for Gemini `generateContent` using [`GeminiConfig::default`].
pub fn build_gemini_request_body(request: &TurnRequest) -> Value {
    build_gemini_request_body_with_config(request, &GeminiConfig::default())
}

/// Builds the stateless JSON payload for Gemini `generateContent` honoring `config`'s tool mode
/// and thinking level.
pub fn build_gemini_request_body_with_config(
    request: &TurnRequest,
    config: &GeminiConfig,
) -> Value {
    let encoded_frame = STANDARD.encode(&request.frame.encoded_bytes);
    let mut parts = vec![json!({
        "text": format_user_instruction(&request.instruction, &request.history),
    })];
    for entry in &request.history {
        if let Some(part) = build_function_response_part(entry) {
            parts.push(part);
        }
    }
    parts.push(json!({
        "inlineData": {
            "mimeType": request.frame.mime_type,
            "data": encoded_frame,
        }
    }));

    let tools = build_tools_payload(config.tool_mode);
    let mut body = json!({
        "systemInstruction": {
            "parts": [{
                "text": "You control a Wayland Linux desktop using normalized 0..=999 coordinates \
                         where (0,0) is top-left and (999,999) is bottom-right. \
                         Always include a short `intent` on every action. \
                         For risky or irreversible actions (sending messages, deleting files, purchases, auth), \
                         include `safety_decision: {\"decision\": \"require_confirmation\", \"explanation\": \"...\"}`. \
                         Use `annotate_screen` to highlight regions or ask clarifying questions."
            }]
        },
        "contents": [{
            "role": "user",
            "parts": parts
        }],
        "tools": tools
    });

    if let Some(level) = config.thinking_level
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert(
            "generationConfig".into(),
            json!({
                "thinkingConfig": {
                    "thinkingLevel": level.as_api_str()
                }
            }),
        );
    }

    body
}

fn build_tools_payload(mode: GeminiToolMode) -> Value {
    match mode {
        GeminiToolMode::DirectFunctions => json!([
            {
                "functionDeclarations": direct_function_declarations()
            }
        ]),
        GeminiToolMode::ComputerUse => json!([
            {
                "computerUse": {
                    "environment": "ENVIRONMENT_DESKTOP"
                }
            },
            {
                "functionDeclarations": [annotate_screen_declaration()]
            }
        ]),
    }
}

pub(crate) fn direct_function_declarations() -> Vec<Value> {
    vec![
        click_tool_declaration(
            "click_at",
            "Click the mouse at normalized 0..=999 coordinates.",
        ),
        click_tool_declaration(
            "double_click_at",
            "Double-click the mouse at normalized 0..=999 coordinates.",
        ),
        hover_tool_declaration(),
        drag_tool_declaration(),
        scroll_tool_declaration(),
        type_text_tool_declaration(),
        key_combo_tool_declaration(),
        wait_tool_declaration(),
        annotate_screen_declaration(),
    ]
}

fn safety_decision_schema() -> Value {
    json!({
        "type": "OBJECT",
        "description": "Optional safety classification when an action is risky or irreversible.",
        "properties": {
            "decision": {
                "type": "STRING",
                "enum": ["regular", "require_confirmation", "blocked"]
            },
            "explanation": { "type": "STRING" }
        }
    })
}

fn click_tool_declaration(name: &str, description: &str) -> Value {
    json!({
        "name": name,
        "description": description,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "x": { "type": "INTEGER" },
                "y": { "type": "INTEGER" },
                "button": { "type": "STRING", "enum": ["left", "right", "middle"] },
                "intent": { "type": "STRING" },
                "safety_decision": safety_decision_schema()
            },
            "required": ["x", "y", "intent"]
        }
    })
}

fn hover_tool_declaration() -> Value {
    json!({
        "name": "hover_at",
        "description": "Move the pointer to normalized 0..=999 coordinates without clicking.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "x": { "type": "INTEGER" },
                "y": { "type": "INTEGER" },
                "intent": { "type": "STRING" }
            },
            "required": ["x", "y", "intent"]
        }
    })
}

fn drag_tool_declaration() -> Value {
    json!({
        "name": "drag_and_drop",
        "description": "Drag from (x, y) to (destination_x, destination_y) in 0..=999 coordinates.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "x": { "type": "INTEGER" },
                "y": { "type": "INTEGER" },
                "destination_x": { "type": "INTEGER" },
                "destination_y": { "type": "INTEGER" },
                "button": { "type": "STRING", "enum": ["left", "right", "middle"] },
                "intent": { "type": "STRING" },
                "safety_decision": safety_decision_schema()
            },
            "required": ["x", "y", "destination_x", "destination_y", "intent"]
        }
    })
}

fn scroll_tool_declaration() -> Value {
    json!({
        "name": "scroll_at",
        "description": "Scroll at normalized 0..=999 coordinates.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "x": { "type": "INTEGER" },
                "y": { "type": "INTEGER" },
                "direction": { "type": "STRING", "enum": ["up", "down", "left", "right"] },
                "magnitude": { "type": "INTEGER" },
                "intent": { "type": "STRING" }
            },
            "required": ["direction", "intent"]
        }
    })
}

fn type_text_tool_declaration() -> Value {
    json!({
        "name": "type_text_at",
        "description": "Optionally click (x, y) then type text, optionally pressing Enter.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": { "type": "STRING" },
                "x": { "type": "INTEGER" },
                "y": { "type": "INTEGER" },
                "press_enter": { "type": "BOOLEAN" },
                "intent": { "type": "STRING" },
                "safety_decision": safety_decision_schema()
            },
            "required": ["text", "intent"]
        }
    })
}

fn key_combo_tool_declaration() -> Value {
    json!({
        "name": "key_combination",
        "description": "Press a key chord such as `Control+c`, `Return`, or `Alt+Tab`.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "keys": { "type": "STRING" },
                "intent": { "type": "STRING" },
                "safety_decision": safety_decision_schema()
            },
            "required": ["keys", "intent"]
        }
    })
}

fn wait_tool_declaration() -> Value {
    json!({
        "name": "wait",
        "description": "Pause briefly to allow UI transitions to settle.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "millis": { "type": "INTEGER" },
                "intent": { "type": "STRING" }
            },
            "required": ["millis", "intent"]
        }
    })
}

fn build_function_response_part(entry: &ActionHistoryEntry) -> Option<Value> {
    let name = entry.tool_name.as_deref()?;
    let status = execution_status_str(entry.status);
    let mut response = json!({ "status": status });
    if entry.safety_acknowledged
        && let Some(obj) = response.as_object_mut()
    {
        obj.insert("safety_acknowledgement".into(), Value::Bool(true));
    }

    let mut fn_resp = json!({
        "name": name,
        "response": response,
    });
    if let Some(id) = &entry.call_id
        && let Some(obj) = fn_resp.as_object_mut()
    {
        obj.insert("id".into(), Value::String(id.clone()));
    }
    Some(json!({ "functionResponse": fn_resp }))
}

pub(crate) fn format_user_instruction(instruction: &str, history: &[ActionHistoryEntry]) -> String {
    if history.is_empty() {
        return instruction.to_owned();
    }

    let mut summary = String::from("Recent local actions:\n");
    for entry in history {
        let status = execution_status_str(entry.status);
        let _ = writeln!(summary, "- [{status}] {}", entry.intent);
    }
    summary.push_str("\nCurrent instruction: ");
    summary.push_str(instruction);
    summary
}

const fn execution_status_str(status: ActionExecutionStatus) -> &'static str {
    match status {
        ActionExecutionStatus::Executed => "executed",
        ActionExecutionStatus::Previewed => "previewed_dry_run",
        ActionExecutionStatus::Denied => "denied_by_user",
    }
}

fn annotate_screen_declaration() -> Value {
    json!({
        "name": "annotate_screen",
        "description": "Draw a non-intrusive visual annotation or clarifying question on the user's overlay (0..=999 coordinates). Use left/top/right/bottom for highlight_box, x/y for pointer_callout, text for text_banner, and question for question_prompt.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "kind": {
                    "type": "STRING",
                    "enum": ["highlight_box", "pointer_callout", "text_banner", "question_prompt"]
                },
                "x": { "type": "INTEGER" },
                "y": { "type": "INTEGER" },
                "left": { "type": "INTEGER" },
                "top": { "type": "INTEGER" },
                "right": { "type": "INTEGER" },
                "bottom": { "type": "INTEGER" },
                "label": { "type": "STRING" },
                "text": { "type": "STRING" },
                "question": { "type": "STRING" }
            },
            "required": ["kind"]
        }
    })
}
