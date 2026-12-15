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

/// Default Gemini model supporting desktop Computer Use.
pub const DEFAULT_GEMINI_MODEL: &str = "gemini-4-hydrogen";

const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_API_ERROR_CHARS: usize = 240;

static RUSTLS_INIT: Once = Once::new();

fn ensure_rustls_provider() {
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
    /// Model identifier (e.g., `gemini-4-hydrogen`).
    pub model: String,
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
        let payload = build_gemini_request_body(request);
        let started = Instant::now();
        debug!(
            model = %self.config.model,
            frame_bytes = request.frame.encoded_bytes.len(),
            width = request.frame.width,
            height = request.frame.height,
            history_len = request.history.len(),
            timeout_secs = self.config.timeout.as_secs(),
            "sending Gemini generateContent turn"
        );

        let (status, body) = race_cancel(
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

async fn race_cancel<T, F>(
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
            "gemini",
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

fn format_reqwest_error(action: &str, err: reqwest::Error) -> String {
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
    match extract_gemini_error_message(body) {
        Some(detail) => {
            let redacted = redact_secret(&detail, api_key);
            PortError::new("gemini", format!("HTTP {code} from Gemini API: {redacted}"))
        }
        None => PortError::new("gemini", format!("HTTP {code} from Gemini API")),
    }
}

fn redact_secret(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        return text.to_owned();
    }
    text.replace(secret, "[REDACTED]")
}

/// Extracts a sanitized, bounded `error.message` summary from a Gemini JSON error response.
pub fn extract_gemini_error_message(body: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(body).ok()?;
    let raw = parsed.pointer("/error/message")?.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let single_line: String = raw
        .chars()
        .map(sanitize_error_char)
        .take(MAX_API_ERROR_CHARS)
        .collect();
    if raw.chars().count() > MAX_API_ERROR_CHARS {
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

/// Builds the stateless JSON payload for Gemini `generateContent` with Computer Use and `annotate_screen`.
pub fn build_gemini_request_body(request: &TurnRequest) -> Value {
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

    json!({
        "systemInstruction": {
            "parts": [{
                "text": "You control a Wayland Linux desktop using normalized 0..=999 coordinates. \
                         Always include a short `intent` on every action. \
                         Use `annotate_screen` to highlight regions or ask the user clarifying questions."
            }]
        },
        "contents": [{
            "role": "user",
            "parts": parts
        }],
        "tools": [
            {
                "computerUse": {
                    "environment": "ENVIRONMENT_DESKTOP"
                }
            },
            {
                "functionDeclarations": [annotate_screen_declaration()]
            }
        ]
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

fn format_user_instruction(instruction: &str, history: &[ActionHistoryEntry]) -> String {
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
        "description": "Draw a non-intrusive visual annotation or clarifying question on the user's overlay (0..=999 coordinates).",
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
