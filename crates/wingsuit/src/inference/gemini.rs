//! Stateless Gemini Computer Use adapter implementing [`wingsuit_core::InferenceBackend`].

use std::fmt::Write as _;
use std::sync::Once;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use tokio::runtime::Handle;
use tracing::instrument;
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

const DEFAULT_TIMEOUT_SECS: u64 = 30;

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
    /// Request timeout for one planning turn.
    pub timeout: Duration,
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_GEMINI_BASE_URL.into(),
            model: DEFAULT_GEMINI_MODEL.into(),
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
            .timeout(config.timeout)
            .build()
            .map_err(|err| {
                PortError::new("gemini", format!("failed to build HTTP client: {err}"))
            })?;
        Ok(Self {
            config,
            api_key,
            http,
            runtime,
        })
    }

    /// Executes one stateless planning turn asynchronously.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] on network failure, non-2xx HTTP status, or invalid schema.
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

        let response = self
            .http
            .post(&endpoint)
            .header("x-goog-api-key", self.api_key.expose())
            .json(&payload)
            .send()
            .await
            .map_err(|err| PortError::new("gemini", format!("HTTP request failed: {err}")))?;

        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|err| PortError::new("gemini", format!("failed reading body: {err}")))?;

        if !status.is_success() {
            return Err(PortError::new(
                "gemini",
                format!("HTTP {} from Gemini API", status.as_u16()),
            ));
        }

        parse_gemini_response(&body)
    }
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
