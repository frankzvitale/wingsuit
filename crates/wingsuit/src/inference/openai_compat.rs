//! Stateless OpenAI-compatible `/v1/chat/completions` inference adapter.
//!
//! Supports 100% offline local vision servers (`Ollama`, `llama.cpp`, `vLLM`, e.g.
//! `qwen3-vl:2b-instruct`) with no API key as well as cloud OpenAI-compatible endpoints
//! (`OpenRouter`, OpenAI) with `store: false` and inline base64 JPEG frames.

use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::runtime::Handle;
use tokio::sync::watch;
use tracing::{debug, instrument};
use wingsuit_core::{InferenceBackend, PortError, TurnRequest, TurnResponse};

use crate::inference::gemini::{
    direct_function_declarations, ensure_rustls_provider, format_reqwest_error,
    format_user_instruction, race_cancel, redact_secret,
};
use crate::inference::gemini_parser::apply_tool_call;
use crate::inference::secret::SecretKey;

/// Default local OpenAI-compatible endpoint (Ollama / llama.cpp).
pub const DEFAULT_OPENAI_COMPAT_BASE_URL: &str = "http://127.0.0.1:11434/v1";

/// Default local vision model for offline desktop grounding.
pub const DEFAULT_LOCAL_VISION_MODEL: &str = "qwen3-vl:2b-instruct";

const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_API_ERROR_CHARS: usize = 240;

/// Configuration for [`OpenAiCompatClient`].
#[derive(Debug, Clone)]
pub struct OpenAiCompatConfig {
    /// Base URL ending in `/v1` (e.g., `http://127.0.0.1:11434/v1`).
    pub base_url: String,
    /// Model identifier understood by the target server.
    pub model: String,
    /// TCP/TLS connect timeout.
    pub connect_timeout: Duration,
    /// Total request timeout per turn.
    pub timeout: Duration,
}

impl Default for OpenAiCompatConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_OPENAI_COMPAT_BASE_URL.into(),
            model: DEFAULT_LOCAL_VISION_MODEL.into(),
            connect_timeout: Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }
}

/// Stateless OpenAI-compatible `/v1/chat/completions` HTTP client.
#[derive(Debug)]
pub struct OpenAiCompatClient {
    config: OpenAiCompatConfig,
    api_key: Option<SecretKey>,
    http: reqwest::Client,
    runtime: Handle,
    cancel: Option<watch::Receiver<bool>>,
}

impl OpenAiCompatClient {
    /// Constructs a new client bound to `runtime`. Pass `api_key = None` for local servers.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the HTTP client fails to initialize.
    pub fn new(
        config: OpenAiCompatConfig,
        api_key: Option<SecretKey>,
        runtime: Handle,
    ) -> Result<Self, PortError> {
        ensure_rustls_provider();
        let http = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.timeout)
            .build()
            .map_err(|err| {
                PortError::new(
                    "openai_compat",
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

    /// Attaches a cancellation watch channel so takeover or shutdown aborts in-flight calls.
    #[must_use]
    pub fn with_cancel(mut self, cancel: watch::Receiver<bool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Executes one stateless planning turn asynchronously.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] on cancellation, policy violation, transport error, or invalid JSON.
    #[instrument(skip_all, fields(model = %self.config.model, history_len = request.history.len()))]
    pub async fn plan_turn_async(&self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        if request.store_remote {
            return Err(PortError::new(
                "openai_compat",
                "stateless privacy policy forbids store_remote = true",
            ));
        }

        let endpoint = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let payload = build_openai_chat_request_body(request, &self.config.model);
        let started = Instant::now();
        debug!(
            model = %self.config.model,
            frame_bytes = request.frame.encoded_bytes.len(),
            width = request.frame.width,
            height = request.frame.height,
            history_len = request.history.len(),
            "sending OpenAI-compatible chat/completions turn"
        );

        let (status, body) = race_cancel(
            "openai_compat",
            self.cancel.as_ref(),
            self.send_and_read(&endpoint, &payload),
        )
        .await?;
        debug!(
            status = status.as_u16(),
            elapsed_ms = started.elapsed().as_millis(),
            response_bytes = body.len(),
            "received OpenAI-compatible response"
        );

        if !status.is_success() {
            let secret = self.api_key.as_ref().map_or("", SecretKey::expose);
            return Err(format_status_error(status, &body, secret));
        }

        parse_openai_chat_response(&body)
    }

    async fn send_and_read(
        &self,
        endpoint: &str,
        payload: &Value,
    ) -> Result<(reqwest::StatusCode, String), PortError> {
        let mut builder = self.http.post(endpoint).json(payload);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key.expose());
        }
        let response = builder.send().await.map_err(|err| {
            PortError::new(
                "openai_compat",
                format_reqwest_error("HTTP request failed", err),
            )
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|err| {
            PortError::new(
                "openai_compat",
                format_reqwest_error("failed reading response body", err),
            )
        })?;
        Ok((status, body))
    }
}

impl InferenceBackend for OpenAiCompatClient {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.runtime.block_on(self.plan_turn_async(request))
    }
}

/// Builds a stateless OpenAI `/v1/chat/completions` request payload (`store: false`, inline JPEG).
pub fn build_openai_chat_request_body(request: &TurnRequest, model: &str) -> Value {
    let encoded_frame = STANDARD.encode(&request.frame.encoded_bytes);
    let data_url = format!("data:{};base64,{encoded_frame}", request.frame.mime_type);
    let tools: Vec<Value> = direct_function_declarations()
        .into_iter()
        .map(to_openai_tool_schema)
        .collect();

    json!({
        "model": model,
        "store": false,
        "messages": [
            {
                "role": "system",
                "content": "You control a Wayland Linux desktop using normalized 0..=999 coordinates \
                            where (0,0) is top-left and (999,999) is bottom-right. \
                            Always include a short `intent` on every tool call. \
                            For risky or irreversible actions (sending messages, deleting files, purchases, auth), \
                            include `safety_decision: {\"decision\": \"require_confirmation\", \"explanation\": \"...\"}`. \
                            Use `annotate_screen` to highlight regions or ask clarifying questions."
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": format_user_instruction(&request.instruction, &request.history)
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url
                        }
                    }
                ]
            }
        ],
        "tools": tools,
        "tool_choice": "auto"
    })
}

fn to_openai_tool_schema(decl: Value) -> Value {
    let normalized = lowercase_json_schema_types(decl);
    json!({
        "type": "function",
        "function": normalized,
    })
}

fn lowercase_json_schema_types(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if k == "type"
                    && let Value::String(s) = v
                {
                    out.insert(k, Value::String(s.to_ascii_lowercase()));
                } else {
                    out.insert(k, lowercase_json_schema_types(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => {
            Value::Array(items.into_iter().map(lowercase_json_schema_types).collect())
        }
        other => other,
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: Option<ChatMessage>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatToolCall>>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCall {
    id: Option<String>,
    function: ChatFunctionCall,
}

#[derive(Debug, Deserialize)]
struct ChatFunctionCall {
    name: String,
    #[serde(default)]
    arguments: Value,
}

/// Parses an OpenAI-compatible `/v1/chat/completions` JSON response into a [`TurnResponse`].
///
/// # Errors
///
/// Returns [`PortError`] if the JSON or embedded tool arguments are malformed.
pub fn parse_openai_chat_response(raw_json: &str) -> Result<TurnResponse, PortError> {
    let parsed: ChatCompletionResponse = serde_json::from_str(raw_json)
        .map_err(|err| PortError::new("openai_compat", format!("invalid response JSON: {err}")))?;

    let mut response = TurnResponse::default();
    let Some(message) = parsed.choices.into_iter().find_map(|choice| choice.message) else {
        return Ok(response);
    };

    if let Some(text) = message.content
        && !text.trim().is_empty()
    {
        response.message = Some(text.trim().to_owned());
    }

    for call in message.tool_calls.unwrap_or_default() {
        let args = decode_tool_arguments(call.function.arguments)?;
        apply_tool_call(
            call.id.as_deref(),
            &call.function.name,
            &args,
            &mut response,
        )?;
    }
    Ok(response)
}

fn decode_tool_arguments(raw: Value) -> Result<Value, PortError> {
    match raw {
        Value::String(text) => serde_json::from_str(&text).map_err(|err| {
            PortError::new(
                "openai_compat",
                format!("invalid tool arguments JSON: {err}"),
            )
        }),
        other => Ok(other),
    }
}

fn format_status_error(status: reqwest::StatusCode, body: &str, secret: &str) -> PortError {
    let code = status.as_u16();
    let detail = serde_json::from_str::<Value>(body).ok().and_then(|val| {
        let raw = val
            .pointer("/error/message")
            .or_else(|| val.pointer("/error"))
            .or_else(|| val.pointer("/detail"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|msg| !msg.is_empty())?;
        let redacted = redact_secret(raw, secret);
        let clean: String = redacted
            .chars()
            .map(|ch| if ch.is_control() { ' ' } else { ch })
            .take(MAX_API_ERROR_CHARS)
            .collect();
        Some(clean)
    });
    match detail {
        Some(msg) => PortError::new(
            "openai_compat",
            format!("HTTP {code} from OpenAI-compatible API: {msg}"),
        ),
        None => PortError::new(
            "openai_compat",
            format!("HTTP {code} from OpenAI-compatible API"),
        ),
    }
}
