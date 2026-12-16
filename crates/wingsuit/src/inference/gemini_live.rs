//! Bidirectional WebSocket adapter for Gemini Live (`gemini-4-live` / `gemini-3.8-live`).
//!
//! Maintains a warm persistent WebSocket session over `BidiGenerateContent` so desktop frames and
//! user instructions stream without per-turn TCP/TLS/HTTP setup overhead. Taking ownership of the
//! active session during each turn guarantees any mid-flight cancellation or timeout drops the
//! desynchronized socket and cleanly reconnects on the next turn.

use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures_util::{SinkExt as _, StreamExt as _};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::runtime::Handle;
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest as _;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tracing::{debug, instrument};
use wingsuit_core::{
    ActionExecutionStatus, ActionHistoryEntry, InferenceBackend, PortError, TurnRequest,
    TurnResponse,
};

use crate::inference::gemini::{
    direct_function_declarations, ensure_rustls_provider, format_user_instruction, race_cancel,
    redact_secret,
};
use crate::inference::gemini_parser::apply_tool_call;
use crate::inference::secret::SecretKey;

/// Default Gemini Live bidirectional WebSocket URL.
pub const DEFAULT_GEMINI_LIVE_WS_URL: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

/// Default Gemini Live model identifier.
pub const DEFAULT_GEMINI_LIVE_MODEL: &str = "gemini-4-live";

const DEFAULT_LIVE_TIMEOUT_SECS: u64 = 30;

type LiveSocket = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct PendingToolCall {
    id: String,
    name: String,
}

struct LiveSession {
    ws: LiveSocket,
    pending_calls: Vec<PendingToolCall>,
}

/// Configuration for [`GeminiLiveClient`].
#[derive(Debug, Clone)]
pub struct GeminiLiveConfig {
    /// WebSocket endpoint URL (overridable for loopback mock WebSocket tests).
    pub ws_url: String,
    /// Live model slug (e.g., `gemini-4-live` or `gemini-3.8-live`).
    pub model: String,
    /// Per-turn timeout waiting for tool calls / `turnComplete`.
    pub timeout: Duration,
}

impl Default for GeminiLiveConfig {
    fn default() -> Self {
        Self {
            ws_url: DEFAULT_GEMINI_LIVE_WS_URL.into(),
            model: DEFAULT_GEMINI_LIVE_MODEL.into(),
            timeout: Duration::from_secs(DEFAULT_LIVE_TIMEOUT_SECS),
        }
    }
}

/// Persistent bidirectional WebSocket client for Gemini Live implementing [`InferenceBackend`].
pub struct GeminiLiveClient {
    config: GeminiLiveConfig,
    api_key: SecretKey,
    runtime: Handle,
    cancel: Option<watch::Receiver<bool>>,
    session: AsyncMutex<Option<LiveSession>>,
}

impl std::fmt::Debug for GeminiLiveClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiLiveClient")
            .field("config", &self.config)
            .field("api_key", &self.api_key)
            .finish_non_exhaustive()
    }
}

impl GeminiLiveClient {
    /// Creates a new lazy-connecting Gemini Live WebSocket client.
    pub fn new(config: GeminiLiveConfig, api_key: SecretKey, runtime: Handle) -> Self {
        ensure_rustls_provider();
        Self {
            config,
            api_key,
            runtime,
            cancel: None,
            session: AsyncMutex::new(None),
        }
    }

    /// Attaches a cancellation watch channel so takeover or shutdown aborts in-flight turns.
    #[must_use]
    pub fn with_cancel(mut self, cancel: watch::Receiver<bool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Streams one desktop frame + instruction turn over the warm WebSocket session.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] on policy violation, cancellation, WebSocket error, timeout, or bad JSON.
    #[instrument(skip_all, fields(model = %self.config.model, history_len = request.history.len()))]
    pub async fn plan_turn_async(&self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        if request.store_remote {
            return Err(PortError::new(
                "gemini_live",
                "stateless privacy policy forbids store_remote = true",
            ));
        }

        let started = Instant::now();
        let future =
            tokio::time::timeout(self.config.timeout, Box::pin(self.exchange_turn(request)));
        let response = Box::pin(race_cancel("gemini_live", self.cancel.as_ref(), async {
            future
                .await
                .map_err(|_| PortError::new("gemini_live", "WebSocket turn timed out"))?
        }))
        .await?;
        debug!(
            elapsed_ms = started.elapsed().as_millis(),
            steps = response.steps.len(),
            annotations = response.annotations.len(),
            "received Gemini Live turn response"
        );
        Ok(response)
    }

    async fn exchange_turn(&self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        // Take ownership out of the mutex before any `.await` on socket I/O so dropping this
        // future on cancellation or timeout automatically closes the dirty socket and forces
        // a clean reconnect on the next turn.
        let mut live = {
            let mut guard = self.session.lock().await;
            guard.take()
        };
        let mut live_session = match live.take() {
            Some(existing) => existing,
            None => self.connect_and_setup().await?,
        };

        let mut outgoing = Vec::with_capacity(3);
        if !live_session.pending_calls.is_empty() {
            let pending = std::mem::take(&mut live_session.pending_calls);
            outgoing.push(build_live_tool_response_message(&pending, &request.history));
        }
        outgoing.push(build_live_media_chunk_message(request));
        outgoing.push(build_live_client_content_message(request));

        send_json_frames(&mut live_session.ws, &outgoing, self.api_key.expose()).await?;
        let (response, new_pending) =
            read_live_turn_response(&mut live_session.ws, self.api_key.expose()).await?;
        live_session.pending_calls = new_pending;

        let mut guard = self.session.lock().await;
        *guard = Some(live_session);
        Ok(response)
    }

    async fn connect_and_setup(&self) -> Result<LiveSession, PortError> {
        let mut req = self
            .config
            .ws_url
            .as_str()
            .into_client_request()
            .map_err(|err| {
                PortError::new(
                    "gemini_live",
                    format!(
                        "invalid WebSocket URL: {}",
                        redact_secret(&err.to_string(), self.api_key.expose())
                    ),
                )
            })?;
        let header_val = self.api_key.expose().parse().map_err(|_| {
            PortError::new("gemini_live", "API key contains invalid header characters")
        })?;
        req.headers_mut().insert("x-goog-api-key", header_val);

        let (mut ws, _) = connect_async(req).await.map_err(|err| {
            PortError::new(
                "gemini_live",
                format!(
                    "WebSocket connect failed: {}",
                    redact_secret(&err.to_string(), self.api_key.expose())
                ),
            )
        })?;

        let setup = build_live_setup_message(&self.config.model);
        send_json_frames(&mut ws, &[setup], self.api_key.expose()).await?;
        wait_for_setup_complete(&mut ws, self.api_key.expose()).await?;
        Ok(LiveSession {
            ws,
            pending_calls: Vec::new(),
        })
    }
}

impl InferenceBackend for GeminiLiveClient {
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError> {
        self.runtime.block_on(self.plan_turn_async(request))
    }
}

/// Builds the initial Gemini Live `setup` JSON frame configuring model and desktop tool schema.
pub fn build_live_setup_message(model: &str) -> Value {
    let qualified = if model.starts_with("models/") {
        model.to_owned()
    } else {
        format!("models/{model}")
    };
    json!({
        "setup": {
            "model": qualified,
            "generationConfig": {
                "responseModalities": ["TEXT"]
            },
            "systemInstruction": {
                "parts": [{
                    "text": "You control a Wayland Linux desktop using normalized 0..=999 coordinates. \
                             Always include a short `intent` on every action. \
                             For risky or irreversible actions (sending messages, deleting files, purchases, auth), \
                             include `safety_decision: {\"decision\": \"require_confirmation\", \"explanation\": \"...\"}`. \
                             Use `annotate_screen` to highlight regions or ask clarifying questions."
                }]
            },
            "tools": [{
                "functionDeclarations": direct_function_declarations()
            }]
        }
    })
}

/// Builds a `realtimeInput.mediaChunks` frame carrying the inline base64 JPEG desktop image.
pub fn build_live_media_chunk_message(request: &TurnRequest) -> Value {
    let encoded_frame = STANDARD.encode(&request.frame.encoded_bytes);
    json!({
        "realtimeInput": {
            "mediaChunks": [{
                "mimeType": request.frame.mime_type,
                "data": encoded_frame
            }]
        }
    })
}

/// Builds a `clientContent` turn frame carrying the user instruction and ephemeral history summary.
pub fn build_live_client_content_message(request: &TurnRequest) -> Value {
    json!({
        "clientContent": {
            "turns": [{
                "role": "user",
                "parts": [{
                    "text": format_user_instruction(&request.instruction, &request.history)
                }]
            }],
            "turnComplete": true
        }
    })
}

fn build_live_tool_response_message(
    pending: &[PendingToolCall],
    history: &[ActionHistoryEntry],
) -> Value {
    let responses: Vec<Value> = pending
        .iter()
        .map(|call| {
            let matched = history
                .iter()
                .rev()
                .find(|entry| entry.call_id.as_deref() == Some(call.id.as_str()));
            let (status, ack) = match matched {
                Some(entry) => (status_label(entry.status), entry.safety_acknowledged),
                None if call.name == "annotate_screen" => ("rendered", false),
                None => ("acknowledged", false),
            };
            let mut resp = json!({ "status": status });
            if ack && let Some(obj) = resp.as_object_mut() {
                obj.insert("safety_acknowledgement".into(), Value::Bool(true));
            }
            json!({
                "id": call.id,
                "name": call.name,
                "response": resp,
            })
        })
        .collect();
    json!({
        "toolResponse": {
            "functionResponses": responses
        }
    })
}

const fn status_label(status: ActionExecutionStatus) -> &'static str {
    match status {
        ActionExecutionStatus::Executed => "executed",
        ActionExecutionStatus::Previewed => "previewed_dry_run",
        ActionExecutionStatus::Denied => "denied_by_user",
    }
}

async fn send_json_frames(
    ws: &mut LiveSocket,
    frames: &[Value],
    secret: &str,
) -> Result<(), PortError> {
    for frame in frames {
        ws.send(Message::Text(frame.to_string().into()))
            .await
            .map_err(|err| {
                PortError::new(
                    "gemini_live",
                    format!(
                        "WebSocket send failed: {}",
                        redact_secret(&err.to_string(), secret)
                    ),
                )
            })?;
    }
    Ok(())
}

async fn wait_for_setup_complete(ws: &mut LiveSocket, secret: &str) -> Result<(), PortError> {
    while let Some(msg) = read_next_json_message(ws, secret).await? {
        if msg.get("setupComplete").is_some() {
            return Ok(());
        }
    }
    Err(PortError::new(
        "gemini_live",
        "WebSocket closed before setupComplete",
    ))
}

async fn read_live_turn_response(
    ws: &mut LiveSocket,
    secret: &str,
) -> Result<(TurnResponse, Vec<PendingToolCall>), PortError> {
    let mut response = TurnResponse::default();
    let mut text_buffer = String::new();
    let mut pending_calls = Vec::new();

    while let Some(msg) = read_next_json_message(ws, secret).await? {
        let done =
            apply_live_server_message(&msg, &mut response, &mut text_buffer, &mut pending_calls)?;
        if done {
            let trimmed = text_buffer.trim();
            if !trimmed.is_empty() {
                response.message = Some(trimmed.to_owned());
            }
            return Ok((response, pending_calls));
        }
    }
    Err(PortError::new(
        "gemini_live",
        "WebSocket closed before turn completion",
    ))
}

async fn read_next_json_message(
    ws: &mut LiveSocket,
    secret: &str,
) -> Result<Option<Value>, PortError> {
    while let Some(frame) = ws.next().await {
        let msg = frame.map_err(|err| {
            PortError::new(
                "gemini_live",
                format!(
                    "WebSocket read failed: {}",
                    redact_secret(&err.to_string(), secret)
                ),
            )
        })?;
        match msg {
            Message::Text(text) => {
                let value: Value = serde_json::from_str(&text).map_err(|err| {
                    PortError::new("gemini_live", format!("invalid Live JSON: {err}"))
                })?;
                return Ok(Some(value));
            }
            Message::Binary(bytes) => {
                let value: Value = serde_json::from_slice(&bytes).map_err(|err| {
                    PortError::new("gemini_live", format!("invalid Live binary JSON: {err}"))
                })?;
                return Ok(Some(value));
            }
            Message::Close(_) => return Ok(None),
            Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => {}
        }
    }
    Ok(None)
}

fn apply_live_server_message(
    msg: &Value,
    response: &mut TurnResponse,
    text_buffer: &mut String,
    pending_calls: &mut Vec<PendingToolCall>,
) -> Result<bool, PortError> {
    if let Some(cancelled_ids) = msg
        .pointer("/toolCallCancellation/ids")
        .and_then(Value::as_array)
    {
        let ids: Vec<&str> = cancelled_ids.iter().filter_map(Value::as_str).collect();
        pending_calls.retain(|call| !ids.contains(&call.id.as_str()));
        return Ok(false);
    }

    if let Some(calls) = msg
        .pointer("/toolCall/functionCalls")
        .and_then(Value::as_array)
    {
        for call in calls {
            let name = call.get("name").and_then(Value::as_str).unwrap_or("");
            let id = call.get("id").and_then(Value::as_str);
            let args = call.get("args").cloned().unwrap_or(Value::Null);
            apply_tool_call(id, name, &args, response)?;
            if let Some(call_id) = id {
                pending_calls.push(PendingToolCall {
                    id: call_id.to_owned(),
                    name: name.to_owned(),
                });
            }
        }
        return Ok(true);
    }

    if let Some(parts) = msg
        .pointer("/serverContent/modelTurn/parts")
        .and_then(Value::as_array)
    {
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                text_buffer.push_str(text);
            }
        }
    }

    Ok(msg
        .pointer("/serverContent/turnComplete")
        .and_then(Value::as_bool)
        .unwrap_or(false))
}
