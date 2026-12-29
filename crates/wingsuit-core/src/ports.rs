//! Narrow port traits isolating domain logic from Wayland, PipeWire, voice, and AI adapters.

use std::fmt;

use crate::action::{Annotation, DesktopAction, ProposedStep};
use crate::telemetry::SessionActivity;
use crate::viewport::{ViewportPoint, ViewportRect};

/// Error surfaced across an adapter seam.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortError {
    /// Subsystem label identifying which adapter failed.
    pub context: &'static str,
    /// Human-readable error summary (must not contain raw user media or secrets).
    pub message: String,
}

impl PortError {
    /// Creates a typed adapter error scoped to `context`.
    pub fn new(context: &'static str, message: impl Into<String>) -> Self {
        Self {
            context,
            message: message.into(),
        }
    }
}

impl fmt::Display for PortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.context, self.message)
    }
}

impl std::error::Error for PortError {}

/// Single captured desktop frame held strictly in RAM (never persisted to disk by default).
///
/// [`fmt::Debug`] intentionally redacts [`Self::encoded_bytes`] to its byte length so raw
/// desktop pixels can never leak into logs or error diagnostics.
#[derive(Clone, PartialEq, Eq)]
pub struct Frame {
    /// Frame width in physical pixels.
    pub width: u32,
    /// Frame height in physical pixels.
    pub height: u32,
    /// Monotonic capture timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Compressed frame bytes (e.g., JPEG) ready for inference transport.
    pub encoded_bytes: Vec<u8>,
    /// MIME type of [`Self::encoded_bytes`].
    pub mime_type: String,
    /// Out-of-band cursor position when the compositor supplies `SPA_META_Cursor`.
    pub cursor: Option<ViewportPoint>,
    /// Optional dirty regions reported by PipeWire `SPA_META_VideoDamage`.
    pub damage: Vec<ViewportRect>,
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("timestamp_ms", &self.timestamp_ms)
            .field("encoded_bytes_len", &self.encoded_bytes.len())
            .field("mime_type", &self.mime_type)
            .field("cursor", &self.cursor)
            .field("damage_count", &self.damage.len())
            .finish()
    }
}

/// Summary of a previously executed or gated step kept in ephemeral RAM history.
///
/// Never stores raw desktop frames so turn history stays small and stateless on the server.
#[derive(Clone, PartialEq, Eq)]
pub struct ActionHistoryEntry {
    /// Provider call identifier when emitted by the model.
    pub call_id: Option<String>,
    /// Provider tool name when emitted by the model (e.g., `click_at`).
    pub tool_name: Option<String>,
    /// Human-readable intent of the action.
    pub intent: String,
    /// Whether the action was executed, previewed in dry-run, or denied.
    pub status: ActionExecutionStatus,
    /// True when the user explicitly approved a provider `require_confirmation` prompt.
    pub safety_acknowledged: bool,
}

impl fmt::Debug for ActionHistoryEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActionHistoryEntry")
            .field("call_id", &self.call_id)
            .field("tool_name", &self.tool_name)
            .field("intent", &"<redacted>")
            .field("status", &self.status)
            .field("safety_acknowledged", &self.safety_acknowledged)
            .finish()
    }
}

/// Outcome recorded for one step in [`ActionHistoryEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionExecutionStatus {
    Executed,
    Previewed,
    Denied,
}

/// Request sent to an [`InferenceBackend`] for one planning turn.
///
/// [`fmt::Debug`] intentionally redacts [`Self::instruction`] to its byte length so spoken
/// or typed user instructions never leak into diagnostic logs.
#[derive(Clone, PartialEq, Eq)]
pub struct TurnRequest {
    /// User goal for this turn.
    pub instruction: String,
    /// Captured desktop frame accompanying the instruction.
    pub frame: Frame,
    /// Ephemeral local history of recent steps and safety acknowledgements (RAM-only).
    pub history: Vec<ActionHistoryEntry>,
    /// Must stay `false` on cloud APIs to prevent server-side conversation persistence.
    pub store_remote: bool,
}

impl fmt::Debug for TurnRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TurnRequest")
            .field("instruction", &"<redacted>")
            .field("instruction_len", &self.instruction.len())
            .field("frame", &self.frame)
            .field("history_len", &self.history.len())
            .field("store_remote", &self.store_remote)
            .finish()
    }
}

/// Structured output from one [`InferenceBackend`] turn.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TurnResponse {
    /// Ordered proposed desktop actions for the session to gate and execute.
    pub steps: Vec<ProposedStep>,
    /// Model-driven visual primitives to render on the overlay.
    pub annotations: Vec<Annotation>,
    /// Optional short status message displayed on the overlay banner.
    pub message: Option<String>,
}

/// Produces fresh desktop frames from the active compositor session.
pub trait ScreenCapture {
    /// Returns the latest available desktop frame.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if capture is unavailable or the compositor stream closed.
    fn next_frame(&mut self) -> Result<Frame, PortError>;
}

/// Dispatches concrete input events into the active desktop compositor.
pub trait InputActuator {
    /// Executes one [`DesktopAction`] against the desktop.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if virtual input or EIS delivery fails.
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError>;
}

/// Renders click-through status indicators and model [`Annotation`]s above normal windows.
pub trait OverlaySurface {
    /// Replaces the currently displayed overlay annotations.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the Wayland surface cannot commit.
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError>;

    /// Clears all annotations from the overlay.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the Wayland surface cannot commit.
    fn clear(&mut self) -> Result<(), PortError>;

    /// Updates the compact activity status badge shown on the overlay.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the Wayland surface cannot commit.
    fn set_activity(&mut self, _activity: SessionActivity) -> Result<(), PortError> {
        Ok(())
    }

    /// Replaces the displayed annotations and updates the compact activity status badge together.
    ///
    /// Implementations should override this when both updates can share a single surface redraw.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the Wayland surface cannot commit.
    fn render_with_activity(
        &mut self,
        annotations: &[Annotation],
        activity: SessionActivity,
    ) -> Result<(), PortError> {
        self.set_activity(activity)?;
        self.render(annotations)
    }
}

/// Supplies transcribed user instructions from local microphone capture or push-to-talk.
pub trait VoiceInput {
    /// Returns the next completed user instruction, if one is ready.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if audio capture or local ASR fails.
    fn poll_instruction(&mut self) -> Result<Option<String>, PortError>;
}

/// Plans desktop actions and visual annotations from an instruction and desktop frame.
pub trait InferenceBackend {
    /// Runs one stateless inference turn.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] on transport, authentication, or schema failure.
    fn plan_turn(&mut self, request: &TurnRequest) -> Result<TurnResponse, PortError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_raw_frame_bytes_and_instruction_text() {
        let secret_bytes = b"RAW_SECRET_PIXELS_12345".to_vec();
        let request = TurnRequest {
            instruction: "transfer funds to secret account".into(),
            frame: Frame {
                width: 1920,
                height: 1080,
                timestamp_ms: 99,
                encoded_bytes: secret_bytes,
                mime_type: "image/jpeg".into(),
                cursor: None,
                damage: vec![],
            },
            history: vec![ActionHistoryEntry {
                call_id: Some("call_1".into()),
                tool_name: Some("click_at".into()),
                intent: "secret intent phrase".into(),
                status: ActionExecutionStatus::Executed,
                safety_acknowledged: true,
            }],
            store_remote: false,
        };

        let debug_output = format!("{request:?}");
        let entry_debug = format!("{:?}", request.history[0]);
        assert!(!debug_output.contains("transfer funds"));
        assert!(!debug_output.contains("RAW_SECRET_PIXELS"));
        assert!(!entry_debug.contains("secret intent phrase"));
        assert!(debug_output.contains("encoded_bytes_len: 23"));
        assert!(debug_output.contains("<redacted>"));
    }
}
