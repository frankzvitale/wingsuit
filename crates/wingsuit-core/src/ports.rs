//! Narrow port traits isolating domain logic from Wayland, PipeWire, voice, and AI adapters.

use std::fmt;

use crate::action::{Annotation, DesktopAction, ProposedStep};
use crate::viewport::{ViewportPoint, ViewportRect};

/// Error surfaced across an adapter seam.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortError {
    pub context: &'static str,
    pub message: String,
}

impl PortError {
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub timestamp_ms: u64,
    /// Compressed frame bytes (e.g., JPEG) ready for inference transport.
    pub encoded_bytes: Vec<u8>,
    pub mime_type: String,
    /// Out-of-band cursor position when the compositor supplies `SPA_META_Cursor`.
    pub cursor: Option<ViewportPoint>,
    /// Optional dirty regions reported by PipeWire `SPA_META_VideoDamage`.
    pub damage: Vec<ViewportRect>,
}

/// Request sent to an [`InferenceBackend`] for one planning turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnRequest {
    pub instruction: String,
    pub frame: Frame,
    /// Must stay `false` on cloud APIs to prevent server-side conversation persistence.
    pub store_remote: bool,
}

/// Structured output from one [`InferenceBackend`] turn.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TurnResponse {
    pub steps: Vec<ProposedStep>,
    pub annotations: Vec<Annotation>,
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
