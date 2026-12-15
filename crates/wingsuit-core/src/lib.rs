//! Pure domain model, session state machine, safety policy, and port seams for Wingsuit.
//!
//! This crate intentionally has zero OS, Wayland, PipeWire, ML, or network dependencies
//! so every safety invariant and session transition remains fast and deterministically testable.

#![forbid(unsafe_code)]

pub mod action;
pub mod ports;
pub mod safety;
pub mod session;
pub mod takeover;
pub mod viewport;

pub use action::{Annotation, DesktopAction, MouseButton, ProposedStep, ScrollDelta};
pub use ports::{
    ActionExecutionStatus, ActionHistoryEntry, Frame, InferenceBackend, InputActuator,
    OverlaySurface, PortError, ScreenCapture, TurnRequest, TurnResponse, VoiceInput,
};
pub use safety::{ArmingMode, ProviderSafetyHint, SafetyGate, SafetyVerdict};
pub use session::{
    MAX_HISTORY_ENTRIES, Session, SessionOutcome, SessionPhase, SessionSnapshot, SessionState,
};
pub use takeover::{
    CursorTakeoverDetector, DEFAULT_MAX_DRIFT_UNITS, DEFAULT_SETTLE_WINDOW_MS, TakeoverReason,
};
pub use viewport::{PhysicalPoint, ViewportError, ViewportPoint, ViewportRect};
