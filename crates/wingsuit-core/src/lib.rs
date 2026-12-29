//! Pure domain model, session state machine, safety policy, and port seams for Wingsuit.
//!
//! This crate intentionally has zero OS, Wayland, PipeWire, ML, or network dependencies
//! so every safety invariant and session transition remains fast and deterministically testable.

#![forbid(unsafe_code)]

pub mod action;
pub mod local_command;
pub mod monitor;
pub mod ports;
pub mod safety;
pub mod session;
pub mod takeover;
pub mod telemetry;
pub mod viewport;

pub use action::{Annotation, DesktopAction, MouseButton, ProposedStep, ScrollDelta};
pub use local_command::{DEFAULT_FOLLOWUP_WINDOW_MS, LocalCommandParser, LocalCommandPlan};
pub use monitor::{
    GlobalLogicalPoint, MonitorGeometry, MonitorTarget, OutputId, OutputTransform,
    correlate_stream_output,
};
pub use ports::{
    ActionExecutionStatus, ActionHistoryEntry, Frame, InferenceBackend, InputActuator,
    OverlaySurface, PortError, ScreenCapture, TurnRequest, TurnResponse, VoiceInput,
};
pub use safety::{ArmingMode, ProviderSafetyHint, SafetyGate, SafetyVerdict};
pub use session::{
    DEFAULT_MAX_MULTI_TURNS, MAX_HISTORY_ENTRIES, MultiTurnBudget, MultiTurnProgress,
    MultiTurnReport, Session, SessionOutcome, SessionPhase, SessionSnapshot, SessionState,
};
pub use takeover::{
    ASSISTIVE_MAX_DRIFT_UNITS, ASSISTIVE_SETTLE_WINDOW_MS, CursorTakeoverDetector,
    DEFAULT_MAX_DRIFT_UNITS, DEFAULT_SETTLE_WINDOW_MS, TakeoverProfile, TakeoverReason,
};
pub use telemetry::{SessionActivity, TurnTimings};
pub use viewport::{PhysicalPoint, ViewportError, ViewportPoint, ViewportRect};
