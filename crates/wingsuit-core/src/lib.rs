//! Pure domain model, session state machine, safety policy, and port seams for Wingsuit.
//!
//! This crate intentionally has zero OS, Wayland, PipeWire, ML, or network dependencies
//! so every safety invariant and session transition remains fast and deterministically testable.

pub mod action;
pub mod ports;
pub mod safety;
pub mod session;
pub mod viewport;

pub use action::{Annotation, DesktopAction, MouseButton, ProposedStep, ScrollDelta};
pub use ports::{
    Frame, InferenceBackend, InputActuator, OverlaySurface, PortError, ScreenCapture, TurnRequest,
    TurnResponse, VoiceInput,
};
pub use safety::{ArmingMode, ProviderSafetyHint, SafetyGate, SafetyVerdict};
pub use session::{Session, SessionOutcome, SessionState};
pub use viewport::{PhysicalPoint, ViewportError, ViewportPoint, ViewportRect};
