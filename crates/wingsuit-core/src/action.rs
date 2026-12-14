//! Desktop input operations and model-driven overlay annotations.

use crate::safety::ProviderSafetyHint;
use crate::viewport::{ViewportPoint, ViewportRect};

/// Mouse button targeted by pointer actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Middle,
    Right,
}

/// Relative scroll displacement in logical wheel steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrollDelta {
    pub dx: i32,
    pub dy: i32,
}

/// A concrete input operation targeting the desktop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesktopAction {
    Click {
        at: ViewportPoint,
        button: MouseButton,
    },
    DoubleClick {
        at: ViewportPoint,
        button: MouseButton,
    },
    Move {
        to: ViewportPoint,
    },
    Drag {
        from: ViewportPoint,
        to: ViewportPoint,
        button: MouseButton,
    },
    Scroll {
        at: ViewportPoint,
        delta: ScrollDelta,
    },
    TypeText {
        text: String,
        press_enter: bool,
    },
    KeyCombination {
        keys: Vec<String>,
    },
    Wait {
        millis: u32,
    },
}

/// A model-driven visual primitive rendered on the click-through [`crate::ports::OverlaySurface`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Annotation {
    /// Draws a highlight rectangle around a target UI region with an optional label.
    HighlightBox {
        region: ViewportRect,
        label: Option<String>,
    },
    /// Points to a specific screen location with a short callout caption.
    PointerCallout { at: ViewportPoint, label: String },
    /// Displays a non-intrusive status banner along the overlay edge.
    TextBanner { text: String },
    /// Displays a confirmation or clarifying question anchored near a screen location.
    QuestionPrompt {
        anchor: Option<ViewportPoint>,
        question: String,
    },
}

/// One proposed actuation step returned by an inference turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProposedStep {
    /// Optional provider tool-call identifier used to correlate action outcomes and safety acknowledgements.
    pub call_id: Option<String>,
    /// Optional provider tool name (e.g., `click_at`) for structured function responses.
    pub tool_name: Option<String>,
    pub action: DesktopAction,
    /// Short human-readable rationale explaining why the model chose this action.
    pub intent: String,
    /// Optional safety signal emitted by the upstream provider (e.g., Gemini `safety_decision`).
    pub provider_safety: ProviderSafetyHint,
}
