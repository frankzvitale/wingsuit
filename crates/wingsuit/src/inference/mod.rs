//! Inference backend adapters and redacted API credential loading.

pub mod decision;
pub mod demo;
pub mod gemini;
pub mod gemini_live;
pub mod gemini_parser;
pub mod openai_compat;
pub mod secret;

pub use decision::{
    DEFAULT_DECISION_MODEL, DecisionConfig, GeminiDecisionMonitor, MonitoredInference,
    VisualSafetyAssessment,
};
pub use demo::DemoInference;
pub use gemini::{
    GeminiClient, GeminiConfig, GeminiToolMode, ThinkingLevel, default_thinking_level_for_model,
};
pub use gemini_live::{
    DEFAULT_GEMINI_LIVE_MODEL, DEFAULT_GEMINI_LIVE_WS_URL, GeminiLiveClient, GeminiLiveConfig,
};
pub use openai_compat::{
    DEFAULT_LOCAL_VISION_MODEL, DEFAULT_OPENAI_COMPAT_BASE_URL, OpenAiCompatClient,
    OpenAiCompatConfig,
};
pub use secret::{SecretKey, SecretPresence};
