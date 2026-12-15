//! Inference backend adapters and redacted API credential loading.

pub mod demo;
pub mod gemini;
pub mod gemini_parser;
pub mod secret;

pub use demo::DemoInference;
pub use gemini::{
    GeminiClient, GeminiConfig, GeminiToolMode, ThinkingLevel, default_thinking_level_for_model,
};
pub use secret::{SecretKey, SecretPresence};
