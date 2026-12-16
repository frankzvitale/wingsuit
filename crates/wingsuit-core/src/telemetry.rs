//! Privacy-preserving numeric-only latency stage clocks and live overlay session activity.

/// Numeric-only latency breakdown for one session turn (milliseconds).
///
/// Strictly contains scalar timings and counts — never instructions, pixels, or audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TurnTimings {
    pub vad_ms: u64,
    pub asr_ms: u64,
    pub capture_ms: u64,
    pub encode_ms: u64,
    pub inference_ms: u64,
    pub dispatch_ms: u64,
    pub total_ms: u64,
    pub turns_executed: usize,
    pub used_local_fast_path: bool,
}

/// Live user-facing activity badge rendered on the overlay status strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SessionActivity {
    #[default]
    Idle,
    Listening,
    Thinking,
    Working,
    AwaitingConfirmation,
    Paused,
}

impl SessionActivity {
    /// Short human-readable label for compact overlay indicators.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening",
            Self::Thinking => "Thinking",
            Self::Working => "Working",
            Self::AwaitingConfirmation => "Confirm?",
            Self::Paused => "Paused",
        }
    }
}
