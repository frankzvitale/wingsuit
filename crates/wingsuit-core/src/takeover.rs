//! Pure cursor-drift takeover detection using out-of-band `SPA_META_Cursor` metadata.

use crate::viewport::ViewportPoint;

/// Default grace period after injecting pointer input before cursor drift triggers takeover.
pub const DEFAULT_SETTLE_WINDOW_MS: u64 = 250;

/// Default normalized `0..=999` axis delta treated as unsolicited physical pointer movement.
pub const DEFAULT_MAX_DRIFT_UNITS: u16 = 25;

/// Assistive settle window (milliseconds) accommodating trackpoint/gamepad pointer lag.
pub const ASSISTIVE_SETTLE_WINDOW_MS: u64 = 450;

/// Assistive normalized `0..=999` drift threshold tolerating micro-drift without blocking takeover.
pub const ASSISTIVE_MAX_DRIFT_UNITS: u16 = 80;

/// Configurable pointer-drift sensitivity profile for automatic physical Takeover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TakeoverProfile {
    /// Standard mouse/touchpad sensitivity (250 ms settle, 25/1000 drift threshold).
    #[default]
    Standard,
    /// High-tolerance profile for trackpoints, gamepads, or assistive pointers (450 ms / 80 units).
    Assistive,
}

impl TakeoverProfile {
    /// Returns `(settle_window_ms, max_drift_units)` for this profile.
    pub const fn thresholds(self) -> (u64, u16) {
        match self {
            Self::Standard => (DEFAULT_SETTLE_WINDOW_MS, DEFAULT_MAX_DRIFT_UNITS),
            Self::Assistive => (ASSISTIVE_SETTLE_WINDOW_MS, ASSISTIVE_MAX_DRIFT_UNITS),
        }
    }
}

/// Reason why physical user activity triggered an automatic [`crate::Session`] takeover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TakeoverReason {
    /// Physical pointer moved further than allowed from the expected cursor location.
    CursorDrift {
        expected: ViewportPoint,
        observed: ViewportPoint,
    },
    /// Explicit kill-switch hotkey or control-socket takeover request.
    ExplicitTakeover { detail: String },
}

impl TakeoverReason {
    /// Concise human-readable reason suitable for the overlay banner.
    pub fn summary(&self) -> String {
        match self {
            Self::CursorDrift { expected, observed } => format!(
                "physical cursor drift ({},{}) -> ({},{})",
                expected.x(),
                expected.y(),
                observed.x(),
                observed.y()
            ),
            Self::ExplicitTakeover { detail } => detail.clone(),
        }
    }
}

/// Tracks expected cursor position against compositor cursor metadata to detect human takeover.
///
/// Uses caller-provided monotonic timestamps so detection is deterministic and testable
/// without wall-clock sleeps.
#[derive(Debug, Clone)]
pub struct CursorTakeoverDetector {
    settle_window_ms: u64,
    max_drift_units: u16,
    expected_cursor: Option<ViewportPoint>,
    last_injection_ms: Option<u64>,
}

impl Default for CursorTakeoverDetector {
    fn default() -> Self {
        Self::new(DEFAULT_SETTLE_WINDOW_MS, DEFAULT_MAX_DRIFT_UNITS)
    }
}

impl CursorTakeoverDetector {
    /// Creates a detector configured from a named [`TakeoverProfile`].
    pub const fn from_profile(profile: TakeoverProfile) -> Self {
        let (settle_window_ms, max_drift_units) = profile.thresholds();
        Self {
            settle_window_ms,
            max_drift_units,
            expected_cursor: None,
            last_injection_ms: None,
        }
    }

    /// Creates a detector with explicit settle window (milliseconds) and drift threshold (`0..=999`).
    pub fn new(settle_window_ms: u64, max_drift_units: u16) -> Self {
        Self {
            settle_window_ms,
            max_drift_units,
            expected_cursor: None,
            last_injection_ms: None,
        }
    }

    /// Records a synthetic pointer target injected by Wingsuit at `now_ms`.
    pub fn record_injection(&mut self, target: ViewportPoint, now_ms: u64) {
        self.expected_cursor = Some(target);
        self.last_injection_ms = Some(now_ms);
    }

    /// Clears cursor expectations when a session resets or resumes after takeover.
    pub fn reset(&mut self) {
        self.expected_cursor = None;
        self.last_injection_ms = None;
    }

    /// Inspects an incoming cursor observation at `frame_timestamp_ms`.
    ///
    /// Returns [`Some(TakeoverReason::CursorDrift)`] when the cursor deviates beyond
    /// `max_drift_units` after any active injection settle window expires.
    pub fn observe(
        &mut self,
        observed: ViewportPoint,
        frame_timestamp_ms: u64,
    ) -> Option<TakeoverReason> {
        let Some(expected) = self.expected_cursor else {
            self.expected_cursor = Some(observed);
            return None;
        };

        if self.within_settle_window(frame_timestamp_ms) {
            return None;
        }

        if chebyshev_distance(expected, observed) > self.max_drift_units {
            return Some(TakeoverReason::CursorDrift { expected, observed });
        }

        self.expected_cursor = Some(observed);
        None
    }

    fn within_settle_window(&self, frame_timestamp_ms: u64) -> bool {
        self.last_injection_ms.is_some_and(|injected_ms| {
            frame_timestamp_ms.saturating_sub(injected_ms) <= self.settle_window_ms
        })
    }
}

fn chebyshev_distance(a: ViewportPoint, b: ViewportPoint) -> u16 {
    a.x().abs_diff(b.x()).max(a.y().abs_diff(b.y()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: u16, y: u16) -> ViewportPoint {
        ViewportPoint::new(x, y).expect("valid point")
    }

    #[test]
    fn tolerates_transient_lag_during_settle_window() {
        let mut detector = CursorTakeoverDetector::new(250, 25);
        detector.record_injection(pt(500, 500), 1_000);

        assert_eq!(detector.observe(pt(100, 100), 1_150), None);
        assert_eq!(detector.observe(pt(495, 505), 1_300), None);
    }

    #[test]
    fn triggers_takeover_on_physical_drift_after_settle_window() {
        let mut detector = CursorTakeoverDetector::new(250, 25);
        detector.record_injection(pt(500, 500), 1_000);

        let reason = detector.observe(pt(650, 500), 1_300);
        assert_eq!(
            reason,
            Some(TakeoverReason::CursorDrift {
                expected: pt(500, 500),
                observed: pt(650, 500),
            })
        );
    }

    #[test]
    fn triggers_takeover_from_baseline_without_prior_injection() {
        let mut detector = CursorTakeoverDetector::new(250, 25);

        assert_eq!(detector.observe(pt(200, 200), 100), None);
        assert_eq!(detector.observe(pt(210, 205), 150), None);
        assert!(matches!(
            detector.observe(pt(400, 205), 200),
            Some(TakeoverReason::CursorDrift { .. })
        ));
    }

    #[test]
    fn reset_clears_expected_cursor_for_resume() {
        let mut detector = CursorTakeoverDetector::new(250, 25);
        detector.record_injection(pt(500, 500), 1_000);
        detector.reset();

        assert_eq!(detector.observe(pt(50, 50), 1_500), None);
    }
}
