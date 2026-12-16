//! Voice Activity Detection (`VadEngine`) with Silero VAD v5 ONNX (`ort`), deterministic RMS
//! fallback, and a speculative VAD-pause state machine for sub-500 ms utterance latency.

use std::fmt;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use wingsuit_core::PortError;

use crate::voice::ort_runtime::build_ort_session;
use crate::voice::ring_buffer::VOICE_SAMPLE_RATE_HZ;

/// Canonical Silero VAD v5 frame size at 16 kHz (512 samples = 32 ms).
pub const VAD_FRAME_SAMPLES: usize = 512;

/// Duration of one 512-sample frame at 16 kHz in milliseconds.
pub const VAD_FRAME_MS: u32 = 32;

/// Narrow seam for per-frame voice activity detection.
pub trait VadEngine {
    /// Expected number of mono 16 kHz `f32` samples per frame.
    fn frame_size(&self) -> usize;

    /// Returns estimated speech probability in `[0.0, 1.0]` for one PCM frame.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if frame length mismatches or ONNX inference fails.
    fn speech_probability(&mut self, frame_16k: &[f32]) -> Result<f32, PortError>;

    /// Resets any recurrent hidden state between utterances.
    fn reset(&mut self);
}

/// Zero-dependency RMS energy VAD used as a deterministic fallback when no Silero ONNX model is configured.
#[derive(Debug, Clone)]
pub struct RmsVad {
    frame_size: usize,
    gain: f32,
}

impl Default for RmsVad {
    fn default() -> Self {
        Self {
            frame_size: VAD_FRAME_SAMPLES,
            gain: 10.0,
        }
    }
}

impl RmsVad {
    /// Creates an RMS VAD with explicit frame size and gain mapping RMS amplitude to `[0, 1]`.
    pub fn new(frame_size: usize, gain: f32) -> Self {
        Self {
            frame_size: frame_size.max(1),
            gain: gain.max(0.1),
        }
    }
}

impl VadEngine for RmsVad {
    fn frame_size(&self) -> usize {
        self.frame_size
    }

    fn speech_probability(&mut self, frame_16k: &[f32]) -> Result<f32, PortError> {
        if frame_16k.len() != self.frame_size {
            return Err(PortError::new(
                "vad",
                format!(
                    "expected {} samples, got {}",
                    self.frame_size,
                    frame_16k.len()
                ),
            ));
        }
        let sum_sq: f32 = frame_16k.iter().map(|s| s * s).sum();
        #[expect(clippy::cast_precision_loss, reason = "frame_size <= 4096")]
        let rms = (sum_sq / frame_16k.len() as f32).sqrt();
        Ok((rms * self.gain).clamp(0.0, 1.0))
    }

    fn reset(&mut self) {}
}

/// Silero VAD v5 ONNX adapter backed by the shared `ort` runtime.
pub struct SileroVadOrt {
    session: Session,
    sr_is_scalar: bool,
    state: Vec<f32>,
    context: Vec<f32>,
}

const SILERO_CONTEXT_SAMPLES: usize = 64;
const SILERO_STATE_LEN: usize = 2 * 128;

impl fmt::Debug for SileroVadOrt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SileroVadOrt")
            .field("frame_size", &VAD_FRAME_SAMPLES)
            .finish_non_exhaustive()
    }
}

impl SileroVadOrt {
    /// Loads a Silero VAD v5 `.onnx` model using the shared ONNX Runtime environment.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the file is missing or ONNX session initialization fails.
    pub fn from_file(model_path: &Path) -> Result<Self, PortError> {
        let session = build_ort_session(model_path, 1)?;
        let sr_is_scalar = session
            .inputs()
            .iter()
            .find(|input| input.name() == "sr")
            .and_then(|input| input.dtype().tensor_shape())
            .is_none_or(|shape| shape.is_empty());
        Ok(Self {
            session,
            sr_is_scalar,
            state: vec![0.0_f32; SILERO_STATE_LEN],
            context: vec![0.0_f32; SILERO_CONTEXT_SAMPLES],
        })
    }
}

impl VadEngine for SileroVadOrt {
    fn frame_size(&self) -> usize {
        VAD_FRAME_SAMPLES
    }

    fn speech_probability(&mut self, frame_16k: &[f32]) -> Result<f32, PortError> {
        if frame_16k.len() != VAD_FRAME_SAMPLES {
            return Err(PortError::new(
                "vad",
                format!(
                    "Silero VAD expects {VAD_FRAME_SAMPLES} samples, got {}",
                    frame_16k.len()
                ),
            ));
        }

        let mut input_buf = Vec::with_capacity(SILERO_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES);
        input_buf.extend_from_slice(&self.context);
        input_buf.extend_from_slice(frame_16k);

        let input_tensor = Tensor::from_array(([1_usize, input_buf.len()], input_buf))
            .map_err(|err| PortError::new("vad", format!("input tensor: {err}")))?;
        let state_tensor = Tensor::from_array(([2_usize, 1, 128], self.state.clone()))
            .map_err(|err| PortError::new("vad", format!("state tensor: {err}")))?;
        let sr_value = i64::from(VOICE_SAMPLE_RATE_HZ);
        let sr_tensor = if self.sr_is_scalar {
            Tensor::from_array(([0_usize; 0], vec![sr_value]))
        } else {
            Tensor::from_array(([1_usize], vec![sr_value]))
        }
        .map_err(|err| PortError::new("vad", format!("sr tensor: {err}")))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input" => input_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor,
            ])
            .map_err(|err| PortError::new("vad", format!("Silero VAD run failed: {err}")))?;

        let prob = outputs
            .get("output")
            .ok_or_else(|| PortError::new("vad", "Silero VAD missing `output` tensor"))?
            .try_extract_tensor::<f32>()
            .map_err(|err| PortError::new("vad", format!("extract probability: {err}")))?
            .1
            .first()
            .copied()
            .unwrap_or(0.0);

        let next_state = outputs
            .get("stateN")
            .ok_or_else(|| PortError::new("vad", "Silero VAD missing `stateN` tensor"))?;
        let (_, state_slice) = next_state
            .try_extract_tensor::<f32>()
            .map_err(|err| PortError::new("vad", format!("extract stateN: {err}")))?;
        if state_slice.len() != self.state.len() {
            return Err(PortError::new(
                "vad",
                format!(
                    "Silero VAD unexpected stateN length {} (expected {})",
                    state_slice.len(),
                    self.state.len()
                ),
            ));
        }
        self.state.copy_from_slice(state_slice);
        if let Some(tail) = frame_16k.get(VAD_FRAME_SAMPLES - SILERO_CONTEXT_SAMPLES..) {
            self.context.copy_from_slice(tail);
        }

        Ok(prob.clamp(0.0, 1.0))
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}

/// Configuration for [`SpeculativeVadTracker`].
#[derive(Debug, Clone, Copy)]
pub struct VadConfig {
    /// Speech probability threshold in `[0.0, 1.0]` to enter/stay in speech.
    pub speech_threshold: f32,
    /// Trailing silence (ms) before emitting a speculative draft for eager ASR.
    pub speculative_pause_ms: u32,
    /// Trailing silence (ms) before finalizing the utterance.
    pub commit_silence_ms: u32,
    /// Minimum voiced duration (ms) required to avoid emitting clicks/pops.
    pub min_speech_ms: u32,
    /// Hard cap on one utterance (ms) to keep RAM bounded.
    pub max_utterance_ms: u32,
    /// Duration of one VAD frame in milliseconds (32 ms for 512 samples @ 16 kHz).
    pub frame_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.5,
            speculative_pause_ms: 320,
            commit_silence_ms: 640,
            min_speech_ms: 160,
            max_utterance_ms: 15_000,
            frame_ms: VAD_FRAME_MS,
        }
    }
}

/// Typed transition events emitted by [`SpeculativeVadTracker`].
///
/// [`fmt::Debug`] intentionally redacts raw PCM buffers to their sample length.
#[derive(Clone, PartialEq)]
pub enum VadEvent {
    /// User started speaking (triggers speculative frame capture and Listening badge).
    SpeechStarted,
    /// Brief pause reached (`speculative_pause_ms`): run speculative ASR on the buffered audio.
    SpeculativeDraftReady(Vec<f32>),
    /// User resumed speaking before commit silence: discard any speculative draft.
    SpeechResumed,
    /// Short click/pop below `min_speech_ms` was discarded (clears Listening state and VAD hidden state).
    SpeechDiscarded,
    /// Utterance finalized (`commit_silence_ms` or `max_utterance_ms`).
    /// `matches_speculative_draft` is `true` when no new voiced frames arrived after the last draft.
    UtteranceFinalized {
        audio: Vec<f32>,
        matches_speculative_draft: bool,
    },
}

impl fmt::Debug for VadEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SpeechStarted => f.write_str("SpeechStarted"),
            Self::SpeculativeDraftReady(pcm) => f
                .debug_struct("SpeculativeDraftReady")
                .field("samples", &pcm.len())
                .finish(),
            Self::SpeechResumed => f.write_str("SpeechResumed"),
            Self::SpeechDiscarded => f.write_str("SpeechDiscarded"),
            Self::UtteranceFinalized {
                audio,
                matches_speculative_draft,
            } => f
                .debug_struct("UtteranceFinalized")
                .field("samples", &audio.len())
                .field("matches_speculative_draft", matches_speculative_draft)
                .finish(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackerState {
    Silent,
    Speaking,
    SpeculativePause,
}

/// Deterministic VAD state machine supporting speculative pause transcription.
pub struct SpeculativeVadTracker {
    config: VadConfig,
    state: TrackerState,
    utterance_pcm: Vec<f32>,
    voiced_ms: u32,
    total_ms: u32,
    silence_ms: u32,
    draft_emitted_clean: bool,
}

impl fmt::Debug for SpeculativeVadTracker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeculativeVadTracker")
            .field("state", &self.state)
            .field("samples", &self.utterance_pcm.len())
            .field("voiced_ms", &self.voiced_ms)
            .field("silence_ms", &self.silence_ms)
            .finish_non_exhaustive()
    }
}

impl SpeculativeVadTracker {
    /// Creates a new speculative VAD tracker from `config`.
    pub fn new(mut config: VadConfig) -> Self {
        config.frame_ms = config.frame_ms.max(1);
        Self {
            config,
            state: TrackerState::Silent,
            utterance_pcm: Vec::new(),
            voiced_ms: 0,
            total_ms: 0,
            silence_ms: 0,
            draft_emitted_clean: false,
        }
    }

    /// Returns `true` when the user is currently speaking or mid-pause in an utterance.
    pub const fn is_active(&self) -> bool {
        !matches!(self.state, TrackerState::Silent)
    }

    /// Feeds one 16 kHz PCM frame and its speech probability, returning any emitted [`VadEvent`]s.
    pub fn push_frame(&mut self, frame: &[f32], speech_prob: f32) -> Vec<VadEvent> {
        let is_speech = speech_prob >= self.config.speech_threshold;
        match self.state {
            TrackerState::Silent => self.on_silent(frame, is_speech),
            TrackerState::Speaking => self.on_speaking(frame, is_speech),
            TrackerState::SpeculativePause => self.on_speculative_pause(frame, is_speech),
        }
    }

    /// Clears buffered utterance audio and resets to `Silent`.
    pub fn reset(&mut self) {
        self.utterance_pcm.fill(0.0);
        self.utterance_pcm.clear();
        self.state = TrackerState::Silent;
        self.voiced_ms = 0;
        self.total_ms = 0;
        self.silence_ms = 0;
        self.draft_emitted_clean = false;
    }

    fn on_silent(&mut self, frame: &[f32], is_speech: bool) -> Vec<VadEvent> {
        if !is_speech {
            return Vec::new();
        }
        self.state = TrackerState::Speaking;
        self.utterance_pcm.clear();
        self.utterance_pcm.extend_from_slice(frame);
        self.voiced_ms = self.config.frame_ms;
        self.total_ms = self.config.frame_ms;
        self.silence_ms = 0;
        self.draft_emitted_clean = false;
        vec![VadEvent::SpeechStarted]
    }

    fn on_speaking(&mut self, frame: &[f32], is_speech: bool) -> Vec<VadEvent> {
        self.append_frame(frame, is_speech);
        if self.total_ms >= self.config.max_utterance_ms {
            return self.finalize_utterance(false);
        }
        if !is_speech && self.silence_ms >= self.config.speculative_pause_ms {
            if self.voiced_ms < self.config.min_speech_ms {
                self.reset();
                return vec![VadEvent::SpeechDiscarded];
            }
            self.state = TrackerState::SpeculativePause;
            self.draft_emitted_clean = true;
            return vec![VadEvent::SpeculativeDraftReady(self.utterance_pcm.clone())];
        }
        Vec::new()
    }

    fn on_speculative_pause(&mut self, frame: &[f32], is_speech: bool) -> Vec<VadEvent> {
        if is_speech {
            self.state = TrackerState::Speaking;
            self.draft_emitted_clean = false;
            self.append_frame(frame, true);
            if self.total_ms >= self.config.max_utterance_ms {
                let mut events = vec![VadEvent::SpeechResumed];
                events.extend(self.finalize_utterance(false));
                return events;
            }
            return vec![VadEvent::SpeechResumed];
        }

        self.append_frame(frame, false);
        if self.silence_ms >= self.config.commit_silence_ms
            || self.total_ms >= self.config.max_utterance_ms
        {
            return self.finalize_utterance(self.draft_emitted_clean);
        }
        Vec::new()
    }

    fn append_frame(&mut self, frame: &[f32], is_speech: bool) {
        self.utterance_pcm.extend_from_slice(frame);
        self.total_ms = self.total_ms.saturating_add(self.config.frame_ms);
        if is_speech {
            self.voiced_ms = self.voiced_ms.saturating_add(self.config.frame_ms);
            self.silence_ms = 0;
        } else {
            self.silence_ms = self.silence_ms.saturating_add(self.config.frame_ms);
        }
    }

    fn finalize_utterance(&mut self, matches_speculative_draft: bool) -> Vec<VadEvent> {
        let meets_min = self.voiced_ms >= self.config.min_speech_ms;
        let mut audio = std::mem::take(&mut self.utterance_pcm);
        self.reset();
        if !meets_min {
            audio.fill(0.0);
            return vec![VadEvent::SpeechDiscarded];
        }
        vec![VadEvent::UtteranceFinalized {
            audio,
            matches_speculative_draft,
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_vad_emits_start_draft_and_clean_finalize() {
        let mut tracker = SpeculativeVadTracker::new(VadConfig {
            speech_threshold: 0.5,
            speculative_pause_ms: 96,
            commit_silence_ms: 192,
            min_speech_ms: 64,
            max_utterance_ms: 5_000,
            frame_ms: 32,
        });
        let voiced = vec![0.3_f32; 8];
        let silent = vec![0.0_f32; 8];
        let steps = [
            (&silent, 0.05),
            (&voiced, 0.9),
            (&voiced, 0.85),
            (&silent, 0.05),
            (&silent, 0.05),
            (&silent, 0.05),
            (&silent, 0.05),
            (&silent, 0.05),
            (&silent, 0.05),
        ];
        let mut events = Vec::new();
        for (frame, prob) in steps {
            events.extend(tracker.push_frame(frame, prob));
        }
        assert!(matches!(
            events.as_slice(),
            [
                VadEvent::SpeechStarted,
                VadEvent::SpeculativeDraftReady(_),
                VadEvent::UtteranceFinalized {
                    matches_speculative_draft: true,
                    ..
                }
            ]
        ));
        assert!(!tracker.is_active());
    }

    #[test]
    fn resuming_speech_after_speculative_pause_invalidates_draft() {
        let mut tracker = SpeculativeVadTracker::new(VadConfig {
            speculative_pause_ms: 64,
            commit_silence_ms: 128,
            min_speech_ms: 32,
            frame_ms: 32,
            ..VadConfig::default()
        });
        let voiced = vec![0.4_f32; 4];
        let silent = vec![0.0_f32; 4];

        let _ = tracker.push_frame(&voiced, 0.9);
        let _ = tracker.push_frame(&silent, 0.0);
        let draft = tracker.push_frame(&silent, 0.0);
        assert!(matches!(
            draft.as_slice(),
            [VadEvent::SpeculativeDraftReady(_)]
        ));

        // User resumes speaking -> SpeechResumed
        assert_eq!(
            tracker.push_frame(&voiced, 0.95),
            vec![VadEvent::SpeechResumed]
        );
        assert!(tracker.is_active());
    }

    #[test]
    fn rms_vad_distinguishes_silence_from_voice_signal() {
        let mut vad = RmsVad::default();
        let quiet = vec![0.0_f32; VAD_FRAME_SAMPLES];
        let loud = vec![0.2_f32; VAD_FRAME_SAMPLES];
        assert!(vad.speech_probability(&quiet).expect("quiet") < 0.05);
        assert!(vad.speech_probability(&loud).expect("loud") > 0.8);
    }
}
