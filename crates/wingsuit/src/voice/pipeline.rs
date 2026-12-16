//! End-to-end RAM-only local voice pipeline:
//! PipeWire mic -> bounded ring buffer -> speculative VAD -> Parakeet TDT ASR -> voice directives,
//! paired with speculative frame capture on speech onset (`SPA_META_VideoDamage` aware).

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tracing::debug;
use wingsuit_core::{Frame, PortError, ScreenCapture, VoiceInput};

use crate::voice::asr::AsrEngine;
use crate::voice::pipewire_mic::AudioSource;
use crate::voice::ring_buffer::AudioRingBuffer;
use crate::voice::vad::{SpeculativeVadTracker, VadConfig, VadEngine, VadEvent};

/// Default TTL for a speculatively pre-captured desktop frame.
pub const DEFAULT_SPECULATIVE_FRAME_TTL: Duration = Duration::from_millis(2_500);

/// High-level directive parsed from a local voice transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceDirective {
    /// Hands-free approval of a pending `SafetyGate` confirmation.
    Confirm,
    /// Hands-free denial of a pending `SafetyGate` confirmation.
    Deny,
    /// Immediate takeover / abort kill switch (`"stop"`, `"abort"`, `"cancel"`, `"hands off"`).
    Abort,
    /// Resume from takeover pause (`"resume"`).
    Resume,
    /// Regular spoken user goal for the session loop.
    Instruction(String),
}

/// Classifies a transcribed voice utterance into a control command or regular instruction.
pub fn parse_voice_directive(transcript: &str) -> Option<VoiceDirective> {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = normalize_voice_command(trimmed);
    match normalized.as_str() {
        "confirm" | "approve" | "yes confirm" | "yes proceed" | "proceed" => {
            Some(VoiceDirective::Confirm)
        }
        "deny" | "reject" | "no deny" | "do not proceed" => Some(VoiceDirective::Deny),
        "stop" | "abort" | "cancel" | "hands off" | "stop now" => Some(VoiceDirective::Abort),
        "resume" | "continue" => Some(VoiceDirective::Resume),
        _ => Some(VoiceDirective::Instruction(trimmed.to_owned())),
    }
}

fn normalize_voice_command(raw: &str) -> String {
    raw.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch.is_whitespace() {
                ch.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Shared signal allowing the voice pipeline to notify the daemon and capture adapter
/// the instant the user starts speaking.
#[derive(Debug, Default)]
pub struct SpeechSignal {
    onset_epoch: AtomicU64,
    speaking: AtomicBool,
}

impl SpeechSignal {
    /// Creates an idle speech signal.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Marks speech onset and increments the monotonic epoch counter.
    pub fn mark_speech_started(&self) {
        self.speaking.store(true, Ordering::Release);
        self.onset_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Marks the end of an active utterance.
    pub fn mark_speech_ended(&self) {
        self.speaking.store(false, Ordering::Release);
    }

    /// Returns `true` while the user is currently speaking.
    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
    }

    /// Monotonic counter incremented on every [`VadEvent::SpeechStarted`].
    pub fn onset_epoch(&self) -> u64 {
        self.onset_epoch.load(Ordering::Acquire)
    }
}

/// Narrow daemon-side trait for polling voice directives and listening state.
pub trait VoiceDirectiveSource {
    /// Polls the microphone/VAD/ASR pipeline for the next completed [`VoiceDirective`].
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if audio capture, VAD, or ASR fails.
    fn poll_directive(&mut self) -> Result<Option<VoiceDirective>, PortError>;

    /// Returns `true` when speech is actively being captured.
    fn is_speaking(&self) -> bool;
}

/// RAM-only local voice pipeline wiring [`AudioSource`] -> [`SpeculativeVadTracker`] -> [`AsrEngine`].
pub struct LocalVoicePipeline<S, V, A> {
    source: S,
    ring: AudioRingBuffer,
    vad: V,
    asr: A,
    tracker: SpeculativeVadTracker,
    frame_scratch: Vec<f32>,
    speculative_transcript: Option<String>,
    pending_directives: Vec<VoiceDirective>,
    speech_signal: Arc<SpeechSignal>,
}

impl<S, V, A> fmt::Debug for LocalVoicePipeline<S, V, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalVoicePipeline")
            .field("ring", &self.ring)
            .field("tracker", &self.tracker)
            .field(
                "has_speculative_draft",
                &self.speculative_transcript.is_some(),
            )
            .finish_non_exhaustive()
    }
}

impl<S, V, A> LocalVoicePipeline<S, V, A>
where
    S: AudioSource,
    V: VadEngine,
    A: AsrEngine,
{
    /// Creates a new local voice pipeline with a shared [`SpeechSignal`].
    pub fn new(
        source: S,
        vad: V,
        asr: A,
        vad_config: VadConfig,
        speech_signal: Arc<SpeechSignal>,
    ) -> Self {
        let frame_size = vad.frame_size();
        Self {
            source,
            ring: AudioRingBuffer::default(),
            vad,
            asr,
            tracker: SpeculativeVadTracker::new(vad_config),
            frame_scratch: Vec::with_capacity(frame_size),
            speculative_transcript: None,
            pending_directives: Vec::new(),
            speech_signal,
        }
    }

    /// Returns the shared speech signal driven by this pipeline.
    pub fn speech_signal(&self) -> Arc<SpeechSignal> {
        Arc::clone(&self.speech_signal)
    }

    /// Drains newly arrived PCM frames and advances VAD + speculative ASR.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if audio source, VAD, or ASR returns an error.
    pub fn step(&mut self) -> Result<(), PortError> {
        let _ = self.source.drain_into(&mut self.ring)?;
        let frame_size = self.vad.frame_size();
        while self.ring.pop_frame(frame_size, &mut self.frame_scratch) {
            let prob = self.vad.speech_probability(&self.frame_scratch)?;
            let events = self.tracker.push_frame(&self.frame_scratch, prob);
            for event in events {
                self.handle_vad_event(event)?;
            }
        }
        Ok(())
    }

    fn handle_vad_event(&mut self, event: VadEvent) -> Result<(), PortError> {
        match event {
            VadEvent::SpeechStarted => {
                debug!("voice speech onset detected");
                self.speculative_transcript = None;
                self.speech_signal.mark_speech_started();
            }
            VadEvent::SpeculativeDraftReady(mut pcm) => {
                debug!(
                    samples = pcm.len(),
                    "running speculative ASR on speech pause"
                );
                let text = self.asr.transcribe(&pcm)?;
                pcm.fill(0.0);
                self.speculative_transcript = Some(text);
            }
            VadEvent::SpeechResumed => {
                debug!("speech resumed before commit; discarding speculative draft");
                self.speculative_transcript = None;
            }
            VadEvent::UtteranceFinalized {
                mut audio,
                matches_speculative_draft,
            } => {
                self.speech_signal.mark_speech_ended();
                self.vad.reset();
                let transcript =
                    self.resolve_final_transcript(&audio, matches_speculative_draft)?;
                audio.fill(0.0);
                if let Some(directive) = parse_voice_directive(&transcript) {
                    self.pending_directives.push(directive);
                }
            }
        }
        Ok(())
    }

    fn resolve_final_transcript(
        &mut self,
        audio: &[f32],
        matches_speculative_draft: bool,
    ) -> Result<String, PortError> {
        if matches_speculative_draft && let Some(draft) = self.speculative_transcript.take() {
            debug!("committing pre-computed speculative ASR transcript");
            return Ok(draft);
        }
        self.speculative_transcript = None;
        self.asr.transcribe(audio)
    }
}

impl<S, V, A> VoiceDirectiveSource for LocalVoicePipeline<S, V, A>
where
    S: AudioSource,
    V: VadEngine,
    A: AsrEngine,
{
    fn poll_directive(&mut self) -> Result<Option<VoiceDirective>, PortError> {
        self.step()?;
        if self.pending_directives.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.pending_directives.remove(0)))
    }

    fn is_speaking(&self) -> bool {
        self.tracker.is_active()
    }
}

impl<S, V, A> VoiceInput for LocalVoicePipeline<S, V, A>
where
    S: AudioSource,
    V: VadEngine,
    A: AsrEngine,
{
    fn poll_instruction(&mut self) -> Result<Option<String>, PortError> {
        let Some(directive) = self.poll_directive()? else {
            return Ok(None);
        };
        let text = match directive {
            VoiceDirective::Confirm => "confirm".into(),
            VoiceDirective::Deny => "deny".into(),
            VoiceDirective::Abort => "stop".into(),
            VoiceDirective::Resume => "resume".into(),
            VoiceDirective::Instruction(instr) => instr,
        };
        Ok(Some(text))
    }
}

/// [`ScreenCapture`] decorator that pre-captures a desktop frame on voice speech onset and
/// serves it immediately at utterance end unless `SPA_META_VideoDamage` invalidated the screen.
pub struct SpeculativeScreenCapture<C> {
    inner: C,
    signal: Arc<SpeechSignal>,
    ttl: Duration,
    last_prefetched_epoch: u64,
    cached: Option<(Instant, Frame)>,
}

impl<C> fmt::Debug for SpeculativeScreenCapture<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeculativeScreenCapture")
            .field("ttl_ms", &self.ttl.as_millis())
            .field("has_cached_frame", &self.cached.is_some())
            .finish_non_exhaustive()
    }
}

impl<C: ScreenCapture> SpeculativeScreenCapture<C> {
    /// Wraps `inner` with speculative speech-onset pre-capture driven by `signal`.
    pub fn new(inner: C, signal: Arc<SpeechSignal>, ttl: Duration) -> Self {
        Self {
            inner,
            signal,
            ttl,
            last_prefetched_epoch: 0,
            cached: None,
        }
    }

    /// Pre-captures one desktop frame if a new speech onset epoch has arrived.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the underlying capture adapter fails.
    pub fn maybe_prefetch_on_speech_onset(&mut self) -> Result<bool, PortError> {
        let epoch = self.signal.onset_epoch();
        if epoch == 0 || epoch == self.last_prefetched_epoch {
            return Ok(false);
        }
        let frame = self.inner.next_frame()?;
        self.last_prefetched_epoch = epoch;
        self.cached = Some((Instant::now(), frame));
        debug!(
            epoch,
            "speculatively captured desktop frame on speech onset"
        );
        Ok(true)
    }

    /// Invalidates any cached speculative frame (e.g., when compositor damage or takeover occurs).
    pub fn invalidate(&mut self) {
        self.cached = None;
    }

    /// Returns whether a valid, undamaged speculative frame is currently cached.
    fn take_fresh_cached(&mut self) -> Option<Frame> {
        let (captured_at, frame) = self.cached.take()?;
        let fresh = captured_at.elapsed() <= self.ttl;
        let undamaged = frame.damage.is_empty();
        if fresh && undamaged {
            Some(frame)
        } else {
            debug!(
                fresh,
                damage_count = frame.damage.len(),
                "discarding stale or damaged speculative frame"
            );
            None
        }
    }
}

impl<C: ScreenCapture> ScreenCapture for SpeculativeScreenCapture<C> {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        if let Some(frame) = self.take_fresh_cached() {
            debug!("serving speculatively pre-captured desktop frame");
            return Ok(frame);
        }
        self.inner.next_frame()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_directive_parser_recognizes_hands_free_safety_commands() {
        let cases = [
            ("Confirm!", Some(VoiceDirective::Confirm)),
            ("  yes, proceed. ", Some(VoiceDirective::Confirm)),
            ("deny", Some(VoiceDirective::Deny)),
            ("Hands off!", Some(VoiceDirective::Abort)),
            ("STOP", Some(VoiceDirective::Abort)),
            ("resume", Some(VoiceDirective::Resume)),
            (
                "Click the search bar",
                Some(VoiceDirective::Instruction("Click the search bar".into())),
            ),
            ("   ", None),
        ];
        for (input, expected) in cases {
            assert_eq!(parse_voice_directive(input), expected);
        }
    }
}
