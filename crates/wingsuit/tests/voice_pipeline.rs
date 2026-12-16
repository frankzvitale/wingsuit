//! Offline deterministic tests for the RAM-only local voice pipeline, speculative VAD
//! transcription, speech-onset speculative capture, and hands-free daemon voice controls.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{oneshot, watch};
use wingsuit::daemon::{ControlRequest, DaemonServer, send_control_request};
use wingsuit::voice::{
    AsrEngine, AudioRingBuffer, AudioSource, LocalVoicePipeline, RmsVad, SpeculativeScreenCapture,
    SpeechSignal, VadConfig, VoiceDirective, VoiceDirectiveSource,
};
use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MouseButton,
    OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate, ScreenCapture,
    Session, TurnRequest, TurnResponse, ViewportPoint, ViewportRect, VoiceInput,
};

struct ScriptedAudioSource {
    chunks: VecDeque<Vec<f32>>,
}

impl ScriptedAudioSource {
    fn new(chunks: Vec<Vec<f32>>) -> Self {
        Self {
            chunks: chunks.into(),
        }
    }
}

impl AudioSource for ScriptedAudioSource {
    fn drain_into(&mut self, buffer: &mut AudioRingBuffer) -> Result<usize, PortError> {
        let Some(chunk) = self.chunks.pop_front() else {
            return Ok(0);
        };
        let len = chunk.len();
        buffer.push_samples(&chunk);
        Ok(len)
    }
}

struct CountingAsr {
    calls: Arc<AtomicUsize>,
    replies: VecDeque<String>,
}

impl CountingAsr {
    fn new(replies: Vec<&str>, calls: Arc<AtomicUsize>) -> Self {
        Self {
            calls,
            replies: replies.into_iter().map(str::to_owned).collect(),
        }
    }
}

impl AsrEngine for CountingAsr {
    fn transcribe(&mut self, _samples_16k: &[f32]) -> Result<String, PortError> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        Ok(self.replies.pop_front().unwrap_or_default())
    }
}

fn voiced_frame(len: usize) -> Vec<f32> {
    vec![0.25_f32; len]
}

fn silent_frame(len: usize) -> Vec<f32> {
    vec![0.0_f32; len]
}

#[test]
fn speculative_vad_reuses_draft_without_second_asr_pass() {
    let frame_len = 64;
    let calls = Arc::new(AtomicUsize::new(0));
    let source = ScriptedAudioSource::new(vec![
        voiced_frame(frame_len),
        voiced_frame(frame_len),
        // 2 silent frames -> speculative draft ready
        silent_frame(frame_len),
        silent_frame(frame_len),
        // 2 more silent frames -> commit silence reached cleanly
        silent_frame(frame_len),
        silent_frame(frame_len),
    ]);
    let vad = RmsVad::new(frame_len, 10.0);
    let asr = CountingAsr::new(vec!["open terminal"], Arc::clone(&calls));
    let config = VadConfig {
        speech_threshold: 0.5,
        speculative_pause_ms: 64,
        commit_silence_ms: 128,
        min_speech_ms: 64,
        max_utterance_ms: 5_000,
        frame_ms: 32,
    };
    let signal = SpeechSignal::new();
    let mut pipeline = LocalVoicePipeline::new(source, vad, asr, config, Arc::clone(&signal));
    let early: Vec<_> = (0..4)
        .filter_map(|_| pipeline.poll_directive().expect("poll"))
        .collect();
    assert_eq!(early, Vec::<VoiceDirective>::new());
    assert_eq!(
        (
            signal.onset_epoch(),
            signal.is_speaking(),
            calls.load(Ordering::Acquire)
        ),
        (1, true, 1)
    );

    // Step through remaining commit silence -> emits cached speculative transcript with ZERO extra ASR calls.
    let _ = pipeline.poll_directive().expect("poll");
    let directive = pipeline.poll_directive().expect("poll final");
    assert_eq!(
        directive,
        Some(VoiceDirective::Instruction("open terminal".into()))
    );
    assert_eq!(
        (calls.load(Ordering::Acquire), signal.is_speaking()),
        (1, false)
    );
}

#[test]
fn resuming_speech_discards_speculative_draft_and_retranscribes_full_utterance() {
    let frame_len = 64;
    let calls = Arc::new(AtomicUsize::new(0));
    let source = ScriptedAudioSource::new(vec![
        voiced_frame(frame_len),
        voiced_frame(frame_len),
        silent_frame(frame_len),
        silent_frame(frame_len), // speculative draft #1
        voiced_frame(frame_len), // speech resumes -> discards draft #1
        silent_frame(frame_len),
        silent_frame(frame_len), // speculative draft #2
        silent_frame(frame_len),
        silent_frame(frame_len), // finalize -> commits draft #2
    ]);
    let vad = RmsVad::new(frame_len, 10.0);
    let asr = CountingAsr::new(vec!["open", "open settings"], Arc::clone(&calls));
    let config = VadConfig {
        speech_threshold: 0.5,
        speculative_pause_ms: 64,
        commit_silence_ms: 128,
        min_speech_ms: 64,
        max_utterance_ms: 5_000,
        frame_ms: 32,
    };
    let mut pipeline = LocalVoicePipeline::new(source, vad, asr, config, SpeechSignal::new());

    let mut emitted = None;
    for _ in 0..10 {
        if let Some(text) = pipeline.poll_instruction().expect("poll_instruction") {
            emitted = Some(text);
            break;
        }
    }
    assert_eq!(emitted.as_deref(), Some("open settings"));
    assert_eq!(calls.load(Ordering::Acquire), 2);
}

struct CountingCapture {
    calls: Arc<AtomicUsize>,
    next_damage: Arc<Mutex<Vec<ViewportRect>>>,
}

impl ScreenCapture for CountingCapture {
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        let count = self.calls.fetch_add(1, Ordering::AcqRel);
        let damage = self
            .next_damage
            .lock()
            .map_or_default(|guard| guard.clone());
        Ok(Frame {
            width: 1280,
            height: 720,
            timestamp_ms: (count as u64 + 1) * 100,
            encoded_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
            mime_type: "image/jpeg".into(),
            cursor: None,
            damage,
        })
    }
}

#[test]
fn speculative_capture_reuses_undamaged_frame_and_refreshes_on_video_damage() {
    let calls = Arc::new(AtomicUsize::new(0));
    let damage = Arc::new(Mutex::new(Vec::<ViewportRect>::new()));
    let signal = SpeechSignal::new();
    let mut capture = SpeculativeScreenCapture::new(
        CountingCapture {
            calls: Arc::clone(&calls),
            next_damage: Arc::clone(&damage),
        },
        Arc::clone(&signal),
        Duration::from_secs(5),
    );

    // 1. Speech onset with clean screen -> prefetches once and reuses on next_frame().
    signal.mark_speech_started();
    assert!(
        capture
            .maybe_prefetch_on_speech_onset()
            .expect("prefetch 1")
    );
    assert_eq!(calls.load(Ordering::Acquire), 1);
    let _frame1 = capture.next_frame().expect("reuse cached frame");
    assert_eq!(calls.load(Ordering::Acquire), 1);

    // 2. Speech onset with SPA_META_VideoDamage -> discards speculative frame and recaptures.
    if let Ok(mut guard) = damage.lock() {
        guard.push(ViewportRect::new(10, 10, 200, 200).expect("rect"));
    }
    signal.mark_speech_started();
    assert!(
        capture
            .maybe_prefetch_on_speech_onset()
            .expect("prefetch 2")
    );
    assert_eq!(calls.load(Ordering::Acquire), 2);
    let _frame2 = capture.next_frame().expect("fresh frame on damage");
    assert_eq!(calls.load(Ordering::Acquire), 3);
}

type VoiceEventQueue = Arc<Mutex<VecDeque<(bool, Option<VoiceDirective>)>>>;

struct QueueVoiceSource {
    events: VoiceEventQueue,
    speaking: bool,
}

impl VoiceDirectiveSource for QueueVoiceSource {
    fn poll_directive(&mut self) -> Result<Option<VoiceDirective>, PortError> {
        let mut guard = self
            .events
            .lock()
            .map_err(|_| PortError::new("voice", "lock"))?;
        let Some((speaking, directive)) = guard.pop_front() else {
            return Ok(None);
        };
        self.speaking = speaking;
        Ok(directive)
    }

    fn is_speaking(&self) -> bool {
        self.speaking
    }
}

struct RiskyInference;

impl InferenceBackend for RiskyInference {
    fn plan_turn(&mut self, _request: &TurnRequest) -> Result<TurnResponse, PortError> {
        Ok(TurnResponse {
            steps: vec![ProposedStep {
                call_id: Some("call_risk".into()),
                tool_name: Some("click_at".into()),
                action: DesktopAction::Click {
                    at: ViewportPoint::CENTER,
                    button: MouseButton::Left,
                },
                intent: "Click Delete Account".into(),
                provider_safety: ProviderSafetyHint::RequireConfirmation {
                    explanation: "Destructive action".into(),
                },
            }],
            annotations: vec![],
            message: None,
        })
    }
}

struct RecordingActuator(Arc<Mutex<Vec<DesktopAction>>>);

impl InputActuator for RecordingActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        if let Ok(mut guard) = self.0.lock() {
            guard.push(action.clone());
        }
        Ok(())
    }
}

struct RecordingOverlay(Arc<Mutex<Vec<Vec<Annotation>>>>);

impl OverlaySurface for RecordingOverlay {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        if let Ok(mut guard) = self.0.lock() {
            guard.push(annotations.to_vec());
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        Ok(())
    }
}

fn temp_socket_path(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wingsuit-voice-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{label}.sock"))
}

#[tokio::test]
async fn daemon_voice_handles_listening_confirm_and_hands_free_stop() {
    let socket = temp_socket_path("voice-confirm-stop");
    let _ = std::fs::remove_file(&socket);

    let voice_events = Arc::new(Mutex::new(VecDeque::from([
        (true, None),
        (
            false,
            Some(VoiceDirective::Instruction("delete test item".into())),
        ),
    ])));
    let executed = Arc::new(Mutex::new(Vec::new()));
    let overlay_frames = Arc::new(Mutex::new(Vec::new()));
    let capture_calls = Arc::new(AtomicUsize::new(0));
    let signal = SpeechSignal::new();
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let capture = SpeculativeScreenCapture::new(
        CountingCapture {
            calls: Arc::clone(&capture_calls),
            next_damage: Arc::new(Mutex::new(Vec::new())),
        },
        Arc::clone(&signal),
        Duration::from_secs(5),
    );
    let session = Session::new(ArmingMode::Armed, SafetyGate::conservative());
    let mut server = DaemonServer::bind_with_cancel(
        socket.clone(),
        session,
        capture,
        RiskyInference,
        RecordingActuator(Arc::clone(&executed)),
        RecordingOverlay(Arc::clone(&overlay_frames)),
        cancel_tx,
    )
    .expect("bind daemon")
    .with_voice_source(Box::new(QueueVoiceSource {
        events: Arc::clone(&voice_events),
        speaking: false,
    }))
    .with_speech_onset_hook(move |cap| {
        signal.mark_speech_started();
        let _ = cap.maybe_prefetch_on_speech_onset();
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let task = tokio::spawn(async move { server.serve_until(shutdown_rx).await });

    // Wait for voice instruction to hit awaiting_confirmation.
    let mut saw_confirm = false;
    for _ in 0..40 {
        let status = send_control_request(&socket, &ControlRequest::Status)
            .await
            .expect("status");
        if status.state == "awaiting_confirmation" {
            saw_confirm = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        saw_confirm,
        "voice instruction should reach awaiting_confirmation"
    );

    // Speak "confirm" -> executes the gated action!
    if let Ok(mut guard) = voice_events.lock() {
        guard.push_back((false, Some(VoiceDirective::Confirm)));
    }
    let mut saw_executed = false;
    for _ in 0..40 {
        if executed.lock().map_or(0, |g| g.len()) == 1 {
            saw_executed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(saw_executed, "spoken confirm should execute gated action");

    // Speak "stop" -> immediately sets cancel_rx and pauses by takeover!
    if let Ok(mut guard) = voice_events.lock() {
        guard.push_back((false, Some(VoiceDirective::Abort)));
    }
    let mut saw_paused = false;
    for _ in 0..40 {
        let status = send_control_request(&socket, &ControlRequest::Status)
            .await
            .expect("status after stop");
        if status.state == "paused_by_takeover" && *cancel_rx.borrow() {
            saw_paused = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(saw_paused, "spoken stop must trigger takeover + cancel_rx");

    // Verify listening badge rendered and speculative capture ran only once for the spoken turn.
    let saw_listening = overlay_frames.lock().is_ok_and(|frames| {
        frames
            .iter()
            .flatten()
            .any(|ann| matches!(ann, Annotation::TextBanner { text } if text.contains("listening")))
    });
    assert!(saw_listening, "speech onset should show listening badge");
    assert_eq!(capture_calls.load(Ordering::Acquire), 1);

    let _ = shutdown_tx.send(());
    task.await.expect("join").expect("daemon clean shutdown");
    let _ = std::fs::remove_file(&socket);
}
