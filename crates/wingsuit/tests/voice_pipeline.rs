//! Offline deterministic tests for the RAM-only local voice pipeline, speculative VAD
//! transcription, speech-onset speculative capture, and hands-free daemon voice controls.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{oneshot, watch};
use wingsuit::daemon::{ControlRequest, DaemonServer, send_control_request};
use wingsuit::voice::{
    AsrEngine, AudioRingBuffer, AudioSource, LocalVoicePipeline, RmsVad, SpeculativeScreenCapture,
    SpeechSignal, VadConfig, VadEvent, VoiceDirective, VoiceDirectiveSource,
};
use wingsuit_core::{
    Annotation, ArmingMode, DesktopAction, Frame, InferenceBackend, InputActuator, MouseButton,
    OverlaySurface, PortError, ProposedStep, ProviderSafetyHint, SafetyGate, ScreenCapture,
    Session, SessionActivity, TurnRequest, TurnResponse, ViewportPoint, ViewportRect, VoiceInput,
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
fn debug_redacts_voice_directive_and_vad_event_audio() {
    let dir = VoiceDirective::Instruction("secret bank passcode 4242".into());
    let dir_dbg = format!("{dir:?}");
    assert!(!dir_dbg.contains("secret bank"));
    assert!(dir_dbg.contains("<redacted>"));

    let draft = VadEvent::SpeculativeDraftReady(vec![0.123_456, -0.987_654]);
    let draft_dbg = format!("{draft:?}");
    assert!(!draft_dbg.contains("0.123456"));
    assert!(draft_dbg.contains("samples: 2"));
}

#[test]
fn short_click_below_min_speech_resets_signal_without_running_asr() {
    let frame_len = 64;
    let calls = Arc::new(AtomicUsize::new(0));
    let source = ScriptedAudioSource::new(vec![
        voiced_frame(frame_len), // 32 ms (< min_speech_ms=64)
        silent_frame(frame_len),
        silent_frame(frame_len), // 64 ms pause -> SpeechDiscarded
    ]);
    let vad = RmsVad::new(frame_len, 10.0);
    let asr = CountingAsr::new(vec!["should not run"], Arc::clone(&calls));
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

    assert_eq!(pipeline.poll_directive().expect("voiced"), None);
    assert!(signal.is_speaking());
    let _ = pipeline.poll_directive().expect("silent 1");
    let _ = pipeline.poll_directive().expect("silent 2");
    assert_eq!(
        (
            signal.is_speaking(),
            pipeline.is_speaking(),
            calls.load(Ordering::Acquire)
        ),
        (false, false, 0)
    );
}

#[test]
fn speculative_capture_reuses_unchanged_epoch_and_refreshes_on_damage_or_ttl() {
    let calls = Arc::new(AtomicUsize::new(0));
    let damage = Arc::new(Mutex::new(vec![
        ViewportRect::new(10, 10, 200, 200).expect("rect"),
    ]));
    let signal = SpeechSignal::new();
    let damage_epoch = Arc::new(AtomicU64::new(7));
    let mut capture = SpeculativeScreenCapture::new(
        CountingCapture {
            calls: Arc::clone(&calls),
            next_damage: Arc::clone(&damage),
        },
        Arc::clone(&signal),
        Arc::clone(&damage_epoch),
        Duration::from_secs(5),
    );

    // 1. Even if onset frame carried prior damage, static screen (same damage_epoch) reuses cache!
    signal.mark_speech_started();
    assert!(
        capture
            .maybe_prefetch_on_speech_onset()
            .expect("prefetch 1")
    );
    let _ = capture.next_frame().expect("reuse cached frame");
    assert_eq!(calls.load(Ordering::Acquire), 1);

    // 2. Post-onset PipeWire frame updates damage_epoch -> discards cache and recaptures.
    signal.mark_speech_started();
    let _ = capture
        .maybe_prefetch_on_speech_onset()
        .expect("prefetch 2");
    damage_epoch.fetch_add(1, Ordering::AcqRel);
    let _ = capture
        .next_frame()
        .expect("fresh frame on post-onset damage");
    assert_eq!(calls.load(Ordering::Acquire), 3);

    // 3. Expired TTL (Duration::ZERO) also forces a fresh recapture.
    let mut zero_ttl = SpeculativeScreenCapture::new(
        CountingCapture {
            calls: Arc::clone(&calls),
            next_damage: Arc::clone(&damage),
        },
        Arc::clone(&signal),
        damage_epoch,
        Duration::ZERO,
    );
    signal.mark_speech_started();
    let _ = zero_ttl
        .maybe_prefetch_on_speech_onset()
        .expect("prefetch 3");
    let _ = zero_ttl.next_frame().expect("fresh frame after ttl");
    assert_eq!(calls.load(Ordering::Acquire), 5);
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

struct RecordingOverlay {
    rendered: Arc<Mutex<Vec<Vec<Annotation>>>>,
    clears: Arc<AtomicUsize>,
    activities: Arc<Mutex<Vec<SessionActivity>>>,
}

impl OverlaySurface for RecordingOverlay {
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        if let Ok(mut guard) = self.rendered.lock() {
            guard.push(annotations.to_vec());
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<(), PortError> {
        self.clears.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
        if let Ok(mut guard) = self.activities.lock() {
            guard.push(activity);
        }
        Ok(())
    }
}

async fn wait_for_state(socket: &std::path::Path, expected: &str) -> bool {
    for _ in 0..40 {
        if let Ok(status) = send_control_request(socket, &ControlRequest::Status).await
            && status.state == expected
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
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
    let overlay_clears = Arc::new(AtomicUsize::new(0));
    let overlay_activities = Arc::new(Mutex::new(Vec::new()));
    let capture_calls = Arc::new(AtomicUsize::new(0));
    let signal = SpeechSignal::new();
    let damage_epoch = Arc::new(AtomicU64::new(0));
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let capture = SpeculativeScreenCapture::new(
        CountingCapture {
            calls: Arc::clone(&capture_calls),
            next_damage: Arc::new(Mutex::new(Vec::new())),
        },
        Arc::clone(&signal),
        damage_epoch,
        Duration::from_secs(5),
    );
    let session = Session::new(ArmingMode::Armed, SafetyGate::conservative());
    let mut server = DaemonServer::bind_with_cancel(
        socket.clone(),
        session,
        capture,
        RiskyInference,
        RecordingActuator(Arc::clone(&executed)),
        RecordingOverlay {
            rendered: Arc::clone(&overlay_frames),
            clears: Arc::clone(&overlay_clears),
            activities: Arc::clone(&overlay_activities),
        },
        cancel_tx,
    )
    .expect("bind daemon")
    .with_voice_source(Box::new(QueueVoiceSource {
        events: Arc::clone(&voice_events),
        speaking: false,
    }))
    .with_speech_capture_hook(move |cap, prefetch| {
        if prefetch {
            signal.mark_speech_started();
            let _ = cap.maybe_prefetch_on_speech_onset();
        } else {
            cap.invalidate();
        }
    });

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let task = tokio::spawn(async move { server.serve_until(shutdown_rx).await });

    assert!(wait_for_state(&socket, "awaiting_confirmation").await);

    // Speak "confirm" -> executes the gated action!
    if let Ok(mut guard) = voice_events.lock() {
        guard.push_back((false, Some(VoiceDirective::Confirm)));
    }
    assert!(wait_for_state(&socket, "idle").await);
    assert_eq!(executed.lock().map_or(0, |g| g.len()), 1);

    // Speak "stop" -> immediately sets cancel_rx and pauses by takeover!
    if let Ok(mut guard) = voice_events.lock() {
        guard.push_back((false, Some(VoiceDirective::Abort)));
    }
    assert!(wait_for_state(&socket, "paused_by_takeover").await);
    assert!(*cancel_rx.borrow());

    // Speak "resume", then another risky instruction, then "deny", then dropped noise click!
    if let Ok(mut guard) = voice_events.lock() {
        guard.push_back((false, Some(VoiceDirective::Resume)));
        guard.push_back((
            false,
            Some(VoiceDirective::Instruction("delete second item".into())),
        ));
        guard.push_back((false, Some(VoiceDirective::Deny)));
        guard.push_back((true, None));
        guard.push_back((false, None));
    }
    assert!(wait_for_state(&socket, "idle").await);
    // Allow trailing noise-drop SpeechEnded tick to run.
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert_eq!(executed.lock().map_or(0, |g| g.len()), 1);
    assert!(overlay_clears.load(Ordering::Acquire) >= 1);

    let activities = overlay_activities
        .lock()
        .expect("overlay activities lock")
        .clone();
    assert!(
        activities.contains(&SessionActivity::Listening),
        "speech onset should set Listening activity: {activities:?}"
    );
    assert!(
        activities
            .windows(2)
            .any(|pair| pair == [SessionActivity::Listening, SessionActivity::Idle]),
        "speech end should return activity from Listening to Idle: {activities:?}"
    );

    let _ = shutdown_tx.send(());
    task.await.expect("join").expect("daemon clean shutdown");
    let _ = std::fs::remove_file(&socket);
}
