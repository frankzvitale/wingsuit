//! Local RAM-only voice pipeline: PipeWire 16 kHz mic -> bounded ring buffer ->
//! speculative Silero/RMS VAD -> Parakeet TDT v3 ONNX (`ort`) -> hands-free voice directives.

pub mod asr;
pub mod models;
pub mod ort_runtime;
pub mod pipeline;
pub mod pipewire_mic;
pub mod ring_buffer;
pub mod vad;

pub use asr::{AsrEngine, ParakeetModelPaths, ParakeetTdtOrt, WINGSUIT_MODEL_DIR_ENV};
pub use models::{
    DECODER_JOINT_CANDIDATES, DEFAULT_VOICE_MODELS, ENCODER_CANDIDATES, FetchArtifactOutcome,
    FetchReport, ModelArtifact, ModelFileStatus, ModelStatusReport, SILERO_VAD_CANDIDATES,
    VOCAB_CANDIDATES, VoiceModelInventory, fetch_default_models, fetch_manifest_to_dir,
    find_model_artifact, model_status, model_status_in_dir, resolve_model_dir,
    resolve_model_dir_from,
};
pub use ort_runtime::{ORT_DYLIB_ENV, OrtRuntimeStatus, build_ort_session, probe_onnx_runtime};
pub use pipeline::{
    DEFAULT_SPECULATIVE_FRAME_TTL, LocalVoicePipeline, SpeculativeScreenCapture, SpeechSignal,
    VoiceDirective, VoiceDirectiveSource, parse_voice_directive,
};
pub use pipewire_mic::{AudioSource, PipeWireMicCapture};
pub use ring_buffer::{AudioRingBuffer, DEFAULT_RING_BUFFER_SAMPLES, VOICE_SAMPLE_RATE_HZ};
pub use vad::{
    RmsVad, SileroVadOrt, SpeculativeVadTracker, VAD_FRAME_MS, VAD_FRAME_SAMPLES, VadConfig,
    VadEngine, VadEvent,
};
