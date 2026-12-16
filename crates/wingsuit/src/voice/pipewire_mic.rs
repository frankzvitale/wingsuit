//! PipeWire 16 kHz mono `f32` microphone capture stream feeding directly into a bounded RAM buffer.
//!
//! Never writes audio samples to disk; closes the PipeWire loop cleanly on [`Drop`].

use std::fmt;
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use pipewire as pw;
use pw::context::ContextBox;
use pw::main_loop::MainLoopRc;
use pw::properties::properties;
use pw::spa::param::audio::{AudioFormat, AudioInfoRaw};
use pw::spa::param::format::{MediaSubtype, MediaType};
use pw::spa::pod::Pod;
use pw::spa::pod::serialize::PodSerializer;
use pw::spa::utils::Direction;
use pw::stream::{StreamBox, StreamFlags, StreamState};
use tracing::{debug, warn};
use wingsuit_core::PortError;

use crate::voice::ring_buffer::{
    AudioRingBuffer, DEFAULT_RING_BUFFER_SAMPLES, VOICE_SAMPLE_RATE_HZ,
};

/// Narrow seam producing mono 16 kHz `f32` PCM samples into an [`AudioRingBuffer`].
pub trait AudioSource {
    /// Drains any newly captured samples into `buffer`, returning the sample count appended.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the underlying microphone stream failed or disconnected.
    fn drain_into(&mut self, buffer: &mut AudioRingBuffer) -> Result<usize, PortError>;
}

struct SharedMicBuffer {
    ring: AudioRingBuffer,
    error: Option<String>,
    closed: bool,
}

/// Live PipeWire microphone capture stream (16 kHz mono `f32` PCM, strictly in RAM).
pub struct PipeWireMicCapture {
    shared: Arc<Mutex<SharedMicBuffer>>,
    quit_tx: Option<pw::channel::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl fmt::Debug for PipeWireMicCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipeWireMicCapture").finish_non_exhaustive()
    }
}

impl Drop for PipeWireMicCapture {
    fn drop(&mut self) {
        if let Some(tx) = self.quit_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if let Ok(mut guard) = self.shared.lock() {
            guard.ring.clear_and_zeroize();
        }
    }
}

impl PipeWireMicCapture {
    /// Connects to the default PipeWire audio input source at 16 kHz mono `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the PipeWire microphone worker thread cannot start.
    pub fn connect() -> Result<Self, PortError> {
        let shared = Arc::new(Mutex::new(SharedMicBuffer {
            ring: AudioRingBuffer::new(DEFAULT_RING_BUFFER_SAMPLES),
            error: None,
            closed: false,
        }));
        let (quit_tx, quit_rx) = pw::channel::channel::<()>();
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("wingsuit-pw-mic".into())
            .spawn(move || {
                if let Err(err) = run_mic_loop(&worker_shared, quit_rx) {
                    record_mic_error(&worker_shared, err.to_string());
                }
            })
            .map_err(|err| PortError::new("voice", format!("spawn pipewire mic thread: {err}")))?;

        Ok(Self {
            shared,
            quit_tx: Some(quit_tx),
            worker: Some(worker),
        })
    }
}

impl AudioSource for PipeWireMicCapture {
    fn drain_into(&mut self, buffer: &mut AudioRingBuffer) -> Result<usize, PortError> {
        let mut temp = {
            let mut guard = self
                .shared
                .lock()
                .map_err(|_| PortError::new("voice", "microphone buffer lock poisoned"))?;
            if let Some(err) = guard.error.as_ref() {
                return Err(PortError::new("voice", err.clone()));
            }
            if guard.closed && guard.ring.is_empty() {
                return Err(PortError::new("voice", "PipeWire microphone stream closed"));
            }
            let mut temp = Vec::with_capacity(guard.ring.len());
            guard.ring.drain_into(&mut temp);
            temp
        };
        let count = temp.len();
        buffer.push_samples(&temp);
        temp.fill(0.0);
        Ok(count)
    }
}

fn record_mic_error(shared: &Arc<Mutex<SharedMicBuffer>>, message: String) {
    if let Ok(mut guard) = shared.lock() {
        guard.error = Some(message);
        guard.closed = true;
    }
}

fn run_mic_loop(
    shared: &Arc<Mutex<SharedMicBuffer>>,
    quit_rx: pw::channel::Receiver<()>,
) -> Result<(), PortError> {
    pw::init();
    let mainloop = MainLoopRc::new(None)
        .map_err(|err| PortError::new("voice", format!("PipeWire MainLoop init failed: {err}")))?;
    let context = ContextBox::new(mainloop.loop_(), None)
        .map_err(|err| PortError::new("voice", format!("PipeWire Context init failed: {err}")))?;
    let core = context
        .connect(None)
        .map_err(|err| PortError::new("voice", format!("PipeWire connect failed: {err}")))?;

    let stream = StreamBox::new(
        &core,
        "wingsuit-voice-mic",
        properties! {
            *pw::keys::MEDIA_TYPE => "Audio",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Communication",
        },
    )
    .map_err(|err| {
        PortError::new(
            "voice",
            format!("PipeWire audio stream create failed: {err}"),
        )
    })?;

    let loop_for_quit = mainloop.clone();
    let _quit_attach = quit_rx.attach(mainloop.loop_(), move |()| {
        loop_for_quit.quit();
    });

    let shared_for_state = Arc::clone(shared);
    let shared_for_process = Arc::clone(shared);
    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |_, (), old, new| {
            debug!(?old, ?new, "PipeWire microphone stream state changed");
            if let StreamState::Error(msg) = new {
                warn!(error = msg, "PipeWire microphone stream error");
                record_mic_error(&shared_for_state, format!("PipeWire mic error: {msg}"));
            }
        })
        .process(move |stream, ()| {
            process_mic_buffer(stream, &shared_for_process);
        })
        .register()
        .map_err(|err| PortError::new("voice", format!("register PipeWire mic listener: {err}")))?;

    let pod_bytes = serialize_audio_format_pod()?;
    let pod = Pod::from_bytes(&pod_bytes)
        .ok_or_else(|| PortError::new("voice", "failed constructing PipeWire audio format pod"))?;
    let mut params = [pod];
    stream
        .connect(
            Direction::Input,
            None,
            StreamFlags::AUTOCONNECT | StreamFlags::MAP_BUFFERS,
            &mut params,
        )
        .map_err(|err| PortError::new("voice", format!("connect PipeWire mic stream: {err}")))?;

    mainloop.run();
    if let Ok(mut guard) = shared.lock() {
        guard.closed = true;
    }
    Ok(())
}

fn process_mic_buffer(stream: &pw::stream::Stream, shared: &Arc<Mutex<SharedMicBuffer>>) {
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let datas = buffer.datas_mut();
    let Some(data) = datas.first_mut() else {
        return;
    };
    let chunk_size = usize::try_from(data.chunk().size()).unwrap_or(0);
    let chunk_offset = usize::try_from(data.chunk().offset()).unwrap_or(0);
    let Some(raw) = data.data() else {
        return;
    };
    let end = chunk_offset.saturating_add(chunk_size).min(raw.len());
    let Some(slice) = raw.get(chunk_offset..end) else {
        return;
    };
    let samples = decode_f32_le_samples(slice);
    if samples.is_empty() {
        return;
    }
    if let Ok(mut guard) = shared.lock() {
        guard.ring.push_samples(&samples);
    }
}

/// Decodes little-endian `f32` PCM bytes into clamped `f32` samples.
pub fn decode_f32_le_samples(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|arr| {
            let sample = f32::from_le_bytes(*arr);
            if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

fn serialize_audio_format_pod() -> Result<Vec<u8>, PortError> {
    let mut audio_info = AudioInfoRaw::new();
    audio_info.set_format(AudioFormat::F32LE);
    audio_info.set_rate(VOICE_SAMPLE_RATE_HZ);
    audio_info.set_channels(1);

    let obj = pw::spa::pod::Object {
        type_: pw::spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: pw::spa::param::ParamType::EnumFormat.as_raw(),
        properties: vec![
            pw::spa::pod::Property::new(
                pw::spa::param::format::FormatProperties::MediaType.as_raw(),
                pw::spa::pod::Value::Id(pw::spa::utils::Id(MediaType::Audio.as_raw())),
            ),
            pw::spa::pod::Property::new(
                pw::spa::param::format::FormatProperties::MediaSubtype.as_raw(),
                pw::spa::pod::Value::Id(pw::spa::utils::Id(MediaSubtype::Raw.as_raw())),
            ),
            pw::spa::pod::Property::new(
                pw::spa::param::format::FormatProperties::AudioFormat.as_raw(),
                pw::spa::pod::Value::Id(pw::spa::utils::Id(audio_info.format().as_raw())),
            ),
            pw::spa::pod::Property::new(
                pw::spa::param::format::FormatProperties::AudioRate.as_raw(),
                pw::spa::pod::Value::Int(i32::try_from(audio_info.rate()).unwrap_or(16_000)),
            ),
            pw::spa::pod::Property::new(
                pw::spa::param::format::FormatProperties::AudioChannels.as_raw(),
                pw::spa::pod::Value::Int(i32::try_from(audio_info.channels()).unwrap_or(1)),
            ),
        ],
    };

    let mut out = Vec::new();
    PodSerializer::serialize(Cursor::new(&mut out), &pw::spa::pod::Value::Object(obj))
        .map_err(|err| PortError::new("voice", format!("serialize PipeWire audio pod: {err:?}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_f32_le_samples_clamps_and_sanitizes_non_finite_values() {
        let mut bytes = Vec::new();
        for v in [0.5_f32, -2.5_f32, f32::NAN, f32::INFINITY] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.push(0xAA); // trailing incomplete byte ignored cleanly
        let decoded = decode_f32_le_samples(&bytes);
        assert_eq!(decoded, vec![0.5, -1.0, 0.0, 0.0]);
    }
}
