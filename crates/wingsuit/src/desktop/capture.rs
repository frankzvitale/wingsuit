//! Wayland `xdg-desktop-portal` `ScreenCast` + PipeWire capture adapter (`SPA_DATA_MemFd`).
//!
//! Keeps at most one reusable raw compositor frame strictly in RAM and encodes JPEG lazily
//! only when [`ScreenCapture::next_frame`] is requested, avoiding per-vblank CPU overhead.

use std::io::Cursor;
use std::os::fd::OwnedFd;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ashpd::desktop::{
    CreateSessionOptions, PersistMode, Session as PortalSession,
    screencast::{
        CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType,
        StartCastOptions,
    },
};
use pipewire as pw;
use pw::context::ContextBox;
use pw::main_loop::MainLoopRc;
use pw::properties::properties;
use pw::spa::buffer::meta::{MetaCursor, MetaVideoDamage};
use pw::spa::param::format::{MediaSubtype, MediaType};
use pw::spa::param::format_utils::parse_format;
use pw::spa::param::video::{VideoFormat, VideoInfoRaw};
use pw::spa::pod::serialize::PodSerializer;
use pw::spa::pod::{ChoiceValue, Object, Pod, Property, PropertyFlags, Value};
use pw::spa::sys as spa_sys;
use pw::spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Direction, Fraction, Id, Rectangle};
use pw::stream::{Stream, StreamBox, StreamFlags, StreamState};
use tracing::{debug, instrument, warn};
use wingsuit_core::{Frame, PortError, ScreenCapture, ViewportPoint, ViewportRect};

use crate::desktop::frame_encode::{
    DEFAULT_JPEG_QUALITY, RawPixelFormat, encode_frame_jpeg, normalize_damage_rect, normalize_point,
};

const FRAME_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

struct RawFrame {
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: RawPixelFormat,
    timestamp_ms: u64,
    bytes: Vec<u8>,
    cursor: Option<ViewportPoint>,
    damage: Vec<ViewportRect>,
}

#[derive(Default)]
struct FrameSlot {
    raw: Option<RawFrame>,
    fresh: bool,
    closed: bool,
    error: Option<String>,
}

struct StreamFormatState {
    width: u32,
    height: u32,
    pixel_format: RawPixelFormat,
    started_at: Instant,
}

impl Default for StreamFormatState {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pixel_format: RawPixelFormat::Bgrx,
            started_at: Instant::now(),
        }
    }
}

/// Live `ScreenCapture` backed by `xdg-desktop-portal` `ScreenCast` and PipeWire.
pub struct WaylandScreenCapture {
    slot: Arc<(Mutex<FrameSlot>, Condvar)>,
    quit_tx: Option<pw::channel::Sender<()>>,
    worker: Option<JoinHandle<()>>,
    _portal_session: PortalSession<Screencast>,
}

impl std::fmt::Debug for WaylandScreenCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaylandScreenCapture")
            .finish_non_exhaustive()
    }
}

impl Drop for WaylandScreenCapture {
    fn drop(&mut self) {
        if let Some(tx) = self.quit_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl WaylandScreenCapture {
    /// Opens an `xdg-desktop-portal` `ScreenCast` session asynchronously and starts the PipeWire thread.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if portal negotiation fails, the user cancels selection,
    /// or the PipeWire worker thread cannot start.
    #[instrument(skip_all)]
    pub async fn connect() -> Result<Self, PortError> {
        let (portal_session, node_id, pw_fd) = open_portal_screencast().await?;
        let slot = Arc::new((Mutex::new(FrameSlot::default()), Condvar::new()));
        let (quit_tx, quit_rx) = pw::channel::channel::<()>();

        let worker_slot = Arc::clone(&slot);
        let worker = thread::Builder::new()
            .name("wingsuit-pipewire".into())
            .spawn(move || {
                if let Err(err) = run_pipewire_loop(pw_fd, node_id, &worker_slot, quit_rx) {
                    publish_error(&worker_slot, err.to_string());
                }
            })
            .map_err(|err| PortError::new("capture", format!("spawn pipewire thread: {err}")))?;

        Ok(Self {
            slot,
            quit_tx: Some(quit_tx),
            worker: Some(worker),
            _portal_session: portal_session,
        })
    }
}

impl ScreenCapture for WaylandScreenCapture {
    #[instrument(skip_all)]
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        let (lock, cvar) = &*self.slot;
        let mut guard = lock
            .lock()
            .map_err(|_| PortError::new("capture", "frame slot lock poisoned"))?;

        let deadline = Instant::now() + FRAME_WAIT_TIMEOUT;
        while guard.raw.is_none() && !guard.closed {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(PortError::new(
                    "capture",
                    "timed out waiting for PipeWire desktop frame",
                ));
            }
            let (next_guard, wait_res) = cvar
                .wait_timeout(guard, remaining)
                .map_err(|_| PortError::new("capture", "frame slot condvar poisoned"))?;
            guard = next_guard;
            if wait_res.timed_out() && guard.raw.is_none() {
                return Err(PortError::new(
                    "capture",
                    "timed out waiting for PipeWire desktop frame",
                ));
            }
        }

        if let Some(raw) = guard.raw.as_ref() {
            let encoded_bytes = encode_frame_jpeg(
                &raw.bytes,
                raw.width,
                raw.height,
                raw.stride,
                raw.pixel_format,
                DEFAULT_JPEG_QUALITY,
            )?;
            let frame = Frame {
                width: raw.width,
                height: raw.height,
                timestamp_ms: raw.timestamp_ms,
                encoded_bytes,
                mime_type: "image/jpeg".into(),
                cursor: raw.cursor,
                damage: raw.damage.clone(),
            };
            guard.fresh = false;
            return Ok(frame);
        }

        let reason = guard
            .error
            .clone()
            .unwrap_or_else(|| "PipeWire capture stream closed".into());
        Err(PortError::new("capture", reason))
    }
}

async fn open_portal_screencast() -> Result<(PortalSession<Screencast>, u32, OwnedFd), PortError> {
    let proxy = Screencast::new()
        .await
        .map_err(|err| PortError::new("capture", format!("ScreenCast portal init: {err}")))?;
    let session = proxy
        .create_session(CreateSessionOptions::default())
        .await
        .map_err(|err| PortError::new("capture", format!("create_session failed: {err}")))?;

    proxy
        .select_sources(
            &session,
            SelectSourcesOptions::default()
                .set_cursor_mode(CursorMode::METADATA)
                .set_sources(SourceType::MONITOR)
                .set_multiple(false)
                .set_persist_mode(PersistMode::Application),
        )
        .await
        .map_err(|err| PortError::new("capture", format!("select_sources failed: {err}")))?;

    let response = proxy
        .start(&session, None, StartCastOptions::default())
        .await
        .map_err(|err| PortError::new("capture", format!("ScreenCast start failed: {err}")))?
        .response()
        .map_err(|err| PortError::new("capture", format!("ScreenCast cancelled: {err}")))?;

    let stream = response
        .streams()
        .first()
        .ok_or_else(|| PortError::new("capture", "portal returned no PipeWire streams"))?;
    let node_id = stream.pipe_wire_node_id();

    let pw_fd = proxy
        .open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default())
        .await
        .map_err(|err| PortError::new("capture", format!("open_pipe_wire_remote failed: {err}")))?;

    Ok((session, node_id, pw_fd))
}

fn run_pipewire_loop(
    pw_fd: OwnedFd,
    node_id: u32,
    slot: &Arc<(Mutex<FrameSlot>, Condvar)>,
    quit_rx: pw::channel::Receiver<()>,
) -> Result<(), PortError> {
    pw::init();

    let mainloop = MainLoopRc::new(None)
        .map_err(|err| PortError::new("capture", format!("PipeWire MainLoopRc: {err}")))?;
    let context = ContextBox::new(mainloop.loop_(), None)
        .map_err(|err| PortError::new("capture", format!("PipeWire ContextBox: {err}")))?;
    let core = context
        .connect_fd(pw_fd, None)
        .map_err(|err| PortError::new("capture", format!("PipeWire connect_fd: {err}")))?;

    let stream = StreamBox::new(
        &core,
        "wingsuit-capture",
        properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
        },
    )
    .map_err(|err| PortError::new("capture", format!("PipeWire StreamBox: {err}")))?;

    let state_slot = Arc::clone(slot);
    let process_slot = Arc::clone(slot);
    let _listener = stream
        .add_local_listener_with_user_data(StreamFormatState::default())
        .state_changed(move |_stream, _fmt_state, old, new| {
            debug!(?old, ?new, "PipeWire capture stream state changed");
            if let StreamState::Error(msg) = new {
                warn!(error = %msg, "PipeWire capture stream entered error state");
                publish_error(&state_slot, format!("PipeWire stream error: {msg}"));
            }
        })
        .param_changed(on_param_changed)
        .process(move |stream, fmt_state| {
            on_process_frame(stream, fmt_state, &process_slot);
        })
        .register()
        .map_err(|err| PortError::new("capture", format!("stream listener register: {err}")))?;

    let format_bytes = build_video_format_pod()?;
    let Some(format_pod) = Pod::from_bytes(&format_bytes) else {
        return Err(PortError::new("capture", "failed to decode format SPA pod"));
    };

    stream
        .connect(
            Direction::Input,
            Some(node_id),
            StreamFlags::AUTOCONNECT | StreamFlags::MAP_BUFFERS,
            &mut [format_pod],
        )
        .map_err(|err| PortError::new("capture", format!("PipeWire stream connect: {err}")))?;

    let loop_weak = mainloop.downgrade();
    let _quit_watch = quit_rx.attach(mainloop.loop_(), move |()| {
        if let Some(ml) = loop_weak.upgrade() {
            ml.quit();
        }
    });

    mainloop.run();
    Ok(())
}

fn on_param_changed(stream: &Stream, state: &mut StreamFormatState, id: u32, param: Option<&Pod>) {
    let Some(param) = param else {
        return;
    };
    if id != spa_sys::SPA_PARAM_Format {
        return;
    }

    let Ok((MediaType::Video, MediaSubtype::Raw)) = parse_format(param) else {
        return;
    };
    let mut info = VideoInfoRaw::new();
    if info.parse(param).is_err() {
        return;
    }

    state.width = info.size().width;
    state.height = info.size().height;
    state.pixel_format = map_video_format(info.format());
    debug!(
        width = state.width,
        height = state.height,
        format = ?state.pixel_format,
        "PipeWire capture format negotiated"
    );

    if let Ok(params) = build_negotiation_pods() {
        let mut pods: Vec<&Pod> = params
            .iter()
            .filter_map(|bytes| Pod::from_bytes(bytes))
            .collect();
        if let Err(err) = stream.update_params(&mut pods) {
            warn!(error = %err, "PipeWire update_params failed");
        }
    }
}

fn on_process_frame(
    stream: &Stream,
    state: &mut StreamFormatState,
    slot: &Arc<(Mutex<FrameSlot>, Condvar)>,
) {
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    if state.width == 0 || state.height == 0 {
        return;
    }

    let cursor = extract_cursor(&buffer, state.width, state.height);
    let damage = extract_damage(&buffer, state.width, state.height);
    let Some((raw, stride)) = extract_raw_slice(&mut buffer, state.width) else {
        return;
    };

    let timestamp_ms = u64::try_from(state.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    publish_raw_frame(slot, state, raw, stride, timestamp_ms, cursor, damage);
}

fn extract_raw_slice<'a>(
    buffer: &'a mut pw::buffer::Buffer<'_>,
    width: u32,
) -> Option<(&'a [u8], usize)> {
    let data = buffer.datas_mut().first_mut()?;
    let chunk = data.chunk();
    let stride = usize::try_from(chunk.stride())
        .ok()
        .filter(|&s| s > 0)
        .unwrap_or_else(|| usize::try_from(width).unwrap_or(0).saturating_mul(4));
    let offset = usize::try_from(chunk.offset()).ok()?;
    let size = usize::try_from(chunk.size()).ok()?;
    let slice = data.data()?;
    let raw = slice.get(offset..offset.saturating_add(size))?;
    Some((raw, stride))
}

fn extract_cursor(
    buffer: &pw::buffer::Buffer<'_>,
    width: u32,
    height: u32,
) -> Option<ViewportPoint> {
    let meta = buffer.find_meta::<MetaCursor>()?;
    if !meta.is_valid() {
        return None;
    }
    let pos = meta.position();
    normalize_point(pos.x, pos.y, width, height)
}

fn extract_damage(buffer: &pw::buffer::Buffer<'_>, width: u32, height: u32) -> Vec<ViewportRect> {
    let Some(damage) = buffer.find_meta::<MetaVideoDamage>() else {
        return Vec::new();
    };
    damage
        .iter()
        .filter_map(|region| {
            let pos = region.position();
            let size = region.size();
            normalize_damage_rect(pos.x, pos.y, size.width, size.height, width, height)
        })
        .collect()
}

fn map_video_format(fmt: VideoFormat) -> RawPixelFormat {
    match fmt {
        VideoFormat::BGRA => RawPixelFormat::Bgra,
        VideoFormat::RGBx => RawPixelFormat::Rgbx,
        VideoFormat::RGBA => RawPixelFormat::Rgba,
        _ => RawPixelFormat::Bgrx,
    }
}

fn build_video_format_pod() -> Result<Vec<u8>, PortError> {
    let obj = Object {
        type_: spa_sys::SPA_TYPE_OBJECT_Format,
        id: spa_sys::SPA_PARAM_EnumFormat,
        properties: vec![
            Property {
                key: spa_sys::SPA_FORMAT_mediaType,
                flags: PropertyFlags::empty(),
                value: Value::Id(Id(spa_sys::SPA_MEDIA_TYPE_video)),
            },
            Property {
                key: spa_sys::SPA_FORMAT_mediaSubtype,
                flags: PropertyFlags::empty(),
                value: Value::Id(Id(spa_sys::SPA_MEDIA_SUBTYPE_raw)),
            },
            Property {
                key: spa_sys::SPA_FORMAT_VIDEO_format,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Id(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Enum {
                        default: Id(spa_sys::SPA_VIDEO_FORMAT_BGRx),
                        alternatives: vec![
                            Id(spa_sys::SPA_VIDEO_FORMAT_BGRx),
                            Id(spa_sys::SPA_VIDEO_FORMAT_BGRA),
                            Id(spa_sys::SPA_VIDEO_FORMAT_RGBx),
                            Id(spa_sys::SPA_VIDEO_FORMAT_RGBA),
                        ],
                    },
                ))),
            },
            Property {
                key: spa_sys::SPA_FORMAT_VIDEO_size,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Rectangle(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: Rectangle {
                            width: 1920,
                            height: 1080,
                        },
                        min: Rectangle {
                            width: 1,
                            height: 1,
                        },
                        max: Rectangle {
                            width: 8192,
                            height: 8192,
                        },
                    },
                ))),
            },
            Property {
                key: spa_sys::SPA_FORMAT_VIDEO_framerate,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Fraction(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: Fraction { num: 0, denom: 1 },
                        min: Fraction { num: 0, denom: 1 },
                        max: Fraction { num: 240, denom: 1 },
                    },
                ))),
            },
            Property {
                key: spa_sys::SPA_FORMAT_VIDEO_maxFramerate,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Fraction(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: Fraction { num: 30, denom: 1 },
                        min: Fraction { num: 1, denom: 1 },
                        max: Fraction { num: 240, denom: 1 },
                    },
                ))),
            },
        ],
    };
    serialize_pod(&Value::Object(obj))
}

// Niri allocates 384x384 BGRA cursor metadata (~590 KiB); allow up to 4 MiB so
// SPA_PARAM_Meta intersection succeeds on high-DPI compositors.
const MAX_CURSOR_META_BYTES: i32 = 4 * 1024 * 1024;
const DEFAULT_CURSOR_META_BYTES: i32 = 65_536;

fn build_negotiation_pods() -> Result<Vec<Vec<u8>>, PortError> {
    let mem_fd = 1i32 << spa_sys::SPA_DATA_MemFd;
    let mem_ptr = 1i32 << spa_sys::SPA_DATA_MemPtr;
    let buffers_pod = serialize_pod(&Value::Object(Object {
        type_: spa_sys::SPA_TYPE_OBJECT_ParamBuffers,
        id: spa_sys::SPA_PARAM_Buffers,
        properties: vec![
            Property {
                key: spa_sys::SPA_PARAM_BUFFERS_buffers,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: 4,
                        min: 2,
                        max: 16,
                    },
                ))),
            },
            Property {
                key: spa_sys::SPA_PARAM_BUFFERS_blocks,
                flags: PropertyFlags::empty(),
                value: Value::Int(1),
            },
            Property {
                key: spa_sys::SPA_PARAM_BUFFERS_dataType,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Flags {
                        default: mem_fd,
                        flags: vec![mem_fd, mem_ptr],
                    },
                ))),
            },
        ],
    }))?;

    let damage_meta_pod = serialize_pod(&Value::Object(Object {
        type_: spa_sys::SPA_TYPE_OBJECT_ParamMeta,
        id: spa_sys::SPA_PARAM_Meta,
        properties: vec![
            Property {
                key: spa_sys::SPA_PARAM_META_type,
                flags: PropertyFlags::empty(),
                value: Value::Id(Id(spa_sys::SPA_META_VideoDamage)),
            },
            Property {
                key: spa_sys::SPA_PARAM_META_size,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: 256,
                        min: 16,
                        max: 4096,
                    },
                ))),
            },
        ],
    }))?;

    let cursor_meta_pod = serialize_pod(&Value::Object(Object {
        type_: spa_sys::SPA_TYPE_OBJECT_ParamMeta,
        id: spa_sys::SPA_PARAM_Meta,
        properties: vec![
            Property {
                key: spa_sys::SPA_PARAM_META_type,
                flags: PropertyFlags::empty(),
                value: Value::Id(Id(spa_sys::SPA_META_Cursor)),
            },
            Property {
                key: spa_sys::SPA_PARAM_META_size,
                flags: PropertyFlags::empty(),
                value: Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: DEFAULT_CURSOR_META_BYTES,
                        min: 64,
                        max: MAX_CURSOR_META_BYTES,
                    },
                ))),
            },
        ],
    }))?;

    Ok(vec![buffers_pod, damage_meta_pod, cursor_meta_pod])
}

fn serialize_pod(value: &Value) -> Result<Vec<u8>, PortError> {
    let mut cursor = Cursor::new(Vec::new());
    PodSerializer::serialize(&mut cursor, value)
        .map_err(|err| PortError::new("capture", format!("SPA pod serialize failed: {err:?}")))?;
    Ok(cursor.into_inner())
}

fn publish_raw_frame(
    slot: &Arc<(Mutex<FrameSlot>, Condvar)>,
    state: &StreamFormatState,
    raw: &[u8],
    stride: usize,
    timestamp_ms: u64,
    cursor: Option<ViewportPoint>,
    damage: Vec<ViewportRect>,
) {
    let (lock, cvar) = &**slot;
    let Ok(mut guard) = lock.lock() else {
        return;
    };
    if let Some(existing) = guard.raw.as_mut() {
        existing.width = state.width;
        existing.height = state.height;
        existing.stride = stride;
        existing.pixel_format = state.pixel_format;
        existing.timestamp_ms = timestamp_ms;
        existing.bytes.clear();
        existing.bytes.extend_from_slice(raw);
        existing.cursor = cursor;
        existing.damage = damage;
    } else {
        guard.raw = Some(RawFrame {
            width: state.width,
            height: state.height,
            stride,
            pixel_format: state.pixel_format,
            timestamp_ms,
            bytes: raw.to_vec(),
            cursor,
            damage,
        });
    }
    guard.fresh = true;
    cvar.notify_all();
}

fn publish_error(slot: &Arc<(Mutex<FrameSlot>, Condvar)>, message: String) {
    let (lock, cvar) = &**slot;
    if let Ok(mut guard) = lock.lock() {
        guard.closed = true;
        guard.error = Some(message);
        cvar.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_format_and_negotiation_pods_serialize_cleanly() {
        let format_bytes = build_video_format_pod().expect("format pod");
        assert!(Pod::from_bytes(&format_bytes).is_some());

        let neg_pods = build_negotiation_pods().expect("negotiation pods");
        assert_eq!(neg_pods.len(), 3);
        for bytes in &neg_pods {
            assert!(Pod::from_bytes(bytes).is_some());
        }
        // Niri uses 384x384 BGRA cursor metadata (~590 KiB).
        const {
            assert!(MAX_CURSOR_META_BYTES >= 600_000);
        }
    }
}
