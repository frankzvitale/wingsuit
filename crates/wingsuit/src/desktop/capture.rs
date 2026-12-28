//! Wayland `xdg-desktop-portal` `ScreenCast` + PipeWire capture adapter
//! (`SPA_DATA_DmaBuf` via EGL/GLES2 with automatic `SPA_DATA_MemFd` fallback).
//!
//! Keeps a reusable in-RAM pixel slot (swapped without full-frame copies on the DMA-BUF path)
//! and encodes JPEG lazily only when [`ScreenCapture::next_frame`] is requested.

use std::cell::RefCell;
use std::io::Cursor;
use std::os::fd::OwnedFd;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ashpd::desktop::{
    CreateSessionOptions, PersistMode, Session as PortalSession,
    screencast::{
        CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType,
        StartCastOptions, Stream as PortalStream,
    },
};
use pipewire as pw;
use pw::context::ContextBox;
use pw::main_loop::MainLoopRc;
use pw::properties::properties;
use pw::spa::buffer::DataType;
use pw::spa::buffer::meta::{MetaCursor, MetaVideoDamage};
use pw::spa::param::format::{MediaSubtype, MediaType};
use pw::spa::param::format_utils::parse_format;
use pw::spa::param::video::{VideoFormat, VideoInfoRaw};
use pw::spa::pod::serialize::PodSerializer;
use pw::spa::pod::{ChoiceValue, Object, Pod, PodPropFlags, Property, PropertyFlags, Value};
use pw::spa::sys as spa_sys;
use pw::spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Direction, Fraction, Id, Rectangle};
use pw::stream::{Stream, StreamBox, StreamFlags, StreamListener, StreamState};
use tracing::{debug, instrument, warn};
use wingsuit_core::{Frame, PortError, ScreenCapture, ViewportPoint, ViewportRect};

use crate::desktop::dmabuf_egl::{
    DRM_FORMAT_ARGB8888, DRM_FORMAT_MOD_INVALID, DRM_FORMAT_XRGB8888, DmaBufImageDesc, DmaBufPlane,
    EglDmaBufImporter, drm_fourcc_for_pixel_format,
};
use crate::desktop::frame_encode::{
    DEFAULT_JPEG_QUALITY, MAX_CAPTURE_LONG_EDGE, RawPixelFormat, encode_frame_jpeg,
    normalize_damage_rect, normalize_point,
};
use crate::desktop::restore_token::{
    default_restore_token_path, load_restore_token, save_restore_token,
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

struct FrameSlot {
    raw: Option<RawFrame>,
    fresh: bool,
    closed: bool,
    error: Option<String>,
    damage_epoch: Arc<AtomicU64>,
    shared_damage_epoch: Option<Arc<AtomicU64>>,
}

impl Default for FrameSlot {
    fn default() -> Self {
        Self {
            raw: None,
            fresh: false,
            closed: false,
            error: None,
            damage_epoch: Arc::new(AtomicU64::new(0)),
            shared_damage_epoch: None,
        }
    }
}

struct StreamFormatState {
    width: u32,
    height: u32,
    pixel_format: RawPixelFormat,
    dmabuf_modifier: Option<u64>,
    egl: Option<Rc<RefCell<EglDmaBufImporter>>>,
    scratch_rgba: Vec<u8>,
    started_at: Instant,
}

impl StreamFormatState {
    fn new(egl: Option<Rc<RefCell<EglDmaBufImporter>>>) -> Self {
        Self {
            width: 0,
            height: 0,
            pixel_format: RawPixelFormat::Bgrx,
            dmabuf_modifier: None,
            egl,
            scratch_rgba: Vec::new(),
            started_at: Instant::now(),
        }
    }
}

/// Portal-reported logical stream geometry used to correlate a `ScreenCast` stream
/// back to a specific compositor `wl_output`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamGeometry {
    pub position: Option<(i32, i32)>,
    pub size: Option<(u32, u32)>,
}

trait StopSignal: Send + Sync {
    fn signal(&mut self);
}

impl StopSignal for Option<pw::channel::Sender<()>> {
    fn signal(&mut self) {
        if let Some(tx) = self.take() {
            let _ = tx.send(());
        }
    }
}

trait CaptureSessionKeepalive: Send + Sync {}

struct PipeWireSessionGuard<Q: StopSignal, S: Send + Sync> {
    quit: Q,
    worker: Option<JoinHandle<()>>,
    _portal_session: S,
}

impl<Q: StopSignal, S: Send + Sync> CaptureSessionKeepalive for PipeWireSessionGuard<Q, S> {}

impl<Q: StopSignal, S: Send + Sync> Drop for PipeWireSessionGuard<Q, S> {
    fn drop(&mut self) {
        self.quit.signal();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Live per-stream `ScreenCapture` handle backed by a shared PipeWire mainloop and portal session.
pub struct CapturedStreamHandle {
    slot: Arc<(Mutex<FrameSlot>, Condvar)>,
    damage_epoch: Arc<AtomicU64>,
    stream_geometry: StreamGeometry,
    _session: Arc<dyn CaptureSessionKeepalive>,
}

impl std::fmt::Debug for CapturedStreamHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapturedStreamHandle")
            .field("stream_geometry", &self.stream_geometry)
            .finish_non_exhaustive()
    }
}

impl CapturedStreamHandle {
    /// Returns a shared counter incremented whenever a new PipeWire desktop frame arrives on this stream.
    #[must_use]
    pub fn damage_epoch(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.damage_epoch)
    }

    /// Attaches or clears an external shared `damage_epoch` counter (e.g., `OutputPool`)
    /// incremented whenever a PipeWire frame arrives on this stream.
    pub fn attach_shared_damage_epoch(&self, shared: Option<Arc<AtomicU64>>) {
        if let Ok(mut guard) = self.slot.0.lock() {
            guard.shared_damage_epoch = shared;
        }
    }

    /// Returns the portal-reported position and size of this `ScreenCast` stream.
    #[must_use]
    pub const fn stream_geometry(&self) -> StreamGeometry {
        self.stream_geometry
    }
}

impl ScreenCapture for CapturedStreamHandle {
    #[instrument(skip_all)]
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        read_or_wait_frame(&self.slot)
    }
}

/// Live `ScreenCapture` backed by `xdg-desktop-portal` `ScreenCast` and PipeWire.
pub struct WaylandScreenCapture {
    handle: CapturedStreamHandle,
}

impl std::fmt::Debug for WaylandScreenCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaylandScreenCapture")
            .finish_non_exhaustive()
    }
}

impl WaylandScreenCapture {
    /// Opens a single-monitor `xdg-desktop-portal` `ScreenCast` session asynchronously and starts the PipeWire thread.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if portal negotiation fails, the user cancels selection,
    /// or the PipeWire worker thread cannot start.
    #[instrument(skip_all)]
    pub async fn connect() -> Result<Self, PortError> {
        let cast = open_portal_screencast(false, None).await?;
        let mut handles = spawn_pipewire_session(cast)?;
        let handle = handles
            .drain(..)
            .next()
            .ok_or_else(|| PortError::new("capture", "portal returned no PipeWire streams"))?;
        Ok(Self { handle })
    }

    /// Opens a multi-monitor `xdg-desktop-portal` `ScreenCast` session (`set_multiple(true)`),
    /// reusing and persisting the opaque `restore_token` in `$XDG_STATE_HOME`, and connects
    /// one shared PipeWire mainloop across all returned [`CapturedStreamHandle`]s.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if portal negotiation fails, the user cancels selection,
    /// the portal returns no streams, or the PipeWire worker thread cannot start.
    #[instrument(skip_all)]
    pub async fn connect_multi() -> Result<Vec<CapturedStreamHandle>, PortError> {
        let token_path = default_restore_token_path();
        let saved_token = token_path.as_deref().and_then(load_restore_token);
        let cast = open_portal_screencast(true, saved_token.as_deref()).await?;
        persist_portal_restore_token(token_path.as_deref(), cast.restore_token.as_deref());
        spawn_pipewire_session(cast)
    }

    /// Returns a shared counter incremented whenever a new PipeWire desktop frame arrives.
    #[must_use]
    pub fn damage_epoch(&self) -> Arc<AtomicU64> {
        self.handle.damage_epoch()
    }

    /// Returns the portal-reported position and size of the selected `ScreenCast` stream.
    #[must_use]
    pub const fn stream_geometry(&self) -> StreamGeometry {
        self.handle.stream_geometry()
    }
}

impl ScreenCapture for WaylandScreenCapture {
    #[instrument(skip_all)]
    fn next_frame(&mut self) -> Result<Frame, PortError> {
        self.handle.next_frame()
    }
}

fn read_or_wait_frame(slot: &Arc<(Mutex<FrameSlot>, Condvar)>) -> Result<Frame, PortError> {
    let (lock, cvar) = &**slot;
    let mut guard = lock
        .lock()
        .map_err(|_| PortError::new("capture", "frame slot lock poisoned"))?;

    let deadline = Instant::now() + FRAME_WAIT_TIMEOUT;
    while guard.raw.is_none() && !guard.closed {
        guard = wait_next_frame(cvar, guard, deadline)?;
    }

    if let Some(raw) = guard.raw.as_ref() {
        let frame = encode_raw_frame(raw)?;
        guard.fresh = false;
        return Ok(frame);
    }

    let reason = guard
        .error
        .clone()
        .unwrap_or_else(|| "PipeWire capture stream closed".into());
    Err(PortError::new("capture", reason))
}

fn wait_next_frame<'a>(
    cvar: &Condvar,
    guard: std::sync::MutexGuard<'a, FrameSlot>,
    deadline: Instant,
) -> Result<std::sync::MutexGuard<'a, FrameSlot>, PortError> {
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
    if wait_res.timed_out() && next_guard.raw.is_none() {
        return Err(PortError::new(
            "capture",
            "timed out waiting for PipeWire desktop frame",
        ));
    }
    Ok(next_guard)
}

fn encode_raw_frame(raw: &RawFrame) -> Result<Frame, PortError> {
    let encoded_bytes = encode_frame_jpeg(
        &raw.bytes,
        raw.width,
        raw.height,
        raw.stride,
        raw.pixel_format,
        DEFAULT_JPEG_QUALITY,
    )?;
    Ok(Frame {
        width: raw.width,
        height: raw.height,
        timestamp_ms: raw.timestamp_ms,
        encoded_bytes,
        mime_type: "image/jpeg".into(),
        cursor: raw.cursor,
        damage: raw.damage.clone(),
    })
}

struct PortalStreamTarget {
    node_id: u32,
    geometry: StreamGeometry,
}

struct PortalCastSession {
    session: PortalSession<Screencast>,
    targets: Vec<PortalStreamTarget>,
    pw_fd: OwnedFd,
    restore_token: Option<String>,
}

struct WorkerStreamTarget {
    node_id: u32,
    slot: Arc<(Mutex<FrameSlot>, Condvar)>,
}

struct ActivePipeWireStream<'c> {
    _listener: StreamListener<StreamFormatState>,
    _stream: StreamBox<'c>,
}

async fn open_portal_screencast(
    multiple: bool,
    restore_token: Option<&str>,
) -> Result<PortalCastSession, PortError> {
    let proxy = Screencast::new()
        .await
        .map_err(|err| PortError::new("capture", format!("ScreenCast portal init: {err}")))?;
    let session = proxy
        .create_session(CreateSessionOptions::default())
        .await
        .map_err(|err| PortError::new("capture", format!("create_session failed: {err}")))?;

    let options = SelectSourcesOptions::default()
        .set_cursor_mode(CursorMode::METADATA)
        .set_sources(SourceType::MONITOR)
        .set_multiple(multiple)
        .set_persist_mode(PersistMode::Application)
        .set_restore_token(restore_token);

    proxy
        .select_sources(&session, options)
        .await
        .map_err(|err| PortError::new("capture", format!("select_sources failed: {err}")))?;

    let response = proxy
        .start(&session, None, StartCastOptions::default())
        .await
        .map_err(|err| PortError::new("capture", format!("ScreenCast start failed: {err}")))?
        .response()
        .map_err(|err| PortError::new("capture", format!("ScreenCast cancelled: {err}")))?;

    let targets = extract_stream_targets(response.streams())?;
    let next_token = response.restore_token().map(str::to_owned);
    let pw_fd = proxy
        .open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default())
        .await
        .map_err(|err| PortError::new("capture", format!("open_pipe_wire_remote failed: {err}")))?;

    Ok(PortalCastSession {
        session,
        targets,
        pw_fd,
        restore_token: next_token,
    })
}

fn extract_stream_targets(streams: &[PortalStream]) -> Result<Vec<PortalStreamTarget>, PortError> {
    if streams.is_empty() {
        return Err(PortError::new(
            "capture",
            "portal returned no PipeWire streams",
        ));
    }
    Ok(streams.iter().map(stream_to_target).collect())
}

fn stream_to_target(stream: &PortalStream) -> PortalStreamTarget {
    let stream_size = stream.size().and_then(|(w, h)| {
        let w = u32::try_from(w).ok()?;
        let h = u32::try_from(h).ok()?;
        (w > 0 && h > 0).then_some((w, h))
    });
    PortalStreamTarget {
        node_id: stream.pipe_wire_node_id(),
        geometry: StreamGeometry {
            position: stream.position(),
            size: stream_size,
        },
    }
}

fn persist_portal_restore_token(path: Option<&Path>, token: Option<&str>) {
    let (Some(path), Some(token)) = (path, token) else {
        return;
    };
    if let Err(err) = save_restore_token(path, token) {
        warn!(error = %err, "failed to persist ScreenCast restore token");
    }
}

fn spawn_pipewire_session(cast: PortalCastSession) -> Result<Vec<CapturedStreamHandle>, PortError> {
    let mut worker_targets = Vec::with_capacity(cast.targets.len());
    let mut all_slots = Vec::with_capacity(cast.targets.len());
    let mut handle_parts = Vec::with_capacity(cast.targets.len());

    for target in cast.targets {
        let initial_slot = FrameSlot::default();
        let damage_epoch = Arc::clone(&initial_slot.damage_epoch);
        let slot = Arc::new((Mutex::new(initial_slot), Condvar::new()));
        worker_targets.push(WorkerStreamTarget {
            node_id: target.node_id,
            slot: Arc::clone(&slot),
        });
        all_slots.push(Arc::clone(&slot));
        handle_parts.push((slot, damage_epoch, target.geometry));
    }

    let (quit_tx, quit_rx) = pw::channel::channel::<()>();
    let pw_fd = cast.pw_fd;
    let worker = thread::Builder::new()
        .name("wingsuit-pipewire".into())
        .spawn(move || {
            if let Err(err) = run_pipewire_loop(pw_fd, &worker_targets, quit_rx) {
                publish_error_all(&all_slots, &err.to_string());
            }
        })
        .map_err(|err| PortError::new("capture", format!("spawn pipewire thread: {err}")))?;

    let session_guard: Arc<dyn CaptureSessionKeepalive> = Arc::new(PipeWireSessionGuard {
        quit: Some(quit_tx),
        worker: Some(worker),
        _portal_session: cast.session,
    });

    Ok(handle_parts
        .into_iter()
        .map(
            |(slot, damage_epoch, stream_geometry)| CapturedStreamHandle {
                slot,
                damage_epoch,
                stream_geometry,
                _session: Arc::clone(&session_guard),
            },
        )
        .collect())
}

fn init_shared_egl() -> Option<Rc<RefCell<EglDmaBufImporter>>> {
    match EglDmaBufImporter::try_new() {
        Ok(importer) => Some(Rc::new(RefCell::new(importer))),
        Err(err) => {
            debug!(error = %err, "EGL DMA-BUF unavailable; negotiating MemFd-only PipeWire stream");
            None
        }
    }
}

fn run_pipewire_loop(
    pw_fd: OwnedFd,
    targets: &[WorkerStreamTarget],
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

    let egl = init_shared_egl();
    let format_pod_bytes = {
        let egl_borrow = egl.as_ref().and_then(|cell| cell.try_borrow().ok());
        build_initial_format_pods(egl_borrow.as_deref())?
    };

    let mut active_streams = Vec::with_capacity(targets.len());
    for (index, target) in targets.iter().enumerate() {
        active_streams.push(connect_pipewire_stream(
            &core,
            index,
            target,
            egl.clone(),
            &format_pod_bytes,
        )?);
    }

    let loop_weak = mainloop.downgrade();
    let _quit_watch = quit_rx.attach(mainloop.loop_(), move |()| {
        if let Some(ml) = loop_weak.upgrade() {
            ml.quit();
        }
    });

    mainloop.run();
    Ok(())
}

fn connect_pipewire_stream<'c>(
    core: &'c pw::core::Core,
    index: usize,
    target: &WorkerStreamTarget,
    egl: Option<Rc<RefCell<EglDmaBufImporter>>>,
    format_pod_bytes: &[Vec<u8>],
) -> Result<ActivePipeWireStream<'c>, PortError> {
    let stream_name = format!("wingsuit-capture-{index}");
    let stream = StreamBox::new(
        core,
        &stream_name,
        properties! {
            *pw::keys::MEDIA_TYPE => "Video",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Screen",
        },
    )
    .map_err(|err| PortError::new("capture", format!("PipeWire StreamBox: {err}")))?;

    let mut format_pods: Vec<&Pod> = format_pod_bytes
        .iter()
        .filter_map(|bytes| Pod::from_bytes(bytes))
        .collect();
    if format_pods.is_empty() {
        return Err(PortError::new(
            "capture",
            "failed to decode format SPA pods",
        ));
    }

    let state_slot = Arc::clone(&target.slot);
    let process_slot = Arc::clone(&target.slot);
    let listener = stream
        .add_local_listener_with_user_data(StreamFormatState::new(egl))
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

    stream
        .connect(
            Direction::Input,
            Some(target.node_id),
            StreamFlags::AUTOCONNECT | StreamFlags::MAP_BUFFERS,
            &mut format_pods,
        )
        .map_err(|err| PortError::new("capture", format!("PipeWire stream connect: {err}")))?;

    Ok(ActivePipeWireStream {
        _listener: listener,
        _stream: stream,
    })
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
    let modifier_state = inspect_modifier_prop(param);
    if modifier_state == ModifierState::AwaitingFixation {
        debug!("PipeWire modifier awaiting producer fixation");
        return;
    }

    let mut info = VideoInfoRaw::new();
    if info.parse(param).is_err() {
        return;
    }

    state.width = info.size().width;
    state.height = info.size().height;
    state.pixel_format = map_video_format(info.format());
    state.dmabuf_modifier = (modifier_state == ModifierState::Fixated).then(|| info.modifier());
    let transport = if state.dmabuf_modifier.is_some() {
        BufferTransport::DmaBuf
    } else {
        BufferTransport::SharedMemory
    };
    debug!(
        width = state.width,
        height = state.height,
        format = ?state.pixel_format,
        ?transport,
        modifier = ?state.dmabuf_modifier,
        "PipeWire capture format negotiated"
    );

    if let Ok(params) = build_negotiation_pods(transport) {
        let mut pods: Vec<&Pod> = params
            .iter()
            .filter_map(|bytes| Pod::from_bytes(bytes))
            .collect();
        if let Err(err) = stream.update_params(&mut pods) {
            warn!(error = %err, "PipeWire update_params failed");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BufferTransport {
    DmaBuf,
    SharedMemory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModifierState {
    Absent,
    AwaitingFixation,
    Fixated,
}

fn inspect_modifier_prop(param: &Pod) -> ModifierState {
    let Ok(obj) = param.as_object() else {
        return ModifierState::Absent;
    };
    let Some(prop) = obj.find_prop(Id(spa_sys::SPA_FORMAT_VIDEO_modifier)) else {
        return ModifierState::Absent;
    };
    if prop.flags().contains(PodPropFlags::DONT_FIXATE) {
        ModifierState::AwaitingFixation
    } else {
        ModifierState::Fixated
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
    let timestamp_ms = u64::try_from(state.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

    let first_type = buffer.datas_mut().first().map(pw::spa::buffer::Data::type_);
    if first_type == Some(DataType::DmaBuf) {
        handle_dmabuf_frame(&mut buffer, state, slot, timestamp_ms, cursor, damage);
        return;
    }

    let Some((raw, stride)) = extract_raw_slice(&mut buffer, state.width) else {
        return;
    };
    publish_shm_frame(
        slot,
        FrameMeta {
            width: state.width,
            height: state.height,
            stride,
            pixel_format: state.pixel_format,
            timestamp_ms,
            cursor,
            damage,
        },
        raw,
    );
}

fn handle_dmabuf_frame(
    buffer: &mut pw::buffer::Buffer<'_>,
    state: &mut StreamFormatState,
    slot: &Arc<(Mutex<FrameSlot>, Condvar)>,
    timestamp_ms: u64,
    cursor: Option<ViewportPoint>,
    damage: Vec<ViewportRect>,
) {
    let planes = collect_dmabuf_planes(buffer, state.width);
    if planes.is_empty() {
        return;
    }
    let Some(egl_cell) = state.egl.as_ref() else {
        return;
    };
    let Ok(mut egl) = egl_cell.try_borrow_mut() else {
        warn!("EGL DMA-BUF importer already borrowed on PipeWire thread");
        return;
    };
    let desc = DmaBufImageDesc {
        width: state.width,
        height: state.height,
        fourcc: drm_fourcc_for_pixel_format(state.pixel_format),
        modifier: state.dmabuf_modifier.unwrap_or(DRM_FORMAT_MOD_INVALID),
        planes: &planes,
    };
    let (dst_w, dst_h) = match egl.import_and_read_rgba_scaled(
        &desc,
        MAX_CAPTURE_LONG_EDGE,
        &mut state.scratch_rgba,
    ) {
        Ok(dims) => dims,
        Err(err) => {
            warn!(error = %err, "EGL DMA-BUF frame import failed");
            return;
        }
    };
    let stride = usize::try_from(dst_w).unwrap_or(0).saturating_mul(4);
    publish_swapped_frame(
        slot,
        FrameMeta {
            width: dst_w,
            height: dst_h,
            stride,
            pixel_format: RawPixelFormat::Rgba,
            timestamp_ms,
            cursor,
            damage,
        },
        &mut state.scratch_rgba,
    );
}

fn collect_dmabuf_planes(buffer: &mut pw::buffer::Buffer<'_>, width: u32) -> Vec<DmaBufPlane> {
    let default_stride = width.saturating_mul(4);
    buffer
        .datas_mut()
        .iter()
        .filter(|d| d.type_() == DataType::DmaBuf && d.fd() >= 0)
        .map(|d| {
            let chunk = d.chunk();
            let stride = u32::try_from(chunk.stride())
                .ok()
                .filter(|&s| s > 0)
                .unwrap_or(default_stride);
            DmaBufPlane {
                fd: d.fd(),
                offset: chunk.offset(),
                stride,
            }
        })
        .collect()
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

fn build_initial_format_pods(egl: Option<&EglDmaBufImporter>) -> Result<Vec<Vec<u8>>, PortError> {
    let mut pods = Vec::new();
    if let Some(importer) = egl {
        for (spa_fmt, fourcc) in [
            (spa_sys::SPA_VIDEO_FORMAT_BGRx, DRM_FORMAT_XRGB8888),
            (spa_sys::SPA_VIDEO_FORMAT_BGRA, DRM_FORMAT_ARGB8888),
        ] {
            let modifiers = importer.query_modifiers(fourcc);
            pods.push(build_dmabuf_format_pod(spa_fmt, &modifiers)?);
        }
    }
    pods.push(build_shm_format_pod()?);
    Ok(pods)
}

fn build_dmabuf_format_pod(spa_format: u32, modifiers: &[u64]) -> Result<Vec<u8>, PortError> {
    let mod_values: Vec<i64> = if modifiers.is_empty() {
        vec![i64::from_ne_bytes(DRM_FORMAT_MOD_INVALID.to_ne_bytes())]
    } else {
        modifiers
            .iter()
            .map(|&m| i64::from_ne_bytes(m.to_ne_bytes()))
            .collect()
    };
    let default_mod = mod_values.first().copied().unwrap_or(0);
    let mut properties = base_video_format_properties(Value::Id(Id(spa_format)));
    properties.push(Property {
        key: spa_sys::SPA_FORMAT_VIDEO_modifier,
        flags: PropertyFlags::MANDATORY | PropertyFlags::DONT_FIXATE,
        value: Value::Choice(ChoiceValue::Long(Choice(
            ChoiceFlags::empty(),
            ChoiceEnum::Enum {
                default: default_mod,
                alternatives: mod_values,
            },
        ))),
    });
    serialize_pod(&Value::Object(Object {
        type_: spa_sys::SPA_TYPE_OBJECT_Format,
        id: spa_sys::SPA_PARAM_EnumFormat,
        properties,
    }))
}

fn build_shm_format_pod() -> Result<Vec<u8>, PortError> {
    let format_value = Value::Choice(ChoiceValue::Id(Choice(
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
    )));
    serialize_pod(&Value::Object(Object {
        type_: spa_sys::SPA_TYPE_OBJECT_Format,
        id: spa_sys::SPA_PARAM_EnumFormat,
        properties: base_video_format_properties(format_value),
    }))
}

fn base_video_format_properties(format_value: Value) -> Vec<Property> {
    vec![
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
            value: format_value,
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
    ]
}

// Niri allocates 384x384 BGRA cursor metadata (~590 KiB); allow up to 4 MiB so
// SPA_PARAM_Meta intersection succeeds on high-DPI compositors.
const MAX_CURSOR_META_BYTES: i32 = 4 * 1024 * 1024;
const DEFAULT_CURSOR_META_BYTES: i32 = 65_536;

fn build_negotiation_pods(transport: BufferTransport) -> Result<Vec<Vec<u8>>, PortError> {
    let buffers_pod = build_buffers_pod(transport)?;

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

fn build_buffers_pod(transport: BufferTransport) -> Result<Vec<u8>, PortError> {
    let (blocks_val, data_type_val) = match transport {
        BufferTransport::DmaBuf => {
            let dma = 1i32 << spa_sys::SPA_DATA_DmaBuf;
            (
                Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: 1,
                        min: 1,
                        max: 4,
                    },
                ))),
                Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Flags {
                        default: dma,
                        flags: vec![dma],
                    },
                ))),
            )
        }
        BufferTransport::SharedMemory => {
            let mem_fd = 1i32 << spa_sys::SPA_DATA_MemFd;
            let mem_ptr = 1i32 << spa_sys::SPA_DATA_MemPtr;
            // In `SPA_CHOICE_Flags`, `default` holds the bitmask intersected with the producer.
            (
                Value::Int(1),
                Value::Choice(ChoiceValue::Int(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Flags {
                        default: mem_fd | mem_ptr,
                        flags: vec![mem_fd, mem_ptr],
                    },
                ))),
            )
        }
    };

    serialize_pod(&Value::Object(Object {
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
                value: blocks_val,
            },
            Property {
                key: spa_sys::SPA_PARAM_BUFFERS_dataType,
                flags: PropertyFlags::empty(),
                value: data_type_val,
            },
        ],
    }))
}

fn serialize_pod(value: &Value) -> Result<Vec<u8>, PortError> {
    let mut cursor = Cursor::new(Vec::new());
    PodSerializer::serialize(&mut cursor, value)
        .map_err(|err| PortError::new("capture", format!("SPA pod serialize failed: {err:?}")))?;
    Ok(cursor.into_inner())
}

struct FrameMeta {
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: RawPixelFormat,
    timestamp_ms: u64,
    cursor: Option<ViewportPoint>,
    damage: Vec<ViewportRect>,
}

fn publish_shm_frame(slot: &Arc<(Mutex<FrameSlot>, Condvar)>, meta: FrameMeta, raw: &[u8]) {
    let (lock, cvar) = &**slot;
    let Ok(mut guard) = lock.lock() else {
        return;
    };
    if let Some(existing) = guard.raw.as_mut() {
        apply_frame_meta(existing, meta);
        existing.bytes.clear();
        existing.bytes.extend_from_slice(raw);
    } else {
        guard.raw = Some(frame_from_meta(meta, raw.to_vec()));
    }
    mark_frame_published(&mut guard);
    cvar.notify_all();
}

fn publish_swapped_frame(
    slot: &Arc<(Mutex<FrameSlot>, Condvar)>,
    meta: FrameMeta,
    bytes: &mut Vec<u8>,
) {
    let (lock, cvar) = &**slot;
    let Ok(mut guard) = lock.lock() else {
        return;
    };
    if let Some(existing) = guard.raw.as_mut() {
        apply_frame_meta(existing, meta);
        std::mem::swap(&mut existing.bytes, bytes);
    } else {
        let owned = std::mem::take(bytes);
        guard.raw = Some(frame_from_meta(meta, owned));
    }
    mark_frame_published(&mut guard);
    cvar.notify_all();
}

fn mark_frame_published(guard: &mut FrameSlot) {
    guard.fresh = true;
    guard.damage_epoch.fetch_add(1, Ordering::Release);
    if let Some(shared) = guard.shared_damage_epoch.as_ref() {
        shared.fetch_add(1, Ordering::Release);
    }
}

fn apply_frame_meta(target: &mut RawFrame, meta: FrameMeta) {
    target.width = meta.width;
    target.height = meta.height;
    target.stride = meta.stride;
    target.pixel_format = meta.pixel_format;
    target.timestamp_ms = meta.timestamp_ms;
    target.cursor = meta.cursor;
    target.damage = meta.damage;
}

fn frame_from_meta(meta: FrameMeta, bytes: Vec<u8>) -> RawFrame {
    RawFrame {
        width: meta.width,
        height: meta.height,
        stride: meta.stride,
        pixel_format: meta.pixel_format,
        timestamp_ms: meta.timestamp_ms,
        bytes,
        cursor: meta.cursor,
        damage: meta.damage,
    }
}

fn publish_error_all(slots: &[Arc<(Mutex<FrameSlot>, Condvar)>], message: &str) {
    for slot in slots {
        publish_error(slot, message.to_owned());
    }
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
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;

    use super::*;

    impl StopSignal for Option<mpsc::Sender<()>> {
        fn signal(&mut self) {
            if let Some(tx) = self.take() {
                let _ = tx.send(());
            }
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn handles_are_send_and_sync() {
        assert_send_sync::<CapturedStreamHandle>();
        assert_send_sync::<WaylandScreenCapture>();
    }

    fn make_test_handle(
        pos: (i32, i32),
        size: (u32, u32),
        guard: &Arc<dyn CaptureSessionKeepalive>,
    ) -> (Arc<(Mutex<FrameSlot>, Condvar)>, CapturedStreamHandle) {
        let initial = FrameSlot::default();
        let epoch = Arc::clone(&initial.damage_epoch);
        let slot = Arc::new((Mutex::new(initial), Condvar::new()));
        let handle = CapturedStreamHandle {
            slot: Arc::clone(&slot),
            damage_epoch: epoch,
            stream_geometry: StreamGeometry {
                position: Some(pos),
                size: Some(size),
            },
            _session: Arc::clone(guard),
        };
        (slot, handle)
    }

    #[test]
    fn dropping_subset_of_handles_keeps_shared_session_alive_until_last_drop() {
        let (tx, rx) = mpsc::channel::<()>();
        let worker_exited = Arc::new(AtomicBool::new(false));
        let exited_flag = Arc::clone(&worker_exited);

        let worker = thread::spawn(move || {
            let _ = rx.recv();
            exited_flag.store(true, Ordering::Release);
        });

        let guard: Arc<dyn CaptureSessionKeepalive> = Arc::new(PipeWireSessionGuard {
            quit: Some(tx),
            worker: Some(worker),
            _portal_session: (),
        });

        let (slot_a, mut handle_a) = make_test_handle((0, 0), (1920, 1080), &guard);
        let (_slot_b, handle_b) = make_test_handle((1920, 0), (2560, 1440), &guard);
        drop(guard);

        assert!(format!("{handle_a:?}").contains("CapturedStreamHandle"));
        assert_eq!(handle_b.stream_geometry().size, Some((2560, 1440)));

        drop(handle_b);
        assert!(!worker_exited.load(Ordering::Acquire));

        publish_shm_frame(
            &slot_a,
            FrameMeta {
                width: 2,
                height: 2,
                stride: 8,
                pixel_format: RawPixelFormat::Rgba,
                timestamp_ms: 42,
                cursor: None,
                damage: vec![],
            },
            &[255u8; 16],
        );
        assert_eq!(handle_a.damage_epoch().load(Ordering::Acquire), 1);
        let frame = handle_a.next_frame().expect("encode frame");
        assert_eq!((frame.width, frame.height), (2, 2));
        assert_ne!(frame.encoded_bytes, [] as [u8; 0]);

        drop(handle_a);
        assert!(worker_exited.load(Ordering::Acquire));
    }

    #[test]
    fn attach_shared_damage_epoch_propagates_and_detaches_cleanly() {
        let initial = FrameSlot::default();
        let stream_epoch = Arc::clone(&initial.damage_epoch);
        let slot = Arc::new((Mutex::new(initial), Condvar::new()));
        let guard: Arc<dyn CaptureSessionKeepalive> = Arc::new(PipeWireSessionGuard {
            quit: None::<mpsc::Sender<()>>,
            worker: None,
            _portal_session: (),
        });
        let handle = CapturedStreamHandle {
            slot: Arc::clone(&slot),
            damage_epoch: stream_epoch,
            stream_geometry: StreamGeometry::default(),
            _session: guard,
        };

        let shared = Arc::new(AtomicU64::new(10));
        handle.attach_shared_damage_epoch(Some(Arc::clone(&shared)));

        publish_shm_frame(
            &slot,
            FrameMeta {
                width: 2,
                height: 2,
                stride: 8,
                pixel_format: RawPixelFormat::Rgba,
                timestamp_ms: 1,
                cursor: None,
                damage: vec![],
            },
            &[0u8; 16],
        );
        assert_eq!(handle.damage_epoch().load(Ordering::Acquire), 1);
        assert_eq!(shared.load(Ordering::Acquire), 11);

        let mut swapped = vec![1u8; 16];
        publish_swapped_frame(
            &slot,
            FrameMeta {
                width: 2,
                height: 2,
                stride: 8,
                pixel_format: RawPixelFormat::Rgba,
                timestamp_ms: 2,
                cursor: None,
                damage: vec![],
            },
            &mut swapped,
        );
        assert_eq!(handle.damage_epoch().load(Ordering::Acquire), 2);
        assert_eq!(shared.load(Ordering::Acquire), 12);

        handle.attach_shared_damage_epoch(None);
        publish_shm_frame(
            &slot,
            FrameMeta {
                width: 2,
                height: 2,
                stride: 8,
                pixel_format: RawPixelFormat::Rgba,
                timestamp_ms: 3,
                cursor: None,
                damage: vec![],
            },
            &[2u8; 16],
        );
        assert_eq!(handle.damage_epoch().load(Ordering::Acquire), 3);
        assert_eq!(shared.load(Ordering::Acquire), 12);
    }

    #[test]
    fn closed_slot_surfaces_error_and_persist_token_is_best_effort() {
        let slot = Arc::new((Mutex::new(FrameSlot::default()), Condvar::new()));
        publish_error(&slot, "stream disconnected".into());
        let err = read_or_wait_frame(&slot).expect_err("closed slot must error");
        assert!(err.to_string().contains("stream disconnected"));

        let temp_path = std::env::temp_dir().join(format!(
            "wingsuit-capture-token-test-{}",
            std::process::id()
        ));
        persist_portal_restore_token(Some(&temp_path), Some("tok-abc"));
        assert_eq!(load_restore_token(&temp_path).as_deref(), Some("tok-abc"));
        persist_portal_restore_token(Some(&temp_path), Some("bad\ntoken"));
        assert_eq!(load_restore_token(&temp_path).as_deref(), Some("tok-abc"));
        let _ = std::fs::remove_file(&temp_path);
    }

    #[test]
    fn dmabuf_and_shm_format_and_negotiation_pods_serialize_cleanly() {
        let dmabuf_pod = build_dmabuf_format_pod(
            spa_sys::SPA_VIDEO_FORMAT_BGRx,
            &[0x0300_0000_0060_6010, DRM_FORMAT_MOD_INVALID],
        )
        .expect("dmabuf format pod");
        let parsed_dmabuf = Pod::from_bytes(&dmabuf_pod).expect("valid dmabuf pod");
        assert_eq!(
            inspect_modifier_prop(parsed_dmabuf),
            ModifierState::AwaitingFixation
        );

        let shm_pod = build_shm_format_pod().expect("shm format pod");
        let parsed_shm = Pod::from_bytes(&shm_pod).expect("valid shm pod");
        assert_eq!(inspect_modifier_prop(parsed_shm), ModifierState::Absent);

        for transport in [BufferTransport::SharedMemory, BufferTransport::DmaBuf] {
            let neg_pods = build_negotiation_pods(transport).expect("negotiation pods");
            assert_eq!(neg_pods.len(), 3);
            for bytes in &neg_pods {
                assert!(Pod::from_bytes(bytes).is_some());
            }
        }
        // Niri uses 384x384 BGRA cursor metadata (~590 KiB).
        const {
            assert!(MAX_CURSOR_META_BYTES >= 600_000);
        }
    }
}
