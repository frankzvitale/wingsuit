//! `xdg-desktop-portal` `RemoteDesktop` + `libei`/`EIS` (`reis`) input actuation adapter.
//!
//! Targets KDE Plasma and GNOME Wayland compositors where `zwlr_virtual_pointer_manager_v1`
//! and `zwp_virtual_keyboard_manager_v1` are unavailable, with zero `/dev/uinput` or `unsafe`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::os::fd::{AsFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::task::{Context as TaskContext, Poll, Waker};
use std::time::{Duration, Instant};

use ashpd::desktop::{
    CreateSessionOptions, PersistMode, Session as PortalSession,
    remote_desktop::{
        ConnectToEISOptions, DeviceType, RemoteDesktop, SelectDevicesOptions, StartOptions,
    },
};
use futures_util::StreamExt as _;
use reis::ei;
use reis::enumflags2::BitFlags;
use reis::event::{Connection as EiConnection, Device as EiDevice, DeviceCapability, EiEvent};
use reis::tokio::EiConvertEventStream;
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use tokio::runtime::Handle;
use tracing::{debug, warn};
use wingsuit_core::{
    DesktopAction, InputActuator, MonitorGeometry, MouseButton, PortError, ScrollDelta,
    ViewportPoint,
};
use xkbcommon::xkb;

use crate::desktop::keymap::{
    KEY_ENTER, KEY_LEFTSHIFT, MOD_SHIFT, char_to_keystroke, modifier_mask_to_evdev_codes,
    mouse_button_code, resolve_key_combination,
};
use crate::desktop::restore_token::{
    default_remote_desktop_restore_token_path, load_restore_token, save_restore_token,
};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(5);
const PAUSED_WAIT_TIMEOUT: Duration = Duration::from_secs(2);
const SPLIT_DEVICE_GRACE: Duration = Duration::from_millis(100);
const MAX_WAIT_MILLIS: u32 = 10_000;
const MAX_KEYMAP_BYTES: u64 = 16 * 1024 * 1024;
const EI_TEXT_MAX_UTF8_LEN: usize = 254;
const SCROLL_DISCRETE_UNIT: i32 = 120;
const XKB_KEYCODE_OFFSET: u32 = 8;

/// Pure representation of an EIS absolute pointer region (`ei_device.region`).
#[derive(Debug, Clone, PartialEq)]
pub struct EisRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    pub mapping_id: Option<String>,
}

impl From<&reis::event::Region> for EisRegion {
    fn from(region: &reis::event::Region) -> Self {
        Self {
            x: region.x,
            y: region.y,
            width: region.width,
            height: region.height,
            scale: region.scale,
            mapping_id: region.mapping_id.clone(),
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "EIS pointer coordinates are f32 logical pixels; desktop coordinates fit comfortably within exact f32 mantissa range"
)]
const fn u32_to_f32(value: u32) -> f32 {
    value as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "EIS pointer coordinates are f32 logical pixels; desktop coordinates fit comfortably within exact f32 mantissa range"
)]
const fn i32_to_f32(value: i32) -> f32 {
    value as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "u64 region upper bound is only used to ensure strict `< r.x + r.width` clamping in f32"
)]
const fn u64_to_f32(value: u64) -> f32 {
    value as f32
}

fn clamp_axis_in_region(coord: f32, origin: u32, extent: u32) -> f32 {
    let min = u32_to_f32(origin);
    let bound = u64_to_f32(u64::from(origin).saturating_add(u64::from(extent)));
    let mut max = (min + u32_to_f32(extent) - 1e-3).max(min);
    if max >= bound && bound > min {
        max = f32::from_bits(bound.to_bits().saturating_sub(1)).max(min);
    }
    coord.clamp(min, max)
}

fn clamp_global_in_region(gx: i32, gy: i32, region: &EisRegion) -> (f32, f32) {
    (
        clamp_axis_in_region(i32_to_f32(gx), region.x, region.width),
        clamp_axis_in_region(i32_to_f32(gy), region.y, region.height),
    )
}

fn map_linear_in_region(point: ViewportPoint, region: &EisRegion) -> (f32, f32) {
    let raw_x = u32_to_f32(region.x) + (f32::from(point.x()) * u32_to_f32(region.width)) / 1000.0;
    let raw_y = u32_to_f32(region.y) + (f32::from(point.y()) * u32_to_f32(region.height)) / 1000.0;
    (
        clamp_axis_in_region(raw_x, region.x, region.width),
        clamp_axis_in_region(raw_y, region.y, region.height),
    )
}

fn region_matches_geometry(region: &EisRegion, geom: &MonitorGeometry) -> bool {
    u32::try_from(geom.logical_x).ok() == Some(region.x)
        && u32::try_from(geom.logical_y).ok() == Some(region.y)
        && region.width == geom.logical_width
        && region.height == geom.logical_height
}

fn region_contains_point(region: &EisRegion, x: i32, y: i32) -> bool {
    let (Ok(px), Ok(py)) = (u64::try_from(x), u64::try_from(y)) else {
        return false;
    };
    let rx = u64::from(region.x);
    let ry = u64::from(region.y);
    let rw = u64::from(region.width);
    let rh = u64::from(region.height);
    px >= rx && px < rx.saturating_add(rw) && py >= ry && py < ry.saturating_add(rh)
}

fn map_with_target_geometry(
    point: ViewportPoint,
    geom: &MonitorGeometry,
    valid: &[(usize, &EisRegion)],
) -> Option<(usize, f32, f32)> {
    let global = geom.normalized_to_logical(point);
    if let Some(&(idx, region)) = valid
        .iter()
        .find(|(_, region)| region_matches_geometry(region, geom))
    {
        let (x, y) = clamp_global_in_region(global.x, global.y, region);
        return Some((idx, x, y));
    }
    let center = geom.normalized_to_logical(ViewportPoint::CENTER);
    if let Some(&(idx, region)) = valid
        .iter()
        .find(|(_, region)| region_contains_point(region, center.x, center.y))
    {
        let (x, y) = clamp_global_in_region(global.x, global.y, region);
        return Some((idx, x, y));
    }
    if valid.len() == 1
        && let Some(&(idx, region)) = valid.first()
    {
        let (x, y) = map_linear_in_region(point, region);
        return Some((idx, x, y));
    }
    None
}

/// Maps a normalized `0..=999` [`ViewportPoint`] and optional target [`MonitorGeometry`]
/// onto a matching valid [`EisRegion`], returning `(region_index, x, y)`.
///
/// Zero-size regions (`width == 0 || height == 0`) are skipped before division or clamping.
pub fn map_viewport_to_eis_region(
    point: ViewportPoint,
    target: Option<&MonitorGeometry>,
    regions: &[EisRegion],
) -> Option<(usize, f32, f32)> {
    let valid: Vec<(usize, &EisRegion)> = regions
        .iter()
        .enumerate()
        .filter(|(_, r)| r.width > 0 && r.height > 0)
        .collect();

    if valid.is_empty() {
        let geom = target?;
        let global = geom.normalized_to_logical(point);
        return (global.x >= 0 && global.y >= 0)
            .then(|| (0, i32_to_f32(global.x), i32_to_f32(global.y)));
    }

    match target {
        Some(geom) => map_with_target_geometry(point, geom, &valid),
        None => valid.first().map(|&(idx, region)| {
            let (x, y) = map_linear_in_region(point, region);
            (idx, x, y)
        }),
    }
}

struct TrackedDevice {
    device: EiDevice,
    pointer_abs: Option<ei::PointerAbsolute>,
    button: Option<ei::Button>,
    scroll: Option<ei::Scroll>,
    keyboard: Option<ei::Keyboard>,
    text: Option<ei::Text>,
    regions: Vec<EisRegion>,
    keymap_chars: Option<HashMap<char, (u32, bool)>>,
    resumed: bool,
    emulating: bool,
    pressed_buttons: Vec<u32>,
    pressed_keys: Vec<u32>,
}

impl TrackedDevice {
    fn from_ei_device(device: EiDevice) -> Self {
        let regions = device.regions().iter().map(EisRegion::from).collect();
        let keymap_chars = parse_device_keymap(&device);
        Self {
            pointer_abs: device.interface::<ei::PointerAbsolute>(),
            button: device.interface::<ei::Button>(),
            scroll: device.interface::<ei::Scroll>(),
            keyboard: device.interface::<ei::Keyboard>(),
            text: device.interface::<ei::Text>(),
            device,
            regions,
            keymap_chars,
            resumed: false,
            emulating: false,
            pressed_buttons: Vec::new(),
            pressed_keys: Vec::new(),
        }
    }

    fn lookup_char(&self, ch: char) -> Option<(u32, bool)> {
        lookup_char_in_keymap(self.keymap_chars.as_ref(), ch)
    }
}

fn lookup_char_in_keymap(
    keymap_chars: Option<&HashMap<char, (u32, bool)>>,
    ch: char,
) -> Option<(u32, bool)> {
    if let Some(map) = keymap_chars {
        return map.get(&ch).copied();
    }
    char_to_keystroke(ch).map(|stroke| (stroke.keycode, (stroke.modifiers & MOD_SHIFT) != 0))
}

enum EisConnectSource {
    EnvOrPortal,
    Stream(UnixStream),
}

enum EisCommand {
    Execute(
        DesktopAction,
        std::sync::mpsc::Sender<Result<(), PortError>>,
    ),
    SetTargetGeometry(Option<MonitorGeometry>),
    #[cfg(test)]
    DrainEvents(std::sync::mpsc::Sender<Result<(), PortError>>),
    #[cfg(test)]
    IsPointerResumedAndEmulating(std::sync::mpsc::Sender<(bool, bool)>),
}

/// Input actuator using `xdg-desktop-portal` `RemoteDesktop` + `libei`/`EIS` (`reis`).
#[derive(Debug)]
pub struct EisInputActuator {
    tx: Option<std::sync::mpsc::Sender<EisCommand>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for EisInputActuator {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl EisInputActuator {
    /// Connects via `LIBEI_SOCKET` if present, otherwise opens an `xdg-desktop-portal`
    /// `RemoteDesktop` session (`Keyboard | Pointer`) and connects to EIS.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if portal negotiation, EI handshake, or device readiness fails.
    pub async fn connect(
        runtime: Handle,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        Self::spawn_worker(runtime, EisConnectSource::EnvOrPortal, target_geometry).await
    }

    /// Connects directly over an existing EI `UnixStream` (used by portal handoff and tests).
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if the EI handshake or device readiness fails.
    pub async fn connect_stream(
        runtime: Handle,
        stream: UnixStream,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        Self::spawn_worker(runtime, EisConnectSource::Stream(stream), target_geometry).await
    }

    async fn spawn_worker(
        runtime: Handle,
        source: EisConnectSource,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let worker = std::thread::Builder::new()
            .name("wingsuit-eis".into())
            .spawn(move || run_eis_worker(&runtime, source, target_geometry, ready_tx))
            .map_err(|err| PortError::new("eis_input", format!("spawn EIS thread: {err}")))?;
        let tx = ready_rx
            .await
            .map_err(|_| PortError::new("eis_input", "EIS worker exited during startup"))??;
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    /// Updates the active monitor geometry used to map normalized viewport points onto EIS regions.
    pub fn set_target_geometry(&mut self, geometry: Option<MonitorGeometry>) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(EisCommand::SetTargetGeometry(geometry));
        }
    }

    #[cfg(test)]
    fn drain_events(&self) -> Result<(), PortError> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| PortError::new("eis_input", "EIS worker channel closed"))?;
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        tx.send(EisCommand::DrainEvents(reply_tx))
            .map_err(|_| PortError::new("eis_input", "EIS worker thread stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| PortError::new("eis_input", "EIS worker dropped reply"))?
    }

    #[cfg(test)]
    fn is_pointer_resumed_and_emulating(&self) -> (bool, bool) {
        let Some(tx) = &self.tx else {
            return (false, false);
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        if tx
            .send(EisCommand::IsPointerResumedAndEmulating(reply_tx))
            .is_err()
        {
            return (false, false);
        }
        reply_rx.recv().unwrap_or((false, false))
    }
}

impl InputActuator for EisInputActuator {
    fn execute(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| PortError::new("eis_input", "EIS worker channel closed"))?;
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        tx.send(EisCommand::Execute(action.clone(), reply_tx))
            .map_err(|_| PortError::new("eis_input", "EIS worker thread stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| PortError::new("eis_input", "EIS worker dropped reply"))?
    }
}

fn connect_eis_client_on_worker(
    runtime: &Handle,
    source: EisConnectSource,
    target_geometry: Option<MonitorGeometry>,
) -> Result<EisClient, PortError> {
    if runtime.runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread {
        let worker_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| {
                PortError::new(
                    "eis_input",
                    format!("EIS current-thread runtime init failed: {err}"),
                )
            })?;
        let mut client = worker_rt.block_on(EisClient::connect_source(
            worker_rt.handle().clone(),
            source,
            target_geometry,
        ))?;
        client.worker_rt = Some(worker_rt);
        return Ok(client);
    }
    runtime.block_on(EisClient::connect_source(
        runtime.clone(),
        source,
        target_geometry,
    ))
}

fn run_eis_worker(
    runtime: &Handle,
    source: EisConnectSource,
    target_geometry: Option<MonitorGeometry>,
    ready_tx: tokio::sync::oneshot::Sender<Result<std::sync::mpsc::Sender<EisCommand>, PortError>>,
) {
    let client = match connect_eis_client_on_worker(runtime, source, target_geometry) {
        Ok(client) => client,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };
    run_eis_command_loop(client, ready_tx);
}

fn run_eis_command_loop(
    mut client: EisClient,
    ready_tx: tokio::sync::oneshot::Sender<Result<std::sync::mpsc::Sender<EisCommand>, PortError>>,
) {
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
    if ready_tx.send(Ok(cmd_tx)).is_err() {
        return;
    }
    while let Ok(cmd) = cmd_rx.recv() {
        handle_eis_command(&mut client, cmd);
    }
}

fn handle_eis_command(client: &mut EisClient, cmd: EisCommand) {
    match cmd {
        EisCommand::Execute(action, reply_tx) => {
            let _ = reply_tx.send(client.execute_action(&action));
        }
        EisCommand::SetTargetGeometry(geometry) => {
            client.set_target_geometry(geometry);
        }
        #[cfg(test)]
        EisCommand::DrainEvents(reply_tx) => {
            let _ = reply_tx.send(client.drain_events());
        }
        #[cfg(test)]
        EisCommand::IsPointerResumedAndEmulating(reply_tx) => {
            let state = client
                .devices
                .iter()
                .find(|d| d.pointer_abs.is_some())
                .map_or((false, false), |d| (d.resumed, d.emulating));
            let _ = reply_tx.send(state);
        }
    }
}

struct EisClient {
    runtime: Handle,
    context: ei::Context,
    connection: EiConnection,
    events: EiConvertEventStream,
    devices: Vec<TrackedDevice>,
    target_geometry: Option<MonitorGeometry>,
    started_at: Instant,
    next_sequence: u32,
    disconnected: Option<String>,
    _portal_session: Option<PortalSession<RemoteDesktop>>,
    // Must stay last so `Drop` releases devices and portal session before stopping the worker runtime.
    worker_rt: Option<tokio::runtime::Runtime>,
}

impl Drop for EisClient {
    fn drop(&mut self) {
        let _ = self.drain_events();
        self.release_and_stop_active_devices();
        if self.disconnected.is_none() {
            self.connection.connection().disconnect();
            let _ = self.connection.flush();
        }
    }
}

impl EisClient {
    async fn connect_source(
        runtime: Handle,
        source: EisConnectSource,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        match source {
            EisConnectSource::EnvOrPortal => Self::connect(runtime, target_geometry).await,
            EisConnectSource::Stream(stream) => {
                Self::connect_stream(runtime, stream, target_geometry).await
            }
        }
    }

    async fn connect(
        runtime: Handle,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        if let Some(ctx) = ei::Context::connect_to_env().map_err(|err| {
            PortError::new("eis_input", format!("LIBEI_SOCKET connect failed: {err}"))
        })? {
            debug!("connected to EIS via LIBEI_SOCKET");
            return Self::init_from_context(runtime, ctx, None, None, target_geometry).await;
        }

        let (stream, session, granted_devices) = open_portal_eis_stream().await?;
        stream
            .set_nonblocking(true)
            .map_err(|err| PortError::new("eis_input", format!("set_nonblocking failed: {err}")))?;
        let ctx = ei::Context::new(stream)
            .map_err(|err| PortError::new("eis_input", format!("EI context init failed: {err}")))?;
        Self::init_from_context(
            runtime,
            ctx,
            Some(session),
            Some(granted_devices),
            target_geometry,
        )
        .await
    }

    async fn connect_stream(
        runtime: Handle,
        stream: UnixStream,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        stream
            .set_nonblocking(true)
            .map_err(|err| PortError::new("eis_input", format!("set_nonblocking failed: {err}")))?;
        let ctx = ei::Context::new(stream)
            .map_err(|err| PortError::new("eis_input", format!("EI context init failed: {err}")))?;
        Self::init_from_context(runtime, ctx, None, None, target_geometry).await
    }

    fn set_target_geometry(&mut self, geometry: Option<MonitorGeometry>) {
        self.target_geometry = geometry;
    }

    async fn init_from_context(
        runtime: Handle,
        context: ei::Context,
        portal_session: Option<PortalSession<RemoteDesktop>>,
        expected_devices: Option<DeviceType>,
        target_geometry: Option<MonitorGeometry>,
    ) -> Result<Self, PortError> {
        let (connection, events) = tokio::time::timeout(
            STARTUP_TIMEOUT,
            context.handshake_tokio("wingsuit", ei::handshake::ContextType::Sender),
        )
        .await
        .map_err(|_| PortError::new("eis_input", "EI handshake timed out"))?
        .map_err(|err| PortError::new("eis_input", format!("EI handshake failed: {err}")))?;

        let mut client = Self {
            runtime,
            context,
            connection,
            events,
            devices: Vec::new(),
            target_geometry,
            started_at: Instant::now(),
            next_sequence: 1,
            disconnected: None,
            _portal_session: portal_session,
            worker_rt: None,
        };

        client.wait_until_devices_ready(expected_devices).await?;
        Ok(client)
    }

    async fn wait_until_devices_ready(
        &mut self,
        expected_devices: Option<DeviceType>,
    ) -> Result<(), PortError> {
        let deadline = tokio::time::Instant::now() + STARTUP_TIMEOUT;
        let mut grace_deadline: Option<tokio::time::Instant> = None;

        loop {
            if let Some(reason) = &self.disconnected {
                return Err(PortError::new("eis_input", reason.clone()));
            }
            if self.startup_devices_satisfied(expected_devices) {
                return Ok(());
            }

            let wait_until =
                self.next_startup_deadline(expected_devices, deadline, &mut grace_deadline);
            match tokio::time::timeout_at(wait_until, self.events.next()).await {
                Ok(item) => self.consume_stream_item(item)?,
                Err(_) if self.mandatory_devices_resumed(expected_devices) => return Ok(()),
                Err(_) => {
                    return Err(PortError::new(
                        "eis_input",
                        "timed out waiting for EIS mandatory devices to resume",
                    ));
                }
            }
        }
    }

    fn next_startup_deadline(
        &self,
        expected: Option<DeviceType>,
        startup_deadline: tokio::time::Instant,
        grace_deadline: &mut Option<tokio::time::Instant>,
    ) -> tokio::time::Instant {
        if self.mandatory_devices_resumed(expected) {
            let grace = *grace_deadline
                .get_or_insert_with(|| tokio::time::Instant::now() + SPLIT_DEVICE_GRACE);
            grace.min(startup_deadline)
        } else {
            *grace_deadline = None;
            startup_deadline
        }
    }

    fn device_capability_flags(&self) -> Vec<(bool, bool, bool, bool, bool)> {
        self.devices
            .iter()
            .map(|d| {
                (
                    d.resumed,
                    d.pointer_abs.is_some(),
                    d.button.is_some(),
                    d.scroll.is_some(),
                    d.keyboard.is_some(),
                )
            })
            .collect()
    }

    fn mandatory_devices_resumed(&self, expected: Option<DeviceType>) -> bool {
        let flags = self.device_capability_flags();
        evaluate_device_readiness(&flags, expected).0
    }

    fn startup_devices_satisfied(&self, expected: Option<DeviceType>) -> bool {
        let flags = self.device_capability_flags();
        evaluate_device_readiness(&flags, expected).1
    }

    fn drain_events(&mut self) -> Result<(), PortError> {
        if let Some(reason) = &self.disconnected {
            return Err(PortError::new("eis_input", reason.clone()));
        }

        let read_res = self.context.read();
        self.drain_ready_events()?;
        match read_res {
            Ok(_) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                let msg = self
                    .disconnected
                    .get_or_insert_with(|| "EIS connection closed (EOF)".into())
                    .clone();
                Err(PortError::new("eis_input", msg))
            }
            Err(err) => {
                let msg = format!("EIS stream error: {err}");
                self.disconnected = Some(msg.clone());
                Err(PortError::new("eis_input", msg))
            }
        }
    }

    fn drain_ready_events(&mut self) -> Result<(), PortError> {
        let mut cx = TaskContext::from_waker(Waker::noop());
        loop {
            match self.events.poll_next_unpin(&mut cx) {
                Poll::Ready(item) => self.consume_stream_item(item)?,
                Poll::Pending => return Ok(()),
            }
        }
    }

    fn consume_stream_item(
        &mut self,
        item: Option<Result<EiEvent, reis::Error>>,
    ) -> Result<(), PortError> {
        match item {
            Some(Ok(event)) => {
                self.handle_ei_event(event)?;
                if let Some(reason) = &self.disconnected {
                    return Err(PortError::new("eis_input", reason.clone()));
                }
                Ok(())
            }
            Some(Err(err)) => {
                let msg = format!("EIS stream error: {err}");
                self.disconnected = Some(msg.clone());
                Err(PortError::new("eis_input", msg))
            }
            None => {
                let msg = self
                    .disconnected
                    .get_or_insert_with(|| "EIS connection closed (EOF)".into())
                    .clone();
                Err(PortError::new("eis_input", msg))
            }
        }
    }

    fn handle_ei_event(&mut self, event: EiEvent) -> Result<(), PortError> {
        match event {
            EiEvent::SeatAdded(added) => {
                added.seat.bind_capabilities(desired_seat_capabilities());
                self.flush_connection()?;
            }
            EiEvent::DeviceAdded(added) => self.on_device_added(added.device)?,
            EiEvent::DeviceResumed(resumed) => self.on_device_resumed(&resumed.device),
            EiEvent::DevicePaused(paused) => self.on_device_paused(&paused.device),
            EiEvent::DeviceRemoved(removed) => {
                self.devices.retain(|entry| entry.device != removed.device);
            }
            EiEvent::Disconnected(disc) => {
                let detail = disc
                    .explanation
                    .unwrap_or_else(|| format!("{:?}", disc.reason));
                self.disconnected = Some(format!("EIS disconnected: {detail}"));
            }
            _ => {}
        }
        Ok(())
    }

    fn on_device_added(&mut self, device: EiDevice) -> Result<(), PortError> {
        if device.device().version() >= 3 {
            device.device().ready();
            self.flush_connection()?;
        }
        if let Some(existing) = self.devices.iter_mut().find(|d| d.device == device) {
            *existing = TrackedDevice::from_ei_device(device);
        } else {
            self.devices.push(TrackedDevice::from_ei_device(device));
        }
        Ok(())
    }

    fn on_device_resumed(&mut self, device: &EiDevice) {
        if let Some(tracked) = self.devices.iter_mut().find(|d| &d.device == device) {
            tracked.resumed = true;
        }
    }

    fn on_device_paused(&mut self, device: &EiDevice) {
        if let Some(tracked) = self.devices.iter_mut().find(|d| &d.device == device) {
            tracked.resumed = false;
            tracked.emulating = false;
            tracked.pressed_buttons.clear();
            tracked.pressed_keys.clear();
        }
    }

    fn flush_connection(&self) -> Result<(), PortError> {
        self.connection
            .flush()
            .map_err(|err| PortError::new("eis_input", format!("EIS flush failed: {err}")))
    }

    fn timestamp_us(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    fn ensure_device_ready(&mut self, idx: usize) -> Result<(), PortError> {
        if let Some(reason) = &self.disconnected {
            return Err(PortError::new("eis_input", reason.clone()));
        }
        let target = self
            .devices
            .get(idx)
            .ok_or_else(|| PortError::new("eis_input", "target EIS device removed"))?;
        if !target.resumed {
            let target_device = target.device.clone();
            self.wait_for_device_resume(&target_device)?;
        }
        self.start_emulating_if_needed(idx)
    }

    fn wait_for_device_resume(&mut self, target: &EiDevice) -> Result<(), PortError> {
        let deadline = Instant::now() + PAUSED_WAIT_TIMEOUT;
        loop {
            self.drain_events()?;
            let is_resumed = self
                .devices
                .iter()
                .find(|d| &d.device == target)
                .ok_or_else(|| PortError::new("eis_input", "target EIS device removed"))?
                .resumed;
            if is_resumed {
                return Ok(());
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(PortError::new(
                    "eis_input",
                    "target EIS device remained paused",
                ));
            };
            if remaining.is_zero() {
                return Err(PortError::new(
                    "eis_input",
                    "target EIS device remained paused",
                ));
            }
            let fd = self.context.as_fd();
            let mut fds = [PollFd::new(&fd, PollFlags::IN)];
            let timeout = Timespec {
                tv_sec: i64::try_from(remaining.as_secs()).unwrap_or(i64::MAX),
                tv_nsec: i64::from(remaining.subsec_nanos()),
            };
            let _ = poll(&mut fds, Some(&timeout));
        }
    }

    fn start_emulating_if_needed(&mut self, idx: usize) -> Result<(), PortError> {
        let serial = self.connection.serial();
        let seq = self.next_sequence;
        let dev = self
            .devices
            .get_mut(idx)
            .ok_or_else(|| PortError::new("eis_input", "target EIS device missing"))?;
        if !dev.emulating {
            dev.device.device().start_emulating(serial, seq);
            dev.emulating = true;
            self.next_sequence = seq.wrapping_add(1).max(1);
        }
        Ok(())
    }

    fn send_frame(&self, idx: usize) -> Result<(), PortError> {
        let serial = self.connection.serial();
        let ts = self.timestamp_us();
        let dev = self
            .devices
            .get(idx)
            .ok_or_else(|| PortError::new("eis_input", "target EIS device missing"))?;
        dev.device.device().frame(serial, ts);
        Ok(())
    }

    fn select_pointer_coords(&self, point: ViewportPoint) -> Result<(usize, f32, f32), PortError> {
        let mut flat_regions = Vec::new();
        let mut dev_indices = Vec::new();
        let mut pointer_devs = Vec::new();

        for (dev_idx, dev) in self.devices.iter().enumerate() {
            if dev.pointer_abs.is_some() {
                pointer_devs.push(dev_idx);
                for region in &dev.regions {
                    flat_regions.push(region.clone());
                    dev_indices.push(dev_idx);
                }
            }
        }

        if pointer_devs.is_empty() {
            return Err(PortError::new(
                "eis_input",
                "no EIS absolute pointer device available",
            ));
        }

        if flat_regions.is_empty() {
            let (_, x, y) = map_viewport_to_eis_region(point, self.target_geometry.as_ref(), &[])
                .ok_or_else(|| {
                PortError::new(
                    "eis_input",
                    "cannot map viewport coordinate without EIS regions or valid monitor geometry",
                )
            })?;
            let dev_idx = *pointer_devs
                .first()
                .ok_or_else(|| PortError::new("eis_input", "missing pointer device"))?;
            return Ok((dev_idx, x, y));
        }

        let (region_idx, x, y) =
            map_viewport_to_eis_region(point, self.target_geometry.as_ref(), &flat_regions)
                .ok_or_else(|| {
                    PortError::new(
                        "eis_input",
                        "no matching EIS region for target monitor geometry",
                    )
                })?;
        let dev_idx = *dev_indices
            .get(region_idx)
            .ok_or_else(|| PortError::new("eis_input", "mapped EIS region index out of bounds"))?;
        Ok((dev_idx, x, y))
    }

    fn find_button_device(&self, preferred: usize) -> Result<usize, PortError> {
        if self
            .devices
            .get(preferred)
            .is_some_and(|d| d.button.is_some())
        {
            return Ok(preferred);
        }
        self.devices
            .iter()
            .position(|d| d.button.is_some())
            .ok_or_else(|| PortError::new("eis_input", "no EIS button device available"))
    }

    fn find_scroll_device(&self, preferred: usize) -> Result<usize, PortError> {
        if self
            .devices
            .get(preferred)
            .is_some_and(|d| d.scroll.is_some())
        {
            return Ok(preferred);
        }
        self.devices
            .iter()
            .position(|d| d.scroll.is_some())
            .ok_or_else(|| PortError::new("eis_input", "no EIS scroll device available"))
    }

    fn find_keyboard_device(&self) -> Option<usize> {
        self.devices.iter().position(|d| d.keyboard.is_some())
    }

    fn find_text_device(&self, preferred: Option<usize>) -> Option<usize> {
        if let Some(idx) = preferred
            && self.devices.get(idx).is_some_and(|d| d.text.is_some())
        {
            return Some(idx);
        }
        self.devices.iter().position(|d| d.text.is_some())
    }

    fn emit_motion_abs(&mut self, dev_idx: usize, x: f32, y: f32) -> Result<(), PortError> {
        self.ensure_device_ready(dev_idx)?;
        let ptr = self
            .devices
            .get(dev_idx)
            .and_then(|d| d.pointer_abs.as_ref())
            .ok_or_else(|| PortError::new("eis_input", "pointer_abs interface unavailable"))?;
        ptr.motion_absolute(x, y);
        self.send_frame(dev_idx)
    }

    fn emit_button(
        &mut self,
        dev_idx: usize,
        code: u32,
        state: ei::button::ButtonState,
    ) -> Result<(), PortError> {
        self.ensure_device_ready(dev_idx)?;
        let dev = self
            .devices
            .get_mut(dev_idx)
            .ok_or_else(|| PortError::new("eis_input", "button device missing"))?;
        let btn = dev
            .button
            .as_ref()
            .ok_or_else(|| PortError::new("eis_input", "button interface unavailable"))?;
        btn.button(code, state);
        update_pressed_list(
            &mut dev.pressed_buttons,
            code,
            state == ei::button::ButtonState::Press,
        );
        self.send_frame(dev_idx)
    }

    fn emit_key(
        &mut self,
        dev_idx: usize,
        code: u32,
        state: ei::keyboard::KeyState,
    ) -> Result<(), PortError> {
        self.ensure_device_ready(dev_idx)?;
        let dev = self
            .devices
            .get_mut(dev_idx)
            .ok_or_else(|| PortError::new("eis_input", "keyboard device missing"))?;
        let kbd = dev
            .keyboard
            .as_ref()
            .ok_or_else(|| PortError::new("eis_input", "keyboard interface unavailable"))?;
        kbd.key(code, state);
        update_pressed_list(
            &mut dev.pressed_keys,
            code,
            state == ei::keyboard::KeyState::Press,
        );
        self.send_frame(dev_idx)
    }

    fn tap_key(&mut self, dev_idx: usize, code: u32) -> Result<(), PortError> {
        self.emit_key(dev_idx, code, ei::keyboard::KeyState::Press)?;
        self.emit_key(dev_idx, code, ei::keyboard::KeyState::Released)
    }

    fn emit_text_utf8(&mut self, dev_idx: usize, text: &str) -> Result<(), PortError> {
        for chunk in utf8_chunks(text, EI_TEXT_MAX_UTF8_LEN) {
            self.ensure_device_ready(dev_idx)?;
            let iface = self
                .devices
                .get(dev_idx)
                .and_then(|d| d.text.as_ref())
                .ok_or_else(|| PortError::new("eis_input", "text interface unavailable"))?;
            iface.utf8(chunk);
            self.send_frame(dev_idx)?;
        }
        Ok(())
    }

    fn move_to(&mut self, to: ViewportPoint) -> Result<(), PortError> {
        let (ptr_idx, x, y) = self.select_pointer_coords(to)?;
        self.emit_motion_abs(ptr_idx, x, y)
    }

    fn click_once(&mut self, at: ViewportPoint, button: MouseButton) -> Result<(), PortError> {
        let (ptr_idx, x, y) = self.select_pointer_coords(at)?;
        let btn_idx = self.find_button_device(ptr_idx)?;
        let code = mouse_button_code(button);
        self.emit_motion_abs(ptr_idx, x, y)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Press)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Released)
    }

    fn double_click(&mut self, at: ViewportPoint, button: MouseButton) -> Result<(), PortError> {
        let (ptr_idx, x, y) = self.select_pointer_coords(at)?;
        let btn_idx = self.find_button_device(ptr_idx)?;
        let code = mouse_button_code(button);
        self.emit_motion_abs(ptr_idx, x, y)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Press)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Released)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Press)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Released)
    }

    fn drag(
        &mut self,
        from: ViewportPoint,
        to: ViewportPoint,
        button: MouseButton,
    ) -> Result<(), PortError> {
        let (from_idx, fx, fy) = self.select_pointer_coords(from)?;
        let (to_idx, tx, ty) = self.select_pointer_coords(to)?;
        let btn_idx = self.find_button_device(from_idx)?;
        let code = mouse_button_code(button);

        self.emit_motion_abs(from_idx, fx, fy)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Press)?;
        self.emit_motion_abs(to_idx, tx, ty)?;
        self.emit_button(btn_idx, code, ei::button::ButtonState::Released)
    }

    fn scroll(&mut self, at: ViewportPoint, delta: ScrollDelta) -> Result<(), PortError> {
        let (ptr_idx, x, y) = self.select_pointer_coords(at)?;
        let scroll_idx = self.find_scroll_device(ptr_idx)?;
        self.emit_motion_abs(ptr_idx, x, y)?;
        if delta.dx == 0 && delta.dy == 0 {
            return Ok(());
        }
        self.ensure_device_ready(scroll_idx)?;
        let scroll = self
            .devices
            .get(scroll_idx)
            .and_then(|d| d.scroll.as_ref())
            .ok_or_else(|| PortError::new("eis_input", "scroll interface unavailable"))?;
        scroll.scroll_discrete(
            delta.dx.saturating_mul(SCROLL_DISCRETE_UNIT),
            delta.dy.saturating_mul(SCROLL_DISCRETE_UNIT),
        );
        self.send_frame(scroll_idx)
    }

    fn type_text(&mut self, text: &str, press_enter: bool) -> Result<(), PortError> {
        let kbd_idx = self.find_keyboard_device();
        let text_idx = self.find_text_device(kbd_idx);
        if kbd_idx.is_none() && text_idx.is_none() {
            return Err(PortError::new(
                "eis_input",
                "no EIS keyboard or text device available",
            ));
        }

        let mut pending_utf8 = String::new();
        for ch in text.chars() {
            if let Some(idx) = kbd_idx
                && let Some((code, needs_shift)) =
                    self.devices.get(idx).and_then(|d| d.lookup_char(ch))
            {
                self.flush_pending_utf8(text_idx, &mut pending_utf8)?;
                self.tap_char_keycode(idx, code, needs_shift)?;
            } else if text_idx.is_some() {
                pending_utf8.push(ch);
            }
        }
        self.flush_pending_utf8(text_idx, &mut pending_utf8)?;

        if press_enter && let Some(idx) = kbd_idx {
            self.tap_key(idx, KEY_ENTER)?;
        }
        Ok(())
    }

    fn flush_pending_utf8(
        &mut self,
        text_idx: Option<usize>,
        pending: &mut String,
    ) -> Result<(), PortError> {
        if pending.is_empty() {
            return Ok(());
        }
        if let Some(idx) = text_idx {
            let text = std::mem::take(pending);
            self.emit_text_utf8(idx, &text)?;
        } else {
            pending.clear();
        }
        Ok(())
    }

    fn tap_char_keycode(
        &mut self,
        dev_idx: usize,
        code: u32,
        needs_shift: bool,
    ) -> Result<(), PortError> {
        if needs_shift {
            self.emit_key(dev_idx, KEY_LEFTSHIFT, ei::keyboard::KeyState::Press)?;
        }
        self.tap_key(dev_idx, code)?;
        if needs_shift {
            self.emit_key(dev_idx, KEY_LEFTSHIFT, ei::keyboard::KeyState::Released)?;
        }
        Ok(())
    }

    fn press_combination(&mut self, keys: &[String]) -> Result<(), PortError> {
        let kbd_idx = self
            .find_keyboard_device()
            .ok_or_else(|| PortError::new("eis_input", "no EIS keyboard device available"))?;
        let (modifiers, triggers) = resolve_key_combination(keys)?;
        let mod_codes = modifier_mask_to_evdev_codes(modifiers);

        for &code in &mod_codes {
            self.emit_key(kbd_idx, code, ei::keyboard::KeyState::Press)?;
        }
        for code in triggers {
            self.tap_key(kbd_idx, code)?;
        }
        for &code in mod_codes.iter().rev() {
            self.emit_key(kbd_idx, code, ei::keyboard::KeyState::Released)?;
        }
        Ok(())
    }

    fn release_and_stop_active_devices(&mut self) {
        let serial = self.connection.serial();
        let ts = self.timestamp_us();
        for dev in &mut self.devices {
            if !(dev.resumed && dev.emulating) {
                continue;
            }
            if let Some(btn) = &dev.button {
                for code in dev.pressed_buttons.drain(..) {
                    btn.button(code, ei::button::ButtonState::Released);
                    dev.device.device().frame(serial, ts);
                }
            }
            if let Some(kbd) = &dev.keyboard {
                for code in dev.pressed_keys.drain(..).rev() {
                    kbd.key(code, ei::keyboard::KeyState::Released);
                    dev.device.device().frame(serial, ts);
                }
            }
            dev.device.device().stop_emulating(serial);
            dev.emulating = false;
        }
    }

    fn execute_action(&mut self, action: &DesktopAction) -> Result<(), PortError> {
        self.drain_events()?;
        match action {
            DesktopAction::Move { to } => self.move_to(*to)?,
            DesktopAction::Click { at, button } => self.click_once(*at, *button)?,
            DesktopAction::DoubleClick { at, button } => self.double_click(*at, *button)?,
            DesktopAction::Drag { from, to, button } => self.drag(*from, *to, *button)?,
            DesktopAction::Scroll { at, delta } => self.scroll(*at, *delta)?,
            DesktopAction::TypeText { text, press_enter } => {
                self.type_text(text, *press_enter)?;
            }
            DesktopAction::KeyCombination { keys } => self.press_combination(keys)?,
            DesktopAction::Wait { millis } => {
                self.wait_millis(*millis);
                return Ok(());
            }
        }
        self.flush_connection()
    }

    fn wait_millis(&self, millis: u32) {
        let dur = Duration::from_millis(u64::from(millis.min(MAX_WAIT_MILLIS)));
        if let Some(rt) = &self.worker_rt {
            rt.block_on(async {
                tokio::time::sleep(dur).await;
            });
        } else {
            self.runtime.block_on(async {
                tokio::time::sleep(dur).await;
            });
        }
    }
}

fn desired_seat_capabilities() -> BitFlags<DeviceCapability> {
    DeviceCapability::PointerAbsolute
        | DeviceCapability::Button
        | DeviceCapability::Scroll
        | DeviceCapability::Keyboard
        | DeviceCapability::Text
}

fn evaluate_device_readiness(
    devices: &[(bool, bool, bool, bool, bool)],
    expected: Option<DeviceType>,
) -> (bool, bool) {
    if devices.is_empty() || !devices.iter().all(|d| d.0) {
        return (false, false);
    }
    let expect_ptr = expected.is_none_or(|types| types.contains(DeviceType::POINTER));
    let expect_kbd = expected.is_none_or(|types| types.contains(DeviceType::KEYBOARD));
    let has_ptr_abs = devices.iter().any(|d| d.0 && d.1);
    let has_button = devices.iter().any(|d| d.0 && d.2);
    let has_scroll = devices.iter().any(|d| d.0 && d.3);
    let has_kbd = devices.iter().any(|d| d.0 && d.4);
    let mandatory_ok = (!expect_ptr || (has_ptr_abs && has_button)) && (!expect_kbd || has_kbd);
    let all_ok = mandatory_ok && (!expect_ptr || has_scroll);
    (mandatory_ok, all_ok)
}

fn update_pressed_list(list: &mut Vec<u32>, code: u32, pressed: bool) {
    if pressed {
        if !list.contains(&code) {
            list.push(code);
        }
    } else {
        list.retain(|&c| c != code);
    }
}

fn utf8_chunks(text: &str, max_bytes: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let Some(rest) = text.get(start..) else {
            break;
        };
        let end_rel = rest
            .char_indices()
            .take_while(|&(idx, ch)| idx.saturating_add(ch.len_utf8()) <= max_bytes)
            .map(|(idx, ch)| idx.saturating_add(ch.len_utf8()))
            .last()
            .unwrap_or_else(|| rest.chars().next().map_or(rest.len(), char::len_utf8));
        if end_rel == 0 {
            break;
        }
        if let Some(chunk) = rest.get(..end_rel) {
            chunks.push(chunk);
        }
        start = start.saturating_add(end_rel);
    }
    chunks
}

fn parse_device_keymap(device: &EiDevice) -> Option<HashMap<char, (u32, bool)>> {
    let km = device.keymap()?;
    if km.type_ != ei::keyboard::KeymapType::Xkb {
        return None;
    }
    match read_and_build_xkb_char_map(&km.fd, km.size) {
        Ok(map) => Some(map),
        Err(err) => {
            warn!(error = %err, "failed to parse EIS XKB keymap; falling back to US QWERTY table");
            None
        }
    }
}

fn read_and_build_xkb_char_map(
    fd: &OwnedFd,
    declared_size: u32,
) -> Result<HashMap<char, (u32, bool)>, PortError> {
    let dup_fd = rustix::io::dup(fd)
        .map_err(|err| PortError::new("eis_input", format!("dup keymap fd failed: {err}")))?;
    let mut file = File::from(dup_fd);
    file.seek(SeekFrom::Start(0))
        .map_err(|err| PortError::new("eis_input", format!("seek keymap fd failed: {err}")))?;

    let limit = u64::from(declared_size).min(MAX_KEYMAP_BYTES);
    let mut raw = Vec::new();
    file.take(limit)
        .read_to_end(&mut raw)
        .map_err(|err| PortError::new("eis_input", format!("read keymap fd failed: {err}")))?;

    let text = String::from_utf8(raw)
        .map_err(|err| PortError::new("eis_input", format!("keymap is not UTF-8: {err}")))?;
    let trimmed = text.trim_end_matches('\0');
    build_xkb_char_map_from_str(trimmed)
}

fn build_xkb_char_map_from_str(text: &str) -> Result<HashMap<char, (u32, bool)>, PortError> {
    let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_string(
        &context,
        text.to_owned(),
        xkb::KEYMAP_FORMAT_TEXT_V1,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .ok_or_else(|| PortError::new("eis_input", "libxkbcommon rejected EIS keymap"))?;

    Ok(extract_xkb_char_map(&keymap))
}

fn extract_xkb_char_map(keymap: &xkb::Keymap) -> HashMap<char, (u32, bool)> {
    let mut map = HashMap::new();
    let min_raw = keymap.min_keycode().raw();
    let max_raw = keymap.max_keycode().raw();
    for level in 0..=1 {
        collect_level_chars(keymap, min_raw, max_raw, level, &mut map);
    }
    map
}

fn collect_level_chars(
    keymap: &xkb::Keymap,
    min_raw: u32,
    max_raw: u32,
    level: xkb::LevelIndex,
    map: &mut HashMap<char, (u32, bool)>,
) {
    for raw in min_raw..=max_raw {
        let Some(evdev) = raw.checked_sub(XKB_KEYCODE_OFFSET).filter(|&v| v != 0) else {
            continue;
        };
        let keycode = xkb::Keycode::new(raw);
        if keymap.num_layouts_for_key(keycode) == 0
            || keymap.num_levels_for_key(keycode, 0) <= level
        {
            continue;
        }
        for &sym in keymap.key_get_syms_by_level(keycode, 0, level) {
            if let Some(ch) = keysym_to_roundtrip_char(sym) {
                map.entry(ch).or_insert((evdev, level == 1));
            }
        }
    }
}

fn keysym_to_roundtrip_char(sym: xkb::Keysym) -> Option<char> {
    if sym.raw() == xkb::keysyms::KEY_NoSymbol {
        return None;
    }
    let ucs = xkb::keysym_to_utf32(sym);
    if ucs == 0 {
        return None;
    }
    let ch = char::from_u32(ucs)?;
    (xkb::utf32_to_keysym(ucs) == sym).then_some(ch)
}

async fn open_portal_eis_stream()
-> Result<(UnixStream, PortalSession<RemoteDesktop>, DeviceType), PortError> {
    let proxy = RemoteDesktop::new()
        .await
        .map_err(|err| PortError::new("eis_input", format!("RemoteDesktop portal init: {err}")))?;
    let session = proxy
        .create_session(CreateSessionOptions::default())
        .await
        .map_err(|err| {
            PortError::new("eis_input", format!("RemoteDesktop create_session: {err}"))
        })?;

    let token_path = default_remote_desktop_restore_token_path();
    let saved_token = token_path.as_deref().and_then(load_restore_token);
    let select_opts = SelectDevicesOptions::default()
        .set_devices(DeviceType::KEYBOARD | DeviceType::POINTER)
        .set_persist_mode(PersistMode::Application)
        .set_restore_token(saved_token.as_deref());
    proxy
        .select_devices(&session, select_opts)
        .await
        .map_err(|err| {
            PortError::new("eis_input", format!("RemoteDesktop select_devices: {err}"))
        })?;

    let response = proxy
        .start(&session, None, StartOptions::default())
        .await
        .map_err(|err| PortError::new("eis_input", format!("RemoteDesktop start: {err}")))?
        .response()
        .map_err(|err| PortError::new("eis_input", format!("RemoteDesktop response: {err}")))?;

    persist_remote_desktop_token(token_path.as_deref(), response.restore_token());
    let granted = response.devices();
    if !granted.contains(DeviceType::POINTER) && !granted.contains(DeviceType::KEYBOARD) {
        return Err(PortError::new(
            "eis_input",
            "RemoteDesktop portal granted no input devices",
        ));
    }

    let fd: OwnedFd = proxy
        .connect_to_eis(&session, ConnectToEISOptions::default())
        .await
        .map_err(|err| {
            PortError::new("eis_input", format!("RemoteDesktop connect_to_eis: {err}"))
        })?;
    Ok((UnixStream::from(fd), session, granted))
}

fn persist_remote_desktop_token(path: Option<&std::path::Path>, token: Option<&str>) {
    let (Some(path), Some(token)) = (path, token) else {
        return;
    };
    if let Err(err) = save_restore_token(path, token) {
        warn!(error = %err, "failed to persist RemoteDesktop restore token");
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::os::fd::BorrowedFd;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::{self, JoinHandle};

    use reis::eis;
    use reis::handshake::EisHandshaker;
    use reis::request::{EisRequest, EisRequestConverter};
    use rustix::fs::{MemfdFlags, memfd_create};
    use wingsuit_core::{OutputId, OutputTransform};

    use super::*;
    use crate::desktop::keymap::{
        KEY_LEFTALT, KEY_LEFTCTRL, KEY_LEFTMETA, compile_us_xkb_keymap,
        xkb_keymap_char_to_keystroke,
    };

    fn make_monitor(
        name: &str,
        origin: (i32, i32),
        logical: (u32, u32),
        physical: (u32, u32),
        scale_milli: u32,
    ) -> MonitorGeometry {
        MonitorGeometry {
            id: OutputId::new(name).expect("valid output id"),
            logical_x: origin.0,
            logical_y: origin.1,
            logical_width: logical.0,
            logical_height: logical.1,
            physical_width: physical.0,
            physical_height: physical.1,
            scale_milli,
            transform: OutputTransform::Normal,
        }
    }

    fn make_region(x: u32, y: u32, width: u32, height: u32) -> EisRegion {
        EisRegion {
            x,
            y,
            width,
            height,
            scale: 1.0,
            mapping_id: None,
        }
    }

    #[test]
    fn maps_single_region_and_clamps_strictly_below_upper_bound() {
        let regions = vec![make_region(0, 0, 1920, 1080)];
        let target = make_monitor("DP-1", (0, 0), (1920, 1080), (1920, 1080), 1000);

        let origin = ViewportPoint::new(0, 0).expect("origin");
        assert_eq!(
            map_viewport_to_eis_region(origin, Some(&target), &regions),
            Some((0, 0.0, 0.0))
        );

        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, Some(&target), &regions),
            Some((0, 960.0, 540.0))
        );

        let max = ViewportPoint::new(999, 999).expect("max");
        let (idx, x, y) = map_viewport_to_eis_region(max, None, &regions).expect("mapped max");
        assert_eq!(idx, 0);
        assert!((0.0..1920.0).contains(&x), "x={x}");
        assert!((0.0..1080.0).contains(&y), "y={y}");
    }

    #[test]
    fn maps_multi_region_and_fractional_scale_monitors() {
        let regions = vec![
            make_region(0, 0, 1920, 1080),
            EisRegion {
                x: 1920,
                y: 0,
                width: 3072,
                height: 1728,
                scale: 1.25,
                mapping_id: Some("stream-2".into()),
            },
        ];
        // 3840x2160 @ 1.25x -> logical 3072x1728
        let right_hidpi = make_monitor("DP-2", (1920, 0), (3072, 1728), (3840, 2160), 1250);
        let mapped =
            map_viewport_to_eis_region(ViewportPoint::CENTER, Some(&right_hidpi), &regions);
        assert_eq!(mapped, Some((1, 3456.0, 864.0)));

        // Center-containment fallback when target logical size differs slightly from EIS region.
        let right_fallback = make_monitor("DP-2", (1920, 0), (3070, 1720), (3840, 2160), 1250);
        let fallback_mapped = map_viewport_to_eis_region(
            ViewportPoint::new(999, 999).expect("pt"),
            Some(&right_fallback),
            &regions,
        )
        .expect("contained by center");
        assert_eq!(fallback_mapped.0, 1);
        assert!((1920.0..4992.0).contains(&fallback_mapped.1));
        assert!((0.0..1728.0).contains(&fallback_mapped.2));
    }

    #[test]
    fn handles_negative_offset_zero_size_and_empty_regions_safely() {
        let neg_monitor = make_monitor("DP-3", (-1920, 0), (1920, 1080), (1920, 1080), 1000);

        let single_region = vec![make_region(0, 0, 1920, 1080)];
        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, Some(&neg_monitor), &single_region),
            Some((0, 960.0, 540.0))
        );

        let multi_region = vec![
            make_region(0, 0, 1920, 1080),
            make_region(1920, 0, 1920, 1080),
        ];
        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, Some(&neg_monitor), &multi_region),
            None
        );

        let zero_then_valid = vec![
            make_region(0, 0, 0, 1080),
            make_region(0, 0, 1920, 0),
            make_region(100, 200, 800, 600),
        ];
        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, None, &zero_then_valid),
            Some((2, 500.0, 500.0))
        );

        let only_zero = vec![make_region(0, 0, 0, 0)];
        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, None, &only_zero),
            None
        );
        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, Some(&neg_monitor), &[]),
            None
        );

        let pos_monitor = make_monitor("DP-1", (100, 50), (1920, 1080), (1920, 1080), 1000);
        assert_eq!(
            map_viewport_to_eis_region(ViewportPoint::CENTER, Some(&pos_monitor), &[]),
            Some((0, 1060.0, 590.0))
        );
    }

    #[test]
    fn translates_buttons_modifiers_and_discrete_scroll() {
        assert_eq!(mouse_button_code(MouseButton::Left), 0x110);
        assert_eq!(mouse_button_code(MouseButton::Right), 0x111);
        assert_eq!(mouse_button_code(MouseButton::Middle), 0x112);

        let (mods, triggers) = resolve_key_combination(&[
            "Ctrl".into(),
            "Alt".into(),
            "Shift".into(),
            "Super".into(),
            "c".into(),
        ])
        .expect("combo");
        assert_eq!(
            modifier_mask_to_evdev_codes(mods),
            vec![KEY_LEFTSHIFT, KEY_LEFTCTRL, KEY_LEFTALT, KEY_LEFTMETA]
        );
        assert_eq!(triggers, vec![46]);
        assert_eq!((-2_i32).saturating_mul(SCROLL_DISCRETE_UNIT), -240);
        assert_eq!(i32::MAX.saturating_mul(SCROLL_DISCRETE_UNIT), i32::MAX);
    }

    #[test]
    fn builds_xkb_char_map_and_chunks_utf8() {
        let raw_keymap = compile_us_xkb_keymap().expect("us keymap");
        let text = std::str::from_utf8(&raw_keymap)
            .expect("utf8")
            .trim_end_matches('\0');
        let ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_string(
            &ctx,
            text.to_owned(),
            xkb::KEYMAP_FORMAT_TEXT_V1,
            xkb::KEYMAP_COMPILE_NO_FLAGS,
        )
        .expect("parse keymap");
        let map = build_xkb_char_map_from_str(text).expect("char map");

        for code in b' '..=b'~' {
            let ch = char::from(code);
            assert_eq!(
                map.get(&ch).copied(),
                xkb_keymap_char_to_keystroke(&keymap, ch),
                "mismatch for ASCII {ch:?}"
            );
        }

        let long_unicode = "é".repeat(200);
        let chunks = utf8_chunks(&long_unicode, EI_TEXT_MAX_UTF8_LEN);
        assert_eq!(chunks.len(), 2);
        assert!(
            chunks
                .iter()
                .all(|c| !c.is_empty() && c.len() <= EI_TEXT_MAX_UTF8_LEN)
        );
        assert_eq!(chunks.concat(), long_unicode);
    }

    #[derive(Clone, Copy)]
    enum MockDeviceLayout {
        Combined,
        SplitPair,
        FourWaves { delay_before_button_ms: i64 },
    }

    struct MockServerConfig {
        layout: MockDeviceLayout,
        with_keymap: bool,
        with_text: bool,
        custom_keymap: Option<Vec<u8>>,
        regions: Vec<(u32, u32, u32, u32, f32)>,
    }

    impl Default for MockServerConfig {
        fn default() -> Self {
            Self {
                layout: MockDeviceLayout::Combined,
                with_keymap: true,
                with_text: true,
                custom_keymap: None,
                regions: vec![(0, 0, 1920, 1080, 1.0)],
            }
        }
    }

    #[derive(Debug, PartialEq)]
    enum RecordedOp {
        Ready(String),
        StartEmulating(String, u32),
        StopEmulating(String),
        MotionAbs(f32, f32),
        Button(u32, eis::button::ButtonState),
        ScrollDiscrete(i32, i32),
        Key(u32, eis::keyboard::KeyState),
        TextUtf8(String),
        Frame(String),
        Disconnected,
    }

    type ControlMsg = (&'static str, std::sync::mpsc::SyncSender<()>);

    fn wait_fd_readable(fd: BorrowedFd<'_>, millis: i64) {
        let mut fds = [PollFd::new(&fd, PollFlags::IN)];
        let timeout = Timespec {
            tv_sec: 0,
            tv_nsec: millis * 1_000_000,
        };
        let _ = poll(&mut fds, Some(&timeout));
    }

    fn spawn_mock_eis_server(
        server_stream: UnixStream,
        cfg: MockServerConfig,
        stop_flag: Arc<AtomicBool>,
        control_rx: Option<std::sync::mpsc::Receiver<ControlMsg>>,
    ) -> JoinHandle<Vec<RecordedOp>> {
        thread::spawn(move || {
            server_stream
                .set_nonblocking(true)
                .expect("set_nonblocking");
            let ctx = eis::Context::new(server_stream).expect("mock eis context");
            let mut converter = accept_mock_handshake(&ctx);
            run_mock_server_loop(&ctx, &mut converter, &cfg, &stop_flag, control_rx.as_ref())
        })
    }

    fn accept_mock_handshake(ctx: &eis::Context) -> EisRequestConverter {
        let mut handshaker = EisHandshaker::new(ctx, 10);
        loop {
            match ctx.read() {
                Ok(0) => wait_fd_readable(ctx.as_fd(), 2),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    wait_fd_readable(ctx.as_fd(), 2);
                }
                Err(e) => panic!("mock handshake read failed: {e}"),
            }
            while let Some(res) = ctx.pending_request() {
                let reis::PendingRequestResult::Request(req) = res else {
                    panic!("unexpected handshake result: {res:?}");
                };
                if let Some(resp) = handshaker.handle_request(req).expect("handshake") {
                    return EisRequestConverter::new(ctx, resp, 10);
                }
            }
        }
    }

    struct MockServerState {
        ops: Vec<RecordedOp>,
        seat: Option<reis::request::Seat>,
        ptr_dev: Option<reis::request::Device>,
        caps: BitFlags<DeviceCapability>,
        keymap_bytes: Option<Vec<u8>>,
        disconnected: bool,
    }

    fn handle_mock_control(
        converter: &EisRequestConverter,
        state: &mut MockServerState,
        control_rx: Option<&std::sync::mpsc::Receiver<ControlMsg>>,
    ) {
        let Some(rx) = control_rx else {
            return;
        };
        while let Ok((cmd, ack)) = rx.try_recv() {
            match cmd {
                "pause_ptr" => {
                    if let Some(d) = &state.ptr_dev {
                        d.paused();
                        converter.handle().flush().expect("flush pause");
                    }
                }
                "resume_ptr" => {
                    if let Some(d) = &state.ptr_dev {
                        d.resumed();
                        converter.handle().flush().expect("flush resume");
                    }
                }
                "ping" => {
                    let _ping = converter.handle().connection().ping(1);
                    converter.handle().flush().expect("flush ping");
                }
                "disconnect" => {
                    converter.handle().disconnected(
                        eis::connection::DisconnectReason::Disconnected,
                        Some("server closed"),
                    );
                    state.disconnected = true;
                }
                _ => {}
            }
            let _ = ack.send(());
        }
    }

    fn handle_mock_request(
        converter: &EisRequestConverter,
        cfg: &MockServerConfig,
        state: &mut MockServerState,
        req: EisRequest,
    ) {
        match req {
            EisRequest::Bind(bind) => bind_mock_devices(converter, cfg, state, &bind.seat),
            EisRequest::Ready(r) => {
                let name = r.device.name().unwrap_or("unnamed").to_owned();
                state.ops.push(RecordedOp::Ready(name.clone()));
                r.device.resumed();
                converter.handle().flush().expect("flush resumed");
                maybe_emit_next_wave(converter, cfg, state, &name);
            }
            EisRequest::Disconnect => {
                state.ops.push(RecordedOp::Disconnected);
                state.disconnected = true;
            }
            other => record_mock_input_request(&mut state.ops, other),
        }
    }

    fn maybe_emit_next_wave(
        converter: &EisRequestConverter,
        cfg: &MockServerConfig,
        state: &mut MockServerState,
        ready_name: &str,
    ) {
        let MockDeviceLayout::FourWaves {
            delay_before_button_ms,
        } = cfg.layout
        else {
            return;
        };
        let Some(seat) = state.seat.as_ref() else {
            return;
        };
        match ready_name {
            "pointer_abs" => {
                let mut k_caps = BitFlags::from(DeviceCapability::Keyboard);
                if cfg.with_text {
                    k_caps |= DeviceCapability::Text;
                }
                let _kbd =
                    add_mock_device(seat, "keyboard", k_caps, &[], state.keymap_bytes.as_deref());
                converter.handle().flush().expect("flush keyboard wave");
            }
            "keyboard" => {
                if delay_before_button_ms > 0 {
                    let timeout = Timespec {
                        tv_sec: 0,
                        tv_nsec: delay_before_button_ms * 1_000_000,
                    };
                    let _ = poll(&mut [], Some(&timeout));
                }
                let _btn = add_mock_device(
                    seat,
                    "button",
                    BitFlags::from(DeviceCapability::Button),
                    &[],
                    None,
                );
                converter.handle().flush().expect("flush button wave");
            }
            "button" => {
                let _scroll = add_mock_device(
                    seat,
                    "scroll",
                    BitFlags::from(DeviceCapability::Scroll),
                    &[],
                    None,
                );
                converter.handle().flush().expect("flush scroll wave");
            }
            _ => {}
        }
    }

    fn bind_mock_devices(
        converter: &EisRequestConverter,
        cfg: &MockServerConfig,
        state: &mut MockServerState,
        seat: &reis::request::Seat,
    ) {
        state.seat = Some(seat.clone());
        match cfg.layout {
            MockDeviceLayout::Combined => {
                state.ptr_dev = Some(add_mock_device(
                    seat,
                    "combined",
                    state.caps,
                    &cfg.regions,
                    state.keymap_bytes.as_deref(),
                ));
            }
            MockDeviceLayout::SplitPair => {
                let p_caps = DeviceCapability::PointerAbsolute
                    | DeviceCapability::Button
                    | DeviceCapability::Scroll;
                let mut k_caps = BitFlags::from(DeviceCapability::Keyboard);
                if cfg.with_text {
                    k_caps |= DeviceCapability::Text;
                }
                state.ptr_dev = Some(add_mock_device(seat, "pointer", p_caps, &cfg.regions, None));
                let _kbd =
                    add_mock_device(seat, "keyboard", k_caps, &[], state.keymap_bytes.as_deref());
            }
            MockDeviceLayout::FourWaves { .. } => {
                state.ptr_dev = Some(add_mock_device(
                    seat,
                    "pointer_abs",
                    BitFlags::from(DeviceCapability::PointerAbsolute),
                    &cfg.regions,
                    None,
                ));
            }
        }
        converter.handle().flush().expect("flush devices");
    }

    fn record_mock_input_request(ops: &mut Vec<RecordedOp>, req: EisRequest) {
        match req {
            EisRequest::DeviceStartEmulating(s) => {
                ops.push(RecordedOp::StartEmulating(
                    s.device.name().unwrap_or("unnamed").to_owned(),
                    s.sequence,
                ));
            }
            EisRequest::DeviceStopEmulating(s) => {
                ops.push(RecordedOp::StopEmulating(
                    s.device.name().unwrap_or("unnamed").to_owned(),
                ));
            }
            EisRequest::PointerMotionAbsolute(m) => {
                ops.push(RecordedOp::MotionAbs(m.dx_absolute, m.dy_absolute));
            }
            EisRequest::Button(b) => ops.push(RecordedOp::Button(b.button, b.state)),
            EisRequest::ScrollDiscrete(s) => {
                ops.push(RecordedOp::ScrollDiscrete(s.discrete_dx, s.discrete_dy));
            }
            EisRequest::KeyboardKey(k) => ops.push(RecordedOp::Key(k.key, k.state)),
            EisRequest::TextUtf8(t) => ops.push(RecordedOp::TextUtf8(t.text)),
            EisRequest::Frame(f) => {
                ops.push(RecordedOp::Frame(
                    f.device.name().unwrap_or("unnamed").to_owned(),
                ));
            }
            _ => {}
        }
    }

    fn run_mock_server_loop(
        ctx: &eis::Context,
        converter: &mut EisRequestConverter,
        cfg: &MockServerConfig,
        stop_flag: &Arc<AtomicBool>,
        control_rx: Option<&std::sync::mpsc::Receiver<ControlMsg>>,
    ) -> Vec<RecordedOp> {
        let mut caps = DeviceCapability::PointerAbsolute
            | DeviceCapability::Button
            | DeviceCapability::Scroll
            | DeviceCapability::Keyboard;
        if cfg.with_text {
            caps |= DeviceCapability::Text;
        }
        let _seat = converter.handle().add_seat(Some("default"), caps);
        converter.handle().flush().expect("flush seat");

        let mut state = MockServerState {
            ops: Vec::new(),
            seat: None,
            ptr_dev: None,
            caps,
            keymap_bytes: cfg.custom_keymap.clone().or_else(|| {
                cfg.with_keymap
                    .then(|| compile_us_xkb_keymap().expect("us keymap"))
            }),
            disconnected: false,
        };

        let deadline = Instant::now() + Duration::from_secs(5);
        while !stop_flag.load(Ordering::Relaxed) && !state.disconnected && Instant::now() < deadline
        {
            handle_mock_control(converter, &mut state, control_rx);
            if state.disconnected {
                break;
            }
            if !pump_mock_socket(ctx, converter) {
                break;
            }
            while let Some(req) = converter.next_request() {
                handle_mock_request(converter, cfg, &mut state, req);
            }
        }
        state.ops
    }

    fn pump_mock_socket(ctx: &eis::Context, converter: &mut EisRequestConverter) -> bool {
        match ctx.read() {
            Ok(0) => wait_fd_readable(ctx.as_fd(), 2),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                wait_fd_readable(ctx.as_fd(), 2);
            }
            Err(_) => return false,
        }
        while let Some(res) = ctx.pending_request() {
            let reis::PendingRequestResult::Request(req) = res else {
                continue;
            };
            converter.handle_request(req).expect("handle request");
        }
        true
    }

    fn add_mock_device(
        seat: &reis::request::Seat,
        name: &str,
        caps: BitFlags<DeviceCapability>,
        regions: &[(u32, u32, u32, u32, f32)],
        keymap_bytes: Option<&[u8]>,
    ) -> reis::request::Device {
        seat.add_device(Some(name), eis::device::DeviceType::Virtual, caps, |dev| {
            for &(x, y, w, h, scale) in regions {
                dev.device().region(x, y, w, h, scale);
            }
            if let Some(bytes) = keymap_bytes
                && let Some(kbd) = dev.interface::<eis::Keyboard>()
            {
                let fd = memfd_create("mock-xkb", MemfdFlags::CLOEXEC).expect("memfd");
                let mut file = File::from(fd);
                file.write_all(bytes).expect("write keymap");
                file.seek(SeekFrom::Start(0)).expect("seek keymap");
                kbd.keymap(
                    eis::keyboard::KeymapType::Xkb,
                    u32::try_from(bytes.len()).expect("len"),
                    file.as_fd(),
                );
            }
        })
    }

    fn build_test_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
    }

    fn execute_sample_pointer_actions(actuator: &mut EisInputActuator) {
        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("move");
        actuator
            .execute(&DesktopAction::Click {
                at: ViewportPoint::new(250, 500).expect("pt"),
                button: MouseButton::Left,
            })
            .expect("click");
        actuator
            .execute(&DesktopAction::DoubleClick {
                at: ViewportPoint::new(100, 100).expect("pt"),
                button: MouseButton::Right,
            })
            .expect("double click");
        actuator
            .execute(&DesktopAction::Drag {
                from: ViewportPoint::new(100, 200).expect("pt"),
                to: ViewportPoint::new(500, 600).expect("pt"),
                button: MouseButton::Left,
            })
            .expect("drag");
        actuator
            .execute(&DesktopAction::Scroll {
                at: ViewportPoint::CENTER,
                delta: ScrollDelta { dx: 1, dy: -2 },
            })
            .expect("scroll");
    }

    fn assert_frame_separation(ops: &[RecordedOp]) {
        for pair in ops.windows(2) {
            assert!(
                !matches!(pair, [RecordedOp::Button(..), RecordedOp::Button(..)]),
                "two button events shared one frame: {pair:?}"
            );
            assert!(
                !matches!(pair, [RecordedOp::Key(..), RecordedOp::Key(..)]),
                "two key events shared one frame: {pair:?}"
            );
        }
    }

    #[test]
    fn wire_protocol_executes_all_actions_and_cleans_up_on_drop() {
        let rt = build_test_runtime();
        let (server_sock, client_sock) = UnixStream::pair().expect("socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let server_thread = spawn_mock_eis_server(
            server_sock,
            MockServerConfig::default(),
            Arc::clone(&stop),
            None,
        );

        let mut actuator = rt
            .block_on(EisInputActuator::connect_stream(
                rt.handle().clone(),
                client_sock,
                None,
            ))
            .expect("connect_stream");

        execute_sample_pointer_actions(&mut actuator);
        actuator
            .execute(&DesktopAction::TypeText {
                text: "Hié".into(),
                press_enter: true,
            })
            .expect("type text");
        actuator
            .execute(&DesktopAction::KeyCombination {
                keys: vec!["Ctrl".into(), "Shift".into(), "c".into()],
            })
            .expect("key combo");
        actuator
            .execute(&DesktopAction::Wait { millis: 1 })
            .expect("wait");

        drop(actuator);
        let ops = server_thread.join().expect("server thread");

        for expected in [
            RecordedOp::Ready("combined".into()),
            RecordedOp::StartEmulating("combined".into(), 1),
            RecordedOp::MotionAbs(960.0, 540.0),
            RecordedOp::Button(0x110, eis::button::ButtonState::Press),
            RecordedOp::Button(0x110, eis::button::ButtonState::Released),
            RecordedOp::Button(0x111, eis::button::ButtonState::Press),
            RecordedOp::ScrollDiscrete(120, -240),
            RecordedOp::TextUtf8("é".into()),
            RecordedOp::Key(KEY_ENTER, eis::keyboard::KeyState::Press),
            RecordedOp::Key(KEY_LEFTCTRL, eis::keyboard::KeyState::Press),
            RecordedOp::Key(KEY_LEFTSHIFT, eis::keyboard::KeyState::Press),
            RecordedOp::Key(46, eis::keyboard::KeyState::Press),
            RecordedOp::StopEmulating("combined".into()),
        ] {
            assert!(ops.contains(&expected), "missing op {expected:?}");
        }
        assert_eq!(ops.last(), Some(&RecordedOp::Disconnected));
        assert_frame_separation(&ops);
    }

    #[test]
    fn wire_protocol_handles_split_devices_and_dynamic_monitor_switch() {
        let rt = build_test_runtime();
        let (server_sock, client_sock) = UnixStream::pair().expect("socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let cfg = MockServerConfig {
            layout: MockDeviceLayout::SplitPair,
            regions: vec![(0, 0, 1920, 1080, 1.0), (1920, 0, 2560, 1440, 1.0)],
            ..MockServerConfig::default()
        };
        let server_thread = spawn_mock_eis_server(server_sock, cfg, Arc::clone(&stop), None);

        let left = make_monitor("DP-1", (0, 0), (1920, 1080), (1920, 1080), 1000);
        let right = make_monitor("DP-2", (1920, 0), (2560, 1440), (2560, 1440), 1000);

        let mut actuator = rt
            .block_on(EisInputActuator::connect_stream(
                rt.handle().clone(),
                client_sock,
                Some(left),
            ))
            .expect("connect_stream split");

        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("move left");
        actuator.set_target_geometry(Some(right));
        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("move right");
        actuator
            .execute(&DesktopAction::TypeText {
                text: "ok".into(),
                press_enter: false,
            })
            .expect("type on split keyboard");

        drop(actuator);
        let ops = server_thread.join().expect("server thread");

        for expected in [
            RecordedOp::Ready("pointer".into()),
            RecordedOp::Ready("keyboard".into()),
            RecordedOp::MotionAbs(960.0, 540.0),
            RecordedOp::MotionAbs(3200.0, 720.0),
            RecordedOp::StartEmulating("pointer".into(), 1),
            RecordedOp::StartEmulating("keyboard".into(), 2),
            RecordedOp::StopEmulating("pointer".into()),
            RecordedOp::StopEmulating("keyboard".into()),
        ] {
            assert!(ops.contains(&expected), "missing op {expected:?}");
        }
    }

    fn send_mock_ctrl(tx: &std::sync::mpsc::Sender<ControlMsg>, cmd: &'static str) {
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        tx.send((cmd, ack_tx)).expect("send mock control");
        ack_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("mock control ack");
    }

    #[test]
    fn wire_protocol_handles_ping_device_paused_resumed() {
        let rt = build_test_runtime();
        let (server_sock, client_sock) = UnixStream::pair().expect("socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let (ctrl_tx, ctrl_rx) = std::sync::mpsc::channel();
        let cfg = MockServerConfig {
            layout: MockDeviceLayout::SplitPair,
            ..MockServerConfig::default()
        };
        let server_thread =
            spawn_mock_eis_server(server_sock, cfg, Arc::clone(&stop), Some(ctrl_rx));

        let mut actuator = rt
            .block_on(EisInputActuator::connect_stream(
                rt.handle().clone(),
                client_sock,
                None,
            ))
            .expect("connect_stream");

        actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect("initial move");

        send_mock_ctrl(&ctrl_tx, "ping");
        send_mock_ctrl(&ctrl_tx, "pause_ptr");
        actuator.drain_events().expect("drain ping and pause_ptr");

        assert_eq!(
            actuator.is_pointer_resumed_and_emulating(),
            (false, false),
            "DevicePaused must clear resumed and emulating"
        );

        let ctrl_resume = ctrl_tx.clone();
        let resume_thread = thread::spawn(move || {
            send_mock_ctrl(&ctrl_resume, "resume_ptr");
        });

        actuator
            .execute(&DesktopAction::Click {
                at: ViewportPoint::CENTER,
                button: MouseButton::Left,
            })
            .expect("click after DeviceResumed");
        resume_thread.join().expect("resume thread");

        send_mock_ctrl(&ctrl_tx, "pause_ptr");
        actuator.drain_events().expect("drain final pause_ptr");
        drop(actuator);

        let ops = server_thread.join().expect("server thread");
        let ptr_starts = ops
            .iter()
            .filter(|op| matches!(op, RecordedOp::StartEmulating(name, _) if name == "pointer"))
            .count();
        assert_eq!(
            ptr_starts, 2,
            "expected re-start_emulating after DevicePaused/Resumed"
        );
        let ptr_stops = ops
            .iter()
            .filter(|op| matches!(op, RecordedOp::StopEmulating(name) if name == "pointer"))
            .count();
        assert_eq!(
            ptr_stops, 0,
            "must not send stop_emulating on paused device"
        );
    }

    #[test]
    fn wire_protocol_reports_server_disconnect_as_port_error() {
        let rt = build_test_runtime();
        let (server_sock, client_sock) = UnixStream::pair().expect("socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let (disc_tx, disc_rx) = std::sync::mpsc::channel();
        let server_thread = spawn_mock_eis_server(
            server_sock,
            MockServerConfig::default(),
            Arc::clone(&stop),
            Some(disc_rx),
        );
        let mut actuator = rt
            .block_on(EisInputActuator::connect_stream(
                rt.handle().clone(),
                client_sock,
                None,
            ))
            .expect("connect_stream");
        send_mock_ctrl(&disc_tx, "disconnect");
        let err = actuator
            .execute(&DesktopAction::Move {
                to: ViewportPoint::CENTER,
            })
            .expect_err("must report disconnect");
        assert_eq!(err.context, "eis_input");
        drop(actuator);
        let _ = server_thread.join();
    }

    #[test]
    fn startup_readiness_enforces_mandatory_capabilities() {
        // (resumed, pointer_abs, button, scroll, keyboard)
        assert_eq!(evaluate_device_readiness(&[], None), (false, false));

        // Missing button -> never mandatory-ready even when pointer_abs + keyboard resumed.
        assert_eq!(
            evaluate_device_readiness(
                &[
                    (true, true, false, false, false),
                    (true, false, false, false, true),
                ],
                None,
            ),
            (false, false)
        );

        // Missing keyboard -> never mandatory-ready when keyboard expected.
        assert_eq!(
            evaluate_device_readiness(
                &[(true, true, true, true, false)],
                Some(DeviceType::POINTER | DeviceType::KEYBOARD),
            ),
            (false, false)
        );

        // Portal granted only POINTER: pointer_abs + button is mandatory-ready; scroll completes all_ok.
        assert_eq!(
            evaluate_device_readiness(
                &[(true, true, true, false, false)],
                Some(DeviceType::POINTER),
            ),
            (true, false)
        );
        assert_eq!(
            evaluate_device_readiness(
                &[(true, true, true, true, false)],
                Some(DeviceType::POINTER),
            ),
            (true, true)
        );

        // Portal granted only KEYBOARD: keyboard alone satisfies both mandatory and all_ok.
        assert_eq!(
            evaluate_device_readiness(
                &[(true, false, false, false, true)],
                Some(DeviceType::KEYBOARD),
            ),
            (true, true)
        );

        // Unresumed optional scroll device blocks readiness until resumed.
        assert_eq!(
            evaluate_device_readiness(
                &[
                    (true, true, true, false, true),
                    (false, false, false, true, false),
                ],
                None,
            ),
            (false, false)
        );
    }

    #[test]
    fn wire_protocol_waits_for_split_devices_across_waves() {
        let rt = build_test_runtime();
        let (server_sock, client_sock) = UnixStream::pair().expect("socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let cfg = MockServerConfig {
            layout: MockDeviceLayout::FourWaves {
                delay_before_button_ms: 150,
            },
            ..MockServerConfig::default()
        };
        let server_thread = spawn_mock_eis_server(server_sock, cfg, Arc::clone(&stop), None);

        let mut actuator = rt
            .block_on(EisInputActuator::connect_stream(
                rt.handle().clone(),
                client_sock,
                None,
            ))
            .expect("connect_stream must wait for all 4 waves");

        actuator
            .execute(&DesktopAction::Click {
                at: ViewportPoint::CENTER,
                button: MouseButton::Left,
            })
            .expect("click across split pointer_abs + button");
        actuator
            .execute(&DesktopAction::Scroll {
                at: ViewportPoint::CENTER,
                delta: ScrollDelta { dx: 0, dy: -1 },
            })
            .expect("scroll across split scroll device");
        actuator
            .execute(&DesktopAction::TypeText {
                text: "x".into(),
                press_enter: false,
            })
            .expect("type across split keyboard device");

        drop(actuator);
        let ops = server_thread.join().expect("server thread");
        for dev_name in ["pointer_abs", "keyboard", "button", "scroll"] {
            assert!(
                ops.contains(&RecordedOp::Ready(dev_name.into())),
                "missing wave Ready({dev_name})"
            );
        }
        assert!(ops.contains(&RecordedOp::Button(0x110, eis::button::ButtonState::Press)));
        assert!(ops.contains(&RecordedOp::ScrollDiscrete(0, -120)));
        assert!(ops.contains(&RecordedOp::Key(45, eis::keyboard::KeyState::Press)));
    }

    fn de_xkb_keymap_bytes() -> Vec<u8> {
        let context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
        let keymap = xkb::Keymap::new_from_names(
            &context,
            "",
            "",
            "de",
            "",
            None,
            xkb::KEYMAP_COMPILE_NO_FLAGS,
        )
        .expect("compile de keymap");
        let mut bytes = keymap
            .get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1)
            .into_bytes();
        if bytes.last() != Some(&0) {
            bytes.push(0);
        }
        bytes
    }

    #[test]
    fn respects_server_xkb_keymap_without_qwerty_fallback() {
        let custom_bytes = de_xkb_keymap_bytes();
        let de_text = std::str::from_utf8(&custom_bytes)
            .expect("utf8")
            .trim_end_matches('\0');
        let de_map = build_xkb_char_map_from_str(de_text).expect("parse de keymap");
        assert!(de_map.contains_key(&'a'));
        assert!(!de_map.contains_key(&'@'));
        assert_eq!(lookup_char_in_keymap(Some(&de_map), '@'), None);
        assert_eq!(lookup_char_in_keymap(None, '@'), Some((3, true)));

        let rt = build_test_runtime();
        let (server_sock, client_sock) = UnixStream::pair().expect("socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let cfg = MockServerConfig {
            with_text: true,
            custom_keymap: Some(custom_bytes),
            ..MockServerConfig::default()
        };
        let server_thread = spawn_mock_eis_server(server_sock, cfg, Arc::clone(&stop), None);

        let mut actuator = rt
            .block_on(EisInputActuator::connect_stream(
                rt.handle().clone(),
                client_sock,
                None,
            ))
            .expect("connect_stream");

        actuator
            .execute(&DesktopAction::TypeText {
                text: "a@".into(),
                press_enter: false,
            })
            .expect("type text with custom keymap");

        drop(actuator);
        let ops = server_thread.join().expect("server thread");
        assert!(ops.contains(&RecordedOp::Key(30, eis::keyboard::KeyState::Press)));
        assert!(ops.contains(&RecordedOp::TextUtf8("@".into())));
        assert!(
            !ops.iter()
                .any(|op| matches!(op, RecordedOp::Key(3 | KEY_LEFTSHIFT, _))),
            "must NOT fall back to US QWERTY Shift+2 when server XKB keymap is present: {ops:?}"
        );
    }
}
