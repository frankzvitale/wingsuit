//! Wayland `wlr-layer-shell` click-through overlay adapter implementing [`wingsuit_core::OverlaySurface`].
//!
//! Degrades gracefully to a no-op overlay when `zwlr_layer_shell_v1` is absent (e.g., GNOME Mutter
//! or headless test environments).

use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, Region},
    delegate_dispatch2, delegate_registry,
    output::{OutputHandler, OutputState},
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    shell::{
        WaylandSurface,
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
    },
    shm::{Shm, ShmHandler, slot::SlotPool},
};
use tracing::{debug, instrument, warn};
use wayland_client::{
    Connection, EventQueue, QueueHandle,
    globals::registry_queue_init,
    protocol::{wl_output, wl_shm, wl_surface},
};
use wingsuit_core::{Annotation, OverlaySurface, PortError, SessionActivity};

use crate::desktop::overlay_renderer::{OverlayRenderOptions, ShmPixelFormat, render_overlay};

/// Layer-shell namespace matched by Niri's `block-out-from "screencast" kind="hide"` rule.
pub const OVERLAY_NAMESPACE: &str = "wingsuit-overlay";

const FALLBACK_WIDTH: u32 = 1920;
const FALLBACK_HEIGHT: u32 = 1080;
const MIN_SCALE_FACTOR: u32 = 1;
const MAX_SCALE_FACTOR: u32 = 8;

/// Click-through desktop overlay backed by `wlr-layer-shell` or a graceful no-op fallback.
#[derive(Debug)]
pub struct WaylandOverlay {
    inner: OverlayBackend,
}

enum OverlayBackend {
    Active(Box<ActiveLayerOverlay>),
    Noop,
}

impl std::fmt::Debug for OverlayBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Active(_) => f.write_str("OverlayBackend::Active"),
            Self::Noop => f.write_str("OverlayBackend::Noop"),
        }
    }
}

struct ActiveLayerOverlay {
    event_queue: EventQueue<LayerState>,
    state: LayerState,
}

struct LayerState {
    registry_state: RegistryState,
    output_state: OutputState,
    shm: Shm,
    layer: Option<LayerSurface>,
    pool: SlotPool,
    width: u32,
    height: u32,
    scale_factor: u32,
    activity: SessionActivity,
    last_annotations: Vec<Annotation>,
    configured: bool,
    pixel_format: ShmPixelFormat,
}

impl WaylandOverlay {
    /// Connects to the active Wayland display and creates a click-through `wlr-layer-shell` overlay.
    ///
    /// Falls back to a no-op overlay when no Wayland display is set or when the compositor
    /// does not advertise `zwlr_layer_shell_v1` (such as GNOME Mutter).
    #[instrument(skip_all)]
    pub fn connect_or_noop() -> Self {
        Self::connect_for_output_or_noop(None)
    }

    /// Connects to the active Wayland display and pins the click-through overlay to the named
    /// `wl_output` (e.g., `"DP-1"`) when available, falling back gracefully to default or no-op.
    #[instrument(skip_all)]
    pub fn connect_for_output_or_noop(target_output: Option<&str>) -> Self {
        match ActiveLayerOverlay::connect(target_output) {
            Ok(active) => Self {
                inner: OverlayBackend::Active(Box::new(active)),
            },
            Err(err) => {
                warn!(reason = %err, "wlr-layer-shell overlay unavailable; falling back to no-op");
                Self {
                    inner: OverlayBackend::Noop,
                }
            }
        }
    }

    /// Creates an explicit no-op overlay (useful for headless CLI modes and tests).
    pub const fn noop() -> Self {
        Self {
            inner: OverlayBackend::Noop,
        }
    }

    /// Returns `true` when backed by an active Wayland `wlr-layer-shell` surface.
    pub const fn is_active(&self) -> bool {
        matches!(self.inner, OverlayBackend::Active(_))
    }
}

impl OverlaySurface for WaylandOverlay {
    #[instrument(skip_all, fields(annotation_count = annotations.len()))]
    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        match &mut self.inner {
            OverlayBackend::Active(active) => active.render(annotations),
            OverlayBackend::Noop => Ok(()),
        }
    }

    #[instrument(skip_all)]
    fn clear(&mut self) -> Result<(), PortError> {
        match &mut self.inner {
            OverlayBackend::Active(active) => active.clear(),
            OverlayBackend::Noop => Ok(()),
        }
    }

    #[instrument(skip_all, fields(activity = ?activity))]
    fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
        match &mut self.inner {
            OverlayBackend::Active(active) => active.set_activity(activity),
            OverlayBackend::Noop => Ok(()),
        }
    }

    #[instrument(skip_all, fields(annotation_count = annotations.len(), activity = ?activity))]
    fn render_with_activity(
        &mut self,
        annotations: &[Annotation],
        activity: SessionActivity,
    ) -> Result<(), PortError> {
        match &mut self.inner {
            OverlayBackend::Active(active) => active.render_with_activity(annotations, activity),
            OverlayBackend::Noop => Ok(()),
        }
    }
}

impl ActiveLayerOverlay {
    fn connect(target_output: Option<&str>) -> Result<Self, PortError> {
        let conn = Connection::connect_to_env()
            .map_err(|err| PortError::new("overlay", format!("wayland connect failed: {err}")))?;
        let (globals, mut event_queue) = registry_queue_init(&conn)
            .map_err(|err| PortError::new("overlay", format!("registry init failed: {err}")))?;
        let qh = event_queue.handle();

        let compositor = CompositorState::bind(&globals, &qh).map_err(|err| {
            PortError::new("overlay", format!("wl_compositor unavailable: {err}"))
        })?;
        let layer_shell = LayerShell::bind(&globals, &qh).map_err(|err| {
            PortError::new("overlay", format!("wlr-layer-shell unavailable: {err}"))
        })?;
        let shm = Shm::bind(&globals, &qh)
            .map_err(|err| PortError::new("overlay", format!("wl_shm unavailable: {err}")))?;

        let initial_bytes = (FALLBACK_WIDTH as usize) * (FALLBACK_HEIGHT as usize) * 4;
        let pool = SlotPool::new(initial_bytes, &shm)
            .map_err(|err| PortError::new("overlay", format!("wl_shm SlotPool failed: {err}")))?;

        let mut state = LayerState {
            registry_state: RegistryState::new(&globals),
            output_state: OutputState::new(&globals, &qh),
            shm,
            layer: None,
            pool,
            width: FALLBACK_WIDTH,
            height: FALLBACK_HEIGHT,
            scale_factor: MIN_SCALE_FACTOR,
            activity: SessionActivity::Idle,
            last_annotations: Vec::new(),
            configured: false,
            pixel_format: ShmPixelFormat::Argb8888,
        };

        // First roundtrip discovers wl_output names and wl_shm formats before creating the layer.
        event_queue
            .roundtrip(&mut state)
            .map_err(|err| PortError::new("overlay", format!("initial roundtrip failed: {err}")))?;

        if state.shm.formats().contains(&wl_shm::Format::Abgr8888) {
            state.pixel_format = ShmPixelFormat::Abgr8888;
        }

        let matched_output = find_named_output(&state.output_state, target_output);
        if let Some(output) = matched_output.as_ref()
            && let Some(info) = state.output_state.info(output)
        {
            state.scale_factor = clamp_scale_factor(info.scale_factor);
        }
        if let Some(target) = target_output {
            if matched_output.is_some() {
                debug!(target, "pinned wlr-layer-shell overlay to wl_output");
            } else {
                warn!(
                    target,
                    "target wl_output not found for wlr-layer-shell overlay; falling back to compositor default"
                );
            }
        }

        let surface = compositor.create_surface(&qh);
        let empty_region = Region::new(&compositor)
            .map_err(|err| PortError::new("overlay", format!("wl_region failed: {err}")))?;
        surface.set_input_region(Some(empty_region.wl_region()));

        let layer = layer_shell.create_layer_surface(
            &qh,
            surface,
            Layer::Overlay,
            Some(OVERLAY_NAMESPACE),
            matched_output.as_ref(),
        );
        layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        layer.set_size(0, 0);
        layer.commit();
        state.layer = Some(layer);

        event_queue.roundtrip(&mut state).map_err(|err| {
            PortError::new(
                "overlay",
                format!("layer configure roundtrip failed: {err}"),
            )
        })?;

        Ok(Self { event_queue, state })
    }

    fn render(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        self.state.last_annotations = annotations.to_vec();
        self.draw()
    }

    fn clear(&mut self) -> Result<(), PortError> {
        self.state.last_annotations.clear();
        self.state.activity = SessionActivity::Idle;
        self.draw()
    }

    fn set_activity(&mut self, activity: SessionActivity) -> Result<(), PortError> {
        if self.state.activity == activity {
            return Ok(());
        }
        self.state.activity = activity;
        self.draw()
    }

    fn render_with_activity(
        &mut self,
        annotations: &[Annotation],
        activity: SessionActivity,
    ) -> Result<(), PortError> {
        self.state.activity = activity;
        self.state.last_annotations = annotations.to_vec();
        self.draw()
    }

    fn draw(&mut self) -> Result<(), PortError> {
        if !self.state.configured {
            self.event_queue.roundtrip(&mut self.state).map_err(|err| {
                PortError::new("overlay", format!("configure wait failed: {err}"))
            })?;
        }
        if !self.state.configured {
            return Ok(());
        }

        let _ = self.event_queue.dispatch_pending(&mut self.state);
        self.state.draw_cached()?;

        self.event_queue
            .flush()
            .map_err(|err| PortError::new("overlay", format!("overlay flush failed: {err}")))?;
        Ok(())
    }
}

impl LayerState {
    fn draw_cached(&mut self) -> Result<(), PortError> {
        if !self.configured {
            return Ok(());
        }

        let dims = compute_physical_dimensions(self.width, self.height, self.scale_factor)?;
        let wl_format = match self.pixel_format {
            ShmPixelFormat::Abgr8888 => wl_shm::Format::Abgr8888,
            ShmPixelFormat::Argb8888 => wl_shm::Format::Argb8888,
        };

        let (buffer, canvas) = self
            .pool
            .create_buffer(dims.width_i32, dims.height_i32, dims.stride_i32, wl_format)
            .map_err(|err| PortError::new("overlay", format!("create_buffer failed: {err}")))?;

        render_overlay(
            canvas,
            dims.width,
            dims.height,
            &self.last_annotations,
            OverlayRenderOptions {
                scale_factor: dims.scale_factor,
                activity: self.activity,
            },
            self.pixel_format,
        )?;

        let Some(layer) = self.layer.as_ref() else {
            return Ok(());
        };
        let wl_surface = layer.wl_surface();
        wl_surface.set_buffer_scale(i32::try_from(dims.scale_factor).unwrap_or(1));
        buffer
            .attach_to(wl_surface)
            .map_err(|err| PortError::new("overlay", format!("buffer attach failed: {err}")))?;
        wl_surface.damage_buffer(0, 0, dims.width_i32, dims.height_i32);
        layer.commit();
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PhysicalSurfaceDims {
    width: u32,
    height: u32,
    width_i32: i32,
    height_i32: i32,
    stride_i32: i32,
    scale_factor: u32,
}

fn clamp_scale_factor(factor: i32) -> u32 {
    u32::try_from(factor)
        .unwrap_or(MIN_SCALE_FACTOR)
        .clamp(MIN_SCALE_FACTOR, MAX_SCALE_FACTOR)
}

fn compute_physical_dimensions(
    logical_width: u32,
    logical_height: u32,
    scale_factor: u32,
) -> Result<PhysicalSurfaceDims, PortError> {
    let clamped_scale = scale_factor.clamp(MIN_SCALE_FACTOR, MAX_SCALE_FACTOR);
    let logical_w = logical_width.max(1);
    let logical_h = logical_height.max(1);
    let width = logical_w
        .checked_mul(clamped_scale)
        .ok_or_else(|| PortError::new("overlay", "surface width overflow"))?;
    let height = logical_h
        .checked_mul(clamped_scale)
        .ok_or_else(|| PortError::new("overlay", "surface height overflow"))?;
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| PortError::new("overlay", "surface stride overflow"))?;
    let width_i32 =
        i32::try_from(width).map_err(|_| PortError::new("overlay", "surface width exceeds i32"))?;
    let height_i32 = i32::try_from(height)
        .map_err(|_| PortError::new("overlay", "surface height exceeds i32"))?;
    let stride_i32 = i32::try_from(row_bytes)
        .map_err(|_| PortError::new("overlay", "surface stride exceeds i32"))?;

    Ok(PhysicalSurfaceDims {
        width,
        height,
        width_i32,
        height_i32,
        stride_i32,
        scale_factor: clamped_scale,
    })
}

fn find_named_output(
    output_state: &OutputState,
    target_output: Option<&str>,
) -> Option<wl_output::WlOutput> {
    let target = target_output?;
    output_state.outputs().find(|out| {
        output_state
            .info(out)
            .and_then(|info| info.name)
            .is_some_and(|name| name == target)
    })
}

impl CompositorHandler for LayerState {
    fn scale_factor_changed(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        new_factor: i32,
    ) {
        let is_own_surface = self
            .layer
            .as_ref()
            .is_some_and(|layer| layer.wl_surface() == surface);
        if !is_own_surface {
            return;
        }
        let next_scale = clamp_scale_factor(new_factor);
        if self.scale_factor == next_scale {
            return;
        }
        self.scale_factor = next_scale;
        if self.configured {
            if let Err(err) = self.draw_cached() {
                warn!(reason = %err, "failed to redraw overlay after scale_factor_changed");
            } else {
                let _ = conn.flush();
            }
        }
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for LayerState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }

    fn new_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn update_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn output_destroyed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }
}

impl LayerShellHandler for LayerState {
    fn closed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _layer: &LayerSurface) {
        self.configured = false;
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _serial: u32,
    ) {
        if configure.new_size.0 > 0 {
            self.width = configure.new_size.0;
        }
        if configure.new_size.1 > 0 {
            self.height = configure.new_size.1;
        }
        self.configured = true;
    }
}

impl ShmHandler for LayerState {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

delegate_dispatch2!(LayerState);
delegate_registry!(LayerState);

impl ProvidesRegistryState for LayerState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_scale_factor_handles_normal_zero_negative_and_oversized_inputs() {
        assert_eq!(clamp_scale_factor(1), 1);
        assert_eq!(clamp_scale_factor(2), 2);
        assert_eq!(clamp_scale_factor(0), 1);
        assert_eq!(clamp_scale_factor(-1), 1);
        assert_eq!(clamp_scale_factor(12), 8);
        assert_eq!(clamp_scale_factor(i32::MIN), 1);
        assert_eq!(clamp_scale_factor(i32::MAX), 8);
    }

    #[test]
    fn compute_physical_dimensions_scales_for_clamped_factors() {
        for (raw_scale, expected_scale) in [(1, 1), (2, 2), (0, 1), (-1, 1), (12, 8)] {
            let scale = clamp_scale_factor(raw_scale);
            let dims = compute_physical_dimensions(1920, 1080, scale).expect("valid dimensions");
            assert_eq!(dims.scale_factor, expected_scale);
            assert_eq!(dims.width, 1920 * expected_scale);
            assert_eq!(dims.height, 1080 * expected_scale);
            assert_eq!(dims.width_i32, i32::try_from(dims.width).expect("i32 w"));
            assert_eq!(dims.height_i32, i32::try_from(dims.height).expect("i32 h"));
            assert_eq!(
                dims.stride_i32,
                i32::try_from(dims.width * 4).expect("i32 stride")
            );
        }
    }

    #[test]
    fn compute_physical_dimensions_clamps_zero_logical_size() {
        let min_dims = compute_physical_dimensions(0, 0, 2).expect("clamped logical size");
        assert_eq!(
            min_dims,
            PhysicalSurfaceDims {
                width: 2,
                height: 2,
                width_i32: 2,
                height_i32: 2,
                stride_i32: 8,
                scale_factor: 2,
            }
        );
    }

    #[test]
    fn compute_physical_dimensions_rejects_overflow() {
        assert!(compute_physical_dimensions(u32::MAX, 1080, 2).is_err());
        assert!(compute_physical_dimensions(u32::try_from(i32::MAX).expect("max"), 10, 1).is_err());
    }

    #[test]
    fn noop_overlay_accepts_render_set_activity_and_clear() {
        let mut overlay = WaylandOverlay::noop();
        assert!(!overlay.is_active());
        assert!(overlay.set_activity(SessionActivity::Thinking).is_ok());
        assert!(overlay.render(&[]).is_ok());
        assert!(
            overlay
                .render_with_activity(&[], SessionActivity::Idle)
                .is_ok()
        );
        assert!(overlay.clear().is_ok());
    }
}
