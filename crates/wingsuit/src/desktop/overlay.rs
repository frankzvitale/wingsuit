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
use wingsuit_core::{Annotation, OverlaySurface, PortError};

use crate::desktop::overlay_renderer::{ShmPixelFormat, render_annotations};

/// Layer-shell namespace matched by Niri's `block-out-from "screencast" kind="hide"` rule.
pub const OVERLAY_NAMESPACE: &str = "wingsuit-overlay";

const FALLBACK_WIDTH: u32 = 1920;
const FALLBACK_HEIGHT: u32 = 1080;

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
            OverlayBackend::Active(active) => active.draw(annotations),
            OverlayBackend::Noop => Ok(()),
        }
    }

    #[instrument(skip_all)]
    fn clear(&mut self) -> Result<(), PortError> {
        self.render(&[])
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

    fn draw(&mut self, annotations: &[Annotation]) -> Result<(), PortError> {
        if !self.state.configured {
            self.event_queue.roundtrip(&mut self.state).map_err(|err| {
                PortError::new("overlay", format!("configure wait failed: {err}"))
            })?;
        }
        if !self.state.configured {
            return Ok(());
        }

        let width = self.state.width.max(1);
        let height = self.state.height.max(1);
        let stride = i32::try_from(width.saturating_mul(4))
            .map_err(|_| PortError::new("overlay", "surface stride overflow"))?;
        let wl_format = match self.state.pixel_format {
            ShmPixelFormat::Abgr8888 => wl_shm::Format::Abgr8888,
            ShmPixelFormat::Argb8888 => wl_shm::Format::Argb8888,
        };

        let (buffer, canvas) = self
            .state
            .pool
            .create_buffer(
                i32::try_from(width).unwrap_or(1),
                i32::try_from(height).unwrap_or(1),
                stride,
                wl_format,
            )
            .map_err(|err| PortError::new("overlay", format!("create_buffer failed: {err}")))?;

        render_annotations(canvas, width, height, annotations, self.state.pixel_format)?;

        let Some(layer) = self.state.layer.as_ref() else {
            return Ok(());
        };
        let wl_surface = layer.wl_surface();
        buffer
            .attach_to(wl_surface)
            .map_err(|err| PortError::new("overlay", format!("buffer attach failed: {err}")))?;
        wl_surface.damage_buffer(
            0,
            0,
            i32::try_from(width).unwrap_or(1),
            i32::try_from(height).unwrap_or(1),
        );
        layer.commit();

        self.event_queue
            .flush()
            .map_err(|err| PortError::new("overlay", format!("overlay flush failed: {err}")))?;
        Ok(())
    }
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
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_factor: i32,
    ) {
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
