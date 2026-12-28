//! Wayland / Niri / Hyprland desktop adapters (capture, overlay, compositor IPC, and virtual input).

pub mod capture;
pub mod compositor_ipc;
pub mod dmabuf_egl;
pub mod eis_input;
pub mod frame_encode;
pub mod hyprland_ipc;
pub mod input;
pub mod keymap;
pub mod niri_ipc;
pub mod output_pool;
pub mod overlay;
pub mod overlay_renderer;
pub mod restore_token;

pub use capture::{CapturedStreamHandle, StreamGeometry, WaylandScreenCapture};
pub use compositor_ipc::{
    CompositorKind, CompositorSnapshot, detect_compositor, is_strong_local_match,
    query_active_compositor_snapshot,
};
pub use eis_input::{EisInputActuator, EisRegion, map_viewport_to_eis_region};
pub use hyprland_ipc::{hyprland_socket_path, query_hyprland_snapshot};
pub use input::WaylandVirtualInput;
pub use niri_ipc::{
    NiriSnapshot, niri_socket_path, query_niri_snapshot, route_instruction_to_monitor,
};
pub use output_pool::{
    OutputBinding, OutputCaptureOverlay, OutputPool, OutputPoolController, PooledActuator,
    PooledCapture, PooledOverlay, bind_output_ids,
};
pub use overlay::{OVERLAY_NAMESPACE, WaylandOverlay};
