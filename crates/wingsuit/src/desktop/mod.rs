//! Wayland / Niri desktop adapters (capture, overlay, and virtual input).

pub mod capture;
pub mod dmabuf_egl;
pub mod frame_encode;
pub mod input;
pub mod keymap;
pub mod niri_ipc;
pub mod overlay;
pub mod overlay_renderer;

pub use capture::{StreamGeometry, WaylandScreenCapture};
pub use input::WaylandVirtualInput;
pub use niri_ipc::{
    NiriSnapshot, niri_socket_path, query_niri_snapshot, route_instruction_to_monitor,
};
pub use overlay::{OVERLAY_NAMESPACE, WaylandOverlay};
