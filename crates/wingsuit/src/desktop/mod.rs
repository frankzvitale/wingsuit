//! Wayland / Niri desktop adapters (capture, overlay, and virtual input).

pub mod capture;
pub mod dmabuf_egl;
pub mod frame_encode;
pub mod input;
pub mod keymap;
pub mod overlay;
pub mod overlay_renderer;

pub use capture::WaylandScreenCapture;
pub use input::WaylandVirtualInput;
pub use overlay::{OVERLAY_NAMESPACE, WaylandOverlay};
