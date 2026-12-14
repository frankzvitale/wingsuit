//! Wayland / Niri desktop adapters (capture, overlay, and virtual input).

pub mod overlay;
pub mod overlay_renderer;

pub use overlay::{OVERLAY_NAMESPACE, WaylandOverlay};
