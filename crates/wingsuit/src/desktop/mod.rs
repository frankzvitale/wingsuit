//! Wayland / Niri desktop adapters (capture, overlay, and virtual input).

pub mod input;
pub mod keymap;
pub mod overlay;
pub mod overlay_renderer;

pub use input::WaylandVirtualInput;
pub use overlay::{OVERLAY_NAMESPACE, WaylandOverlay};
