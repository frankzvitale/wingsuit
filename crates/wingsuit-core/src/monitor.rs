//! Pure multi-monitor output geometry, transform/fractional-scale coordinate mapping,
//! and ScreenCast-to-output correlation (zero OS or Wayland dependencies).

use std::fmt;

use crate::viewport::{NORMALIZED_MAX, PhysicalPoint, ViewportPoint};

/// Compositor connector/output identifier (e.g. `"DP-1"`, `"HDMI-A-1"`, `"eDP-1"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OutputId(String);

impl OutputId {
    /// Creates a non-empty output identifier after trimming surrounding whitespace.
    pub fn new(name: impl Into<String>) -> Option<Self> {
        let trimmed = name.into().trim().to_owned();
        if trimmed.is_empty() {
            return None;
        }
        Some(Self(trimmed))
    }

    /// Underlying connector name slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for OutputId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Global compositor logical-space coordinate across all arranged outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalLogicalPoint {
    pub x: i32,
    pub y: i32,
}

/// Wayland output rotation / flip transform (matching `wl_output::Transform` and Niri IPC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputTransform {
    #[default]
    Normal,
    Rotate90,
    Rotate180,
    Rotate270,
    Flipped,
    Flipped90,
    Flipped180,
    Flipped270,
}

impl OutputTransform {
    /// Returns `true` when the transform swaps horizontal and vertical axes (`90°` or `270°`).
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Rotate90 | Self::Rotate270 | Self::Flipped90 | Self::Flipped270
        )
    }

    /// Parses a Wayland / Niri transform name (e.g. `"Normal"`, `"90"`, `"_90"`, `"270"`, `"Flipped90"`).
    pub fn parse_label(label: &str) -> Self {
        match label.trim().to_ascii_lowercase().as_str() {
            "90" | "_90" | "rotate90" | "rotated90" => Self::Rotate90,
            "180" | "_180" | "rotate180" | "rotated180" => Self::Rotate180,
            "270" | "_270" | "rotate270" | "rotated270" => Self::Rotate270,
            "flipped" => Self::Flipped,
            "flipped90" | "flipped-90" | "flipped_90" => Self::Flipped90,
            "flipped180" | "flipped-180" | "flipped_180" => Self::Flipped180,
            "flipped270" | "flipped-270" | "flipped_270" => Self::Flipped270,
            _ => Self::Normal,
        }
    }

    /// Maps a visual upright normalized point (`0..=999`) into buffer-local normalized coordinates
    /// accounting for output rotation/flip.
    pub fn visual_to_buffer_normalized(self, pt: ViewportPoint) -> ViewportPoint {
        let x = pt.x();
        let y = pt.y();
        let inv_x = NORMALIZED_MAX - x;
        let inv_y = NORMALIZED_MAX - y;
        let (bx, by) = match self {
            Self::Normal => (x, y),
            Self::Rotate90 => (y, inv_x),
            Self::Rotate180 => (inv_x, inv_y),
            Self::Rotate270 => (inv_y, x),
            Self::Flipped => (inv_x, y),
            Self::Flipped90 => (y, x),
            Self::Flipped180 => (x, inv_y),
            Self::Flipped270 => (inv_y, inv_x),
        };
        ViewportPoint::new(bx, by).unwrap_or(ViewportPoint::CENTER)
    }
}

/// Complete logical and physical geometry of a single compositor output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorGeometry {
    /// Connector name (`"DP-1"`, `"HDMI-A-1"`, etc.).
    pub id: OutputId,
    /// Top-left X coordinate in global compositor logical space (can be negative).
    pub logical_x: i32,
    /// Top-left Y coordinate in global compositor logical space (can be negative).
    pub logical_y: i32,
    /// Visual logical width after scaling and transform.
    pub logical_width: u32,
    /// Visual logical height after scaling and transform.
    pub logical_height: u32,
    /// Native physical panel width in pixels (before rotation).
    pub physical_width: u32,
    /// Native physical panel height in pixels (before rotation).
    pub physical_height: u32,
    /// Output scale factor in thousandths (`1000` = `1.0x`, `1250` = `1.25x`, `2000` = `2.0x`).
    pub scale_milli: u32,
    /// Output rotation/flip transform.
    pub transform: OutputTransform,
}

impl MonitorGeometry {
    /// Visual physical pixel dimensions after applying [`Self::transform`].
    pub const fn visual_physical_size(&self) -> (u32, u32) {
        if self.transform.swaps_axes() {
            (self.physical_height, self.physical_width)
        } else {
            (self.physical_width, self.physical_height)
        }
    }

    /// Maps an output-local normalized `0..=999` point into global logical coordinates.
    pub fn normalized_to_logical(&self, pt: ViewportPoint) -> GlobalLogicalPoint {
        let local = pt.to_physical(self.logical_width, self.logical_height);
        let dx = i32::try_from(local.x).unwrap_or(i32::MAX);
        let dy = i32::try_from(local.y).unwrap_or(i32::MAX);
        GlobalLogicalPoint {
            x: self.logical_x.saturating_add(dx),
            y: self.logical_y.saturating_add(dy),
        }
    }

    /// Maps a visual upright normalized `0..=999` point into native physical buffer pixels,
    /// accounting for rotation (`90°`/`270°`) and flip transforms.
    pub fn normalized_to_physical(&self, pt: ViewportPoint) -> PhysicalPoint {
        let buf_norm = self.transform.visual_to_buffer_normalized(pt);
        buf_norm.to_physical(self.physical_width, self.physical_height)
    }

    /// Returns `true` when global logical coordinate `(x, y)` lies inside this monitor's bounds.
    pub fn contains_logical(&self, x: i32, y: i32) -> bool {
        let width = i64::from(self.logical_width);
        let height = i64::from(self.logical_height);
        let lx = i64::from(self.logical_x);
        let ly = i64::from(self.logical_y);
        let px = i64::from(x);
        let py = i64::from(y);
        px >= lx && px < lx + width && py >= ly && py < ly + height
    }

    /// Returns `true` if `size` matches either this output's logical or visual physical dimensions.
    pub const fn matches_size(&self, size: (u32, u32)) -> bool {
        let (vis_w, vis_h) = self.visual_physical_size();
        (size.0 == self.logical_width && size.1 == self.logical_height)
            || (size.0 == vis_w && size.1 == vis_h)
    }
}

/// Selected target monitor returned by local compositor routing or visual selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorTarget {
    /// Connector identifier of the chosen monitor.
    pub output: OutputId,
    /// Concise human-readable reason (e.g., `"matched window app_id"`, `"right monitor"`).
    pub reason: String,
}

/// Correlates an `xdg-desktop-portal` `ScreenCast` stream's advertised `position` and `size`
/// to the exact [`MonitorGeometry`] in a multi-monitor desktop arrangement.
pub fn correlate_stream_output(
    outputs: &[MonitorGeometry],
    stream_pos: Option<(i32, i32)>,
    stream_size: Option<(u32, u32)>,
) -> Option<&MonitorGeometry> {
    if let (Some((px, py)), Some(size)) = (stream_pos, stream_size)
        && let Some(exact) = outputs
            .iter()
            .find(|m| m.logical_x == px && m.logical_y == py && m.matches_size(size))
    {
        return Some(exact);
    }

    if let Some((px, py)) = stream_pos
        && let Some(by_pos) = outputs
            .iter()
            .find(|m| m.logical_x == px && m.logical_y == py)
    {
        return Some(by_pos);
    }

    if let Some(size) = stream_size {
        let mut matches = outputs.iter().filter(|m| m.matches_size(size));
        let first = matches.next();
        if first.is_some() && matches.next().is_none() {
            return first;
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_three_monitors() -> Vec<MonitorGeometry> {
        vec![
            // Left: 1920x1080 @ 1.0x
            MonitorGeometry {
                id: OutputId::new("DP-1").expect("id"),
                logical_x: 0,
                logical_y: 0,
                logical_width: 1920,
                logical_height: 1080,
                physical_width: 1920,
                physical_height: 1080,
                scale_milli: 1000,
                transform: OutputTransform::Normal,
            },
            // Center: 3840x2160 @ 1.25x fractional scale -> logical 3072x1728
            MonitorGeometry {
                id: OutputId::new("DP-2").expect("id"),
                logical_x: 1920,
                logical_y: 0,
                logical_width: 3072,
                logical_height: 1728,
                physical_width: 3840,
                physical_height: 2160,
                scale_milli: 1250,
                transform: OutputTransform::Normal,
            },
            // Right: vertical rotated 90° 1920x1080 -> logical 1080x1920
            MonitorGeometry {
                id: OutputId::new("HDMI-A-1").expect("id"),
                logical_x: 4992,
                logical_y: 0,
                logical_width: 1080,
                logical_height: 1920,
                physical_width: 1920,
                physical_height: 1080,
                scale_milli: 1000,
                transform: OutputTransform::Rotate90,
            },
        ]
    }

    #[test]
    fn maps_normalized_points_under_fractional_scale_and_vertical_rotation() {
        let monitors = sample_three_monitors();
        let center = &monitors[1];
        let global_center = center.normalized_to_logical(ViewportPoint::CENTER);
        assert_eq!(global_center, GlobalLogicalPoint { x: 3456, y: 864 });
        assert!(center.contains_logical(global_center.x, global_center.y));
        assert!(!monitors[0].contains_logical(global_center.x, global_center.y));

        // Top-right visual corner on a 90°-rotated vertical monitor maps to buffer bottom-right/top-left properly.
        let vertical = &monitors[2];
        assert_eq!(vertical.visual_physical_size(), (1080, 1920));
        let top_right = vertical.normalized_to_physical(ViewportPoint::new(999, 0).expect("pt"));
        assert_eq!(top_right, PhysicalPoint { x: 0, y: 0 });
    }

    #[test]
    fn correlates_screencast_stream_to_exact_output_across_mixed_dpi_and_rotation() {
        let monitors = sample_three_monitors();
        let right = correlate_stream_output(&monitors, Some((4992, 0)), Some((1080, 1920)))
            .expect("matched rotated right monitor");
        assert_eq!(right.id.as_str(), "HDMI-A-1");

        let center = correlate_stream_output(&monitors, None, Some((3840, 2160)))
            .expect("unique physical size match");
        assert_eq!(center.id.as_str(), "DP-2");

        // Ambiguous or unmatched size returns None instead of guessing wrong monitor.
        assert_eq!(
            correlate_stream_output(&monitors, None, Some((800, 600))),
            None
        );
    }
}
