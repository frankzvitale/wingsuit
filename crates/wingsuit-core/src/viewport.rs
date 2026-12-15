//! Resolution-independent screen coordinates on a normalized `0..=999` grid.
//!
//! Normalizing coordinates inside `wingsuit-core` insulates planning, safety checks,
//! and overlays from output DPI scaling and multi-monitor pixel geometry.

use std::fmt;

/// Maximum inclusive value along either axis of the normalized viewport grid.
pub const NORMALIZED_MAX: u16 = 999;

/// Error returned when constructing an out-of-range viewport coordinate or rectangle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewportError {
    /// Coordinate exceeded [`NORMALIZED_MAX`].
    OutOfRange { axis: &'static str, value: u16 },
    /// Rectangle had zero width or height, or inverted corners.
    InvalidRect {
        left: u16,
        top: u16,
        right: u16,
        bottom: u16,
    },
}

impl fmt::Display for ViewportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange { axis, value } => {
                write!(
                    f,
                    "viewport {axis} coordinate {value} exceeds max {NORMALIZED_MAX}"
                )
            }
            Self::InvalidRect {
                left,
                top,
                right,
                bottom,
            } => write!(
                f,
                "invalid viewport rect ({left}, {top})..({right}, {bottom})"
            ),
        }
    }
}

impl std::error::Error for ViewportError {}

/// Screen coordinate on a normalized `0..=999` grid, independent of physical output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ViewportPoint {
    x: u16,
    y: u16,
}

/// Physical pixel coordinate within a concrete display output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalPoint {
    pub x: u32,
    pub y: u32,
}

impl ViewportPoint {
    /// Center of the normalized `0..=999` viewport grid.
    pub const CENTER: Self = Self { x: 500, y: 500 };

    /// Constructs a validated normalized point.
    ///
    /// # Errors
    ///
    /// Returns [`ViewportError::OutOfRange`] if either axis exceeds [`NORMALIZED_MAX`].
    pub fn new(x: u16, y: u16) -> Result<Self, ViewportError> {
        if x > NORMALIZED_MAX {
            return Err(ViewportError::OutOfRange {
                axis: "x",
                value: x,
            });
        }
        if y > NORMALIZED_MAX {
            return Err(ViewportError::OutOfRange {
                axis: "y",
                value: y,
            });
        }
        Ok(Self { x, y })
    }

    pub fn x(self) -> u16 {
        self.x
    }

    pub fn y(self) -> u16 {
        self.y
    }

    /// Maps this normalized coordinate into physical pixels, clamping safely inside the display.
    ///
    /// Returns `(0, 0)` if `width` or `height` is zero.
    pub fn to_physical(self, width: u32, height: u32) -> PhysicalPoint {
        if width == 0 || height == 0 {
            return PhysicalPoint { x: 0, y: 0 };
        }
        let scale = |coord: u16, extent: u32| -> u32 {
            let scaled = (u64::from(coord) * u64::from(extent)) / 1000;
            u32::try_from(scaled).unwrap_or(extent - 1).min(extent - 1)
        };
        PhysicalPoint {
            x: scale(self.x, width),
            y: scale(self.y, height),
        }
    }
}

/// Normalized `0..=999` bounding box with strictly ordered corners (`left < right`, `top < bottom`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewportRect {
    left: u16,
    top: u16,
    right: u16,
    bottom: u16,
}

impl ViewportRect {
    /// Constructs a validated normalized rectangle.
    ///
    /// # Errors
    ///
    /// Returns [`ViewportError`] if any corner exceeds [`NORMALIZED_MAX`] or the box is empty/inverted.
    pub fn new(left: u16, top: u16, right: u16, bottom: u16) -> Result<Self, ViewportError> {
        for (axis, value) in [
            ("left", left),
            ("top", top),
            ("right", right),
            ("bottom", bottom),
        ] {
            if value > NORMALIZED_MAX {
                return Err(ViewportError::OutOfRange { axis, value });
            }
        }
        if left >= right || top >= bottom {
            return Err(ViewportError::InvalidRect {
                left,
                top,
                right,
                bottom,
            });
        }
        Ok(Self {
            left,
            top,
            right,
            bottom,
        })
    }

    pub fn left(self) -> u16 {
        self.left
    }

    pub fn top(self) -> u16 {
        self.top
    }

    pub fn right(self) -> u16 {
        self.right
    }

    pub fn bottom(self) -> u16 {
        self.bottom
    }

    pub fn contains(self, point: ViewportPoint) -> bool {
        point.x >= self.left
            && point.x <= self.right
            && point.y >= self.top
            && point.y <= self.bottom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denormalizes_inside_display_bounds() {
        let mid = ViewportPoint::new(500, 250).ok();
        assert_eq!(
            mid.map(|p| p.to_physical(1440, 900)),
            Some(PhysicalPoint { x: 720, y: 225 })
        );

        let max = ViewportPoint::new(NORMALIZED_MAX, NORMALIZED_MAX).ok();
        assert_eq!(
            max.map(|p| p.to_physical(1920, 1080)),
            Some(PhysicalPoint { x: 1918, y: 1078 })
        );
    }

    #[test]
    fn rejects_coordinates_past_grid_limit() {
        assert_eq!(
            ViewportPoint::new(1000, 0),
            Err(ViewportError::OutOfRange {
                axis: "x",
                value: 1000,
            })
        );
    }

    #[test]
    fn validates_rect_ordering_and_containment() {
        let rect = ViewportRect::new(100, 100, 400, 300);
        assert!(rect.is_ok());
        if let (Ok(rect), Ok(inside), Ok(outside)) = (
            rect,
            ViewportPoint::new(200, 200),
            ViewportPoint::new(500, 200),
        ) {
            assert!(rect.contains(inside));
            assert!(!rect.contains(outside));
        }

        assert!(ViewportRect::new(400, 100, 400, 300).is_err());
    }
}
