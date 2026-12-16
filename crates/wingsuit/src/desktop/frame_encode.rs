//! Pure RAM pixel conversion, JPEG encoding, and PipeWire cursor/damage coordinate normalization.

use jpeg_encoder::{ColorType, Encoder};
use wingsuit_core::viewport::NORMALIZED_MAX;
use wingsuit_core::{PortError, ViewportPoint, ViewportRect};

/// Default JPEG quality balancing sharp UI text legibility and fast upload payload size.
pub const DEFAULT_JPEG_QUALITY: u8 = 82;

/// Default maximum long-edge pixels for captured desktop frames (e.g., `1920x1080 -> 1280x720`).
///
/// Normalized `0..=999` coordinates remain resolution-independent while shrinking GPU readback,
/// JPEG encoding, upload bytes, and vision prefill tokens.
pub const MAX_CAPTURE_LONG_EDGE: u32 = 1280;

/// Computes aspect-preserving target dimensions clamped so `max(width, height) <= max_long_edge`.
///
/// Returns `(width, height)` unchanged when already within bounds or when any input is zero.
/// Downscaled dimensions are clamped to at least 2 pixels and rounded to even values for clean
/// GPU/JPEG chroma subsampling.
#[must_use]
pub fn scaled_capture_dimensions(width: u32, height: u32, max_long_edge: u32) -> (u32, u32) {
    if width == 0 || height == 0 || max_long_edge < 2 {
        return (width, height);
    }
    let long_edge = width.max(height);
    if long_edge <= max_long_edge {
        return (width, height);
    }

    let target_long = max_long_edge & !1;
    let (dst_w, dst_h) = if width >= height {
        let scaled_h = u64::from(height)
            .saturating_mul(u64::from(target_long))
            .div_ceil(u64::from(width));
        (target_long, round_even_dim(scaled_h))
    } else {
        let scaled_w = u64::from(width)
            .saturating_mul(u64::from(target_long))
            .div_ceil(u64::from(height));
        (round_even_dim(scaled_w), target_long)
    };
    (dst_w.max(2), dst_h.max(2))
}

fn round_even_dim(value: u64) -> u32 {
    let clamped = u32::try_from(value).unwrap_or(u32::MAX).max(2);
    clamped & !1
}

/// Uncompressed 32-bit pixel layouts negotiated over PipeWire `SPA_DATA_MemFd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawPixelFormat {
    Bgrx,
    Bgra,
    Rgbx,
    Rgba,
}

/// Encodes a raw 32-bit compositor frame into JPEG bytes strictly in RAM.
///
/// # Errors
///
/// Returns [`PortError`] if dimensions are zero, exceed `u16::MAX`, `stride` is too narrow,
/// or the JPEG encoder rejects the buffer.
pub fn encode_frame_jpeg(
    raw: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    format: RawPixelFormat,
    quality: u8,
) -> Result<Vec<u8>, PortError> {
    let w_usize =
        usize::try_from(width).map_err(|_| PortError::new("capture", "frame width overflow"))?;
    let h_usize =
        usize::try_from(height).map_err(|_| PortError::new("capture", "frame height overflow"))?;
    let w_u16 = u16::try_from(width)
        .map_err(|_| PortError::new("capture", "frame width exceeds JPEG limit"))?;
    let h_u16 = u16::try_from(height)
        .map_err(|_| PortError::new("capture", "frame height exceeds JPEG limit"))?;

    let min_row_bytes = w_usize.saturating_mul(4);
    if w_usize == 0 || h_usize == 0 || stride < min_row_bytes {
        return Err(PortError::new(
            "capture",
            "invalid frame dimensions or stride",
        ));
    }

    let rgb = pack_rgb(raw, w_usize, h_usize, stride, format)?;
    let mut jpeg_bytes = Vec::with_capacity(w_usize.saturating_mul(h_usize) / 4);
    let encoder = Encoder::new(&mut jpeg_bytes, quality);
    encoder
        .encode(&rgb, w_u16, h_u16, ColorType::Rgb)
        .map_err(|err| PortError::new("capture", format!("JPEG encode failed: {err}")))?;
    Ok(jpeg_bytes)
}

/// Normalizes a physical cursor coordinate from `SPA_META_Cursor` onto the `0..=999` grid.
pub fn normalize_point(x: i32, y: i32, width: u32, height: u32) -> Option<ViewportPoint> {
    if width == 0 || height == 0 {
        return None;
    }
    let nx = scale_axis(x, width);
    let ny = scale_axis(y, height);
    ViewportPoint::new(nx, ny).ok()
}

/// Normalizes a PipeWire `SPA_META_VideoDamage` rectangle onto the `0..=999` grid.
pub fn normalize_damage_rect(
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    screen_w: u32,
    screen_h: u32,
) -> Option<ViewportRect> {
    if screen_w == 0 || screen_h == 0 || w == 0 || h == 0 {
        return None;
    }
    let left = scale_axis(x, screen_w);
    let top = scale_axis(y, screen_h);
    let right_px = x.saturating_add(i32::try_from(w).unwrap_or(i32::MAX));
    let bottom_px = y.saturating_add(i32::try_from(h).unwrap_or(i32::MAX));
    let right = scale_axis(right_px, screen_w)
        .max(left.saturating_add(1))
        .min(NORMALIZED_MAX);
    let bottom = scale_axis(bottom_px, screen_h)
        .max(top.saturating_add(1))
        .min(NORMALIZED_MAX);
    ViewportRect::new(left, top, right, bottom).ok()
}

fn scale_axis(coord: i32, extent: u32) -> u16 {
    let clamped = u64::try_from(coord.max(0)).unwrap_or(0);
    let extent_u64 = u64::from(extent);
    let scaled = clamped.saturating_mul(1000) / extent_u64;
    u16::try_from(scaled)
        .unwrap_or(NORMALIZED_MAX)
        .min(NORMALIZED_MAX)
}

fn pack_rgb(
    raw: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    format: RawPixelFormat,
) -> Result<Vec<u8>, PortError> {
    let needed = stride.saturating_mul(height);
    if raw.len() < needed {
        return Err(PortError::new(
            "capture",
            "raw frame buffer shorter than stride * height",
        ));
    }

    let mut rgb = Vec::with_capacity(width.saturating_mul(height).saturating_mul(3));
    let row_bytes = width.saturating_mul(4);
    for row_idx in 0..height {
        let start = row_idx.saturating_mul(stride);
        let Some(row) = raw.get(start..start.saturating_add(row_bytes)) else {
            return Err(PortError::new("capture", "frame row slice out of bounds"));
        };
        append_rgb_row(row, format, &mut rgb);
    }
    Ok(rgb)
}

fn append_rgb_row(row: &[u8], format: RawPixelFormat, rgb: &mut Vec<u8>) {
    match format {
        RawPixelFormat::Bgrx | RawPixelFormat::Bgra => {
            for px in row.as_chunks::<4>().0 {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            }
        }
        RawPixelFormat::Rgbx | RawPixelFormat::Rgba => {
            for px in row.as_chunks::<4>().0 {
                rgb.extend_from_slice(&[px[0], px[1], px[2]]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_padded_bgrx_buffer_to_valid_jpeg_in_ram() {
        let width = 16;
        let height = 16;
        let stride = width * 4 + 8; // intentional row padding
        let mut raw = vec![0u8; stride * height];
        for row in 0..height {
            for col in 0..width {
                let off = row * stride + col * 4;
                raw[off] = 200; // B
                raw[off + 1] = 100; // G
                raw[off + 2] = 50; // R
                raw[off + 3] = 255;
            }
        }

        let jpeg = encode_frame_jpeg(
            &raw,
            u32::try_from(width).expect("u32"),
            u32::try_from(height).expect("u32"),
            stride,
            RawPixelFormat::Bgrx,
            DEFAULT_JPEG_QUALITY,
        )
        .expect("jpeg encode");

        assert!(jpeg.len() > 32);
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]); // JPEG SOI marker
        assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]); // JPEG EOI marker
    }

    #[test]
    fn normalizes_cursor_and_damage_rects_into_grid() {
        assert_eq!(
            normalize_point(960, 540, 1920, 1080),
            Some(ViewportPoint::new(500, 500).expect("valid point"))
        );
        assert_eq!(
            normalize_damage_rect(192, 108, 384, 216, 1920, 1080),
            Some(ViewportRect::new(100, 100, 300, 300).expect("valid rect"))
        );
    }

    #[test]
    fn scales_capture_dimensions_preserving_aspect_ratio_and_small_frames() {
        assert_eq!(scaled_capture_dimensions(1920, 1080, 1280), (1280, 720));
        assert_eq!(scaled_capture_dimensions(3440, 1440, 1280), (1280, 536));
        assert_eq!(scaled_capture_dimensions(1080, 1920, 1280), (720, 1280));
        assert_eq!(scaled_capture_dimensions(1280, 720, 1280), (1280, 720));
        assert_eq!(scaled_capture_dimensions(800, 600, 1280), (800, 600));
    }
}
