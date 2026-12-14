//! Pure CPU `tiny-skia` rasterizer for model-driven [`wingsuit_core::Annotation`]s.
//!
//! Renders premultiplied RGBA into caller-supplied `wl_shm` buffers with zero runtime font
//! dependencies and optional zero-allocation `ABGR8888` vs `ARGB8888` swizzling.

use font8x8::{BASIC_FONTS, UnicodeFonts};
use tiny_skia::{Color, Paint, PathBuilder, PixmapMut, Rect, Stroke, Transform};
use wingsuit_core::{Annotation, PortError, ViewportPoint, ViewportRect};

const GLYPH_SIZE: u32 = 8;
const GLYPH_SCALE: u32 = 2;
const CHAR_ADVANCE: u32 = GLYPH_SIZE * GLYPH_SCALE;
const LINE_HEIGHT: u32 = GLYPH_SIZE * GLYPH_SCALE;

/// Wayland `wl_shm` pixel format supported by the overlay renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmPixelFormat {
    /// Little-endian `[R, G, B, A]` matching `tiny-skia` directly (zero swizzle).
    Abgr8888,
    /// Little-endian `[B, G, R, A]` requiring an R<->B channel swap after rasterization.
    Argb8888,
}

/// Clears `buffer` to transparent and renders all `annotations` for a `width x height` surface.
///
/// # Errors
///
/// Returns [`PortError`] if `width == 0`, `height == 0`, or `buffer.len() < width * height * 4`.
pub fn render_annotations(
    buffer: &mut [u8],
    width: u32,
    height: u32,
    annotations: &[Annotation],
    format: ShmPixelFormat,
) -> Result<(), PortError> {
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if expected_len == 0 || buffer.len() < expected_len {
        return Err(PortError::new(
            "overlay",
            "overlay buffer too small for surface dimensions",
        ));
    }

    let frame_buf = buffer
        .get_mut(..expected_len)
        .ok_or_else(|| PortError::new("overlay", "overlay buffer slice out of bounds"))?;
    frame_buf.fill(0);

    let mut pixmap = PixmapMut::from_bytes(frame_buf, width, height)
        .ok_or_else(|| PortError::new("overlay", "failed to wrap wl_shm buffer as pixmap"))?;

    for annotation in annotations {
        draw_annotation(&mut pixmap, width, height, annotation);
    }

    if format == ShmPixelFormat::Argb8888 {
        swizzle_rgba_to_bgra(frame_buf);
    }
    Ok(())
}

/// Swaps the red and blue bytes of every 4-byte pixel in place (`RGBA` <-> `BGRA`).
pub fn swizzle_rgba_to_bgra(pixels: &mut [u8]) {
    for px in pixels.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

fn draw_annotation(pixmap: &mut PixmapMut<'_>, width: u32, height: u32, annotation: &Annotation) {
    match annotation {
        Annotation::HighlightBox { region, label } => {
            draw_highlight_box(pixmap, width, height, *region, label.as_deref());
        }
        Annotation::PointerCallout { at, label } => {
            draw_pointer_callout(pixmap, width, height, *at, label);
        }
        Annotation::TextBanner { text } => {
            draw_text_banner(pixmap, width, text);
        }
        Annotation::QuestionPrompt { anchor, question } => {
            draw_question_prompt(pixmap, width, height, *anchor, question);
        }
    }
}

fn draw_highlight_box(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    region: ViewportRect,
    label: Option<&str>,
) {
    let Ok(tl_pt) = ViewportPoint::new(region.left(), region.top()) else {
        return;
    };
    let Ok(br_pt) = ViewportPoint::new(region.right(), region.bottom()) else {
        return;
    };
    let tl = tl_pt.to_physical(width, height);
    let br = br_pt.to_physical(width, height);
    let rect_w = br.x.saturating_sub(tl.x).max(4);
    let rect_h = br.y.saturating_sub(tl.y).max(4);

    fill_rect(
        pixmap,
        tl.x,
        tl.y,
        rect_w,
        rect_h,
        Color::from_rgba8(56, 189, 248, 40),
    );
    stroke_rect(
        pixmap,
        tl.x,
        tl.y,
        rect_w,
        rect_h,
        3.0,
        Color::from_rgba8(56, 189, 248, 240),
    );

    if let Some(caption) = label
        && !caption.is_empty()
    {
        let pill_y = tl.y.saturating_sub(LINE_HEIGHT + 12);
        draw_label_pill(
            pixmap,
            tl.x,
            pill_y,
            caption,
            Color::from_rgba8(15, 23, 42, 225),
            Color::from_rgba8(248, 250, 252, 255),
        );
    }
}

fn draw_pointer_callout(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    at: ViewportPoint,
    label: &str,
) {
    let pos = at.to_physical(width, height);
    stroke_circle(
        pixmap,
        pos.x,
        pos.y,
        14.0,
        3.0,
        Color::from_rgba8(250, 204, 21, 245),
    );
    stroke_circle(
        pixmap,
        pos.x,
        pos.y,
        4.0,
        4.0,
        Color::from_rgba8(239, 68, 68, 255),
    );

    if !label.is_empty() {
        draw_label_pill(
            pixmap,
            pos.x.saturating_add(18),
            pos.y.saturating_sub(LINE_HEIGHT / 2 + 4),
            label,
            Color::from_rgba8(15, 23, 42, 230),
            Color::from_rgba8(254, 240, 138, 255),
        );
    }
}

fn draw_text_banner(pixmap: &mut PixmapMut<'_>, width: u32, text: &str) {
    let pill_w = measure_pill_width(text);
    let x = width.saturating_sub(pill_w) / 2;
    draw_label_pill(
        pixmap,
        x,
        24,
        text,
        Color::from_rgba8(15, 23, 42, 235),
        Color::from_rgba8(241, 245, 249, 255),
    );
}

fn draw_question_prompt(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    anchor: Option<ViewportPoint>,
    question: &str,
) {
    let caption = format!("{question}  [wingsuit confirm / deny]");
    let pill_w = measure_pill_width(&caption);
    let (x, y) = match anchor {
        Some(pt) => {
            let p = pt.to_physical(width, height);
            (
                p.x.min(width.saturating_sub(pill_w + 16)),
                p.y.saturating_add(20).min(height.saturating_sub(60)),
            )
        }
        None => (width.saturating_sub(pill_w) / 2, height / 3),
    };
    draw_label_pill(
        pixmap,
        x,
        y,
        &caption,
        Color::from_rgba8(127, 29, 29, 240),
        Color::from_rgba8(254, 242, 242, 255),
    );
}

fn measure_pill_width(text: &str) -> u32 {
    let chars = u32::try_from(text.chars().count()).unwrap_or(80).min(80);
    chars.saturating_mul(CHAR_ADVANCE).saturating_add(24)
}

fn draw_label_pill(pixmap: &mut PixmapMut<'_>, x: u32, y: u32, text: &str, bg: Color, fg: Color) {
    let pill_w = measure_pill_width(text);
    let pill_h = LINE_HEIGHT + 16;
    fill_rect(pixmap, x, y, pill_w, pill_h, bg);
    stroke_rect(
        pixmap,
        x,
        y,
        pill_w,
        pill_h,
        1.5,
        Color::from_rgba8(148, 163, 184, 180),
    );
    draw_ascii_text(pixmap, x + 12, y + 8, text, fg);
}

fn draw_ascii_text(pixmap: &mut PixmapMut<'_>, x: u32, y: u32, text: &str, color: Color) {
    for (idx, ch) in text.chars().take(80).enumerate() {
        let glyph = BASIC_FONTS.get(ch).unwrap_or([0; 8]);
        let gx = x.saturating_add(u32::try_from(idx).unwrap_or(0) * CHAR_ADVANCE);
        draw_glyph(pixmap, gx, y, glyph, color);
    }
}

fn draw_glyph(pixmap: &mut PixmapMut<'_>, gx: u32, gy: u32, glyph: [u8; 8], color: Color) {
    for (row, bits) in glyph.iter().enumerate() {
        for col in 0..8u32 {
            if (bits >> col) & 1 != 0 {
                let px = gx.saturating_add(col * GLYPH_SCALE);
                let py = gy.saturating_add(u32::try_from(row).unwrap_or(0) * GLYPH_SCALE);
                fill_rect(pixmap, px, py, GLYPH_SCALE, GLYPH_SCALE, color);
            }
        }
    }
}

fn fill_rect(pixmap: &mut PixmapMut<'_>, x: u32, y: u32, w: u32, h: u32, color: Color) {
    let Some(rect) = make_rect(x, y, w, h) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
}

fn stroke_rect(
    pixmap: &mut PixmapMut<'_>,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    stroke_width: f32,
    color: Color,
) {
    let Some(rect) = make_rect(x, y, w, h) else {
        return;
    };
    let path = PathBuilder::from_rect(rect);
    let mut paint = Paint::default();
    paint.set_color(color);
    let stroke = Stroke {
        width: stroke_width,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

fn stroke_circle(
    pixmap: &mut PixmapMut<'_>,
    cx: u32,
    cy: u32,
    radius: f32,
    stroke_width: f32,
    color: Color,
) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "screen pixel coordinates fit in f32"
    )]
    let Some(path) = PathBuilder::from_circle(cx as f32, cy as f32, radius) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width: stroke_width,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

#[expect(
    clippy::cast_precision_loss,
    reason = "screen pixel coordinates fit in f32"
)]
fn make_rect(x: u32, y: u32, w: u32, h: u32) -> Option<Rect> {
    Rect::from_xywh(x as f32, y as f32, w as f32, h as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_annotations_leave_buffer_fully_transparent() {
        let mut buf = vec![255u8; 64 * 64 * 4];
        assert!(render_annotations(&mut buf, 64, 64, &[], ShmPixelFormat::Abgr8888).is_ok());
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn highlight_box_and_banner_draw_visible_pixels() {
        let mut buf = vec![0u8; 320 * 200 * 4];
        let annotations = vec![
            Annotation::HighlightBox {
                region: ViewportRect::new(100, 100, 500, 500).expect("valid rect"),
                label: Some("Target".into()),
            },
            Annotation::TextBanner {
                text: "Dry-run active".into(),
            },
        ];

        assert!(
            render_annotations(&mut buf, 320, 200, &annotations, ShmPixelFormat::Abgr8888).is_ok()
        );
        let non_transparent = buf.as_chunks::<4>().0.iter().filter(|px| px[3] > 0).count();
        assert!(non_transparent > 100);
    }

    #[test]
    fn swizzle_swaps_red_and_blue_channels_preserving_green_and_alpha() {
        let mut pixels = vec![10, 20, 30, 255, 100, 150, 200, 128];
        swizzle_rgba_to_bgra(&mut pixels);
        assert_eq!(pixels, vec![30, 20, 10, 255, 200, 150, 100, 128]);
    }
}
