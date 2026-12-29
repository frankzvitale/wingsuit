//! Pure CPU `tiny-skia` rasterizer for model-driven [`wingsuit_core::Annotation`]s
//! and live [`wingsuit_core::SessionActivity`] status indicators.
//!
//! Renders premultiplied RGBA into caller-supplied `wl_shm` buffers with zero runtime font
//! dependencies and optional zero-allocation `ABGR8888` vs `ARGB8888` swizzling.

use font8x8::{BASIC_FONTS, UnicodeFonts};
use tiny_skia::{Color, FillRule, Paint, PathBuilder, PixmapMut, Rect, Stroke, Transform};
use wingsuit_core::{Annotation, PortError, SessionActivity, ViewportPoint, ViewportRect};

const GLYPH_SIZE: u32 = 8;
const MIN_SCALE_FACTOR: u32 = 1;
const MAX_SCALE_FACTOR: u32 = 8;

/// Wayland `wl_shm` pixel format supported by the overlay renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmPixelFormat {
    /// Little-endian `[R, G, B, A]` matching `tiny-skia` directly (zero swizzle).
    Abgr8888,
    /// Little-endian `[B, G, R, A]` requiring an R<->B channel swap after rasterization.
    Argb8888,
}

/// Rendering options for [`render_overlay`], including `HiDPI` scale and live session activity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayRenderOptions {
    /// Integer `HiDPI` buffer scale factor (clamped to `1..=8`).
    pub scale_factor: u32,
    /// Live activity state rendered as a compact top-right corner pill when non-idle.
    pub activity: SessionActivity,
}

impl Default for OverlayRenderOptions {
    fn default() -> Self {
        Self {
            scale_factor: MIN_SCALE_FACTOR,
            activity: SessionActivity::Idle,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RenderScale {
    factor: u32,
    factor_f: f32,
    glyph_scale: u32,
    char_advance: u32,
    line_height: u32,
}

impl RenderScale {
    fn new(scale_factor: u32) -> Self {
        let factor = scale_factor.clamp(MIN_SCALE_FACTOR, MAX_SCALE_FACTOR);
        let glyph_scale = 2 * factor;
        let char_advance = GLYPH_SIZE * glyph_scale;
        let line_height = GLYPH_SIZE * glyph_scale;
        #[expect(
            clippy::cast_precision_loss,
            reason = "clamped scale factor (1..=8) fits losslessly in f32"
        )]
        let factor_f = factor as f32;
        Self {
            factor,
            factor_f,
            glyph_scale,
            char_advance,
            line_height,
        }
    }

    const fn px(self, base: u32) -> u32 {
        base.saturating_mul(self.factor)
    }

    fn px_f(self, base: f32) -> f32 {
        base * self.factor_f
    }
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
    render_overlay(
        buffer,
        width,
        height,
        annotations,
        OverlayRenderOptions::default(),
        format,
    )
}

/// Clears `buffer` to transparent and renders `annotations` plus an optional corner status pill
/// for a `width x height` physical pixel surface.
///
/// # Errors
///
/// Returns [`PortError`] if `width == 0`, `height == 0`, or `buffer.len() < width * height * 4`.
pub fn render_overlay(
    buffer: &mut [u8],
    width: u32,
    height: u32,
    annotations: &[Annotation],
    options: OverlayRenderOptions,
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
    let scale = RenderScale::new(options.scale_factor);

    for annotation in annotations {
        draw_annotation(&mut pixmap, width, height, annotation, scale);
    }

    if options.activity != SessionActivity::Idle {
        draw_status_pill(&mut pixmap, width, options.activity, scale);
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

fn draw_annotation(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    annotation: &Annotation,
    scale: RenderScale,
) {
    match annotation {
        Annotation::HighlightBox { region, label } => {
            draw_highlight_box(pixmap, width, height, *region, label.as_deref(), scale);
        }
        Annotation::PointerCallout { at, label } => {
            draw_pointer_callout(pixmap, width, height, *at, label, scale);
        }
        Annotation::TextBanner { text } => {
            draw_text_banner(pixmap, width, text, scale);
        }
        Annotation::QuestionPrompt { anchor, question } => {
            draw_question_prompt(pixmap, width, height, *anchor, question, scale);
        }
    }
}

fn draw_highlight_box(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    region: ViewportRect,
    label: Option<&str>,
    scale: RenderScale,
) {
    let Ok(tl_pt) = ViewportPoint::new(region.left(), region.top()) else {
        return;
    };
    let Ok(br_pt) = ViewportPoint::new(region.right(), region.bottom()) else {
        return;
    };
    let tl = tl_pt.to_physical(width, height);
    let br = br_pt.to_physical(width, height);
    let rect_w = br.x.saturating_sub(tl.x).max(scale.px(4));
    let rect_h = br.y.saturating_sub(tl.y).max(scale.px(4));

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
        scale.px_f(3.0),
        Color::from_rgba8(56, 189, 248, 240),
    );

    if let Some(caption) = label
        && !caption.is_empty()
    {
        let pill_y = tl.y.saturating_sub(scale.line_height + scale.px(12));
        draw_label_pill(
            pixmap,
            tl.x,
            pill_y,
            caption,
            Color::from_rgba8(15, 23, 42, 225),
            Color::from_rgba8(248, 250, 252, 255),
            scale,
        );
    }
}

fn draw_pointer_callout(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    at: ViewportPoint,
    label: &str,
    scale: RenderScale,
) {
    let pos = at.to_physical(width, height);
    stroke_circle(
        pixmap,
        pos.x,
        pos.y,
        scale.px_f(14.0),
        scale.px_f(3.0),
        Color::from_rgba8(250, 204, 21, 245),
    );
    stroke_circle(
        pixmap,
        pos.x,
        pos.y,
        scale.px_f(4.0),
        scale.px_f(4.0),
        Color::from_rgba8(239, 68, 68, 255),
    );

    if !label.is_empty() {
        draw_label_pill(
            pixmap,
            pos.x.saturating_add(scale.px(18)),
            pos.y.saturating_sub(scale.line_height / 2 + scale.px(4)),
            label,
            Color::from_rgba8(15, 23, 42, 230),
            Color::from_rgba8(254, 240, 138, 255),
            scale,
        );
    }
}

fn draw_text_banner(pixmap: &mut PixmapMut<'_>, width: u32, text: &str, scale: RenderScale) {
    let pill_w = measure_pill_width(text, scale);
    let x = width.saturating_sub(pill_w) / 2;
    draw_label_pill(
        pixmap,
        x,
        scale.px(24),
        text,
        Color::from_rgba8(15, 23, 42, 235),
        Color::from_rgba8(241, 245, 249, 255),
        scale,
    );
}

fn draw_question_prompt(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    height: u32,
    anchor: Option<ViewportPoint>,
    question: &str,
    scale: RenderScale,
) {
    let caption = format!("{question}  [wingsuit confirm / deny]");
    let pill_w = measure_pill_width(&caption, scale);
    let (x, y) = match anchor {
        Some(pt) => {
            let p = pt.to_physical(width, height);
            (
                p.x.min(width.saturating_sub(pill_w.saturating_add(scale.px(16)))),
                p.y.saturating_add(scale.px(20))
                    .min(height.saturating_sub(scale.px(60))),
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
        scale,
    );
}

fn draw_status_pill(
    pixmap: &mut PixmapMut<'_>,
    width: u32,
    activity: SessionActivity,
    scale: RenderScale,
) {
    let Some(accent) = activity_accent_color(activity) else {
        return;
    };
    let label = activity.label();
    let dot_diameter = scale.px(8);
    let dot_gap = scale.px(8);
    let dot_advance = dot_diameter.saturating_add(dot_gap);
    let pill_w = measure_pill_width_with_extra(label, scale, dot_advance);
    let pill_h = scale.line_height.saturating_add(scale.px(16));
    let margin = scale.px(16);
    let x = width.saturating_sub(pill_w.saturating_add(margin));
    let y = margin;

    fill_rect(
        pixmap,
        x,
        y,
        pill_w,
        pill_h,
        Color::from_rgba8(15, 23, 42, 235),
    );
    stroke_rect(pixmap, x, y, pill_w, pill_h, scale.px_f(1.5), accent);

    let dot_x = x.saturating_add(scale.px(12)).saturating_add(scale.px(4));
    let dot_y = y.saturating_add(pill_h / 2);
    fill_circle(pixmap, dot_x, dot_y, scale.px_f(4.0), accent);

    let text_x = x.saturating_add(scale.px(12)).saturating_add(dot_advance);
    let text_y = y.saturating_add(scale.px(8));
    draw_ascii_text(
        pixmap,
        text_x,
        text_y,
        label,
        Color::from_rgba8(248, 250, 252, 255),
        scale,
    );
}

fn activity_accent_color(activity: SessionActivity) -> Option<Color> {
    match activity {
        SessionActivity::Idle => None,
        SessionActivity::Listening => Some(Color::from_rgba8(34, 211, 238, 255)),
        SessionActivity::Thinking => Some(Color::from_rgba8(167, 139, 250, 255)),
        SessionActivity::Working => Some(Color::from_rgba8(74, 222, 128, 255)),
        SessionActivity::AwaitingConfirmation => Some(Color::from_rgba8(251, 191, 36, 255)),
        SessionActivity::Paused => Some(Color::from_rgba8(248, 113, 113, 255)),
    }
}

fn measure_pill_width(text: &str, scale: RenderScale) -> u32 {
    measure_pill_width_with_extra(text, scale, 0)
}

fn measure_pill_width_with_extra(text: &str, scale: RenderScale, extra_px: u32) -> u32 {
    let chars = u32::try_from(text.chars().count()).unwrap_or(80).min(80);
    chars
        .saturating_mul(scale.char_advance)
        .saturating_add(scale.px(24))
        .saturating_add(extra_px)
}

fn draw_label_pill(
    pixmap: &mut PixmapMut<'_>,
    x: u32,
    y: u32,
    text: &str,
    bg: Color,
    fg: Color,
    scale: RenderScale,
) {
    let pill_w = measure_pill_width(text, scale);
    let pill_h = scale.line_height.saturating_add(scale.px(16));
    fill_rect(pixmap, x, y, pill_w, pill_h, bg);
    stroke_rect(
        pixmap,
        x,
        y,
        pill_w,
        pill_h,
        scale.px_f(1.5),
        Color::from_rgba8(148, 163, 184, 180),
    );
    draw_ascii_text(
        pixmap,
        x.saturating_add(scale.px(12)),
        y.saturating_add(scale.px(8)),
        text,
        fg,
        scale,
    );
}

fn draw_ascii_text(
    pixmap: &mut PixmapMut<'_>,
    x: u32,
    y: u32,
    text: &str,
    color: Color,
    scale: RenderScale,
) {
    for (idx, ch) in text.chars().take(80).enumerate() {
        let glyph = BASIC_FONTS.get(ch).unwrap_or([0; 8]);
        let gx = x.saturating_add(u32::try_from(idx).unwrap_or(0) * scale.char_advance);
        draw_glyph(pixmap, gx, y, glyph, color, scale);
    }
}

fn draw_glyph(
    pixmap: &mut PixmapMut<'_>,
    gx: u32,
    gy: u32,
    glyph: [u8; 8],
    color: Color,
    scale: RenderScale,
) {
    for (row, bits) in glyph.iter().enumerate() {
        for col in 0..8u32 {
            if (bits >> col) & 1 != 0 {
                let px = gx.saturating_add(col * scale.glyph_scale);
                let py = gy.saturating_add(u32::try_from(row).unwrap_or(0) * scale.glyph_scale);
                fill_rect(pixmap, px, py, scale.glyph_scale, scale.glyph_scale, color);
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

fn fill_circle(pixmap: &mut PixmapMut<'_>, cx: u32, cy: u32, radius: f32, color: Color) {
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
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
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

    fn count_visible_pixels(buf: &[u8]) -> usize {
        buf.as_chunks::<4>().0.iter().filter(|px| px[3] > 0).count()
    }

    #[derive(Clone, Copy)]
    struct PixelBounds {
        min_x: u32,
        min_y: u32,
        max_x: u32,
        max_y: u32,
    }

    impl PixelBounds {
        const fn width(self) -> u32 {
            self.max_x - self.min_x + 1
        }

        const fn height(self) -> u32 {
            self.max_y - self.min_y + 1
        }
    }

    fn visible_bounds(buf: &[u8], width: u32, height: u32) -> Option<PixelBounds> {
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0_u32;
        let mut max_y = 0_u32;
        let mut found = false;
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                if buf[idx + 3] > 0 {
                    found = true;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        found.then_some(PixelBounds {
            min_x,
            min_y,
            max_x,
            max_y,
        })
    }

    #[test]
    fn empty_annotations_leave_buffer_fully_transparent() {
        let mut buf = vec![255u8; 64 * 64 * 4];
        assert!(render_annotations(&mut buf, 64, 64, &[], ShmPixelFormat::Abgr8888).is_ok());
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn idle_activity_with_empty_annotations_stays_transparent() {
        let mut buf = vec![255u8; 256 * 128 * 4];
        let options = OverlayRenderOptions {
            scale_factor: 2,
            activity: SessionActivity::Idle,
        };
        assert!(render_overlay(&mut buf, 256, 128, &[], options, ShmPixelFormat::Abgr8888).is_ok());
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
        assert!(count_visible_pixels(&buf) > 100);
    }

    #[test]
    fn scale_factor_2_scales_banner_and_glyph_footprint_cleanly() {
        let banner = [Annotation::TextBanner {
            text: "HiDPI".into(),
        }];

        let mut buf_1x = vec![0u8; 640 * 200 * 4];
        render_overlay(
            &mut buf_1x,
            640,
            200,
            &banner,
            OverlayRenderOptions {
                scale_factor: 1,
                activity: SessionActivity::Idle,
            },
            ShmPixelFormat::Abgr8888,
        )
        .expect("1x render");

        let mut buf_2x = vec![0u8; 1280 * 400 * 4];
        render_overlay(
            &mut buf_2x,
            1280,
            400,
            &banner,
            OverlayRenderOptions {
                scale_factor: 2,
                activity: SessionActivity::Idle,
            },
            ShmPixelFormat::Abgr8888,
        )
        .expect("2x render");

        let bounds_1x = visible_bounds(&buf_1x, 640, 200).expect("1x banner bounds");
        let bounds_2x = visible_bounds(&buf_2x, 1280, 400).expect("2x banner bounds");

        let w1 = bounds_1x.width();
        let h1 = bounds_1x.height();
        let w2 = bounds_2x.width();
        let h2 = bounds_2x.height();

        assert!(
            w2.abs_diff(w1 * 2) <= 2,
            "expected ~2x width ({w1} -> {w2})"
        );
        assert!(
            h2.abs_diff(h1 * 2) <= 2,
            "expected ~2x height ({h1} -> {h2})"
        );
        assert!(bounds_2x.min_y.abs_diff(bounds_1x.min_y * 2) <= 2);

        let px1 = count_visible_pixels(&buf_1x);
        let px2 = count_visible_pixels(&buf_2x);
        assert!(
            px2 >= px1 * 3 && px2 <= px1 * 5,
            "expected ~4x pixel footprint ({px1} -> {px2})"
        );
    }

    #[test]
    fn scale_factor_clamps_to_supported_bounds() {
        assert_eq!(RenderScale::new(0).factor, 1);
        assert_eq!(RenderScale::new(99).factor, 8);
    }

    fn render_and_check_status_pill(activity: SessionActivity, width: u32, height: u32) -> [u8; 4] {
        let mut buf = vec![0u8; (width * height * 4) as usize];
        render_overlay(
            &mut buf,
            width,
            height,
            &[],
            OverlayRenderOptions {
                scale_factor: 1,
                activity,
            },
            ShmPixelFormat::Abgr8888,
        )
        .expect("status pill render");

        let bounds = visible_bounds(&buf, width, height).expect("visible status pill");
        assert!(
            bounds.min_x > width / 3,
            "status pill for {activity:?} should be right-aligned (min_x={})",
            bounds.min_x
        );
        assert!(
            bounds.max_x < width,
            "status pill for {activity:?} should stay inside right margin"
        );
        assert!(
            bounds.min_y >= 14 && bounds.max_y < height / 2,
            "status pill for {activity:?} should stay in top-right corner"
        );

        let scale = RenderScale::new(1);
        let dot_advance = scale.px(8) + scale.px(8);
        let pill_w = measure_pill_width_with_extra(activity.label(), scale, dot_advance);
        let pill_x = width.saturating_sub(pill_w + scale.px(16));
        let pill_h = scale.line_height + scale.px(16);
        let dot_x = pill_x + scale.px(12) + scale.px(4);
        let dot_y = scale.px(16) + pill_h / 2;
        let dot_idx = ((dot_y * width + dot_x) * 4) as usize;
        let dot_rgba = [
            buf[dot_idx],
            buf[dot_idx + 1],
            buf[dot_idx + 2],
            buf[dot_idx + 3],
        ];
        assert_eq!(
            dot_rgba[3], 255,
            "dot center should be opaque for {activity:?}"
        );

        // Gap column between dot (pill_x + 20) and text start (pill_x + 28) has only dark bg.
        let gap_x = pill_x + scale.px(24);
        let gap_idx = ((dot_y * width + gap_x) * 4) as usize;
        assert_eq!(
            [buf[gap_idx], buf[gap_idx + 1], buf[gap_idx + 2]],
            [14, 21, 39], // premultiplied rgba(15, 23, 42, 235)
            "gap between accent dot and label text must remain clear for {activity:?}"
        );

        dot_rgba
    }

    #[test]
    fn all_active_session_activities_render_top_right_status_pill_and_non_overlapping_dot() {
        let activities = [
            SessionActivity::Listening,
            SessionActivity::Thinking,
            SessionActivity::Working,
            SessionActivity::AwaitingConfirmation,
            SessionActivity::Paused,
        ];
        let dot_colors: Vec<[u8; 4]> = activities
            .into_iter()
            .map(|activity| render_and_check_status_pill(activity, 400, 200))
            .collect();

        // All 5 active states use distinct accent colors.
        for i in 0..dot_colors.len() {
            for j in (i + 1)..dot_colors.len() {
                assert_ne!(dot_colors[i], dot_colors[j]);
            }
        }
    }

    #[test]
    fn swizzle_swaps_red_and_blue_channels_preserving_green_and_alpha() {
        let mut pixels = vec![10, 20, 30, 255, 100, 150, 200, 128];
        swizzle_rgba_to_bgra(&mut pixels);
        assert_eq!(pixels, vec![30, 20, 10, 255, 200, 150, 100, 128]);
    }
}
