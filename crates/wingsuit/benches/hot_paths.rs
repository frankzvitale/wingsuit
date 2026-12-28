//! Hot-path latency benchmarks for Wingsuit capture encoding, overlay rasterization,
//! voice log-mel spectrogram extraction, and cursor takeover detection.

use std::f32::consts::PI;

use divan::Bencher;
use wingsuit::desktop::frame_encode::{DEFAULT_JPEG_QUALITY, RawPixelFormat, encode_frame_jpeg};
use wingsuit::desktop::overlay_renderer::{
    ShmPixelFormat, render_annotations, swizzle_rgba_to_bgra,
};
use wingsuit::voice::VOICE_SAMPLE_RATE_HZ;
use wingsuit::voice::asr::{
    PARAKEET_N_MELS, build_hann_window, build_mel_filterbank, extract_log_mel_features,
};
use wingsuit_core::{
    Annotation, CursorTakeoverDetector, TakeoverProfile, ViewportPoint, ViewportRect,
};

const FRAME_WIDTH: u32 = 1280;
const FRAME_HEIGHT: u32 = 720;
const FRAME_STRIDE: usize = 1280 * 4;
const FRAME_BYTES: usize = FRAME_STRIDE * 720;

const ASR_FFT_SIZE: usize = 512;
const ASR_WIN_LENGTH: usize = 400;
const ONE_SECOND_SAMPLES: u16 = 16_000;

fn main() {
    divan::main();
}

#[derive(Debug, Clone, Copy)]
enum CursorTrajectory {
    Steady,
    Drifting,
}

#[divan::bench]
fn jpeg_encode(bencher: Bencher<'_, '_>) {
    let frame = synthetic_bgrx_frame();
    bencher.bench(|| {
        let encoded = encode_frame_jpeg(
            divan::black_box(&frame),
            FRAME_WIDTH,
            FRAME_HEIGHT,
            FRAME_STRIDE,
            RawPixelFormat::Bgrx,
            DEFAULT_JPEG_QUALITY,
        );
        divan::black_box(encoded.ok())
    });
}

#[divan::bench]
fn pixel_swizzle(bencher: Bencher<'_, '_>) {
    let template = synthetic_bgrx_frame();
    bencher
        .with_inputs(|| template.clone())
        .bench_refs(|pixels| {
            swizzle_rgba_to_bgra(divan::black_box(pixels.as_mut_slice()));
        });
}

#[divan::bench(args = [ShmPixelFormat::Abgr8888, ShmPixelFormat::Argb8888])]
fn overlay_render(bencher: Bencher<'_, '_>, format: ShmPixelFormat) {
    let annotations = representative_annotations();
    let mut buffer = vec![0_u8; FRAME_BYTES];
    bencher.bench_local(|| {
        let result = render_annotations(
            divan::black_box(&mut buffer),
            FRAME_WIDTH,
            FRAME_HEIGHT,
            divan::black_box(&annotations),
            format,
        );
        divan::black_box(result.is_ok())
    });
}

#[divan::bench]
fn log_mel_fft(bencher: Bencher<'_, '_>) {
    let hann_window = build_hann_window(ASR_WIN_LENGTH);
    let mel_filters = build_mel_filterbank(PARAKEET_N_MELS, ASR_FFT_SIZE, VOICE_SAMPLE_RATE_HZ);
    let samples = synthetic_pcm_1s();
    bencher.bench(|| {
        let (features, frames) = extract_log_mel_features(
            divan::black_box(&samples),
            divan::black_box(&mel_filters),
            divan::black_box(&hann_window),
        );
        divan::black_box((features.len(), frames))
    });
}

#[divan::bench(args = [CursorTrajectory::Steady, CursorTrajectory::Drifting])]
fn cursor_takeover(bencher: Bencher<'_, '_>, trajectory: CursorTrajectory) {
    let points = build_trajectory(trajectory);
    bencher.bench(|| {
        let mut detector = CursorTakeoverDetector::from_profile(TakeoverProfile::Standard);
        detector.record_injection(point_or_center(500, 500), 1_000);
        let mut triggers = 0_usize;
        for (step, &pt) in points.iter().enumerate() {
            let ts = 1_300_u64.saturating_add(u64::try_from(step).unwrap_or(0).saturating_mul(16));
            if detector.observe(divan::black_box(pt), ts).is_some() {
                triggers = triggers.saturating_add(1);
            }
        }
        divan::black_box(triggers)
    });
}

fn synthetic_bgrx_frame() -> Vec<u8> {
    let mut raw = vec![0_u8; FRAME_BYTES];
    for (idx, px) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let b = u8::try_from(idx & 0xff).unwrap_or(0);
        let g = u8::try_from((idx >> 4) & 0xff).unwrap_or(0);
        let r = u8::try_from((idx >> 8) & 0xff).unwrap_or(0);
        *px = [b, g, r, 255];
    }
    raw
}

fn representative_annotations() -> Vec<Annotation> {
    let mut annotations = Vec::with_capacity(3);
    if let Ok(region) = ViewportRect::new(120, 140, 640, 480) {
        annotations.push(Annotation::HighlightBox {
            region,
            label: Some("Primary action button".to_owned()),
        });
    }
    annotations.push(Annotation::PointerCallout {
        at: point_or_center(380, 310),
        label: "Click here".to_owned(),
    });
    annotations.push(Annotation::TextBanner {
        text: "Dry-run preview active — confirm to execute".to_owned(),
    });
    annotations
}

fn synthetic_pcm_1s() -> Vec<f32> {
    let sr = f32::from(u16::try_from(VOICE_SAMPLE_RATE_HZ).unwrap_or(16_000));
    (0..ONE_SECOND_SAMPLES)
        .map(|i| {
            let t = f32::from(i) / sr;
            (2.0 * PI * 440.0 * t).sin() * 0.25
        })
        .collect()
}

fn build_trajectory(trajectory: CursorTrajectory) -> Vec<ViewportPoint> {
    match trajectory {
        CursorTrajectory::Steady => (0_u16..32)
            .map(|step| point_or_center(500_u16.saturating_add(step % 4), 500))
            .collect(),
        CursorTrajectory::Drifting => (0_u16..32)
            .map(|step| point_or_center(500_u16.saturating_add(step.saturating_mul(10)), 500))
            .collect(),
    }
}

fn point_or_center(x: u16, y: u16) -> ViewportPoint {
    ViewportPoint::new(x, y).unwrap_or(ViewportPoint::CENTER)
}
