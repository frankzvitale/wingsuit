//! Local speech-to-text (`AsrEngine`) backed by NVIDIA Parakeet TDT v3 ONNX via unified `ort`.
//!
//! Includes a pure-Rust 16 kHz log-mel spectrogram frontend and greedy TDT duration-skipping
//! decoder so CPU and CUDA ONNX sessions share one zero-C-DSP pipeline.

use std::f32::consts::PI;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::value::Tensor;
use wingsuit_core::PortError;

use crate::voice::ort_runtime::build_ort_session;
use crate::voice::ring_buffer::VOICE_SAMPLE_RATE_HZ;

/// Environment variable locating local ONNX ASR/VAD model files (`encoder-model.onnx`, etc.).
pub const WINGSUIT_MODEL_DIR_ENV: &str = "WINGSUIT_MODEL_DIR";

/// Number of mel filterbank bins used by Parakeet TDT v3 (`NeMo` 128-bin mel frontend).
pub const PARAKEET_N_MELS: usize = 128;

const FFT_SIZE: usize = 512;
const WIN_LENGTH: usize = 400; // 25 ms @ 16 kHz
const HOP_LENGTH: usize = 160; // 10 ms @ 16 kHz
const PRE_EMPHASIS: f32 = 0.97;
const LOG_FLOOR: f32 = 1e-5;
const MAX_SYMBOLS_PER_STEP: usize = 8;

/// Narrow seam for local speech transcription over 16 kHz mono `f32` PCM audio.
pub trait AsrEngine {
    /// Transcribes one completed or speculative utterance into plain text.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if inference fails.
    fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String, PortError>;
}

/// Model file inventory resolved from `--asr-model-dir` / `$WINGSUIT_MODEL_DIR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetModelPaths {
    pub encoder: PathBuf,
    pub decoder_joint: PathBuf,
    pub vocab: PathBuf,
    pub silero_vad: Option<PathBuf>,
}

impl ParakeetModelPaths {
    /// Resolves and validates required Parakeet TDT v3 files inside `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] listing any missing required file.
    pub fn from_dir(dir: &Path) -> Result<Self, PortError> {
        let encoder = find_first_existing(dir, &["encoder-model.onnx", "encoder.onnx"])
            .ok_or_else(|| {
                PortError::new(
                    "asr",
                    format!(
                        "missing Parakeet encoder (`encoder-model.onnx`) in {}",
                        dir.display()
                    ),
                )
            })?;
        let decoder_joint =
            find_first_existing(dir, &["decoder_joint-model.onnx", "decoder_joint.onnx"])
                .ok_or_else(|| {
                    PortError::new(
                        "asr",
                        format!(
                            "missing Parakeet decoder/joint (`decoder_joint-model.onnx`) in {}",
                            dir.display()
                        ),
                    )
                })?;
        let vocab = find_first_existing(dir, &["vocab.txt", "tokens.txt"]).ok_or_else(|| {
            PortError::new(
                "asr",
                format!(
                    "missing Parakeet vocabulary (`vocab.txt`) in {}",
                    dir.display()
                ),
            )
        })?;
        let silero_vad = find_first_existing(dir, &["silero_vad.onnx", "silero_vad_v5.onnx"]);
        Ok(Self {
            encoder,
            decoder_joint,
            vocab,
            silero_vad,
        })
    }
}

fn find_first_existing(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names
        .iter()
        .map(|name| dir.join(name))
        .find(|candidate| candidate.is_file())
}

/// Parakeet TDT v3 local ONNX transcriber backed by `ort` (CPU default, CUDA EP under `--features cuda`).
pub struct ParakeetTdtOrt {
    encoder: Session,
    decoder_joint: Session,
    vocab: Vec<String>,
    blank_id: usize,
    durations: Vec<usize>,
    mel_filters: Vec<Vec<f32>>,
    hann_window: Vec<f32>,
}

impl fmt::Debug for ParakeetTdtOrt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParakeetTdtOrt")
            .field("vocab_len", &self.vocab.len())
            .field("blank_id", &self.blank_id)
            .finish_non_exhaustive()
    }
}

impl ParakeetTdtOrt {
    /// Loads Parakeet TDT v3 ONNX models and vocabulary from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError`] if required model files are missing or ONNX loading fails.
    pub fn from_dir(model_dir: &Path) -> Result<Self, PortError> {
        let paths = ParakeetModelPaths::from_dir(model_dir)?;
        let vocab = load_vocab(&paths.vocab)?;
        let blank_id = vocab.len().saturating_sub(1);
        let encoder = build_ort_session(&paths.encoder, 4)?;
        let decoder_joint = build_ort_session(&paths.decoder_joint, 2)?;
        Ok(Self {
            encoder,
            decoder_joint,
            vocab,
            blank_id,
            durations: vec![0, 1, 2, 3, 4],
            mel_filters: build_mel_filterbank(PARAKEET_N_MELS, FFT_SIZE, VOICE_SAMPLE_RATE_HZ),
            hann_window: build_hann_window(WIN_LENGTH),
        })
    }

    fn run_encoder(
        &mut self,
        mel: &[f32],
        frames: usize,
    ) -> Result<(Vec<f32>, usize, usize), PortError> {
        let signal = Tensor::from_array(([1_usize, PARAKEET_N_MELS, frames], mel.to_vec()))
            .map_err(|err| PortError::new("asr", format!("encoder signal tensor: {err}")))?;
        #[expect(clippy::cast_possible_wrap, reason = "frames < 10_000")]
        let length = Tensor::from_array(([1_usize], vec![frames as i64]))
            .map_err(|err| PortError::new("asr", format!("encoder length tensor: {err}")))?;

        let outputs = self
            .encoder
            .run(ort::inputs![
                "audio_signal" => signal,
                "length" => length,
            ])
            .map_err(|err| PortError::new("asr", format!("Parakeet encoder run: {err}")))?;

        let (shape, data) = outputs
            .get("outputs")
            .ok_or_else(|| PortError::new("asr", "Parakeet encoder missing `outputs`"))?
            .try_extract_tensor::<f32>()
            .map_err(|err| PortError::new("asr", format!("extract encoder outputs: {err}")))?;

        let enc_dim = usize::try_from(shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
        let enc_frames = usize::try_from(shape.get(2).copied().unwrap_or(0)).unwrap_or(0);
        if enc_dim == 0 || enc_frames == 0 {
            return Err(PortError::new(
                "asr",
                "Parakeet encoder produced empty output",
            ));
        }
        Ok((data.to_vec(), enc_dim, enc_frames))
    }

    fn decode_greedy(
        &mut self,
        enc_data: &[f32],
        enc_dim: usize,
        enc_frames: usize,
    ) -> Result<Vec<usize>, PortError> {
        let mut state_1 = vec![0.0_f32; 2 * 640];
        let mut state_2 = vec![0.0_f32; 2 * 640];
        let mut last_token = self.blank_id;
        let mut emitted = Vec::new();
        let mut frame_idx = 0_usize;

        while frame_idx < enc_frames {
            let enc_step = slice_encoder_frame(enc_data, enc_dim, enc_frames, frame_idx);
            let step_advance = self.decode_one_frame(
                &enc_step,
                &mut last_token,
                &mut state_1,
                &mut state_2,
                &mut emitted,
            )?;
            frame_idx = frame_idx.saturating_add(step_advance.max(1));
        }
        Ok(emitted)
    }

    fn decode_one_frame(
        &mut self,
        enc_step: &[f32],
        last_token: &mut usize,
        state_1: &mut Vec<f32>,
        state_2: &mut Vec<f32>,
        emitted: &mut Vec<usize>,
    ) -> Result<usize, PortError> {
        for _ in 0..MAX_SYMBOLS_PER_STEP {
            let (token_id, dur_step, next_s1, next_s2) =
                self.run_decoder_joint(enc_step, *last_token, state_1, state_2)?;
            if token_id == self.blank_id {
                return Ok(dur_step.max(1));
            }
            emitted.push(token_id);
            *last_token = token_id;
            *state_1 = next_s1;
            *state_2 = next_s2;
            if dur_step > 0 {
                return Ok(dur_step);
            }
        }
        Ok(1)
    }

    fn run_decoder_joint(
        &mut self,
        enc_step: &[f32],
        last_token: usize,
        state_1: &[f32],
        state_2: &[f32],
    ) -> Result<(usize, usize, Vec<f32>, Vec<f32>), PortError> {
        let enc_t = Tensor::from_array(([1_usize, enc_step.len(), 1], enc_step.to_vec()))
            .map_err(|err| PortError::new("asr", format!("enc_step tensor: {err}")))?;
        let token_i32 = i32::try_from(last_token)
            .map_err(|_| PortError::new("asr", "vocabulary token ID exceeds i32 range"))?;
        let target_t = Tensor::from_array(([1_usize, 1], vec![token_i32]))
            .map_err(|err| PortError::new("asr", format!("targets tensor: {err}")))?;
        let target_len = Tensor::from_array(([1_usize], vec![1_i32]))
            .map_err(|err| PortError::new("asr", format!("target_length tensor: {err}")))?;
        let s1 = Tensor::from_array(([2_usize, 1, 640], state_1.to_vec()))
            .map_err(|err| PortError::new("asr", format!("state_1 tensor: {err}")))?;
        let s2 = Tensor::from_array(([2_usize, 1, 640], state_2.to_vec()))
            .map_err(|err| PortError::new("asr", format!("state_2 tensor: {err}")))?;

        let outputs = self
            .decoder_joint
            .run(ort::inputs![
                "encoder_outputs" => enc_t,
                "targets" => target_t,
                "target_length" => target_len,
                "input_states_1" => s1,
                "input_states_2" => s2,
            ])
            .map_err(|err| PortError::new("asr", format!("Parakeet decoder_joint run: {err}")))?;

        let (_, logits) = outputs
            .get("outputs")
            .ok_or_else(|| PortError::new("asr", "decoder_joint missing `outputs`"))?
            .try_extract_tensor::<f32>()
            .map_err(|err| PortError::new("asr", format!("extract logits: {err}")))?;

        let vocab_size = self.vocab.len();
        let token_logits = logits.get(..vocab_size).unwrap_or(logits);
        let dur_logits = logits.get(vocab_size..).unwrap_or(&[]);
        let token_id = argmax_index(token_logits).unwrap_or(self.blank_id);
        let dur_idx = argmax_index(dur_logits).unwrap_or(0);
        let dur_step = self.durations.get(dur_idx).copied().unwrap_or(1);

        let next_s1 = extract_state(&outputs, "output_states_1", state_1)?;
        let next_s2 = extract_state(&outputs, "output_states_2", state_2)?;
        Ok((token_id, dur_step, next_s1, next_s2))
    }
}

impl AsrEngine for ParakeetTdtOrt {
    fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String, PortError> {
        if samples_16k.len() < WIN_LENGTH {
            return Ok(String::new());
        }
        let (mel, frames) =
            extract_log_mel_features(samples_16k, &self.mel_filters, &self.hann_window);
        if frames == 0 {
            return Ok(String::new());
        }
        let (enc_data, enc_dim, enc_frames) = self.run_encoder(&mel, frames)?;
        let tokens = self.decode_greedy(&enc_data, enc_dim, enc_frames)?;
        Ok(detokenize_sentencepiece(&tokens, &self.vocab))
    }
}

fn extract_state(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    fallback: &[f32],
) -> Result<Vec<f32>, PortError> {
    match outputs.get(name) {
        Some(value) => {
            let (_, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|err| PortError::new("asr", format!("extract {name}: {err}")))?;
            Ok(data.to_vec())
        }
        None => Ok(fallback.to_vec()),
    }
}

fn slice_encoder_frame(
    enc_data: &[f32],
    enc_dim: usize,
    enc_frames: usize,
    frame_idx: usize,
) -> Vec<f32> {
    let mut step = Vec::with_capacity(enc_dim);
    for d in 0..enc_dim {
        let offset = d.saturating_mul(enc_frames).saturating_add(frame_idx);
        step.push(enc_data.get(offset).copied().unwrap_or(0.0));
    }
    step
}

fn argmax_index(values: &[f32]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
}

/// Parses a `NeMo` / `SentencePiece` `vocab.txt` (`<token> <id>` or one token per line).
///
/// # Errors
///
/// Returns [`PortError`] if the file cannot be read or is empty.
pub fn load_vocab(path: &Path) -> Result<Vec<String>, PortError> {
    let raw = fs::read_to_string(path)
        .map_err(|err| PortError::new("asr", format!("read vocab {}: {err}", path.display())))?;
    let tokens: Vec<String> = raw
        .lines()
        .filter(|line| !line.is_empty())
        .map(parse_vocab_line)
        .collect();
    if tokens.is_empty() {
        return Err(PortError::new("asr", "Parakeet vocabulary file is empty"));
    }
    Ok(tokens)
}

fn parse_vocab_line(line: &str) -> String {
    line.rsplit_once(' ')
        .filter(|(_, id)| id.parse::<usize>().is_ok())
        .map_or_else(|| line.to_owned(), |(tok, _)| tok.to_owned())
}

/// Reconstructs clean UTF-8 text from `SentencePiece` token IDs (`▁` -> space).
pub fn detokenize_sentencepiece(token_ids: &[usize], vocab: &[String]) -> String {
    let mut out = String::new();
    for &id in token_ids {
        if let Some(piece) = vocab.get(id) {
            if piece.starts_with('<') && piece.ends_with('>') {
                continue;
            }
            out.push_str(&piece.replace('\u{2581}', " "));
        }
    }
    out.trim().to_owned()
}

/// Computes normalized `[n_mels, frames]` log-mel spectrogram features from 16 kHz mono PCM.
pub fn extract_log_mel_features(
    samples: &[f32],
    mel_filters: &[Vec<f32>],
    hann_window: &[f32],
) -> (Vec<f32>, usize) {
    let n_mels = mel_filters.len();
    if samples.len() < WIN_LENGTH || n_mels == 0 {
        return (Vec::new(), 0);
    }

    let pre = apply_pre_emphasis(samples);
    let frames = (pre.len() - WIN_LENGTH) / HOP_LENGTH + 1;
    let mut features = vec![0.0_f32; n_mels * frames];
    let mut fft_re = vec![0.0_f32; FFT_SIZE];
    let mut fft_im = vec![0.0_f32; FFT_SIZE];

    for frame_idx in 0..frames {
        let start = frame_idx * HOP_LENGTH;
        fill_windowed_frame(&pre, start, hann_window, &mut fft_re, &mut fft_im);
        radix2_fft(&mut fft_re, &mut fft_im);
        accumulate_mel_bins(
            &fft_re,
            &fft_im,
            mel_filters,
            frame_idx,
            frames,
            &mut features,
        );
    }
    normalize_mel_channels(&mut features, n_mels, frames);
    (features, frames)
}

fn apply_pre_emphasis(samples: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(samples.len());
    let mut prev = 0.0_f32;
    for &sample in samples {
        out.push(sample - PRE_EMPHASIS * prev);
        prev = sample;
    }
    out
}

fn fill_windowed_frame(
    pre: &[f32],
    start: usize,
    window: &[f32],
    fft_re: &mut [f32],
    fft_im: &mut [f32],
) {
    fft_re.fill(0.0);
    fft_im.fill(0.0);
    for (i, (&w, dst)) in window.iter().zip(fft_re.iter_mut()).enumerate() {
        let sample = pre.get(start + i).copied().unwrap_or(0.0);
        *dst = sample * w;
    }
}

fn accumulate_mel_bins(
    fft_re: &[f32],
    fft_im: &[f32],
    mel_filters: &[Vec<f32>],
    frame_idx: usize,
    total_frames: usize,
    features: &mut [f32],
) {
    let n_bins = FFT_SIZE / 2 + 1;
    for (mel_idx, filter) in mel_filters.iter().enumerate() {
        let mut energy = 0.0_f32;
        for (bin, &weight) in filter.iter().take(n_bins).enumerate() {
            if weight == 0.0 {
                continue;
            }
            let re = fft_re.get(bin).copied().unwrap_or(0.0);
            let im = fft_im.get(bin).copied().unwrap_or(0.0);
            energy += weight * (re * re + im * im);
        }
        if let Some(slot) = features.get_mut(mel_idx * total_frames + frame_idx) {
            *slot = (energy + LOG_FLOOR).ln();
        }
    }
}

fn normalize_mel_channels(features: &mut [f32], n_mels: usize, frames: usize) {
    if frames <= 1 {
        return;
    }
    #[expect(clippy::cast_precision_loss, reason = "frames < 10_000")]
    let denom = frames as f32;
    for m in 0..n_mels {
        let Some(row) = features.get_mut(m * frames..(m + 1) * frames) else {
            continue;
        };
        let mean: f32 = row.iter().sum::<f32>() / denom;
        let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / denom;
        let inv_std = 1.0 / (var.sqrt() + 1e-5);
        for v in row {
            *v = (*v - mean) * inv_std;
        }
    }
}

/// Builds a periodic Hann window of length `len`.
pub fn build_hann_window(len: usize) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "len <= 4096")]
    let denom = len.max(1) as f32;
    (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 4096")]
            let phase = 2.0 * PI * (i as f32) / denom;
            0.5 - 0.5 * phase.cos()
        })
        .collect()
}

/// Builds a triangular Slaney-style mel filterbank (`[n_mels][fft_size/2 + 1]`).
pub fn build_mel_filterbank(n_mels: usize, fft_size: usize, sample_rate_hz: u32) -> Vec<Vec<f32>> {
    let n_bins = fft_size / 2 + 1;
    #[expect(clippy::cast_precision_loss, reason = "sample rate 16000 fits in f32")]
    let sr = sample_rate_hz as f32;
    let mel_max = hz_to_mel(sr * 0.5);
    #[expect(clippy::cast_precision_loss, reason = "n_mels <= 256")]
    let points: Vec<f32> = (0..=(n_mels + 1))
        .map(|i| mel_to_hz(mel_max * (i as f32) / ((n_mels + 1) as f32)))
        .collect();

    #[expect(clippy::cast_precision_loss, reason = "fft_size <= 4096")]
    let bin_hz = sr / fft_size as f32;
    (0..n_mels)
        .map(|m| build_single_mel_row(&points, m, n_bins, bin_hz))
        .collect()
}

fn build_single_mel_row(points: &[f32], m: usize, n_bins: usize, bin_hz: f32) -> Vec<f32> {
    let left = points.get(m).copied().unwrap_or(0.0);
    let center = points.get(m + 1).copied().unwrap_or(left + 1.0);
    let right = points.get(m + 2).copied().unwrap_or(center + 1.0);
    (0..n_bins)
        .map(|bin| {
            #[expect(clippy::cast_precision_loss, reason = "bin <= 2048")]
            let freq = bin as f32 * bin_hz;
            triangular_weight(freq, left, center, right)
        })
        .collect()
}

fn triangular_weight(freq: f32, left: f32, center: f32, right: f32) -> f32 {
    if freq <= left || freq >= right {
        return 0.0;
    }
    if freq <= center {
        (freq - left) / (center - left).max(1e-6)
    } else {
        (right - freq) / (right - center).max(1e-6)
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// In-place iterative Cooley-Tukey radix-2 FFT (power-of-two lengths).
fn radix2_fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    if n <= 1 || !n.is_power_of_two() || im.len() != n {
        return;
    }
    bit_reverse_permute(re, im);

    let mut len = 2_usize;
    while len <= n {
        #[expect(clippy::cast_precision_loss, reason = "len <= 4096")]
        let angle = -2.0 * PI / (len as f32);
        let (w_len_re, w_len_im) = (angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            fft_butterfly_block(re, im, start, len / 2, w_len_re, w_len_im);
        }
        len <<= 1;
    }
}

fn bit_reverse_permute(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
}

fn fft_butterfly_block(
    re: &mut [f32],
    im: &mut [f32],
    start: usize,
    half: usize,
    w_len_re: f32,
    w_len_im: f32,
) {
    let (mut w_re, mut w_im) = (1.0_f32, 0.0_f32);
    for k in 0..half {
        let i0 = start + k;
        let i1 = i0 + half;
        let (u_re, u_im) = (
            re.get(i0).copied().unwrap_or(0.0),
            im.get(i0).copied().unwrap_or(0.0),
        );
        let (v_re_raw, v_im_raw) = (
            re.get(i1).copied().unwrap_or(0.0),
            im.get(i1).copied().unwrap_or(0.0),
        );
        let v_re = v_re_raw * w_re - v_im_raw * w_im;
        let v_im = v_re_raw * w_im + v_im_raw * w_re;
        if let (Some(r0), Some(i0_mut)) = (re.get_mut(i0), im.get_mut(i0)) {
            *r0 = u_re + v_re;
            *i0_mut = u_im + v_im;
        }
        if let (Some(r1), Some(i1_mut)) = (re.get_mut(i1), im.get_mut(i1)) {
            *r1 = u_re - v_re;
            *i1_mut = u_im - v_im;
        }
        let next_w_re = w_re * w_len_re - w_im * w_len_im;
        w_im = w_re * w_len_im + w_im * w_len_re;
        w_re = next_w_re;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detokenize_replaces_sentencepiece_spaces_and_skips_special_tokens() {
        let vocab = vec![
            "<unk>".into(),
            "\u{2581}open".into(),
            "\u{2581}term".into(),
            "inal".into(),
            "<blk>".into(),
        ];
        assert_eq!(
            detokenize_sentencepiece(&[0, 1, 2, 3, 4], &vocab),
            "open terminal"
        );
    }

    #[test]
    fn log_mel_frontend_produces_expected_shape_and_finite_values() {
        let filters = build_mel_filterbank(PARAKEET_N_MELS, FFT_SIZE, VOICE_SAMPLE_RATE_HZ);
        let window = build_hann_window(WIN_LENGTH);
        // 1600 samples (100 ms @ 16 kHz) -> (1600 - 400) / 160 + 1 = 8 frames
        let samples: Vec<f32> = (0..1600)
            .map(|i| {
                #[expect(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                (2.0 * PI * 440.0 * t).sin() * 0.25
            })
            .collect();
        let (mel, frames) = extract_log_mel_features(&samples, &filters, &window);
        assert_eq!(frames, 8);
        assert_eq!(mel.len(), PARAKEET_N_MELS * frames);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn missing_model_dir_reports_actionable_error() {
        let err = ParakeetModelPaths::from_dir(Path::new("/nonexistent/wingsuit/parakeet"))
            .expect_err("missing dir must error");
        assert!(err.to_string().contains("encoder-model.onnx"));
    }
}
