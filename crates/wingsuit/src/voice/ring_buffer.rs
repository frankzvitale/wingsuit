//! Bounded RAM-only ring buffer for 16 kHz mono f32 microphone audio.
//!
//! Raw audio samples stay strictly in bounded RAM and are never written to disk or logs.

use std::collections::VecDeque;
use std::fmt;

/// Canonical audio sample rate expected by Silero VAD and Parakeet TDT (16 kHz).
pub const VOICE_SAMPLE_RATE_HZ: u32 = 16_000;

/// Default maximum audio retained in RAM (30 seconds at 16 kHz = 480,000 samples ≈ 1.9 MB).
pub const DEFAULT_RING_BUFFER_SAMPLES: usize = VOICE_SAMPLE_RATE_HZ as usize * 30;

/// Fixed-capacity RAM-only ring buffer for mono `f32` PCM samples.
///
/// [`fmt::Debug`] intentionally omits raw audio sample values so microphone audio
/// can never leak into diagnostic logs.
pub struct AudioRingBuffer {
    samples: VecDeque<f32>,
    capacity: usize,
    dropped_samples: u64,
}

impl fmt::Debug for AudioRingBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioRingBuffer")
            .field("len", &self.samples.len())
            .field("capacity", &self.capacity)
            .field("dropped_samples", &self.dropped_samples)
            .finish()
    }
}

impl Default for AudioRingBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_RING_BUFFER_SAMPLES)
    }
}

impl AudioRingBuffer {
    /// Creates a bounded ring buffer holding at most `capacity` samples (clamped to >= 1).
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            samples: VecDeque::with_capacity(capacity),
            capacity,
            dropped_samples: 0,
        }
    }

    /// Maximum sample count held in RAM.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of buffered samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` when no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Cumulative number of oldest samples evicted due to hitting [`Self::capacity`].
    pub const fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }

    /// Appends PCM samples, evicting oldest samples when the buffer reaches capacity.
    pub fn push_samples(&mut self, incoming: &[f32]) {
        if incoming.len() >= self.capacity {
            let overflow = self.samples.len() + (incoming.len() - self.capacity);
            self.dropped_samples = self.dropped_samples.saturating_add(overflow as u64);
            self.samples.clear();
            let keep_from = incoming.len() - self.capacity;
            if let Some(tail) = incoming.get(keep_from..) {
                self.samples.extend(tail.iter().copied());
            }
            return;
        }

        let needed = self
            .samples
            .len()
            .saturating_add(incoming.len())
            .saturating_sub(self.capacity);
        if needed > 0 {
            let _ = self.samples.drain(..needed);
            self.dropped_samples = self.dropped_samples.saturating_add(needed as u64);
        }
        self.samples.extend(incoming.iter().copied());
    }

    /// Pops exactly `frame_len` oldest samples into `out`, returning `false` if fewer are available.
    pub fn pop_frame(&mut self, frame_len: usize, out: &mut Vec<f32>) -> bool {
        if frame_len == 0 || self.samples.len() < frame_len {
            return false;
        }
        out.clear();
        out.extend(self.samples.drain(..frame_len));
        true
    }

    /// Drains all currently buffered samples into `out`.
    pub fn drain_into(&mut self, out: &mut Vec<f32>) {
        out.extend(self.samples.drain(..));
    }

    /// Overwrites buffered samples with zeros and clears the queue.
    pub fn clear_and_zeroize(&mut self) {
        for sample in &mut self.samples {
            *sample = 0.0;
        }
        self.samples.clear();
    }
}

impl Drop for AudioRingBuffer {
    fn drop(&mut self) {
        self.clear_and_zeroize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_oldest_samples_without_exceeding_capacity() {
        let mut ring = AudioRingBuffer::new(4);
        ring.push_samples(&[1.0, 2.0, 3.0]);
        ring.push_samples(&[4.0, 5.0, 6.0]);
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.dropped_samples(), 2);

        let mut out = Vec::new();
        ring.drain_into(&mut out);
        assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
        assert!(ring.is_empty());
    }

    #[test]
    fn oversized_push_keeps_only_newest_capacity_samples() {
        let mut ring = AudioRingBuffer::new(3);
        ring.push_samples(&[0.5, 0.6]);
        ring.push_samples(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.dropped_samples(), 4);

        let mut frame = Vec::new();
        assert!(ring.pop_frame(3, &mut frame));
        assert_eq!(frame, vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn debug_redacts_audio_samples() {
        let mut ring = AudioRingBuffer::new(8);
        ring.push_samples(&[0.123_456, -0.987_654]);
        let dbg = format!("{ring:?}");
        assert!(dbg.contains("len: 2"));
        assert!(!dbg.contains("0.123456"));
        assert!(!dbg.contains("-0.987654"));
    }
}
