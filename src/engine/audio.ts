import { z } from 'zod';
import { aliasFrequency, midiToHz, resample, sampleTone, snrDb, spectrogram } from '@/core/audio';
import { createRng } from '@/core/random';

// ---------------------------------------------------------------- 7.1 sampling and quantization

export const waveConfigSchema = z.object({
  /** Tone frequency in Hz. */
  freq: z.number().min(100).max(4000),
  sampleRate: z.number().int().min(400).max(16000),
  bits: z.number().int().min(2).max(16),
});
export type WaveConfig = z.infer<typeof waveConfigSchema>;
export type WaveMetrics = { alias_error: number; sample_rate: number; snr_db: number; bits: number };

export function runWave(cfg: WaveConfig) {
  const heard = aliasFrequency(cfg.freq, cfg.sampleRate);
  const { exact, quantized } = sampleTone(cfg.freq, cfg.sampleRate, cfg.bits, 2048);
  const metrics: WaveMetrics = {
    alias_error: Math.abs(heard - cfg.freq) / cfg.freq,
    sample_rate: cfg.sampleRate,
    snr_db: snrDb(exact, quantized),
    bits: cfg.bits,
  };
  return { heard, exact, quantized, metrics };
}

// ---------------------------------------------------------------- 7.2 FFT and spectrogram

export const SPECTRO_RATE = 8000;
/** Note choices C4..B4 as MIDI numbers. */
export const noteChoices = Array.from({ length: 12 }, (_, i) => 60 + i);
export const noteNames = ['C4', 'C♯4', 'D4', 'D♯4', 'E4', 'F4', 'F♯4', 'G4', 'G♯4', 'A4', 'A♯4', 'B4'];
/** The hidden melody: E4, A4, F4. E and F are only 20 Hz apart, so a short window cannot tell them apart. */
const melody = [64, 69, 65];
const NOTE_SECONDS = 0.6;

/** The melody with three harmonics per note and a little noise. */
export function melodySignal() {
  const rng = createRng(72);
  const per = Math.round(NOTE_SECONDS * SPECTRO_RATE);
  const out = new Float64Array(per * melody.length);
  melody.forEach((m, k) => {
    const f = midiToHz(m);
    for (let i = 0; i < per; i++) {
      const t = i / SPECTRO_RATE;
      const env = Math.min(1, i / 200, (per - i) / 400);
      out[k * per + i] = env * (0.6 * Math.sin(2 * Math.PI * f * t) + 0.25 * Math.sin(4 * Math.PI * f * t) + 0.12 * Math.sin(6 * Math.PI * f * t)) + 0.05 * rng.normal();
    }
  });
  return out;
}

export const spectroConfigSchema = z.object({
  windowSize: z.union([z.literal(64), z.literal(128), z.literal(256), z.literal(512), z.literal(1024), z.literal(2048)]),
  window: z.enum(['rect', 'hann']),
  /** Predicted MIDI note for each of the three notes (-1 = not answered). */
  predictions: z.array(z.number().int().min(-1).max(127)).length(3),
});
export type SpectroConfig = z.infer<typeof spectroConfigSchema>;
export type SpectroMetrics = { notes_correct: number; freq_resolution: number };

let signalCache: Float64Array | null = null;

export function runSpectro(cfg: SpectroConfig) {
  signalCache ??= melodySignal();
  const hop = cfg.windowSize / 2;
  const frames = spectrogram(signalCache, cfg.windowSize, hop, cfg.window);
  const metrics: SpectroMetrics = {
    notes_correct: cfg.predictions.filter((p, i) => p === melody[i]).length,
    freq_resolution: SPECTRO_RATE / cfg.windowSize,
  };
  return { frames, hop, signal: signalCache, metrics, answers: melody, noteSeconds: NOTE_SECONDS };
}

// ---------------------------------------------------------------- 7.3 keyword spotting

export const KEYWORD_RATE = 8000;

export const keywordConfigSchema = z.object({
  features: z.enum(['waveform', 'spectrogram']),
  epochs: z.number().int().min(5).max(200),
  learningRate: z.number().positive().max(0.1),
});
export type KeywordConfig = z.infer<typeof keywordConfigSchema>;
export type KeywordMetrics = { test_accuracy: number; examples_per_class: number };

/** Linear-interpolation resampling of a mono clip to KEYWORD_RATE, padded or cut to exactly 1 second. */
export const resampleClip = (data: Float32Array, rate: number) => resample(data, rate, KEYWORD_RATE, 1);

const TIME_BINS = 16, FREQ_BANDS = 16;

/**
 * Features of a 1-second clip. Waveform: the loudness envelope in 256 slices. Spectrogram: log energy in 16
 * frequency bands × 16 time slices, scaled per clip so loud and quiet speakers look alike.
 */
export function keywordFeatures(clip: Float32Array, kind: KeywordConfig['features']) {
  if (kind === 'waveform') {
    const n = 256;
    const env = Array.from({ length: n }, (_, i) => {
      const a = Math.floor((i * clip.length) / n), b = Math.floor(((i + 1) * clip.length) / n);
      let s = 0;
      for (let j = a; j < b; j++) s += Math.abs(clip[j]!);
      return s / Math.max(1, b - a);
    });
    const m = Math.max(...env) || 1;
    return Float32Array.from(env, (v) => v / m);
  }
  const frames = spectrogram(clip, 256, 128, 'hann');
  const out = new Float32Array(TIME_BINS * FREQ_BANDS);
  frames.forEach((f, ti) => {
    const t = Math.min(TIME_BINS - 1, Math.floor((ti / frames.length) * TIME_BINS));
    f.forEach((v, b) => {
      // Bands are wider at high frequencies, like the mel scale.
      const band = Math.min(FREQ_BANDS - 1, Math.floor(Math.sqrt(b / f.length) * FREQ_BANDS));
      out[t * FREQ_BANDS + band]! += v * v;
    });
  });
  const logs = Array.from(out, (v) => Math.log10(v + 1e-6));
  const max = Math.max(...logs), min = max - 6;
  return Float32Array.from(logs, (v) => Math.max(0, (v - min) / (max - min)));
}
