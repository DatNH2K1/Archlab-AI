import { z } from 'zod';
import { aliasFrequency, midiToHz, sampleTone, snrDb, spectrogram } from '@/core/audio';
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
