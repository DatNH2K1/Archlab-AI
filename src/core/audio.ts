/** Signal helpers for the audio labs: sampling, quantization, FFT and spectrograms. */

/** Frequency heard after sampling a tone at `fs`: anything above fs/2 folds back (aliasing). */
export function aliasFrequency(f: number, fs: number) {
  const r = f % fs;
  return Math.min(r, fs - r);
}

/** Rounds x in [-1, 1] to one of 2^bits evenly spaced levels. */
export function quantize(x: number, bits: number) {
  const steps = 2 ** bits - 1;
  const clamped = Math.max(-1, Math.min(1, x));
  return (Math.round(((clamped + 1) / 2) * steps) / steps) * 2 - 1;
}

/** Samples a unit sine of frequency f at rate fs for `n` samples, quantized to `bits`. */
export function sampleTone(f: number, fs: number, bits: number, n: number, phase = 0.3) {
  const exact = Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * f * (i / fs) + phase));
  return { exact, quantized: exact.map((x) => quantize(x, bits)) };
}

/** Signal-to-quantization-noise ratio in dB. */
export function snrDb(exact: number[], quantized: number[]) {
  let ps = 0, pn = 0;
  exact.forEach((x, i) => { ps += x * x; pn += (x - quantized[i]!) ** 2; });
  return pn === 0 ? 120 : Math.min(120, 10 * Math.log10(ps / pn));
}

/** In-place iterative radix-2 FFT; `re.length` must be a power of two. */
export function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j]!, re[i]!]; [im[i], im[j]] = [im[j]!, im[i]!]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const a = i + k, b = a + len / 2;
        const xr = re[b]! * wr - im[b]! * wi, xi = re[b]! * wi + im[b]! * wr;
        re[b] = re[a]! - xr; im[b] = im[a]! - xi;
        re[a] = re[a]! + xr; im[a] = im[a]! + xi;
      }
    }
  }
}

/** Magnitude spectrum (first n/2 bins) of one frame, optionally Hann-windowed. */
export function magnitudeSpectrum(frame: ArrayLike<number>, window: 'rect' | 'hann') {
  const n = frame.length;
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < n; i++) re[i] = frame[i]! * (window === 'hann' ? 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)) : 1);
  fft(re, im);
  return Array.from({ length: n / 2 }, (_, k) => Math.hypot(re[k]!, im[k]!));
}

/** Short-time Fourier transform: one magnitude spectrum per hop. */
export function spectrogram(signal: ArrayLike<number>, size: number, hop: number, window: 'rect' | 'hann') {
  const frames: number[][] = [];
  for (let start = 0; start + size <= signal.length; start += hop) {
    frames.push(magnitudeSpectrum(Array.prototype.slice.call(signal, start, start + size) as number[], window));
  }
  return frames;
}

/** Equal-tempered frequency of a MIDI note (A4 = 69 = 440 Hz). */
export const midiToHz = (m: number) => 440 * 2 ** ((m - 69) / 12);

/** Linear-interpolation resampling from rate `from` to rate `to`, padded or cut to `seconds` when given. */
export function resample(data: ArrayLike<number>, from: number, to: number, seconds?: number) {
  const n = seconds ? Math.round(seconds * to) : Math.floor((data.length * to) / from);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i * from) / to, j = Math.floor(p), f = p - j;
    out[i] = j + 1 < data.length ? data[j]! * (1 - f) + data[j + 1]! * f : j < data.length ? data[j]! : 0;
  }
  return out;
}
