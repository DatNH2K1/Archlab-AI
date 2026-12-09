import type { LabDefinition } from '../schema';

const base = { windowSize: 128 as const, window: 'rect' as const, predictions: [-1, -1, -1] };

/** Lab 7.2 FFT and spectrogram: read the three notes of a melody; the window size sets the frequency resolution. */
export const spectrogramLab: LabDefinition = {
  id: 'ch07.spectrogram',
  slug: 'fft-spectrogram',
  chapter: 'ch07',
  modality: 'audio',
  playground: 'spectro',
  seed: 0,
  initialConfig: base,
  stars: [
    [{ metric: 'notes_correct', op: '>=', value: 1 }],
    [{ metric: 'notes_correct', op: '>=', value: 2 }],
    [{ metric: 'notes_correct', op: '>=', value: 3 }],
  ],
  // E4, A4, F4 (MIDI numbers).
  solution: { windowSize: 1024, window: 'hann', predictions: [64, 69, 65] },
  naive: [base, { ...base, predictions: [60, 60, 60] }],
};
