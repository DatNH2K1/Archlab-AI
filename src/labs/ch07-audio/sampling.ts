import type { LabDefinition } from '../schema';

/** Lab 7.1 Sound waves and sampling: Nyquist rate, aliasing and bit depth for a 1200 Hz tone. */
export const samplingAudioLab: LabDefinition = {
  id: 'ch07.sampling',
  slug: 'sound-and-sampling',
  chapter: 'ch07',
  modality: 'audio',
  playground: 'wave',
  seed: 0,
  initialConfig: { freq: 1200, sampleRate: 1600, bits: 4 },
  locked: ['freq'],
  stars: [
    [{ metric: 'alias_error', op: '<=', value: 0.01 }],
    [{ metric: 'sample_rate', op: '<=', value: 3000 }],
    [{ metric: 'snr_db', op: '>=', value: 40 }, { metric: 'bits', op: '<=', value: 8 }],
  ],
  // Just above the Nyquist rate (2 × 1200 Hz); 8 bits give about 50 dB.
  solution: { freq: 1200, sampleRate: 2600, bits: 8 },
  naive: [{ freq: 1200, sampleRate: 1600, bits: 16 }, { freq: 1200, sampleRate: 2000, bits: 8 }],
};
