import type { LabDefinition } from '../schema';

const start = { model: 'tiny', sentence: 0, normalize: false } as const;

/**
 * Lab 7.4 Speech-to-text: Whisper (encoder-decoder) in the browser with word timestamps; the learner reads a sentence
 * and the word error rate is scored. Microphone data, so the balance tests check only the schema.
 */
export const speechToTextLab: LabDefinition = {
  id: 'ch07.speech-to-text',
  slug: 'speech-to-text',
  chapter: 'ch07',
  modality: 'audio',
  playground: 'whisper',
  seed: 0,
  initialConfig: start,
  stars: [
    [{ metric: 'wer', op: '<=', value: 0.5 }],
    [{ metric: 'wer', op: '<=', value: 0.25 }],
    [{ metric: 'wer', op: '<=', value: 0.1 }],
  ],
  solution: { ...start, normalize: true },
  naive: [start],
};
