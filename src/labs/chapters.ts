/** Chapter ids (used internally and in i18n keys) mapped to their URL slugs. */
export const chapterSlugs = {
  ch00: 'foundations',
  ch01: 'regression',
  ch02: 'classification',
  ch03: 'neural-networks',
  ch04: 'unsupervised',
  ch05: 'time-series',
  ch06: 'computer-vision',
  ch07: 'audio',
  ch08: 'video',
  ch09: 'nlp',
  ch10: 'llm',
  ch11: 'generative',
  ch12: 'reinforcement-learning',
  ch13: 'mlops',
} as const;

export type ChapterId = keyof typeof chapterSlugs;
