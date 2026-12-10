import type { Deck } from '@/content/srs';

/** Everything the app keeps in IndexedDB, as written to a backup file (FR-S-02). */
export type BackupData = {
  progress: Record<string, { stars: number; coded?: boolean }>;
  configs: Record<string, unknown>;
  runs: { id: string; time: number; labId: string; [k: string]: unknown }[];
  review: { deck: Deck; quiz: Record<string, boolean> };
};
export type BackupFile = BackupData & { app: 'archlab-ai'; version: 1; exportedAt: string };

export const toBackupFile = (data: BackupData, now = new Date()): BackupFile => ({ app: 'archlab-ai', version: 1, exportedAt: now.toISOString(), ...data });

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

/** Parses a backup file's text; throws on anything that is not an ArchLab AI backup. */
export function parseBackup(text: string): BackupData {
  const raw: unknown = JSON.parse(text);
  if (!isObject(raw) || raw.app !== 'archlab-ai' || raw.version !== 1) throw new Error('not an ArchLab AI backup');
  const progress: BackupData['progress'] = {};
  if (isObject(raw.progress)) {
    for (const [id, v] of Object.entries(raw.progress)) {
      if (isObject(v) && typeof v.stars === 'number') progress[id] = { stars: Math.max(0, Math.min(3, Math.floor(v.stars))), ...(v.coded === true ? { coded: true } : {}) };
    }
  }
  const runs = Array.isArray(raw.runs) ? raw.runs.filter((r): r is BackupData['runs'][number] => isObject(r) && typeof r.id === 'string' && typeof r.time === 'number' && typeof r.labId === 'string') : [];
  const review = isObject(raw.review) ? raw.review : {};
  const deck: Deck = {};
  if (isObject(review.deck)) {
    for (const [k, v] of Object.entries(review.deck)) if (isObject(v) && typeof v.box === 'number' && typeof v.due === 'number') deck[k] = { box: v.box, due: v.due };
  }
  const quiz: Record<string, boolean> = {};
  if (isObject(review.quiz)) for (const [k, v] of Object.entries(review.quiz)) if (typeof v === 'boolean') quiz[k] = v;
  return { progress, configs: isObject(raw.configs) ? raw.configs : {}, runs, review: { deck, quiz } };
}

/**
 * Merges an imported backup into the current data without losing anything: best stars and Code-mode badges are
 * kept from either side, runs are united by id, and for configs, flashcards and quiz answers the backup wins.
 */
export function mergeBackup(current: BackupData, incoming: BackupData, maxRuns: number): BackupData {
  const progress = { ...current.progress };
  for (const [id, p] of Object.entries(incoming.progress)) {
    const c = progress[id];
    progress[id] = { stars: Math.max(c?.stars ?? 0, p.stars), ...(c?.coded || p.coded ? { coded: true } : {}) };
  }
  const byId = new Map(current.runs.map((r) => [r.id, r]));
  for (const r of incoming.runs) byId.set(r.id, r);
  const runs = [...byId.values()].sort((a, b) => a.time - b.time).slice(-maxRuns);
  return {
    progress,
    configs: { ...current.configs, ...incoming.configs },
    runs,
    review: { deck: { ...current.review.deck, ...incoming.review.deck }, quiz: { ...current.review.quiz, ...incoming.review.quiz } },
  };
}
