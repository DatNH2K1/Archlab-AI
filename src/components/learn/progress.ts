'use client';

import { useSyncExternalStore } from 'react';
import { type BackupData, mergeBackup } from './backup';
import { type CardState, type Deck, review as reviewCard } from '@/content/srs';

/** Best stars per lab id; `coded` once the learner passed every test of the lab's Code mode. */
export type Progress = Record<string, { stars: number; coded?: boolean }>;

const DB_NAME = 'archlab-ai';
const DB_VERSION = 1;
const STORE = 'progress';
/** Progress is one record in the store. */
const PROGRESS_KEY = 'progress';
/**
 * The last playground config of each lab sits in the same store under this prefix, so adding it needed no schema
 * upgrade (an upgrade waits for every open tab to let go of the old version).
 */
const CONFIG_PREFIX = 'config:';
/** How long to wait for IndexedDB before the labs open without saved data (e.g. while another tab blocks it). */
const OPEN_TIMEOUT_MS = 3000;
/** localStorage key used before IndexedDB; its data is moved over once. */
const LEGACY_KEY = 'archlab-ai.progress';

const EMPTY: Progress = {};

/** One finished playground run of a lab, kept for the Experiments page (FR-T-03). */
export type Run = {
  id: string;
  labId: string;
  time: number;
  config: Record<string, unknown>;
  metrics: Record<string, number>;
  stars: number;
  /** Per-epoch or per-step curve, if the playground has one (loss or accuracy). */
  curve?: { metric: string; values: number[] };
};
/** All runs are one record; the oldest are dropped past this many. */
const RUNS_KEY = 'runs';
export const MAX_RUNS = 300;
const NO_RUNS: Run[] = [];
let runs: Run[] = NO_RUNS;

/** Review section state: flashcard boxes and whether the last answer to each quiz question was right. */
export type ReviewState = { deck: Deck; quiz: Record<string, boolean> };
const REVIEW_KEY = 'review';
const NO_REVIEW: ReviewState = { deck: {}, quiz: {} };
let reviewState: ReviewState = NO_REVIEW;

/** Change sent to other tabs so they stay in sync. */
type Message = { type: 'progress'; progress: Progress } | { type: 'config'; labId: string; config: unknown } | { type: 'runs'; runs: Run[] }
  | { type: 'review'; review: ReviewState };

let progress: Progress = EMPTY;
let configs: Record<string, unknown> = {};
let ready = false;
let loading: Promise<void> | undefined;
let database: Promise<IDBDatabase> | undefined;
let channel: BroadcastChannel | undefined;
const listeners = new Set<() => void>();

const emit = () => {
  for (const listener of listeners) listener();
};

const openDatabase = () => {
  database ??= new Promise((resolve, reject) => {
    const request = window.indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => {
      // Let a newer version of the app upgrade the database instead of blocking it.
      request.result.onversionchange = () => request.result.close();
      resolve(request.result);
    };
    request.onerror = () => reject(request.error);
  });
  return database;
};

const settle = <T>(request: IDBRequest<T>) =>
  new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });

const readStored = async () => {
  const db = await openDatabase();
  const store = db.transaction(STORE).objectStore(STORE);
  const [keys, values] = await Promise.all([settle(store.getAllKeys()), settle(store.getAll())]);
  let stored: Progress | undefined;
  keys.forEach((key, i) => {
    const name = String(key);
    if (name === PROGRESS_KEY) stored = values[i] as Progress;
    else if (name === RUNS_KEY) runs = values[i] as Run[];
    else if (name === REVIEW_KEY) reviewState = { ...NO_REVIEW, ...(values[i] as ReviewState) };
    else if (name.startsWith(CONFIG_PREFIX)) configs[name.slice(CONFIG_PREFIX.length)] = values[i];
  });
  return stored;
};

const put = async (key: string, value: unknown) => {
  const db = await openDatabase();
  const transaction = db.transaction(STORE, 'readwrite');
  transaction.objectStore(STORE).put(value, key);
  await new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error);
  });
};

/** Merges localStorage progress from older versions into IndexedDB, keeping the best stars, then removes it. */
const migrate = async (stored: Progress | undefined) => {
  let legacy: Progress | undefined;
  try {
    const raw = window.localStorage.getItem(LEGACY_KEY);
    legacy = raw === null ? undefined : (JSON.parse(raw) as Progress);
  } catch {
    return stored;
  }
  if (!legacy) return stored;

  const merged: Progress = { ...stored };
  for (const [id, { stars }] of Object.entries(legacy)) {
    if (stars > (merged[id]?.stars ?? 0)) merged[id] = { stars };
  }
  await put(PROGRESS_KEY, merged);
  window.localStorage.removeItem(LEGACY_KEY);
  return merged;
};

const hydrate = async () => {
  if (typeof BroadcastChannel !== 'undefined') {
    channel = new BroadcastChannel(DB_NAME);
    channel.onmessage = (event: MessageEvent<Message>) => {
      if (event.data.type === 'progress') {
        progress = event.data.progress;
        emit();
      } else if (event.data.type === 'runs') {
        runs = event.data.runs;
        emit();
      } else if (event.data.type === 'review') {
        reviewState = event.data.review;
        emit();
      } else {
        configs = { ...configs, [event.data.labId]: event.data.config };
      }
    };
  }
  try {
    const timeout = new Promise<never>((_, reject) => setTimeout(() => reject(new Error('IndexedDB timed out')), OPEN_TIMEOUT_MS));
    progress = (await Promise.race([readStored().then(migrate), timeout])) ?? EMPTY;
  } catch {
    // IndexedDB is blocked or stuck (some private modes, another tab holding an old version); progress then lives
    // in memory for this tab, and writes are still tried in case the database frees up.
  }
  ready = true;
  emit();
};

const load = () => (loading ??= hydrate());

const subscribe = (callback: () => void) => {
  listeners.add(callback);
  void load();
  return () => {
    listeners.delete(callback);
  };
};

/** Saved progress, empty until IndexedDB has been read; re-renders on change (also from other tabs). */
export const useProgress = () => useSyncExternalStore(subscribe, () => progress, () => EMPTY);

/** True once the saved progress has been read. */
export const useProgressReady = () => useSyncExternalStore(subscribe, () => ready, () => false);

/** Raises the best stars of a lab; a lower or equal score is ignored. */
export const recordStars = (labId: string, stars: number) => {
  void load().then(() => {
    if (stars <= (progress[labId]?.stars ?? 0)) return;
    progress = { ...progress, [labId]: { ...progress[labId], stars } };
    emit();
    put(PROGRESS_KEY, progress).catch(() => {
      // Storage can be full or blocked; the score then lives for this tab only.
    });
    channel?.postMessage({ type: 'progress', progress } satisfies Message);
  });
};

/** Marks a lab's Code mode as solved ("implemented it yourself" badge). */
export const recordCoded = (labId: string) => {
  void load().then(() => {
    if (progress[labId]?.coded) return;
    progress = { ...progress, [labId]: { stars: progress[labId]?.stars ?? 0, coded: true } };
    emit();
    put(PROGRESS_KEY, progress).catch(() => {
      // Storage can be full or blocked; the badge then lives for this tab only.
    });
    channel?.postMessage({ type: 'progress', progress } satisfies Message);
  });
};

/** The playground config last used in a lab; read it once `useProgressReady` is true. */
export const loadConfig = <T>(labId: string) => configs[labId] as T | undefined;

/**
 * Starting config for a playground: the one saved last time, keeping only keys of `base` whose type still matches
 * (configs can change between versions), with `locked` keys always taken from `base`.
 */
export const restoreConfig = <T extends object>(id: string, base: T, locked: readonly string[] = []): T => {
  const saved = loadConfig<Record<string, unknown>>(id);
  if (!saved || typeof saved !== 'object') return base;
  const from = base as Record<string, unknown>;
  const merged = { ...from };
  for (const key of Object.keys(from)) {
    if (!locked.includes(key) && key in saved && typeof saved[key] === typeof from[key] && Array.isArray(saved[key]) === Array.isArray(from[key])) merged[key] = saved[key];
  }
  return merged as T;
};

const pending = new Map<string, ReturnType<typeof setTimeout>>();

/** Keeps the playground config of a lab; writes are debounced so dragging a slider stays cheap. */
export const saveConfig = (labId: string, config: unknown) => {
  void load().then(() => {
    configs = { ...configs, [labId]: config };
    clearTimeout(pending.get(labId));
    pending.set(
      labId,
      setTimeout(() => {
        pending.delete(labId);
        put(CONFIG_PREFIX + labId, config).catch(() => {
          // Storage can be full or blocked; the config then lives for this tab only.
        });
        channel?.postMessage({ type: 'config', labId, config } satisfies Message);
      }, 300),
    );
  });
};

/** Saved runs, oldest first; re-renders on change (also from other tabs). */
export const useRuns = () => useSyncExternalStore(subscribe, () => runs, () => NO_RUNS);

const storeRuns = (next: Run[]) => {
  runs = next;
  emit();
  put(RUNS_KEY, runs).catch(() => {
    // Storage can be full or blocked; the runs then live for this tab only.
  });
  channel?.postMessage({ type: 'runs', runs } satisfies Message);
};

export const recordRun = (run: Omit<Run, 'id' | 'time'>) => {
  void load().then(() => {
    const time = Date.now();
    storeRuns([...runs, { ...run, id: `${time.toString(36)}-${Math.random().toString(36).slice(2, 7)}`, time }].slice(-MAX_RUNS));
  });
};

export const deleteRuns = (ids: readonly string[]) => {
  void load().then(() => storeRuns(runs.filter((r) => !ids.includes(r.id))));
};

/** Flashcard and quiz state; re-renders on change (also from other tabs). */
export const useReview = () => useSyncExternalStore(subscribe, () => reviewState, () => NO_REVIEW);

const storeReview = (next: ReviewState) => {
  reviewState = next;
  emit();
  put(REVIEW_KEY, reviewState).catch(() => {
    // Storage can be full or blocked; the review state then lives for this tab only.
  });
  channel?.postMessage({ type: 'review', review: reviewState } satisfies Message);
};

/** Records a flashcard answer and schedules the card's next review. */
export const recordCard = (key: string, knew: boolean) => {
  void load().then(() => {
    const next: CardState = reviewCard(reviewState.deck[key], knew, Date.now());
    storeReview({ ...reviewState, deck: { ...reviewState.deck, [key]: next } });
  });
};

/** Records whether a quiz question was answered right (the latest answer wins). */
export const recordAnswer = (id: string, correct: boolean) => {
  void load().then(() => storeReview({ ...reviewState, quiz: { ...reviewState.quiz, [id]: correct } }));
};

/** All saved data, for a backup file (FR-S-02). */
export const exportData = async (): Promise<BackupData> => {
  await load();
  return { progress, configs, runs, review: reviewState };
};

/** Merges a backup into the saved data (see `mergeBackup`) and stores it. */
export const importData = async (incoming: BackupData) => {
  await load();
  const merged = mergeBackup({ progress, configs, runs, review: reviewState }, incoming, MAX_RUNS);
  progress = merged.progress;
  configs = merged.configs;
  runs = merged.runs as Run[];
  reviewState = merged.review;
  emit();
  await Promise.all([
    put(PROGRESS_KEY, progress), put(RUNS_KEY, runs), put(REVIEW_KEY, reviewState),
    ...Object.entries(configs).map(([id, c]) => put(CONFIG_PREFIX + id, c)),
  ]);
  channel?.postMessage({ type: 'progress', progress } satisfies Message);
  channel?.postMessage({ type: 'runs', runs } satisfies Message);
  channel?.postMessage({ type: 'review', review: reviewState } satisfies Message);
  for (const [labId, config] of Object.entries(incoming.configs)) channel?.postMessage({ type: 'config', labId, config } satisfies Message);
};
