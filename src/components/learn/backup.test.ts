import { describe, expect, it } from 'vitest';
import { type BackupData, mergeBackup, parseBackup, toBackupFile } from './backup';

const empty: BackupData = { progress: {}, configs: {}, runs: [], review: { deck: {}, quiz: {} } };

describe('backup (FR-S-02)', () => {
  it('round-trips through a file', () => {
    const data: BackupData = { progress: { 'ch01.x': { stars: 2, coded: true } }, configs: { 'ch01.x': { a: 1 } }, runs: [{ id: 'r1', time: 5, labId: 'ch01.x' }], review: { deck: { vector: { box: 2, due: 9 } }, quiz: { 'ch01-01': true } } };
    expect(parseBackup(JSON.stringify(toBackupFile(data)))).toEqual(data);
  });

  it('rejects other JSON and drops malformed entries', () => {
    expect(() => parseBackup('{"progress":{}}')).toThrow();
    expect(() => parseBackup('not json')).toThrow();
    const d = parseBackup(JSON.stringify({ app: 'archlab-ai', version: 1, progress: { a: { stars: 9 }, b: 'x' }, runs: [{ id: 1 }], review: { quiz: { q: 'yes' } } }));
    expect(d.progress).toEqual({ a: { stars: 3 } });
    expect(d.runs).toEqual([]);
    expect(d.review.quiz).toEqual({});
  });

  it('merging keeps the best stars and badges, unites runs and caps them', () => {
    const cur: BackupData = { ...empty, progress: { a: { stars: 3 }, b: { stars: 1, coded: true } }, runs: [{ id: 'r1', time: 1, labId: 'a' }, { id: 'r2', time: 3, labId: 'a' }] };
    const inc: BackupData = { ...empty, progress: { a: { stars: 1 }, b: { stars: 2 }, c: { stars: 1 } }, runs: [{ id: 'r2', time: 3, labId: 'a' }, { id: 'r3', time: 2, labId: 'b' }] };
    const m = mergeBackup(cur, inc, 2);
    expect(m.progress).toEqual({ a: { stars: 3 }, b: { stars: 2, coded: true }, c: { stars: 1 } });
    expect(m.runs.map((r) => r.id)).toEqual(['r3', 'r2']);
  });
});
