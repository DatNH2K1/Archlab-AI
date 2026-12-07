'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useRef, useState } from 'react';
import { PythonRunner } from '@/engine/python/runner';
import type { BenchRow } from '@/engine/tfjs.worker';

type Row = { step: string; ms: number; ok: boolean; note?: string };

const SKLEARN_CODE = `
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
X, y = make_moons(400, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
print("numpy", np.__version__)
[LogisticRegression().fit(Xtr, ytr).score(Xte, yte), KNeighborsClassifier(5).fit(Xtr, ytr).score(Xte, yte)]
`;

// Sample fill-in-the-function exercise (FR-C-04/05): learner code + hidden tests
const STUDENT_CODE = `
def step(w, grad, lr):
    return w - lr * grad
`;
const TESTS = `
assert abs(step(1.0, 2.0, 0.1) - 0.8) < 1e-9, "step(1, 2, 0.1) must equal 0.8"
assert step(0.0, 0.0, 1.0) == 0.0
"pass"
`;

/** Internal spike page (not in the menu): measures Pyodide and TF.js in a real browser. */
export function SpikeRunner() {
  const t = useTranslations('Spike');
  const [py, setPy] = useState<Row[]>([]);
  const [tfRows, setTfRows] = useState<BenchRow[]>([]);
  const [busy, setBusy] = useState(false);
  const runner = useRef<PythonRunner | null>(null);
  const [env, setEnv] = useState('');

  // Read browser capabilities after mount so server and client HTML match.
  useEffect(() => {
    setEnv(t('env', { coi: t(window.crossOriginIsolated ? 'yes' : 'no'), gpu: t('gpu' in navigator ? 'yes' : 'no') }));
  }, [t]);

  const runPy = async () => {
    setBusy(true);
    setPy([]);
    runner.current?.dispose();
    const r = (runner.current = new PythonRunner());
    const add = (step: string, res: { ms: number; ok: boolean; error?: string; result?: unknown; stdout?: string }) =>
      setPy((rows) => [...rows, { step, ms: res.ms, ok: res.ok, note: (res.error === 'timeout' ? t('timeout', { ms: Math.round(res.ms) }) : res.error) ?? [res.stdout, res.result === undefined ? '' : JSON.stringify(res.result)].filter(Boolean).join(' → ') }]);

    add(t('steps.load'), await r.load([]));
    add(t('steps.numpy'), await r.load(['numpy']));
    add(t('steps.sklearn'), await r.load(['scikit-learn']));
    add(t('steps.sklearnRun'), await r.run(SKLEARN_CODE, 30_000));
    add(t('steps.grade'), await r.run(STUDENT_CODE + TESTS));
    add(t('steps.binding'), await r.send({ type: 'bench-binding', fn: 'step', calls: 10_000 }));
    add(t('steps.syntax'), await r.run('def f(:\n  pass'));
    add(t('steps.loop'), await r.run('while True:\n    pass', 3_000));
    add(t('steps.reload'), await r.load(['numpy']));
    setBusy(false);
  };

  const runTf = () => {
    setBusy(true);
    setTfRows([]);
    const w = new Worker(new URL('../engine/tfjs.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent<{ rows: BenchRow[]; done: boolean }>) => {
      setTfRows(e.data.rows);
      if (e.data.done) {
        w.terminate();
        setBusy(false);
      }
    };
    w.onerror = (e) => {
      setTfRows((rows) => [...rows, { backend: '-', task: 'init', ms: 0, note: 'error', detail: e.message }]);
      setBusy(false);
    };
    w.postMessage('start');
  };

  return (
    <div className="flex flex-col gap-6">
      <h1 className="text-2xl font-semibold tracking-tight">{t('title')}</h1>
      <p className="text-sm text-muted">{env}</p>
      <div className="flex gap-3">
        <button type="button" disabled={busy} onClick={() => void runPy()} className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white disabled:opacity-50">{t('runPy')}</button>
        <button type="button" disabled={busy} onClick={runTf} className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white disabled:opacity-50">{t('runTf')}</button>
      </div>
      <Table head={[t('colStep'), t('colMs'), t('colOk'), t('colNote')]} rows={py.map((r) => [r.step, r.ms.toFixed(0), r.ok ? '✔' : '✘', r.note ?? ''])} id="py-results" />
      <Table head={[t('colBackend'), t('colTask'), t('colMs'), t('colNote')]} rows={tfRows.map((r) => [r.backend === 'core' ? t('coreBackend') : r.backend, t(`tasks.${r.task}`), r.ms.toFixed(0), [r.note && t(`notes.${r.note}` as 'notes.yes'), r.detail].filter(Boolean).join(' ')])} id="tf-results" />
    </div>
  );
}

function Table({ head, rows, id }: { head: string[]; rows: string[][]; id: string }) {
  if (!rows.length) return null;
  return (
    <table id={id} className="overflow-hidden rounded-xl border border-line bg-surface text-sm">
      <thead><tr>{head.map((h) => <th key={h} className="border-b border-line bg-canvas px-3 py-2 text-left text-xs font-medium text-muted">{h}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className="border-b border-line px-3 py-1.5 align-top font-mono text-xs whitespace-pre-wrap">{c}</td>)}</tr>)}</tbody>
    </table>
  );
}
