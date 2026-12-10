'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useState } from 'react';
import type { BenchRow } from '@/engine/tfjs.worker';

/** Internal spike page (not in the menu): measures TF.js backends in a real browser. */
export function SpikeRunner() {
  const t = useTranslations('Spike');
  const [tfRows, setTfRows] = useState<BenchRow[]>([]);
  const [busy, setBusy] = useState(false);
  const [env, setEnv] = useState('');

  // Read browser capabilities after mount so server and client HTML match.
  useEffect(() => {
    setEnv(t('env', { coi: t(window.crossOriginIsolated ? 'yes' : 'no'), gpu: t('gpu' in navigator ? 'yes' : 'no') }));
  }, [t]);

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
        <button type="button" disabled={busy} onClick={runTf} className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white disabled:opacity-50">{t('runTf')}</button>
      </div>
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
