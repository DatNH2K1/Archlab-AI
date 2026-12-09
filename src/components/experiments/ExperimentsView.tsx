'use client';
import Link from 'next/link';
import { useFormatter, useLocale, useTranslations } from 'next-intl';
import { useMemo, useState } from 'react';
import { bestRun, keyChallenge, varyingKeys } from '@/labs/experiments';
import { labPath, labs } from '@/labs/registry';
import { labSchema, type MetricLab } from '@/labs/schema';
import { deleteRuns, type Run, useProgressReady, useRuns } from '../learn/progress';
import { Card } from '../ui/Card';
import { Select } from '../ui/Controls';
import { fmtMetric } from '../ui/MetricTile';

const metricLabs = labs.map((l) => labSchema.parse(l)).filter((l): l is MetricLab => l.playground !== 'backprop');
const MAX_COMPARE = 4;
const COLORS = ['var(--color-accent)', 'var(--color-star)', 'var(--color-train)', 'var(--color-test)'];
const fmtValue = (v: unknown) => (typeof v === 'number' ? String(Number(v.toPrecision(4))) : Array.isArray(v) ? `[${v.join(', ')}]` : String(v));

/** Run history per lab with a 2–4 run comparison: overlaid curves, metrics side by side, best run marked (FR-T-03). */
export function ExperimentsView() {
  const t = useTranslations('Experiments');
  const tl = useTranslations('Labs');
  const tm = useTranslations('Lab');
  const format = useFormatter();
  const locale = useLocale();
  const ready = useProgressReady();
  const runs = useRuns();

  // Labs with runs, most recently used first.
  const used = useMemo(() => {
    const last = new Map<string, number>();
    for (const r of runs) last.set(r.labId, Math.max(last.get(r.labId) ?? 0, r.time));
    return metricLabs.filter((l) => last.has(l.id)).sort((a, b) => last.get(b.id)! - last.get(a.id)!);
  }, [runs]);
  const [picked, setPicked] = useState<string | null>(null);
  const lab = used.find((l) => l.id === picked) ?? used[0];
  const labRuns = useMemo(() => (lab ? runs.filter((r) => r.labId === lab.id).sort((a, b) => b.time - a.time) : []), [runs, lab]);
  const [selected, setSelected] = useState<string[]>([]);
  const chosen = labRuns.filter((r) => selected.includes(r.id));
  const shown = chosen.length >= 2 ? chosen : labRuns.slice(0, MAX_COMPARE);
  const best = lab ? bestRun(lab, labRuns) : undefined;
  const keys = useMemo(() => varyingKeys(labRuns.map((r) => r.config)), [labRuns]);
  // Challenge metrics first, then anything else the runs report (e.g. final loss next to steps to converge).
  const metrics = lab ? [...new Set([...lab.stars.flat().map((c) => c.metric as string), ...labRuns.flatMap((r) => Object.keys(r.metrics))])] : [];

  const toggle = (id: string) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : s.length >= MAX_COMPARE ? s : [...s, id]));
  const title = (id: string) => tl(`${id.replace('.', '_')}.title`);
  const remove = () => {
    if (!window.confirm(t('confirmDelete', { n: selected.length }))) return;
    deleteRuns(selected);
    setSelected([]);
  };

  if (!ready) return <main className="mx-auto max-w-6xl px-6 py-10"><div className="h-64 animate-pulse rounded-xl border border-line bg-surface" /></main>;

  return (
    <main className="mx-auto flex max-w-6xl flex-col gap-6 px-6 py-10">
      <div className="flex flex-col gap-2">
        <h1 className="text-3xl font-semibold tracking-tight">{t('title')}</h1>
        <p className="text-muted">{t('intro')}</p>
      </div>
      {!lab ? (
        <p className="rounded-xl border border-dashed border-line px-6 py-12 text-center text-muted">{t('empty')} <Link href={`/${locale}/learn/`} className="text-accent underline">{t('goLearn')}</Link></p>
      ) : (
        <>
          <div className="flex flex-wrap items-end gap-4">
            <div className="w-80"><Select label={t('lab')} value={lab.id} options={used.map((l) => l.id)} format={title} onChange={(v) => { setPicked(v); setSelected([]); }} /></div>
            <Link href={`/${locale}${labPath(lab)}`} className="pb-2 text-sm text-accent underline">{t('openLab')}</Link>
          </div>

          <Card title={t('runs', { n: labRuns.length })} aside={selected.length > 0 && <button type="button" onClick={remove} className="text-xs text-test hover:underline">{t('delete', { n: selected.length })}</button>}>
            <p className="mb-3 text-xs text-muted">{t('selectHint', { max: MAX_COMPARE })}</p>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-xs text-muted">
                    <th className="w-8" /><th className="py-1.5 pr-4 font-medium">{t('time')}</th><th className="pr-4 font-medium">{t('stars')}</th>
                    {keys.map((k) => <th key={k} className="pr-4 font-mono font-medium">{k}</th>)}
                    {metrics.map((m) => <th key={m} className="pr-4 text-right font-medium">{tm(`metric.${m}`)}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {labRuns.map((r) => {
                    const i = shown.indexOf(r);
                    return (
                      <tr key={r.id} className={`border-t border-line ${r.id === best?.id ? 'bg-train/5' : ''}`}>
                        <td className="py-1.5"><input type="checkbox" checked={selected.includes(r.id)} onChange={() => toggle(r.id)} aria-label={t('selectRun')} disabled={!selected.includes(r.id) && selected.length >= MAX_COMPARE} /></td>
                        <td className="pr-4 whitespace-nowrap">
                          {i >= 0 && <span className="mr-1.5 inline-block size-2 rounded-full" style={{ background: COLORS[i] }} />}
                          {format.dateTime(r.time, { dateStyle: 'short', timeStyle: 'short' })}
                          {r.id === best?.id && <span className="ml-2 rounded bg-train/15 px-1.5 py-0.5 text-[10px] font-semibold text-train uppercase">{t('best')}</span>}
                        </td>
                        <td className="pr-4 text-star">{'★'.repeat(r.stars)}<span className="text-line">{'★'.repeat(lab.stars.length - r.stars)}</span></td>
                        {keys.map((k) => <td key={k} className="pr-4 font-mono text-xs">{fmtValue(r.config[k])}</td>)}
                        {metrics.map((m) => <td key={m} className="pr-4 text-right font-mono text-xs">{fmtMetric(r.metrics[m])}</td>)}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          {shown.length >= 2 && (
            <div className="grid gap-4 lg:grid-cols-2">
              <Card title={t('curves')}>
                {shown.some((r) => r.curve) ? <Curves runs={shown} label={t('curves')} metricName={tm(`metric.${shown.find((r) => r.curve)!.curve!.metric}`)} stepLabel={t('step')} /> : <p className="text-sm text-muted">{t('noCurves')}</p>}
              </Card>
              <Card title={t('compare')}>
                <MetricBars runs={shown} metrics={metrics} label={(m) => tm(`metric.${m}`)} target={keyChallenge(lab)} />
              </Card>
            </div>
          )}
        </>
      )}
    </main>
  );
}

/** Overlaid run curves on shared axes. Curves of different lengths share the x axis by step number. */
function Curves({ runs, label, metricName, stepLabel }: { runs: Run[]; label: string; metricName: string; stepLabel: string }) {
  const W = 520, H = 220, P = 28;
  const all = runs.flatMap((r) => r.curve?.values ?? []).filter(Number.isFinite);
  const lo = Math.min(...all), hi = Math.max(...all);
  const n = Math.max(...runs.map((r) => r.curve?.values.length ?? 0));
  const x = (i: number) => P + (i / Math.max(1, n - 1)) * (W - P - 8);
  const y = (v: number) => H - P - ((v - lo) / (hi - lo || 1)) * (H - P - 8);
  return (
    <div className="flex flex-col gap-1">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
        <line x1={P} x2={W - 8} y1={H - P} y2={H - P} className="stroke-line" />
        <line x1={P} x2={P} y1={8} y2={H - P} className="stroke-line" />
        <text x={P - 4} y={12} textAnchor="end" fontSize={9} className="fill-muted">{fmtMetric(hi)}</text>
        <text x={P - 4} y={H - P} textAnchor="end" fontSize={9} className="fill-muted">{fmtMetric(lo)}</text>
        <text x={W - 8} y={H - 10} textAnchor="end" fontSize={9} className="fill-muted">{stepLabel} {n}</text>
        {runs.map((r, k) => r.curve && (
          <path key={r.id} fill="none" stroke={COLORS[k]} strokeWidth={1.8}
            d={r.curve.values.map((v, i) => (Number.isFinite(v) ? `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}` : '')).join('')} />
        ))}
      </svg>
      <span className="text-xs text-muted">{metricName}</span>
    </div>
  );
}

/** One row per challenge metric, a bar per run scaled to the largest value; the target line marks the hardest star. */
function MetricBars({ runs, metrics, label, target }: { runs: Run[]; metrics: string[]; label: (m: string) => string; target: { metric: string; value: number } }) {
  return (
    <div className="flex flex-col gap-4">
      {metrics.map((m) => {
        const vals = runs.map((r) => r.metrics[m]);
        const max = Math.max(...vals.filter((v): v is number => v !== undefined && Number.isFinite(v)), m === target.metric ? target.value : 0) || 1;
        return (
          <div key={m} className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted">{label(m)}</span>
            {runs.map((r, k) => {
              const v = r.metrics[m];
              return (
                <div key={r.id} className="relative flex items-center gap-2">
                  <span className="relative h-3 flex-1 rounded bg-line/60">
                    <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${v === undefined || !Number.isFinite(v) ? 100 : Math.max(1, (Math.abs(v) / max) * 100)}%`, background: COLORS[k], opacity: v !== undefined && Number.isFinite(v) ? 1 : 0.25 }} />
                    {m === target.metric && <span className="absolute inset-y-[-3px] w-px bg-ink" style={{ left: `${(target.value / max) * 100}%` }} />}
                  </span>
                  <span className="w-16 text-right font-mono text-xs">{fmtMetric(v)}</span>
                </div>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}
