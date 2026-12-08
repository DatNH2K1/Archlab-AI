'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { correlation, studentFeatures, type StudentFeature } from '@/core/foundations/students';
import { type ExploreConfig, type ExploreMetrics, runExplore } from '@/engine/foundations';
import { Card } from '../../ui/Card';
import { Select } from '../../ui/Controls';

type Props = { initialConfig: ExploreConfig; seed: number; locked?: (keyof ExploreConfig)[]; onFinish?: (m: ExploreMetrics) => void; onConfigChange?: (cfg: ExploreConfig) => void };

const W = 400, H = 280, PAD = 28;
const all = [...studentFeatures, 'score'] as const;

/** Scatter plot and correlation matrix of a synthetic student dataset; the learner picks the features that matter. */
export function ExplorePlayground({ initialConfig, seed, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Explore');
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const run = useMemo(() => runExplore(cfg, seed), [cfg, seed]);
  const name = (f: string) => t(`feature.${f}`);

  const xs = run.data.map((d) => d[cfg.xFeature]);
  const ys = run.data.map((d) => d[cfg.yFeature]);
  const r = correlation(xs, ys);
  const range = (v: number[]) => { const lo = Math.min(...v), hi = Math.max(...v); return [lo, hi - lo || 1] as const; };
  const [x0, xw] = range(xs), [y0, yw] = range(ys);

  const matrix = useMemo(() => all.map((a) => all.map((b) => correlation(run.data.map((d) => d[a]), run.data.map((d) => d[b])))), [run.data]);
  const toggle = (f: StudentFeature) => setCfg((c) => ({ ...c, picks: c.picks.includes(f) ? c.picks.filter((p) => p !== f) : c.picks.length < 3 ? [...c.picks, f] : c.picks }));
  const cell = (v: number) => (v >= 0 ? `color-mix(in oklab, var(--color-pos) ${Math.round(Math.abs(v) * 85)}%, transparent)` : `color-mix(in oklab, var(--color-neg) ${Math.round(Math.abs(v) * 85)}%, transparent)`);

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('xAxis')} value={cfg.xFeature} options={studentFeatures} format={name} onChange={(v) => setCfg((c) => ({ ...c, xFeature: v }))} locked={locked.includes('xFeature')} />
          <Select label={t('yAxis')} value={cfg.yFeature} options={all} format={name} onChange={(v) => setCfg((c) => ({ ...c, yFeature: v }))} locked={locked.includes('yFeature')} />
          <p className="text-xs leading-relaxed text-muted">{t('hint', { n: cfg.numRows })}</p>
        </div>
      </Card>
      <Card title={t('scatter')}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('scatter')}>
          <rect x={PAD} y={8} width={W - PAD - 8} height={H - PAD - 8} className="fill-none stroke-line" />
          {xs.map((x, i) => <circle key={i} cx={PAD + ((x - x0) / xw) * (W - PAD - 16) + 4} cy={H - PAD - ((ys[i]! - y0) / yw) * (H - PAD - 24) - 4} r={2.5} className="fill-accent/50" />)}
          <text x={(W + PAD) / 2} y={H - 8} textAnchor="middle" className="fill-muted text-[11px]">{name(cfg.xFeature)}</text>
          <text x={12} y={(H - PAD) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(H - PAD) / 2})`} className="fill-muted text-[11px]">{name(cfg.yFeature)}</text>
        </svg>
        <p className="mt-2 text-center font-mono text-sm">r = {r.toFixed(2)}</p>
        <div className="mt-4 overflow-x-auto">
          <table className="mx-auto border-separate border-spacing-0.5 text-[10px]">
            <thead><tr><th />{all.map((f) => <th key={f} className="px-1 font-normal text-muted">{name(f)}</th>)}</tr></thead>
            <tbody>
              {all.map((a, i) => (
                <tr key={a}>
                  <th className="pr-1 text-right font-normal text-muted">{name(a)}</th>
                  {all.map((b, j) => (
                    <td key={b} className="size-9 cursor-pointer rounded text-center font-mono" style={{ background: cell(matrix[i]![j]!) }} title={`${name(a)} × ${name(b)}`}
                      onClick={() => a !== 'score' && setCfg((c) => ({ ...c, xFeature: a, yFeature: b }))}>
                      {matrix[i]![j]!.toFixed(1)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 text-center text-xs text-muted">{t('matrixHint')}</p>
        </div>
      </Card>
      <Card title={t('answer')}>
        <div className="flex flex-col gap-3">
          <p className="text-sm text-muted">{t('pickHint')}</p>
          {studentFeatures.map((f) => (
            <label key={f} className="flex cursor-pointer items-center gap-2 text-sm">
              <input type="checkbox" className="size-4 accent-[var(--color-accent)]" checked={cfg.picks.includes(f)} disabled={!cfg.picks.includes(f) && cfg.picks.length >= 3} onChange={() => toggle(f)} />
              {name(f)}
            </label>
          ))}
          <button type="button" disabled={cfg.picks.length === 0} onClick={() => onFinish?.(run.metrics)} className="mt-2 rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40">
            {t('check')}
          </button>
        </div>
      </Card>
    </div>
  );
}
