'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { apply, type Mat2 } from '@/core/foundations/matrix';
import { type MatrixConfig, type MatrixMetrics, matrixMetrics } from '@/engine/foundations';
import { Card } from '../../ui/Card';
import { Slider } from '../../ui/Controls';
import { fmtMetric, MetricTile } from '../../ui/MetricTile';
import { useHelp } from '../../ui/useHelp';

type Props = { initialConfig: MatrixConfig; seed: number; locked?: (keyof MatrixConfig)[]; onFinish?: (m: MatrixMetrics) => void; onConfigChange?: (cfg: MatrixConfig) => void };

const S = 360, R = 3;
const p = ([x, y]: [number, number]) => `${(((x + R) / (2 * R)) * S).toFixed(1)},${(S - ((y + R) / (2 * R)) * S).toFixed(1)}`;
const square: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];

/** 2×2 matrix as a transformation of the plane: grid, unit square and basis vectors before and after, plus a target. */
export function MatrixPlayground({ initialConfig, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Matrix');
  const { help } = useHelp();
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const metrics = useMemo(() => matrixMetrics(cfg), [cfg]);
  useEffect(() => onFinish?.(metrics), [metrics, onFinish]);
  const m: Mat2 = { a: cfg.a, b: cfg.b, c: cfg.c, d: cfg.d };
  const target: Mat2 = { a: cfg.ta, b: cfg.tb, c: cfg.tc, d: cfg.td };
  const slider = (k: 'a' | 'b' | 'c' | 'd') => (
    <Slider key={k} label={k} value={cfg[k]} min={-2} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => setCfg((c) => ({ ...c, [k]: Math.round(v * 10) / 10 }))} locked={locked.includes(k)} />
  );
  const grid = (mat: Mat2, cls: string) => Array.from({ length: 2 * R + 1 }, (_, i) => i - R).flatMap((k) => [
    <line key={`v${k}`} x1={p(apply(mat, [k, -R])).split(',')[0]} y1={p(apply(mat, [k, -R])).split(',')[1]} x2={p(apply(mat, [k, R])).split(',')[0]} y2={p(apply(mat, [k, R])).split(',')[1]} className={cls} />,
    <line key={`h${k}`} x1={p(apply(mat, [-R, k])).split(',')[0]} y1={p(apply(mat, [-R, k])).split(',')[1]} x2={p(apply(mat, [R, k])).split(',')[0]} y2={p(apply(mat, [R, k])).split(',')[1]} className={cls} />,
  ]);
  const arrow = (v: [number, number], color: string, dashed = false) => {
    const [x2, y2] = p(v).split(',').map(Number);
    const [x1, y1] = p([0, 0]).split(',').map(Number);
    return <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={dashed ? 1.5 : 3} strokeDasharray={dashed ? '4 3' : undefined} markerEnd={dashed ? undefined : 'url(#arrow)'} />;
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('matrix')}>
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-x-4 gap-y-3">{(['a', 'b', 'c', 'd'] as const).map(slider)}</div>
          <div className="flex items-center justify-center gap-2 font-mono text-sm">
            <span className="text-2xl font-light text-muted">[</span>
            <span className="grid grid-cols-2 gap-x-4 text-center">
              <span>{cfg.a.toFixed(1)}</span><span>{cfg.b.toFixed(1)}</span><span>{cfg.c.toFixed(1)}</span><span>{cfg.d.toFixed(1)}</span>
            </span>
            <span className="text-2xl font-light text-muted">]</span>
          </div>
          <p className="text-xs leading-relaxed text-muted">{t('hint')}</p>
        </div>
      </Card>
      <Card title={t('plane')}>
        <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-[360px]" role="img" aria-label={t('plane')}>
          <defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="context-stroke" /></marker></defs>
          {grid({ a: 1, b: 0, c: 0, d: 1 }, 'stroke-line')}
          {grid(m, 'stroke-accent/25')}
          <polygon points={square.map((v) => p(apply(target, v))).join(' ')} className="fill-none stroke-ink" strokeWidth={1.5} strokeDasharray="5 4" />
          <polygon points={square.map((v) => p(apply(m, v))).join(' ')} className="fill-accent/25 stroke-accent" strokeWidth={1.5} />
          {arrow(apply(m, [1, 0]), 'var(--color-pos)')}
          {arrow(apply(m, [0, 1]), 'var(--color-neg)')}
        </svg>
        <p className="mt-2 text-center text-xs text-muted">{t('legend')}</p>
      </Card>
      <Card title={t('results')}>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label={t('error')} value={fmtMetric(metrics.matrix_error)} help={help('metrics', 'matrix_error')} />
          <MetricTile label={t('det')} value={fmtMetric(metrics.determinant)} help={help('metrics', 'determinant')} />
        </div>
        <p className="mt-3 text-xs leading-relaxed text-muted">{t('detHint')}</p>
      </Card>
    </div>
  );
}
