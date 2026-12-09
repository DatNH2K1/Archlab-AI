'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { runDescent, surfaces, TOLERANCE } from '@/core/descent';
import type { DescentLabConfig, DescentMetrics } from '@/engine/descent';
import { Card } from '../ui/Card';
import { IconButton, Select } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';
import { Heatmap } from '../viz/Heatmap';

type Props = { initialConfig: DescentLabConfig; seed: number; locked?: (keyof DescentLabConfig)[]; onFinish?: (m: DescentMetrics, curve?: { metric: string; values: number[] }) => void; onConfigChange?: (cfg: DescentLabConfig) => void };

const LRS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.9, 1, 1.1];
const SIZE = 340;
const GRID = 80;
/** Animation length in ms regardless of the number of steps. */
const ANIM_MS = 1800;

/**
 * Gradient descent on a 2D loss surface: the contour map shows log-loss, the path shows each optimizer step.
 * Press ▶ to animate the run; the metrics (steps to converge, final loss) are reported when it ends.
 */
export function DescentPlayground({ initialConfig, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Descent');
  const tp = useTranslations('Playground');
  const { help } = useHelp();
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(false);
  const raf = useRef(0);
  const isLocked = (k: keyof DescentLabConfig) => locked.includes(k);
  const set = <K extends keyof DescentLabConfig>(k: K, v: DescentLabConfig[K]) => {
    cancelAnimationFrame(raf.current);
    setPlaying(false);
    setShown(0);
    setCfg((c) => ({ ...c, [k]: v }));
  };

  const s = surfaces[cfg.surface];
  const [x0, x1, y0, y1] = s.range;
  const run = useMemo(() => runDescent(cfg), [cfg]);
  const total = run.path.length - 1;

  const heat = useMemo(() => {
    const v = new Float32Array(GRID * GRID);
    let lo = Infinity, hi = -Infinity;
    for (let r = 0; r < GRID; r++) for (let c = 0; c < GRID; c++) {
      const l = Math.log10(s.f(x0 + ((c + 0.5) / GRID) * (x1 - x0), y1 - ((r + 0.5) / GRID) * (y1 - y0)) + 1e-3);
      v[r * GRID + c] = l;
      lo = Math.min(lo, l);
      hi = Math.max(hi, l);
    }
    // Low loss = blue end, high loss = orange end.
    return v.map((l) => 1 - (2 * (l - lo)) / (hi - lo));
  }, [s, x0, x1, y0, y1]);

  const play = () => {
    cancelAnimationFrame(raf.current);
    setPlaying(true);
    const start = performance.now();
    const tick = (now: number) => {
      const k = Math.min(total, Math.ceil(((now - start) / ANIM_MS) * total));
      setShown(k);
      if (k < total) raf.current = requestAnimationFrame(tick);
      else {
        setPlaying(false);
        onFinish?.({ final_loss: run.diverged ? Infinity : run.losses.at(-1)!, converge_steps: run.converged ?? Infinity }, { metric: 'final_loss', values: run.losses.filter(Number.isFinite) });
      }
    };
    raf.current = requestAnimationFrame(tick);
  };
  useEffect(() => () => cancelAnimationFrame(raf.current), []);

  const sx = (x: number) => ((x - x0) / (x1 - x0)) * SIZE;
  const sy = (y: number) => SIZE - ((y - y0) / (y1 - y0)) * SIZE;
  const clampPt = ([x, y]: [number, number]) => `${Math.max(-20, Math.min(SIZE + 20, sx(x))).toFixed(1)},${Math.max(-20, Math.min(SIZE + 20, sy(y))).toFixed(1)}`;
  const visible = run.path.slice(0, shown + 1);
  const cur = visible.at(-1)!;
  const curLoss = run.losses[shown] ?? NaN;
  const done = shown >= total && total > 0;
  const status = !done ? null : run.diverged ? 'diverged' : run.converged !== null ? 'converged' : 'notYet';

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <div className="flex items-center gap-3">
            <IconButton label={tp('reset')} onClick={() => { cancelAnimationFrame(raf.current); setPlaying(false); setShown(0); }}>
              <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round"><path d="M4 10a6 6 0 1 0 2-4.5M4 3v3.5h3.5" /></svg>
            </IconButton>
            <IconButton label={t('run')} variant="primary" size="lg" onClick={play} disabled={playing}>
              <svg viewBox="0 0 20 20" className="ml-0.5 size-5 fill-current"><path d="M6 4.5v11a.8.8 0 0 0 1.2.7l9-5.5a.8.8 0 0 0 0-1.4l-9-5.5A.8.8 0 0 0 6 4.5Z" /></svg>
            </IconButton>
            <span className="font-mono text-sm text-muted">{t('step', { n: shown, total: cfg.steps })}</span>
          </div>
          <Select label={t('surface')} help={help('fields', 'surface')} value={cfg.surface} options={['bowl', 'ravine', 'rosenbrock'] as const} format={(v) => t(`surfaces.${v}`)} onChange={(v) => set('surface', v)} locked={isLocked('surface')} disabled={playing} />
          <Select label={tp('fields.optimizer')} help={help('fields', 'optimizer')} value={cfg.optimizer} options={['gd', 'momentum', 'adam'] as const} format={(v) => t(`optimizers.${v}`)} onChange={(v) => set('optimizer', v)} locked={isLocked('optimizer')} disabled={playing} />
          <Select label={tp('fields.learningRate')} help={help('fields', 'learningRate')} value={cfg.learningRate} options={LRS} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} disabled={playing} />
          <Select label={t('steps')} help={help('fields', 'steps')} value={cfg.steps} options={[50, 100, 200, 500, 1000]} onChange={(v) => set('steps', v)} locked={isLocked('steps')} disabled={playing} />
          <p className="text-xs leading-relaxed text-muted">{t('hint', { tol: TOLERANCE })}</p>
        </div>
      </Card>

      <Card title={t('surfaceMap')}>
        <div className="relative mx-auto overflow-hidden rounded-lg border border-line" style={{ width: SIZE, height: SIZE }}>
          <Heatmap values={heat} size={SIZE} intensity={0.75} className="absolute inset-0" />
          <svg width={SIZE} height={SIZE} className="absolute inset-0" role="img" aria-label={t('surfaceMap')}>
            <circle cx={sx(s.min[0])} cy={sy(s.min[1])} r={6} fill="none" className="stroke-ink" strokeWidth={1.5} strokeDasharray="2 2" />
            <polyline points={visible.map(clampPt).join(' ')} fill="none" className="stroke-ink" strokeWidth={1.6} strokeLinejoin="round" />
            {visible.length < 120 && visible.map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={2} className="fill-ink" />)}
            <circle cx={sx(s.start[0])} cy={sy(s.start[1])} r={5} className="fill-surface stroke-ink" strokeWidth={1.5} />
            <circle cx={Math.max(0, Math.min(SIZE, sx(cur[0])))} cy={Math.max(0, Math.min(SIZE, sy(cur[1])))} r={6} className="fill-accent stroke-surface" strokeWidth={2} />
          </svg>
        </div>
        <p className="mt-2 text-center text-xs text-muted">{t('mapLegend')}</p>
      </Card>

      <Card title={t('results')}>
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-2">
            <MetricTile label={t('loss')} value={fmtMetric(done && run.diverged ? Infinity : curLoss)} help={help('metrics', 'final_loss')} />
            <MetricTile label={t('convergeSteps')} value={done ? fmtMetric(run.converged ?? Infinity) : undefined} help={help('metrics', 'converge_steps')} />
          </div>
          {status && <p className={`rounded-lg px-3 py-2 text-sm ${status === 'converged' ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>{t(`status.${status}`, { n: run.converged ?? 0 })}</p>}
          <LogLossChart losses={run.losses.slice(0, shown + 1)} total={cfg.steps} label={t('loss')} />
        </div>
      </Card>
    </div>
  );
}

function LogLossChart({ losses, total, label }: { losses: number[]; total: number; label: string }) {
  const w = 268, h = 130, pl = 30, pr = 6, pt = 6, pb = 16;
  const lo = -4, hi = 2;
  const x = (i: number) => pl + (i / Math.max(1, total)) * (w - pl - pr);
  const y = (v: number) => pt + (1 - (Math.max(lo, Math.min(hi, Math.log10(Math.max(1e-6, v)))) - lo) / (hi - lo)) * (h - pt - pb);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible" role="img" aria-label={label}>
      {[-4, -2, 0, 2].map((e) => (
        <g key={e}>
          <line x1={pl} x2={w - pr} y1={y(10 ** e)} y2={y(10 ** e)} className="stroke-line" />
          <text x={pl - 4} y={y(10 ** e) + 3} textAnchor="end" className="fill-subtle font-mono text-[8px]">{`1e${e}`}</text>
        </g>
      ))}
      <line x1={pl} x2={w - pr} y1={y(TOLERANCE)} y2={y(TOLERANCE)} className="stroke-train" strokeDasharray="3 2" />
      <path d={losses.map((l, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(l).toFixed(1)}`).join('')} fill="none" className="stroke-accent" strokeWidth={1.8} />
      <text x={w - pr} y={h - 2} textAnchor="end" className="fill-subtle font-mono text-[8px]">{losses.length - 1}/{total}</text>
    </svg>
  );
}
