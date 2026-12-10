'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { createRng } from '@/core/random';
import {
  ARMS, armMeans, type BanditConfig, type BanditMetrics, CART_MAX, type CartState, COLS, GRID, greedyPath, type PgConfig, type PgMetrics,
  pgTrainer, playBandit, type QlearnConfig, type QlearnMetrics, qlearnTrainer, rollout, ROWS, runBandit,
} from '@/engine/rl';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Curve = { metric: string; values: number[] };
type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M, curve?: Curve) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';

/** Line chart of one or more series over x = 0..n-1. */
function LineChart({ series, yMax, yMin = 0, label }: { series: { values: number[]; color: string }[]; yMax: number; yMin?: number; label: string }) {
  const W = 400, H = 160;
  const n = Math.max(2, ...series.map((s) => s.values.length));
  const x = (i: number) => (i / (n - 1)) * W, y = (v: number) => H - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * H;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line" role="img" aria-label={label}>
      {series.map((s, k) => s.values.length > 1 && <polyline key={k} fill="none" stroke={s.color} strokeWidth={1.5} points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} />)}
    </svg>
  );
}

/** Moving average, to smooth noisy reward curves. */
const smooth = (v: number[], k: number) => v.map((_, i) => { const a = v.slice(Math.max(0, i - k + 1), i + 1); return a.reduce((s, x) => s + x, 0) / a.length; });

// ---------------------------------------------------------------- 12.1

export function BanditPlayground(props: Base<BanditConfig, BanditMetrics>) {
  const t = useTranslations('Rl');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [result, setResult] = useState<ReturnType<typeof runBandit> | null>(null);
  // One example run on fixed arms, to show which arms the strategy pulled and what it believes about them.
  const example = useMemo(() => { const means = armMeans(props.seed); return { means, run: playBandit(cfg, means, createRng(props.seed + 5)) }; }, [cfg, props.seed]);

  const run = () => {
    const r = runBandit(cfg, props.seed);
    setResult(r);
    props.onFinish?.(r.metrics, { metric: 'best_arm_pct', values: r.opt.filter((_, i) => i % 10 === 0) });
  };
  const best = example.means.indexOf(Math.max(...example.means));
  const maxCount = Math.max(...example.run.counts);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('strategy')} value={cfg.strategy} options={['greedy', 'epsilon', 'ucb'] as const} format={(v) => t(`strategies.${v}`)} onChange={(v) => set('strategy', v)} locked={isLocked('strategy')} help={help('fields', 'banditStrategy')} />
          {cfg.strategy === 'epsilon' && <Slider label={t('epsilon')} value={cfg.epsilon} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('epsilon', v)} locked={isLocked('epsilon')} help={help('fields', 'rlEpsilon')} />}
          {cfg.strategy === 'ucb' && <Slider label={t('ucbC')} value={cfg.ucbC} min={0} max={5} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('ucbC', v)} locked={isLocked('ucbC')} help={help('fields', 'ucbC')} />}
          <Slider label={t('initialValue')} value={cfg.initialValue} min={0} max={5} step={0.5} format={(v) => v.toFixed(1)} onChange={(v) => set('initialValue', v)} locked={isLocked('initialValue')} help={help('fields', 'initialValue')} />
          <Slider label={t('steps')} value={cfg.steps} min={50} max={2000} step={50} onChange={(v) => set('steps', v)} locked={isLocked('steps')} />
          <button type="button" className={btn} onClick={run}>{t('run')}</button>
          <p className="text-xs leading-relaxed text-muted">{t('banditHint')}</p>
        </div>
      </Card>
      <Card title={t('arms')}>
        <div className="flex flex-col gap-4">
          <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${ARMS}, minmax(0, 1fr))` }}>
            {example.means.map((m, i) => (
              <div key={i} className="flex flex-col items-center gap-1">
                <div className="flex h-28 w-full items-end rounded bg-canvas">
                  <div className={`w-full rounded ${i === best ? 'bg-train' : 'bg-accent'}`} style={{ height: `${(example.run.counts[i]! / maxCount) * 100}%` }} />
                </div>
                <span className="font-mono text-[10px] text-muted">{m.toFixed(1)}</span>
                <span className="font-mono text-[10px] text-ink">{example.run.estimates[i]!.toFixed(1)}</span>
              </div>
            ))}
          </div>
          <p className="text-xs text-muted">{t('armsLegend')}</p>
          {result && <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">{t('bestArmCurve')}</p>
            <LineChart label={t('bestArmCurve')} yMax={1} series={[{ values: smooth(result.opt, 10), color: 'var(--color-accent)' }]} />
          </div>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('bestArmPct')} value={fmtMetric(result?.metrics.best_arm_pct)} help={help('metrics', 'best_arm_pct')} />
          <MetricTile label={t('avgReward')} value={fmtMetric(result?.metrics.avg_reward)} help={help('metrics', 'avg_reward')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 12.2

const arrows = ['↑', '→', '↓', '←'];

export function QlearnPlayground(props: Base<QlearnConfig, QlearnMetrics>) {
  const t = useTranslations('Rl');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [frame, setFrame] = useState<{ ep: number; Q: number[][]; returns: number[]; metrics: QlearnMetrics | null } | null>(null);
  const [running, setRunning] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const train = () => {
    if (timer.current) clearTimeout(timer.current);
    const tr = qlearnTrainer(cfg, props.seed);
    setRunning(true);
    const per = Math.max(1, Math.round(cfg.episodes / 60));
    const tick = () => {
      const ep = tr.advance(per);
      const Q = tr.Q.map((r) => r.slice());
      if (tr.done()) {
        const m = tr.metrics();
        setFrame({ ep, Q, returns: tr.returns.slice(), metrics: m });
        setRunning(false);
        props.onFinish?.(m, { metric: 'return', values: smooth(tr.returns, 10).filter((_, i) => i % Math.max(1, Math.round(cfg.episodes / 100)) === 0) });
      } else {
        setFrame({ ep, Q, returns: tr.returns.slice(), metrics: null });
        timer.current = setTimeout(tick, 30);
      }
    };
    timer.current = setTimeout(tick, 0);
  };
  const stopNow = () => { if (timer.current) clearTimeout(timer.current); setRunning(false); };

  const path = useMemo(() => (frame ? new Set(greedyPath(frame.Q).path) : new Set<number>()), [frame]);
  const vMax = frame ? Math.max(1e-6, ...frame.Q.map((r) => Math.max(...r))) : 1;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('gamma')} value={cfg.gamma} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('gamma', v)} locked={isLocked('gamma')} help={help('fields', 'rlGamma')} />
          <Slider label={t('epsilon')} value={cfg.epsilon} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('epsilon', v)} locked={isLocked('epsilon')} help={help('fields', 'rlEpsilon')} />
          <Slider label={t('alpha')} value={cfg.alpha} min={0.05} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('alpha', v)} locked={isLocked('alpha')} help={help('fields', 'rlAlpha')} />
          <Slider label={t('initialQ')} value={cfg.initialQ} min={0} max={10} step={0.5} format={(v) => v.toFixed(1)} onChange={(v) => set('initialQ', v)} locked={isLocked('initialQ')} help={help('fields', 'initialValue')} />
          <Slider label={t('slip')} value={cfg.slip} min={0} max={0.3} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('slip', v)} locked={isLocked('slip')} />
          <Slider label={t('episodes')} value={cfg.episodes} min={10} max={2000} step={10} onChange={(v) => set('episodes', v)} locked={isLocked('episodes')} />
          <button type="button" className={btn} onClick={running ? stopNow : train}>{running ? t('stop') : t('train')}</button>
        </div>
      </Card>
      <Card title={frame ? t('episodeOf', { ep: frame.ep, total: cfg.episodes }) : t('grid')}>
        <div className="flex flex-col gap-3">
          <div className="grid gap-0.5" style={{ gridTemplateColumns: `repeat(${COLS}, minmax(0, 1fr))` }} role="img" aria-label={t('grid')}>
            {Array.from({ length: ROWS * COLS }, (_, s) => {
              const cell = GRID[Math.floor(s / COLS)]![s % COLS]!;
              const q = frame?.Q[s];
              const v = q ? Math.max(...q) : 0;
              const a = q ? q.indexOf(v) : -1;
              const bg = cell === '#' ? 'var(--color-line)' : cell === 'X' ? 'color-mix(in oklab, var(--color-test) 45%, transparent)'
                : cell === 'G' ? 'color-mix(in oklab, var(--color-train) 55%, transparent)' : cell === '$' ? 'color-mix(in oklab, #f5a623 50%, transparent)'
                  : `color-mix(in oklab, var(--color-accent) ${Math.round(Math.max(0, v / vMax) * 40)}%, var(--color-canvas))`;
              return (
                <div key={s} className={`flex aspect-square items-center justify-center rounded text-sm ${path.has(s) && cell === '.' ? 'ring-2 ring-accent ring-inset' : ''}`} style={{ background: bg }}>
                  {cell === 'S' ? 'S' : cell === 'G' ? '+10' : cell === '$' ? '+2' : cell === 'X' ? '−10' : cell === '.' && q?.some((x) => x !== cfg.initialQ) ? arrows[a] : ''}
                </div>
              );
            })}
          </div>
          <p className="text-xs text-muted">{t('gridLegend')}</p>
          {frame && frame.returns.length > 1 && <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">{t('returnCurve')}</p>
            <LineChart label={t('returnCurve')} yMin={-10} yMax={10} series={[{ values: smooth(frame.returns, 10), color: 'var(--color-accent)' }]} />
          </div>}
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('successRate')} value={fmtMetric(frame?.metrics?.success_rate)} help={help('metrics', 'success_rate')} />
          <MetricTile label={t('pathLength')} value={fmtMetric(frame?.metrics?.path_length)} help={help('metrics', 'path_length')} />
          <MetricTile label={t('avgReturn')} value={fmtMetric(frame?.metrics?.avg_return)} help={help('metrics', 'avg_return')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 12.3

function Cart({ s }: { s: CartState }) {
  const W = 400, H = 160, scale = W / 4.8, cx = W / 2 + s[0] * scale, cy = 120, len = 90;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line" role="img" aria-label="CartPole">
      <line x1={0} y1={cy + 12} x2={W} y2={cy + 12} stroke="var(--color-line)" strokeWidth={2} />
      <rect x={cx - 25} y={cy - 8} width={50} height={20} rx={3} fill="var(--color-accent)" />
      <line x1={cx} y1={cy - 8} x2={cx + len * Math.sin(s[2])} y2={cy - 8 - len * Math.cos(s[2])} stroke="var(--color-ink)" strokeWidth={6} strokeLinecap="round" />
    </svg>
  );
}

export function PgPlayground(props: Base<PgConfig, PgMetrics>) {
  const t = useTranslations('Rl');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const trainer = useRef<ReturnType<typeof pgTrainer> | null>(null);
  const [lengths, setLengths] = useState<number[]>([]);
  const [metrics, setMetrics] = useState<PgMetrics | null>(null);
  const [running, setRunning] = useState(false);
  const [cart, setCart] = useState<{ s: CartState; t: number } | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const anim = useRef<ReturnType<typeof setInterval> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); if (anim.current) clearInterval(anim.current); }, []);

  const train = () => {
    if (timer.current) clearTimeout(timer.current);
    const tr = pgTrainer(cfg, props.seed);
    trainer.current = tr;
    setRunning(true); setMetrics(null);
    const tick = () => {
      tr.advance(10);
      setLengths(tr.lengths.slice());
      if (tr.done()) {
        const m = tr.metrics();
        setMetrics(m); setRunning(false);
        props.onFinish?.(m, { metric: 'episode_length', values: smooth(tr.lengths, 10).filter((_, i) => i % 5 === 0) });
      } else timer.current = setTimeout(tick, 0);
    };
    timer.current = setTimeout(tick, 0);
  };
  const stopNow = () => { if (timer.current) clearTimeout(timer.current); setRunning(false); };

  /** Replays one episode of the current policy at 50 frames per second. */
  const watch = () => {
    const theta = trainer.current?.theta ?? [0, 0, 0, 0, 0];
    const { states } = rollout(theta, createRng(Date.now() % 100000));
    if (anim.current) clearInterval(anim.current);
    let i = 0;
    anim.current = setInterval(() => {
      setCart({ s: states[i]!, t: i + 1 });
      if (++i >= states.length && anim.current) clearInterval(anim.current);
    }, 20);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('learningRate')} value={cfg.learningRate} min={0.001} max={0.5} step={0.001} format={(v) => v.toFixed(3)} onChange={(v) => set('learningRate', v)} locked={isLocked('learningRate')} />
          <Slider label={t('gamma')} value={cfg.gamma} min={0.5} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => set('gamma', v)} locked={isLocked('gamma')} help={help('fields', 'rlGamma')} />
          {!isLocked('baseline') && <Switch checked={cfg.baseline} onChange={(v) => set('baseline', v)} label={t('baseline')} />}
          {!isLocked('normalize') && <Switch checked={cfg.normalize} onChange={(v) => set('normalize', v)} label={t('normalize')} />}
          <Slider label={t('episodes')} value={cfg.episodes} min={10} max={1000} step={10} onChange={(v) => set('episodes', v)} locked={isLocked('episodes')} />
          <button type="button" className={btn} onClick={running ? stopNow : train}>{running ? t('stop') : t('train')}</button>
          <p className="text-xs leading-relaxed text-muted">{t('pgHint')}</p>
        </div>
      </Card>
      <Card title={t('cartpole')}>
        <div className="flex flex-col gap-3">
          <Cart s={cart?.s ?? [0, 0, 0, 0]} />
          <div className="flex items-center gap-3">
            <button type="button" className="rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40" onClick={watch} disabled={running}>{t('watch')}</button>
            {cart && <span className="font-mono text-xs text-muted">{t('balanced', { t: cart.t, max: CART_MAX })}</span>}
          </div>
          <p className="text-xs font-medium text-muted">{t('lengthCurve')}</p>
          <LineChart label={t('lengthCurve')} yMax={CART_MAX} series={[{ values: lengths, color: 'var(--color-line)' }, { values: smooth(lengths, 20), color: 'var(--color-accent)' }]} />
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={t('meanReward')} value={fmtMetric(metrics?.mean_reward)} help={help('metrics', 'mean_reward')} />
          {running && <p className="font-mono text-xs text-muted">{t('episodeOf', { ep: lengths.length, total: cfg.episodes })}</p>}
        </div>
      </Card>
    </div>
  );
}
