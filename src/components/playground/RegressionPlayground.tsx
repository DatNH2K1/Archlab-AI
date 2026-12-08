'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { evalPoly, fitPoly, mse, type XY } from '@/core/regression';
import { type RegressionConfig, type RegressionMetrics, regressionData, runRegression } from '@/engine/regression';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Props = { initialConfig: RegressionConfig; seed: number; locked?: (keyof RegressionConfig)[]; onFinish?: (m: RegressionMetrics) => void; onConfigChange?: (cfg: RegressionConfig) => void };

const LAMBDAS = [0, 0.00001, 0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 1];
const W = 460, H = 320, PAD = 28;
const Y_MIN = -2, Y_MAX = 2;
const px = (x: number) => PAD + ((x + 1) / 2) * (W - 2 * PAD);
const py = (y: number) => H - PAD - ((Math.max(Y_MIN - 1, Math.min(Y_MAX + 1, y)) - Y_MIN) / (Y_MAX - Y_MIN)) * (H - 2 * PAD);

/**
 * 1D regression playground. Manual mode: drag w and b to fit y = w·x + b. Fit mode: least-squares polynomial of a
 * chosen degree with ridge λ, plus a sweep chart of train/test error over the knob the lab leaves open.
 * Metrics update live, so the challenge checklist reacts as the learner moves a slider.
 */
export function RegressionPlayground({ initialConfig, seed, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Regression');
  const { help } = useHelp();
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const [residuals, setResiduals] = useState(true);
  const [showTest, setShowTest] = useState(true);
  const isLocked = (k: keyof RegressionConfig) => locked.includes(k);
  const set = <K extends keyof RegressionConfig>(k: K, v: RegressionConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));

  const run = useMemo(() => runRegression(cfg, seed), [cfg, seed]);
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);

  // Sweep over the knob the learner controls: degree when it is open, otherwise λ.
  const sweepKey: 'degree' | 'lambda' | null = cfg.mode === 'manual' ? null : !isLocked('degree') ? 'degree' : !isLocked('lambda') ? 'lambda' : null;
  const sweep = useMemo(() => {
    if (!sweepKey) return null;
    const { train, test } = regressionData(cfg, seed);
    const values = sweepKey === 'degree' ? Array.from({ length: 15 }, (_, i) => i + 1) : LAMBDAS;
    return values.map((v) => {
      const c = fitPoly(train, sweepKey === 'degree' ? v : cfg.degree, sweepKey === 'lambda' ? v : cfg.lambda);
      return { v, train: mse(c, train), test: mse(c, test) };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sweepKey, seed, cfg.dataset, cfg.numPoints, cfg.noise, cfg.trainRatio, cfg.degree, cfg.lambda]);

  const curve = Array.from({ length: 121 }, (_, i) => {
    const x = -1 + i / 60;
    return `${i ? 'L' : 'M'}${px(x).toFixed(1)},${py(evalPoly(run.coef, x)).toFixed(1)}`;
  }).join('');

  const dot = (p: XY, test: boolean, i: number) => (
    <circle key={`${test ? 't' : 'a'}${i}`} cx={px(p.x)} cy={py(p.y)} r={4} className={test ? 'fill-surface stroke-test' : 'fill-accent stroke-surface'} strokeWidth={1.5} />
  );

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          {cfg.mode === 'manual' ? (
            <>
              <Slider label={t('w')} help={help('fields', 'w')} value={cfg.w} min={-2} max={2} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('w', v)} locked={isLocked('w')} />
              <Slider label={t('b')} help={help('fields', 'b')} value={cfg.b} min={-2} max={2} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('b', v)} locked={isLocked('b')} />
              <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-sm">ŷ = {cfg.w.toFixed(2)}·x {cfg.b < 0 ? '−' : '+'} {Math.abs(cfg.b).toFixed(2)}</p>
            </>
          ) : (
            <>
              <Select label={t('degree')} help={help('fields', 'degree')} value={cfg.degree} options={Array.from({ length: 15 }, (_, i) => i + 1)} onChange={(v) => set('degree', v)} locked={isLocked('degree')} />
              <Select label={t('lambda')} help={help('fields', 'lambda')} value={cfg.lambda} options={LAMBDAS} onChange={(v) => set('lambda', v)} locked={isLocked('lambda')} />
            </>
          )}
          <Switch checked={residuals} onChange={setResiduals} label={t('showResiduals')} />
          <Switch checked={showTest} onChange={setShowTest} label={t('showTest')} />
          <p className="text-xs leading-relaxed text-muted">{t(cfg.mode === 'manual' ? 'hintManual' : 'hintFit')}</p>
        </div>
      </Card>

      <Card title={t('plot')}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('plot')}>
          {[-1, -0.5, 0, 0.5, 1].map((x) => <line key={`x${x}`} x1={px(x)} x2={px(x)} y1={PAD} y2={H - PAD} className="stroke-line" />)}
          {[-2, -1, 0, 1, 2].map((y) => (
            <g key={`y${y}`}>
              <line x1={PAD} x2={W - PAD} y1={py(y)} y2={py(y)} className="stroke-line" />
              <text x={PAD - 6} y={py(y) + 3} textAnchor="end" className="fill-subtle font-mono text-[9px]">{y}</text>
            </g>
          ))}
          {residuals && run.train.map((p, i) => <line key={`r${i}`} x1={px(p.x)} x2={px(p.x)} y1={py(p.y)} y2={py(evalPoly(run.coef, p.x))} className="stroke-accent/50" strokeDasharray="3 2" />)}
          <path d={curve} fill="none" className="stroke-ink" strokeWidth={2.2} />
          {run.train.map((p, i) => dot(p, false, i))}
          {showTest && run.test.map((p, i) => dot(p, true, i))}
        </svg>
        <div className="mt-2 flex gap-4 text-xs text-muted">
          <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full bg-accent" />{t('trainPoints')}</span>
          <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-full border-2 border-test" />{t('testPoints')}</span>
        </div>
      </Card>

      <Card title={t('results')}>
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-3 gap-2">
            <MetricTile label={t('trainMse')} value={fmtMetric(run.metrics.train_mse)} tone="train" help={help('metrics', 'train_mse')} />
            <MetricTile label={t('testMse')} value={fmtMetric(run.metrics.test_mse)} tone="test" help={help('metrics', 'test_mse')} />
            <MetricTile label={t('testR2')} value={fmtMetric(run.metrics.test_r2)} help={help('metrics', 'test_r2')} />
          </div>
          {sweep && sweepKey && <SweepChart data={sweep} current={sweepKey === 'degree' ? cfg.degree : cfg.lambda} xLabel={t(sweepKey === 'degree' ? 'degree' : 'lambda')} labels={{ train: t('trainMse'), test: t('testMse') }} />}
        </div>
      </Card>
    </div>
  );
}

/** Train/test MSE across the swept values (log scale in y), current value highlighted. */
function SweepChart({ data, current, xLabel, labels }: { data: { v: number; train: number; test: number }[]; current: number; xLabel: string; labels: { train: string; test: string } }) {
  const w = 268, h = 150, pl = 30, pr = 6, pt = 6, pb = 30;
  const ys = data.flatMap((d) => [d.train, d.test]).map((v) => Math.log10(Math.max(1e-4, v)));
  const lo = Math.floor(Math.min(...ys)), hi = Math.max(lo + 1, Math.ceil(Math.min(2, Math.max(...ys))));
  const x = (i: number) => pl + (i / (data.length - 1)) * (w - pl - pr);
  const y = (v: number) => pt + (1 - (Math.min(hi, Math.log10(Math.max(1e-4, v))) - lo) / (hi - lo)) * (h - pt - pb);
  const path = (k: 'train' | 'test') => data.map((d, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(d[k]).toFixed(1)}`).join('');
  const ci = data.findIndex((d) => d.v === current);
  return (
    <figure className="flex flex-col gap-2">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
        {Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).map((e) => (
          <g key={e}>
            <line x1={pl} x2={w - pr} y1={y(10 ** e)} y2={y(10 ** e)} className="stroke-line" />
            <text x={pl - 4} y={y(10 ** e) + 3} textAnchor="end" className="fill-subtle font-mono text-[8px]">{`1e${e}`}</text>
          </g>
        ))}
        {ci >= 0 && <line x1={x(ci)} x2={x(ci)} y1={pt} y2={h - pb} className="stroke-accent" strokeDasharray="3 2" />}
        <path d={path('train')} fill="none" stroke="var(--color-train)" strokeWidth={1.8} />
        <path d={path('test')} fill="none" stroke="var(--color-test)" strokeWidth={1.8} />
        {data.map((d, i) => (i % Math.ceil(data.length / 8) === 0 || i === ci) && <text key={i} x={x(i)} y={h - pb + 12} textAnchor="middle" className={`font-mono text-[8px] ${i === ci ? 'fill-accent' : 'fill-subtle'}`}>{d.v}</text>)}
        <text x={(pl + w - pr) / 2} y={h - 4} textAnchor="middle" className="fill-muted text-[9px]">{xLabel}</text>
      </svg>
      <figcaption className="flex gap-4 text-xs text-muted">
        <span className="flex items-center gap-1.5"><span className="h-0.5 w-3 rounded bg-train" />{labels.train}</span>
        <span className="flex items-center gap-1.5"><span className="h-0.5 w-3 rounded bg-test" />{labels.test}</span>
      </figcaption>
    </figure>
  );
}
