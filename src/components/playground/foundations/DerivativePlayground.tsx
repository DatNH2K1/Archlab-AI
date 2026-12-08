'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { descend1D, df, DOMAIN, f } from '@/core/foundations/derivative';
import { type DerivativeConfig, type DerivativeMetrics, derivativeMetrics } from '@/engine/foundations';
import { Card } from '../../ui/Card';
import { IconButton, Select, Slider } from '../../ui/Controls';
import { fmtMetric, MetricTile } from '../../ui/MetricTile';
import { useHelp } from '../../ui/useHelp';

type Props = { initialConfig: DerivativeConfig; seed: number; locked?: (keyof DerivativeConfig)[]; onFinish?: (m: DerivativeMetrics) => void; onConfigChange?: (cfg: DerivativeConfig) => void };

const W = 460, H = 300, PAD = 24, YMIN = -2.6, YMAX = 2.6;
const sx = (x: number) => PAD + ((x - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0])) * (W - 2 * PAD);
const sy = (y: number) => PAD + (1 - (Math.max(YMIN - 2, Math.min(YMAX + 2, y)) - YMIN) / (YMAX - YMIN)) * (H - 2 * PAD);

/** 1D gradient descent on a function with two minima: tangent line, slope and each step x ← x − η·f'(x). */
export function DerivativePlayground({ initialConfig, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Derivative');
  const tp = useTranslations('Playground');
  const { help } = useHelp();
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const [k, setK] = useState(0);
  const timer = useRef(0);
  const run = useMemo(() => descend1D(cfg.x0, cfg.learningRate, cfg.steps), [cfg]);
  const last = run.xs.length - 1;
  const done = k >= last;
  const reported = useRef(false);

  const set = <K extends keyof DerivativeConfig>(key: K, v: DerivativeConfig[K]) => {
    window.clearInterval(timer.current);
    reported.current = false;
    setK(0);
    setCfg((c) => ({ ...c, [key]: v }));
  };
  useEffect(() => {
    if (done && last > 0 && !reported.current) {
      reported.current = true;
      onFinish?.(derivativeMetrics(cfg));
    }
  }, [done, last, cfg, onFinish]);
  useEffect(() => () => window.clearInterval(timer.current), []);

  const play = () => {
    window.clearInterval(timer.current);
    timer.current = window.setInterval(() => setK((v) => {
      if (v + 1 >= last) window.clearInterval(timer.current);
      return Math.min(last, v + 1);
    }), 120);
  };

  const x = run.xs[k]!;
  const slope = df(x);
  const curve = Array.from({ length: 201 }, (_, i) => {
    const xx = DOMAIN[0] + (i / 200) * (DOMAIN[1] - DOMAIN[0]);
    return `${i ? 'L' : 'M'}${sx(xx).toFixed(1)},${sy(f(xx)).toFixed(1)}`;
  }).join('');
  const tx = 0.7;
  const status = !done || last === 0 ? null : run.diverged ? 'diverged' : run.converged !== null ? 'flat' : 'notYet';

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <div className="flex items-center gap-2">
            <IconButton label={tp('reset')} onClick={() => { window.clearInterval(timer.current); setK(0); }}>
              <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round"><path d="M4 10a6 6 0 1 0 2-4.5M4 3v3.5h3.5" /></svg>
            </IconButton>
            <IconButton label={t('run')} variant="primary" size="lg" onClick={play} disabled={done}>
              <svg viewBox="0 0 20 20" className="ml-0.5 size-5 fill-current"><path d="M6 4.5v11a.8.8 0 0 0 1.2.7l9-5.5a.8.8 0 0 0 0-1.4l-9-5.5A.8.8 0 0 0 6 4.5Z" /></svg>
            </IconButton>
            <IconButton label={t('stepOnce')} onClick={() => setK((v) => Math.min(last, v + 1))} disabled={done}>
              <svg viewBox="0 0 20 20" className="size-4 fill-current"><path d="M4 5v10l8-5-8-5Z" /><rect x="13" y="5" width="2.5" height="10" rx="1" /></svg>
            </IconButton>
            <span className="font-mono text-sm text-muted">{t('step', { n: k })}</span>
          </div>
          <Slider label={t('x0')} help={help('fields', 'x0')} value={cfg.x0} min={-2.5} max={2.5} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('x0', Math.round(v * 10) / 10)} locked={locked.includes('x0')} />
          <Select label={tp('fields.learningRate')} help={help('fields', 'learningRate')} value={cfg.learningRate} options={[0.01, 0.05, 0.1, 0.2, 0.3, 0.5]} onChange={(v) => set('learningRate', v)} locked={locked.includes('learningRate')} />
          <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-xs">x ← x − η·f′(x)</p>
          <p className="text-xs leading-relaxed text-muted">{t('hint')}</p>
        </div>
      </Card>
      <Card title={t('plot')}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('plot')}>
          <line x1={PAD} x2={W - PAD} y1={sy(0)} y2={sy(0)} className="stroke-line" />
          <line x1={sx(0)} x2={sx(0)} y1={PAD} y2={H - PAD} className="stroke-line" />
          <path d={curve} fill="none" className="stroke-ink" strokeWidth={2} />
          <line x1={sx(x - tx)} y1={sy(f(x) - slope * tx)} x2={sx(x + tx)} y2={sy(f(x) + slope * tx)} className="stroke-test" strokeWidth={2} />
          {run.xs.slice(0, k + 1).map((v, i) => <circle key={i} cx={sx(v)} cy={sy(f(v))} r={i === k ? 6 : 3} className={i === k ? 'fill-accent stroke-surface' : 'fill-accent/50'} strokeWidth={2} />)}
        </svg>
        <p className="mt-2 text-center text-xs text-muted">{t('legend')}</p>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-3 gap-2">
            <MetricTile label="x" value={fmtMetric(x)} />
            <MetricTile label="f(x)" value={fmtMetric(f(x))} />
            <MetricTile label="f′(x)" value={fmtMetric(slope)} tone={slope > 0 ? 'test' : 'train'} help={help('metrics', 'slope')} />
          </div>
          <p className="text-sm text-muted">{slope > 0.01 ? t('goLeft') : slope < -0.01 ? t('goRight') : t('flat')}</p>
          {status && <p className={`rounded-lg px-3 py-2 text-sm ${status === 'flat' ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>{t(`status.${status}`, { n: k })}</p>}
        </div>
      </Card>
    </div>
  );
}
