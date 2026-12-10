'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { countParams, predict } from '@/core/nn';
import {
  type DriftConfig, type DriftMetrics, type ExportConfig, type ExportMetrics, type ReproConfig, type ReproMetrics, runDrift, runExport, runRepro,
} from '@/engine/mlops';
import { downloadNotebook } from '@/labs/code/notebook';
import { torchExportNotebook } from '@/labs/code/torch';
import { Card } from '../ui/Card';
import { FieldLabel, Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';

/** On/off setting with a label and help, greyed out when the lab locks it. */
function Toggle({ label, checked, onChange, locked, help }: { label: string; checked: boolean; onChange: (v: boolean) => void; locked?: boolean; help?: Parameters<typeof FieldLabel>[0]['help'] }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <FieldLabel locked={locked} help={help}>{label}</FieldLabel>
      <button type="button" role="switch" aria-checked={checked} aria-label={label} disabled={locked} onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 shrink-0 rounded-full transition disabled:opacity-50 ${checked ? 'bg-accent' : 'bg-line'}`}>
        <span className={`absolute top-0.5 size-4 rounded-full bg-surface shadow transition-all ${checked ? 'left-4.5' : 'left-0.5'}`} />
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- 13.1

export function ReproPlayground(props: Base<ReproConfig, ReproMetrics>) {
  const t = useTranslations('Mlops');
  const tm = useTranslations('Lab.metric');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [result, setResult] = useState<ReturnType<typeof runRepro> | null>(null);

  const run = () => {
    const r = runRepro(cfg, props.seed);
    setResult(r);
    props.onFinish?.(r.metrics);
  };
  const lo = result ? Math.min(...result.runs.map((r) => r.accuracy)) : 0;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Toggle label={t('fixSplit')} checked={cfg.fixSplit} onChange={(v) => set('fixSplit', v)} locked={isLocked('fixSplit')} help={help('fields', 'fixSplit')} />
          <Toggle label={t('fixSeed')} checked={cfg.fixSeed} onChange={(v) => set('fixSeed', v)} locked={isLocked('fixSeed')} help={help('fields', 'fixSeed')} />
          <Slider label={t('runs')} value={cfg.runs} min={1} max={10} step={1} onChange={(v) => set('runs', v)} locked={isLocked('runs')} help={help('fields', 'runs')} />
          <Slider label={t('epochs')} value={cfg.epochs} min={1} max={100} step={1} onChange={(v) => set('epochs', v)} locked={isLocked('epochs')} />
          <button type="button" className={btn} onClick={run}>{t('run')}</button>
        </div>
      </Card>
      <Card title={t('log')}>
        {!result ? <p className="text-sm text-muted">{t('logEmpty')}</p> : (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="py-1 font-medium">{t('colRun')}</th><th className="font-medium">{t('colSplitSeed')}</th><th className="font-medium">{t('colTrainSeed')}</th><th className="font-medium">{t('colAccuracy')}</th>
              </tr>
            </thead>
            <tbody>
              {result.runs.map((r) => (
                <tr key={r.run} className="border-t border-line font-mono text-xs">
                  <td className="py-1.5">#{r.run}</td><td>{r.splitSeed}</td><td>{r.trainSeed}</td>
                  <td>
                    <div className="flex items-center gap-2">
                      <div className="h-2 flex-1 rounded bg-canvas"><div className="h-2 rounded bg-accent" style={{ width: `${Math.max(2, (r.accuracy - Math.min(lo, 0.7)) / (1 - Math.min(lo, 0.7)) * 100)}%` }} /></div>
                      <span className="w-12 text-right">{r.accuracy.toFixed(3)}</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={tm('runs_logged')} value={result ? String(result.metrics.runs_logged) : undefined} help={help('metrics', 'runs_logged')} />
          <MetricTile label={tm('mean_accuracy')} value={fmtMetric(result?.metrics.mean_accuracy)} help={help('metrics', 'mean_accuracy')} />
          <MetricTile label={tm('run_spread')} value={fmtMetric(result?.metrics.run_spread)} help={help('metrics', 'run_spread')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 13.2

export function DriftPlayground(props: Base<DriftConfig, DriftMetrics>) {
  const t = useTranslations('Mlops');
  const tm = useTranslations('Lab.metric');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const result = useMemo(() => runDrift(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(result.metrics), [result, onFinish]);

  const W = 400, H = 140, n = result.weeks.length;
  const x = (w: number) => ((w - 1) / Math.max(1, n - 1)) * (W - 16) + 8;
  const yAcc = (a: number) => H - 8 - ((a - 0.4) / 0.6) * (H - 16);
  const maxDrift = Math.max(3, ...result.weeks.map((w) => w.drift));
  const yDrift = (d: number) => H - 8 - (d / maxDrift) * (H - 16);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('policy')} value={cfg.policy} options={['never', 'scheduled', 'monitor'] as const} format={(v) => t(`policies.${v}`)} onChange={(v) => set('policy', v)} locked={isLocked('policy')} help={help('fields', 'driftPolicy')} />
          {cfg.policy === 'scheduled' && <Slider label={t('every')} value={cfg.every} min={1} max={10} step={1} onChange={(v) => set('every', v)} locked={isLocked('every')} help={help('fields', 'driftEvery')} />}
          {cfg.policy === 'monitor' && <Slider label={t('threshold')} value={cfg.threshold} min={0.1} max={3} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('threshold', v)} locked={isLocked('threshold')} help={help('fields', 'driftThreshold')} />}
          <Slider label={t('weeks')} value={cfg.weeks} min={10} max={40} step={1} onChange={(v) => set('weeks', v)} locked={isLocked('weeks')} />
        </div>
      </Card>
      <Card title={t('timeline')}>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">{t('accuracyLine')}</p>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line" role="img" aria-label={t('accuracyLine')}>
              <polyline fill="none" stroke="var(--color-accent)" strokeWidth={1.5} points={result.weeks.map((w) => `${x(w.week)},${yAcc(w.accuracy)}`).join(' ')} />
              {result.weeks.filter((w) => w.retrained).map((w) => <circle key={w.week} cx={x(w.week)} cy={yAcc(w.accuracy)} r={3.5} fill="var(--color-train)" />)}
            </svg>
          </div>
          <div className="flex flex-col gap-1">
            <p className="text-xs font-medium text-muted">{t('driftLine')}</p>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded border border-line" role="img" aria-label={t('driftLine')}>
              {cfg.policy === 'monitor' && <line x1={0} x2={W} y1={yDrift(cfg.threshold)} y2={yDrift(cfg.threshold)} stroke="var(--color-test)" strokeDasharray="4 4" />}
              {result.weeks.map((w) => <rect key={w.week} x={x(w.week) - 5} width={10} y={yDrift(w.drift)} height={H - 8 - yDrift(w.drift)} rx={2} fill={w.retrained ? 'var(--color-train)' : 'var(--color-accent)'} opacity={0.8} />)}
            </svg>
          </div>
          <p className="text-xs text-muted">{t('retrainMark')}</p>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={tm('avg_accuracy')} value={fmtMetric(result.metrics.avg_accuracy)} help={help('metrics', 'avg_accuracy')} />
          <MetricTile label={tm('retrains')} value={String(result.metrics.retrains)} help={help('metrics', 'retrains')} />
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 13.3

export function ExportPlayground(props: Base<ExportConfig, ExportMetrics>) {
  const t = useTranslations('Mlops');
  const tt = useTranslations('Torch');
  const tm = useTranslations('Lab.metric');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const result = useMemo(() => runExport(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(result.metrics), [result, onFinish]);

  const pairs = result.test.map((p) => [predict(result.net, [p.x1, p.x2]), predict(result.exported, [p.x1, p.x2])] as const);
  const S = 200;

  const download = () => {
    const samples = result.test.slice(0, 8).map((p) => ({ x: [p.x1, p.x2], p: predict(result.exported, [p.x1, p.x2]) }));
    const nb = torchExportNotebook(result.exported, samples, {
      title: tt('title'), intro: tt('exportIntro'), data: tt('data'), model: tt('model'), train: tt('train'), weights: tt('weights'), check: tt('check'), onnx: tt('onnx'),
    });
    downloadNotebook(nb, `archlab-export-${cfg.width}-${cfg.precision}.ipynb`);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Slider label={t('width')} value={cfg.width} min={2} max={16} step={1} onChange={(v) => set('width', v)} locked={isLocked('width')} help={help('fields', 'exportWidth')} />
          <Select label={t('precision')} value={cfg.precision} options={['float32', 'float16', 'int8'] as const} onChange={(v) => set('precision', v)} locked={isLocked('precision')} help={help('fields', 'precision')} />
          <p className="text-xs text-muted">{t('architecture', { w: cfg.width, params: countParams(result.net) })}</p>
          <button type="button" className={btn} onClick={download} title={t('downloadTorchHint')}>{t('downloadTorch')}</button>
          <p className="text-xs leading-relaxed text-muted">{t('downloadTorchHint')}</p>
        </div>
      </Card>
      <Card title={t('compare')}>
        <div className="flex flex-col items-center gap-2">
          <svg viewBox={`0 0 ${S} ${S}`} className="w-full max-w-sm rounded border border-line" role="img" aria-label={t('compare')}>
            <line x1={0} y1={S} x2={S} y2={0} stroke="var(--color-line)" />
            {pairs.map(([a, b], i) => <circle key={i} cx={a * S} cy={S - b * S} r={2.2} fill="var(--color-accent)" opacity={0.6} />)}
          </svg>
          <p className="text-xs text-muted">{t('compareHint')}</p>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-2">
          <MetricTile label={tm('test_accuracy')} value={fmtMetric(result.metrics.test_accuracy)} help={help('metrics', 'testAcc')} />
          <MetricTile label={tm('size_bytes')} value={String(result.metrics.size_bytes)} help={help('metrics', 'size_bytes')} />
          <MetricTile label={tm('export_error')} value={result.metrics.export_error.toExponential(1)} help={help('metrics', 'export_error')} />
        </div>
      </Card>
    </div>
  );
}
