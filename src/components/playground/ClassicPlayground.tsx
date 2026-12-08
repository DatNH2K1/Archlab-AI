'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { roc } from '@/core/metrics';
import { type ClassicConfig, classicGrid, type ClassicMetrics, trainClassic } from '@/engine/classic';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';
import { DecisionBoundary } from '../viz/DecisionBoundary';

type Model = ClassicConfig['model'];
type Props = { initialConfig: ClassicConfig; seed: number; locked?: (keyof ClassicConfig)[]; models: Model[]; onFinish?: (m: ClassicMetrics) => void; onConfigChange?: (cfg: ClassicConfig) => void };

const pct = (v: number) => `${Math.round(v * 100)}%`;

/**
 * Classic ML on 2D data: k-NN, decision tree, random forest, SVM or logistic regression. Training is instant, so
 * every change retrains and the metrics (and the challenge checklist) update live.
 */
export function ClassicPlayground({ initialConfig, seed, locked = [], models, onFinish, onConfigChange }: Props) {
  const t = useTranslations('Classic');
  const tp = useTranslations('Playground');
  const { help } = useHelp();
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const [showTest, setShowTest] = useState(true);
  const isLocked = (k: keyof ClassicConfig) => locked.includes(k);
  const set = <K extends keyof ClassicConfig>(k: K, v: ClassicConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));

  const run = useMemo(() => trainClassic(cfg, seed), [cfg, seed]);
  const grid = useMemo(() => classicGrid(run.model), [run]);
  const curve = useMemo(() => roc(run.testLabels, run.testScores), [run]);
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);

  const m = run.metrics;
  const c = run.confusion;
  const usesThreshold = cfg.model === 'logistic';
  const fpr = c.fp / Math.max(1, c.fp + c.tn);

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('model')} help={help('fields', 'model')} value={cfg.model} options={models} format={(v) => t(`models.${v}`)} onChange={(v) => set('model', v)} locked={isLocked('model') || models.length < 2} />
          {cfg.model === 'knn' && <Slider label={t('k')} help={help('fields', 'k')} value={cfg.k} min={1} max={50} step={1} onChange={(v) => set('k', v)} locked={isLocked('k')} />}
          {(cfg.model === 'tree' || cfg.model === 'forest') && <Slider label={t('maxDepth')} help={help('fields', 'maxDepth')} value={cfg.maxDepth} min={1} max={10} step={1} onChange={(v) => set('maxDepth', v)} locked={isLocked('maxDepth')} />}
          {cfg.model === 'forest' && <Slider label={t('nTrees')} help={help('fields', 'nTrees')} value={cfg.nTrees} min={1} max={50} step={1} onChange={(v) => set('nTrees', v)} locked={isLocked('nTrees')} />}
          {cfg.model === 'svm' && (
            <>
              <Select label={t('kernel')} help={help('fields', 'kernel')} value={cfg.kernel} options={['linear', 'rbf'] as const} format={(v) => t(`kernels.${v}`)} onChange={(v) => set('kernel', v)} locked={isLocked('kernel')} />
              <Select label="C" help={help('fields', 'C')} value={cfg.C} options={[0.01, 0.1, 0.3, 1, 3, 10, 30, 100]} onChange={(v) => set('C', v)} locked={isLocked('C')} />
              <Select label="γ (gamma)" help={help('fields', 'gamma')} value={cfg.gamma} options={[0.01, 0.05, 0.1, 0.2, 0.5, 1, 2]} onChange={(v) => set('gamma', v)} locked={isLocked('gamma')} disabled={cfg.kernel === 'linear'} />
            </>
          )}
          {cfg.model === 'logistic' && <Select label={t('positiveWeight')} help={help('fields', 'positiveWeight')} value={cfg.positiveWeight} options={[1, 2, 3, 4, 5, 7, 10, 19]} format={(v) => `×${v}`} onChange={(v) => set('positiveWeight', v)} locked={isLocked('positiveWeight')} />}
          {usesThreshold && <Slider label={t('threshold')} help={help('fields', 'threshold')} value={cfg.threshold} min={0.05} max={0.95} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set('threshold', v)} locked={isLocked('threshold')} />}
          <p className="text-xs leading-relaxed text-muted">{t(`hints.${cfg.model}`)}</p>
        </div>
      </Card>

      <Card title={t('boundary')}>
        <div className="flex flex-col items-center gap-3">
          <DecisionBoundary grid={grid} train={run.train} test={run.test} showTest={showTest} label={t('boundary')} size={340} />
          <div className="flex w-full max-w-[340px] items-center justify-between">
            <Switch checked={showTest} onChange={setShowTest} label={tp('showTest')} />
            <span className="text-xs text-muted">{t('dataset', { name: t(`datasets.${cfg.dataset}`) })}</span>
          </div>
        </div>
      </Card>

      <Card title={t('results')}>
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-3 gap-2">
            <MetricTile label={tp('testAcc')} value={pct(m.test_accuracy)} tone="test" help={help('metrics', 'testAcc')} />
            <MetricTile label={t('trainAcc')} value={pct(m.train_accuracy)} tone="train" help={help('metrics', 'train_accuracy')} />
            {cfg.model === 'svm' ? <MetricTile label={t('supportVectors')} value={String(m.support_vectors)} help={help('metrics', 'support_vectors')} />
              : cfg.model === 'tree' || cfg.model === 'forest' ? <MetricTile label={t('depth')} value={String(m.depth)} help={help('metrics', 'depth')} />
              : <MetricTile label="AUC" value={fmtMetric(curve.auc)} help={help('metrics', 'auc')} />}
            <MetricTile label={t('precision')} value={fmtMetric(m.precision)} help={help('metrics', 'precision')} />
            <MetricTile label={t('recall')} value={fmtMetric(m.recall)} help={help('metrics', 'recall')} />
            <MetricTile label="F1" value={fmtMetric(m.f1)} help={help('metrics', 'f1')} />
          </div>
          <ConfusionMatrix c={c} labels={{ title: t('confusion'), actual: t('actual'), predicted: t('predicted'), pos: t('pos'), neg: t('neg') }} />
          {usesThreshold && <RocChart points={curve.points} auc={curve.auc} at={[fpr, m.recall]} label={t('roc')} />}
        </div>
      </Card>
    </div>
  );
}

function ConfusionMatrix({ c, labels }: { c: { tp: number; fp: number; tn: number; fn: number }; labels: { title: string; actual: string; predicted: string; pos: string; neg: string } }) {
  const cell = (n: number, good: boolean, tag: string) => (
    <div className={`flex flex-col items-center rounded-md py-1.5 ${good ? 'bg-train/10' : 'bg-test/10'}`}>
      <span className="font-mono text-base tabular-nums">{n}</span>
      <span className="text-[10px] text-muted">{tag}</span>
    </div>
  );
  return (
    <div className="flex flex-col gap-1.5 text-xs">
      <span className="text-[11px] font-medium tracking-wide text-muted uppercase">{labels.title}</span>
      <div className="grid grid-cols-[auto_1fr_1fr] items-center gap-1.5">
        <span />
        <span className="text-center text-muted">{labels.predicted} {labels.pos}</span>
        <span className="text-center text-muted">{labels.predicted} {labels.neg}</span>
        <span className="text-muted">{labels.actual} {labels.pos}</span>
        {cell(c.tp, true, 'TP')}
        {cell(c.fn, false, 'FN')}
        <span className="text-muted">{labels.actual} {labels.neg}</span>
        {cell(c.fp, false, 'FP')}
        {cell(c.tn, true, 'TN')}
      </div>
    </div>
  );
}

function RocChart({ points, auc, at, label }: { points: [number, number][]; auc: number; at: [number, number]; label: string }) {
  const s = 150, p = 22;
  const x = (v: number) => p + v * (s - p - 4);
  const y = (v: number) => s - p - v * (s - p - 4);
  return (
    <figure className="flex items-center gap-3">
      <svg viewBox={`0 0 ${s} ${s}`} className="w-[150px] shrink-0" role="img" aria-label={label}>
        <rect x={p} y={4} width={s - p - 4} height={s - p - 4} className="fill-none stroke-line" />
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="stroke-line" strokeDasharray="3 2" />
        <path d={points.map(([a, b], i) => `${i ? 'L' : 'M'}${x(a).toFixed(1)},${y(b).toFixed(1)}`).join('')} fill="none" className="stroke-accent" strokeWidth={1.8} />
        <circle cx={x(at[0])} cy={y(at[1])} r={4} className="fill-accent stroke-surface" strokeWidth={1.5} />
        <text x={(p + s) / 2} y={s - 6} textAnchor="middle" className="fill-subtle font-mono text-[8px]">FPR</text>
        <text x={8} y={(s - p) / 2} textAnchor="middle" transform={`rotate(-90 8 ${(s - p) / 2})`} className="fill-subtle font-mono text-[8px]">TPR</text>
      </svg>
      <figcaption className="text-xs text-muted">{label}<br /><span className="font-mono text-ink">AUC = {auc.toFixed(3)}</span></figcaption>
    </figure>
  );
}
