'use client';
import { type Remote, wrap } from 'comlink';
import { useTranslations } from 'next-intl';
import { useCallback, useEffect, useRef, useState } from 'react';
import type { Point } from '@/core/data';
import type { NN2DConfig } from '@/engine/config';
import type { EpochMetrics, FinalMetrics, NetworkSnapshot } from '@/engine/train';
import type { TrainerApi } from '@/engine/worker';
import { Card } from '../ui/Card';
import { IconButton, Select, Slider } from '../ui/Controls';
import { Switch } from '../ui/Switch';
import { DecisionBoundary } from '../viz/DecisionBoundary';
import { LossChart } from '../viz/LossChart';
import { NetworkView } from '../viz/NetworkView';
import { DatasetPicker } from './DatasetPicker';

type Props = {
  initialConfig: NN2DConfig;
  seed: number;
  locked?: (keyof NN2DConfig)[];
  onFinish?: (m: FinalMetrics) => void;
};

const pct = (v: number) => `${Math.round(v * 100)}%`;

/** Neural Net 2D playground. Training runs in a Web Worker (FR-T-01); the UI requests one epoch per animation frame. */
export function NNPlayground({ initialConfig, seed, locked = [], onFinish }: Props) {
  const t = useTranslations('Playground');
  const [cfg, setCfg] = useState(initialConfig);
  const [running, setRunning] = useState(false);
  const [data, setData] = useState<{ train: Point[]; test: Point[] }>({ train: [], test: [] });
  const [grid, setGrid] = useState<Float32Array | null>(null);
  const [network, setNetwork] = useState<NetworkSnapshot | null>(null);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [final, setFinal] = useState<FinalMetrics | null>(null);
  const [showTest, setShowTest] = useState(true);
  const api = useRef<Remote<TrainerApi> | null>(null);
  const runningRef = useRef(false);

  useEffect(() => {
    const worker = new Worker(new URL('../../engine/worker.ts', import.meta.url), { type: 'module' });
    api.current = wrap<TrainerApi>(worker);
    return () => worker.terminate();
  }, []);

  const reset = useCallback(async (c: NN2DConfig) => {
    runningRef.current = false;
    setRunning(false);
    if (!api.current) return;
    const r = await api.current.init(c, seed);
    setData({ train: r.train, test: r.test });
    setGrid(r.grid);
    setNetwork(r.network);
    setFinal(r.final);
    setHistory([]);
  }, [seed]);

  useEffect(() => {
    void reset(cfg);
  }, [cfg, reset]);

  const done = !!final && final.epochs >= cfg.epochs;

  const stepOnce = useCallback(async () => {
    if (!api.current) return null;
    const r = await api.current.step(1);
    setHistory((h) => [...h, ...r.history]);
    setGrid(r.grid);
    setNetwork(r.network);
    setFinal(r.final);
    if (r.final.epochs >= cfg.epochs) {
      runningRef.current = false;
      setRunning(false);
      onFinish?.(r.final);
    }
    return r;
  }, [cfg.epochs, onFinish]);

  const loop = useCallback(async () => {
    if (!runningRef.current) return;
    await stepOnce();
    if (runningRef.current) requestAnimationFrame(() => void loop());
  }, [stepOnce]);

  const toggle = () => {
    if (done) return;
    runningRef.current = !runningRef.current;
    setRunning(runningRef.current);
    if (runningRef.current) void loop();
  };

  const isLocked = (k: keyof NN2DConfig) => locked.includes(k);
  // English term for the tooltip; hidden when it would just repeat the label.
  const term = (k: string) => {
    const key = `terms.${k}` as 'terms.learningRate';
    if (!t.has(key)) return undefined;
    const v = t(key);
    return v.toLowerCase() === t(`fields.${k}` as 'fields.dataset').toLowerCase() ? undefined : v;
  };
  const set = <K extends keyof NN2DConfig>(k: K, v: NN2DConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));
  const last = history.at(-1);
  const busy = running;

  return (
    <div className="flex flex-col gap-4">
      <Card>
        <div className="flex flex-wrap items-center gap-x-6 gap-y-4">
          <div className="flex items-center gap-2">
            <IconButton label={t('reset')} onClick={() => void reset(cfg)}>
              <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round"><path d="M4 10a6 6 0 1 0 2-4.5M4 3v3.5h3.5" /></svg>
            </IconButton>
            <IconButton label={running ? t('pause') : t('train')} variant="primary" size="lg" onClick={toggle} disabled={done}>
              {running
                ? <svg viewBox="0 0 20 20" className="size-5 fill-current"><rect x="5" y="4" width="3.5" height="12" rx="1" /><rect x="11.5" y="4" width="3.5" height="12" rx="1" /></svg>
                : <svg viewBox="0 0 20 20" className="ml-0.5 size-5 fill-current"><path d="M6 4.5v11a.8.8 0 0 0 1.2.7l9-5.5a.8.8 0 0 0 0-1.4l-9-5.5A.8.8 0 0 0 6 4.5Z" /></svg>}
            </IconButton>
            <IconButton label={t('step')} onClick={() => void stepOnce()} disabled={running || done}>
              <svg viewBox="0 0 20 20" className="size-4 fill-current"><path d="M4 5v10l8-5-8-5Z" /><rect x="13" y="5" width="2.5" height="10" rx="1" /></svg>
            </IconButton>
          </div>
          <div className="flex flex-col">
            <span className="text-[11px] font-medium tracking-wide text-muted uppercase">{t('epoch')}</span>
            <span className="font-mono text-2xl tabular-nums">{String(final?.epochs ?? 0).padStart(3, '0')}<span className="text-base text-subtle"> / {cfg.epochs}</span></span>
          </div>
          <div className="grid flex-1 grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <Select label={t('fields.learningRate')} hint={term('learningRate')} value={cfg.learningRate} options={[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]} onChange={(v) => set('learningRate', v)} disabled={busy} locked={isLocked('learningRate')} />
            <Select label={t('fields.activation')} hint={term('activation')} value={cfg.activation} options={['relu', 'tanh', 'sigmoid', 'linear'] as const} onChange={(v) => set('activation', v)} disabled={busy} locked={isLocked('activation')} format={(v) => t(`activation.${v}`)} />
            <Select label={t('fields.optimizer')} hint={term('optimizer')} value={cfg.optimizer} options={['sgd', 'momentum', 'adam'] as const} onChange={(v) => set('optimizer', v)} disabled={busy} locked={isLocked('optimizer')} format={(v) => t(`optimizer.${v}`)} />
            <Select label={t('fields.regularization')} hint={term('regularization')} value={cfg.regularization} options={['none', 'l1', 'l2'] as const} onChange={(v) => set('regularization', v)} disabled={busy} locked={isLocked('regularization')} format={(v) => t(`regularization.${v}`)} />
            <Select label={t('fields.regRate')} hint={term('regRate')} value={cfg.regRate} options={[0, 0.001, 0.003, 0.01, 0.03, 0.1]} onChange={(v) => set('regRate', v)} disabled={busy || cfg.regularization === 'none'} locked={isLocked('regRate')} />
            <Select label={t('fields.epochs')} hint={term('epochs')} value={cfg.epochs} options={[25, 50, 100, 200, 500]} onChange={(v) => set('epochs', v)} disabled={busy} locked={isLocked('epochs')} />
          </div>
        </div>
      </Card>

      <div className="grid gap-4 lg:grid-cols-[230px_minmax(0,1fr)_336px]">
        <Card title={t('data')}>
          <div className="flex flex-col gap-5">
            <DatasetPicker value={cfg.dataset} onChange={(d) => set('dataset', d)} disabled={busy || isLocked('dataset')} label={(d) => t(`dataset.${d}`)} />
            <Slider label={t('fields.trainRatio')} hint={term('trainRatio')} value={cfg.trainRatio} min={0.1} max={0.9} step={0.1} format={pct} onChange={(v) => set('trainRatio', v)} disabled={busy} locked={isLocked('trainRatio')} />
            <Slider label={t('fields.noise')} hint={term('noise')} value={cfg.noise} min={0} max={1} step={0.05} format={pct} onChange={(v) => set('noise', v)} disabled={busy} locked={isLocked('noise')} />
            <Slider label={t('fields.batchSize')} hint={term('batchSize')} value={cfg.batchSize} min={1} max={50} step={1} onChange={(v) => set('batchSize', v)} disabled={busy} locked={isLocked('batchSize')} />
          </div>
        </Card>

        <Card
          title={t('hiddenLayersCount', { count: cfg.hiddenLayers.length })}
          aside={
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted">{t('params')}: <span className="font-mono text-ink">{final?.params ?? '–'}</span></span>
              <IconButton size="sm" label={t('addLayer')} disabled={busy || cfg.hiddenLayers.length >= 6 || isLocked('hiddenLayers')} onClick={() => set('hiddenLayers', [...cfg.hiddenLayers, 4])}><span className="text-sm leading-none">+</span></IconButton>
              <IconButton size="sm" label={t('removeLayer')} disabled={busy || !cfg.hiddenLayers.length || isLocked('hiddenLayers')} onClick={() => set('hiddenLayers', cfg.hiddenLayers.slice(0, -1))}><span className="text-sm leading-none">−</span></IconButton>
            </div>
          }
        >
          <NetworkView
            features={cfg.features}
            hiddenLayers={cfg.hiddenLayers}
            activation={cfg.activation}
            snapshot={network}
            disabled={busy}
            featuresLocked={isLocked('features')}
            featureLabel={(f) => t(`feature.${f}`)}
            neuronsLabel={(n) => t('neurons', { count: n })}
            addNeuronLabel={t('addNeuron')}
            removeNeuronLabel={t('removeNeuron')}
            onToggleFeature={(f) => {
              const next = cfg.features.includes(f) ? cfg.features.filter((x) => x !== f) : [...cfg.features, f];
              if (next.length) set('features', next);
            }}
            onNeurons={(l, d) => set('hiddenLayers', cfg.hiddenLayers.map((v, i) => (i === l ? v + d : v)))}
          />
          <p className="mt-3 text-xs text-muted">{t('networkHint')}</p>
        </Card>

        <Card title={t('output')}>
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-3 gap-2">
              <Metric label={t('testLoss')} value={(last?.testLoss ?? final?.test_loss)?.toFixed(3)} tone="test" />
              <Metric label={t('trainLoss')} value={(last?.trainLoss ?? final?.train_loss)?.toFixed(3)} tone="train" />
              <Metric label={t('testAcc')} value={final ? pct(final.test_accuracy) : undefined} />
            </div>
            <DecisionBoundary grid={grid} train={data.train} test={data.test} showTest={showTest} label={t('a11yBoundary')} />
            <Switch checked={showTest} onChange={setShowTest} label={t('showTest')} />
            <LossChart history={history} labels={{ train: t('trainLoss'), test: t('testLoss'), chart: t('a11yLossChart'), epoch: (n) => t('chartEpoch', { n }) }} />
          </div>
        </Card>
      </div>
    </div>
  );
}

function Metric({ label, value, tone }: { label: string; value?: string; tone?: 'train' | 'test' }) {
  const color = tone === 'train' ? 'text-train' : tone === 'test' ? 'text-test' : 'text-ink';
  return (
    <div className="rounded-lg bg-canvas px-2.5 py-2">
      <div title={label} className="min-h-[2lh] text-[10px] leading-tight font-medium tracking-wide text-muted uppercase">{label}</div>
      <div className={`font-mono text-base tabular-nums ${color}`}>{value ?? '–'}</div>
    </div>
  );
}
