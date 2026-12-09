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
import { type Help, InfoTip } from '../ui/InfoTip';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';
import { DecisionBoundary } from '../viz/DecisionBoundary';
import { LossChart } from '../viz/LossChart';
import { NetworkView } from '../viz/NetworkView';
import { DatasetPicker } from './DatasetPicker';

type Props = {
  initialConfig: NN2DConfig;
  seed: number;
  locked?: (keyof NN2DConfig)[];
  onFinish?: (m: FinalMetrics, curve?: { metric: string; values: number[] }) => void;
  onConfigChange?: (cfg: NN2DConfig) => void;
};

const pct = (v: number) => `${Math.round(v * 100)}%`;

/** Neural Net 2D playground. Training runs in a Web Worker (FR-T-01); the UI requests one epoch per animation frame. */
export function NNPlayground({ initialConfig, seed, locked = [], onFinish, onConfigChange }: Props) {
  const t = useTranslations('Playground');
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const [running, setRunning] = useState(false);
  const [data, setData] = useState<{ train: Point[]; test: Point[] }>({ train: [], test: [] });
  const [grid, setGrid] = useState<Float32Array | null>(null);
  const [network, setNetwork] = useState<NetworkSnapshot | null>(null);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const historyRef = useRef<EpochMetrics[]>([]);
  historyRef.current = history;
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
      onFinish?.(r.final, { metric: 'test_loss', values: [...historyRef.current, ...r.history].map((h) => h.testLoss) });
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
  const { help, infoLabel } = useHelp();
  const set = <K extends keyof NN2DConfig>(k: K, v: NN2DConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));
  const last = history.at(-1);
  const busy = running;
  // The decision map fills the results column, whatever width the screen gives it.
  const outBox = useRef<HTMLDivElement>(null);
  const [boundarySize, setBoundarySize] = useState(300);
  useEffect(() => {
    const el = outBox.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setBoundarySize(Math.max(200, Math.floor(e!.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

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
          <div className="grid flex-1 grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
            <Select label={t('fields.learningRate')} help={help('fields', 'learningRate')} value={cfg.learningRate} options={[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]} onChange={(v) => set('learningRate', v)} disabled={busy} locked={isLocked('learningRate')} />
            <Select label={t('fields.activation')} help={help('fields', 'activation')} value={cfg.activation} options={['relu', 'tanh', 'sigmoid', 'linear'] as const} onChange={(v) => set('activation', v)} disabled={busy} locked={isLocked('activation')} format={(v) => t(`activation.${v}`)} />
            <Select label={t('fields.init')} help={help('fields', 'init')} value={cfg.init} options={['auto', 'small', 'large'] as const} onChange={(v) => set('init', v)} disabled={busy} locked={isLocked('init')} format={(v) => t(`init.${v}`)} />
            <Select label={t('fields.optimizer')} help={help('fields', 'optimizer')} value={cfg.optimizer} options={['sgd', 'momentum', 'adam'] as const} onChange={(v) => set('optimizer', v)} disabled={busy} locked={isLocked('optimizer')} format={(v) => t(`optimizer.${v}`)} />
            <Select label={t('fields.regularization')} help={help('fields', 'regularization')} value={cfg.regularization} options={['none', 'l1', 'l2'] as const} onChange={(v) => set('regularization', v)} disabled={busy} locked={isLocked('regularization')} format={(v) => t(`regularization.${v}`)} />
            <Select label={t('fields.regRate')} help={help('fields', 'regRate')} value={cfg.regRate} options={[0, 0.001, 0.003, 0.01, 0.03, 0.1]} onChange={(v) => set('regRate', v)} disabled={busy || cfg.regularization === 'none'} locked={isLocked('regRate')} />
            <Select label={t('fields.epochs')} help={help('fields', 'epochs')} value={cfg.epochs} options={[25, 50, 100, 200, 500]} onChange={(v) => set('epochs', v)} disabled={busy} locked={isLocked('epochs')} />
          </div>
        </div>
      </Card>

      <div className="grid flex-1 gap-4 lg:grid-cols-[230px_minmax(0,1fr)_336px] 2xl:grid-cols-[260px_minmax(0,1fr)_440px]">
        {/* Data settings and the loss curve share the narrow left column so no column is left half empty. */}
        <div className="flex min-w-0 flex-col gap-4">
        <Card title={<TitleWithHelp title={t('data')} help={help('fields', 'dataset')} label={infoLabel(t('data'))} />}>
          <div className="flex flex-col gap-5">
            {/* A lab that fixes the dataset only needs its name, not the full picker. */}
            {isLocked('dataset')
              ? <span className="rounded-md bg-canvas px-2.5 py-1.5 text-sm font-medium">{t(`dataset.${cfg.dataset}`)}</span>
              : <DatasetPicker value={cfg.dataset} onChange={(d) => set('dataset', d)} disabled={busy} label={(d) => t(`dataset.${d}`)} />}
            <Slider label={t('fields.trainRatio')} help={help('fields', 'trainRatio')} value={cfg.trainRatio} min={0.1} max={0.9} step={0.1} format={pct} onChange={(v) => set('trainRatio', v)} disabled={busy} locked={isLocked('trainRatio')} />
            <Slider label={t('fields.noise')} help={help('fields', 'noise')} value={cfg.noise} min={0} max={1} step={0.05} format={pct} onChange={(v) => set('noise', v)} disabled={busy} locked={isLocked('noise')} />
            <Slider label={t('fields.batchSize')} help={help('fields', 'batchSize')} value={cfg.batchSize} min={1} max={50} step={1} onChange={(v) => set('batchSize', v)} disabled={busy} locked={isLocked('batchSize')} />
          </div>
        </Card>
        <Card title={t('lossCurve')} className="flex-1">
          <div className="flex h-full items-center justify-center">
            <LossChart history={history} width={196} height={130} labels={{ train: t('trainLoss'), test: t('testLoss'), chart: t('a11yLossChart'), epoch: (n) => t('chartEpoch', { n }) }} />
          </div>
        </Card>
        </div>

        <Card
          title={<TitleWithHelp title={t('hiddenLayersCount', { count: cfg.hiddenLayers.length })} help={help('fields', 'hiddenLayers')} label={infoLabel(t('fields.hiddenLayers'))} />}
          aside={
            <div className="flex items-center gap-2">
              <span className="flex items-center gap-1 text-xs text-muted">{t('params')}: <span className="font-mono text-ink">{final?.params ?? '–'}</span><InfoTip help={help('metrics', 'params')} label={infoLabel(t('params'))} /></span>
              <IconButton size="sm" label={t('addLayer')} disabled={busy || cfg.hiddenLayers.length >= 6 || isLocked('hiddenLayers')} onClick={() => set('hiddenLayers', [...cfg.hiddenLayers, 4])}><span className="text-sm leading-none">+</span></IconButton>
              <IconButton size="sm" label={t('removeLayer')} disabled={busy || !cfg.hiddenLayers.length || isLocked('hiddenLayers')} onClick={() => set('hiddenLayers', cfg.hiddenLayers.slice(0, -1))}><span className="text-sm leading-none">−</span></IconButton>
            </div>
          }
        >
          <div className="flex h-full flex-col">
          <div className="flex flex-1 flex-col items-center justify-center">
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
          </div>
          {/* Legend docked to the card bottom instead of floating under the diagram. */}
          <footer className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-line pt-3 text-xs text-muted">
            {isLocked('features') && (
              <span className="flex items-center gap-1.5">
                <svg aria-hidden viewBox="0 0 16 16" className="size-3 fill-subtle"><path d="M5 7V5a3 3 0 1 1 6 0v2h.5A1.5 1.5 0 0 1 13 8.5v5a1.5 1.5 0 0 1-1.5 1.5h-7A1.5 1.5 0 0 1 3 13.5v-5A1.5 1.5 0 0 1 4.5 7H5Zm1.5 0h3V5a1.5 1.5 0 0 0-3 0v2Z" /></svg>
                {t('featuresLocked')}
              </span>
            )}
            <span className="flex items-center gap-1.5"><InfoTip help={help('fields', 'features')} label={infoLabel(t('fields.features'))} />{t('networkHint')}</span>
          </footer>
          </div>
        </Card>

        <Card title={t('output')} aside={<Switch checked={showTest} onChange={setShowTest} label={t('showTest')} />}>
          <div ref={outBox} className="flex flex-col gap-3">
            <div className="grid grid-cols-3 gap-2">
              <Metric label={t('testLoss')} value={(last?.testLoss ?? final?.test_loss)?.toFixed(3)} tone="test" help={help('metrics', 'testLoss')} />
              <Metric label={t('trainLoss')} value={(last?.trainLoss ?? final?.train_loss)?.toFixed(3)} tone="train" help={help('metrics', 'trainLoss')} />
              <Metric label={t('testAcc')} value={final ? pct(final.test_accuracy) : undefined} help={help('metrics', 'testAcc')} />
            </div>
            <DecisionBoundary grid={grid} train={data.train} test={data.test} showTest={showTest} size={boundarySize} label={t('a11yBoundary')} />
          </div>
        </Card>
      </div>
    </div>
  );
}

function Metric({ label, value, tone, help }: { label: string; value?: string; tone?: 'train' | 'test'; help: Help }) {
  const { infoLabel } = useHelp();
  const color = tone === 'train' ? 'text-train' : tone === 'test' ? 'text-test' : 'text-ink';
  return (
    <div className="rounded-lg bg-canvas px-2.5 py-2">
      <div className="flex min-h-[2lh] items-start justify-between gap-1 text-[10px] leading-tight font-medium tracking-wide text-muted uppercase">
        <span>{label}</span>
        <InfoTip help={help} label={infoLabel(label)} />
      </div>
      <div className={`font-mono text-base tabular-nums ${color}`}>{value ?? '–'}</div>
    </div>
  );
}

function TitleWithHelp({ title, help, label }: { title: string; help: Help; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      {title}
      <InfoTip help={help} label={label} />
    </span>
  );
}
