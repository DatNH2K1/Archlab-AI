'use client';
import dynamic from 'next/dynamic';
import { useTranslations } from 'next-intl';
import { Fragment, useCallback, useMemo, useState } from 'react';
import type { ClassicConfig } from '@/engine/classic';
import type { NN2DConfig } from '@/engine/config';
import type { DescentLabConfig } from '@/engine/descent';
import type { DerivativeConfig, ExploreConfig, MatrixConfig, SamplingConfig } from '@/engine/foundations';
import type { RegressionConfig } from '@/engine/regression';
import { type Metrics, passes, scoreStars } from '@/labs/evaluate';
import type { MetricLab } from '@/labs/schema';
import { DescentPlayground } from '../playground/DescentPlayground';
import { DerivativePlayground } from '../playground/foundations/DerivativePlayground';
import { NNPlayground } from '../playground/NNPlayground';
import { InfoTip } from '../ui/InfoTip';
import { fmtMetric } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';
import { LabShell, type Neighbor, StarTier, useBestStars } from './LabShell';
import { loadConfig, saveConfig, useProgressReady } from './progress';

// Live playgrounds train their model while rendering. Server (Node) and browser floating-point math can differ in
// the last digit, enough to change an SVM or a tree and break hydration, so they render on the client only.
const placeholder = () => <div className="h-[420px] animate-pulse rounded-xl border border-line bg-surface" />;
const ClassicPlayground = dynamic(() => import('../playground/ClassicPlayground').then((m) => m.ClassicPlayground), { ssr: false, loading: placeholder });
const MatrixPlayground = dynamic(() => import('../playground/foundations/MatrixPlayground').then((m) => m.MatrixPlayground), { ssr: false, loading: placeholder });
const SamplingPlayground = dynamic(() => import('../playground/foundations/SamplingPlayground').then((m) => m.SamplingPlayground), { ssr: false, loading: placeholder });
const ExplorePlayground = dynamic(() => import('../playground/foundations/ExplorePlayground').then((m) => m.ExplorePlayground), { ssr: false, loading: placeholder });
const RegressionPlayground = dynamic(() => import('../playground/RegressionPlayground').then((m) => m.RegressionPlayground), { ssr: false, loading: placeholder });

/** Help keys for the NN metrics predate the generic naming; every other metric uses its own name. */
const legacyHelpKey: Record<string, string> = { test_accuracy: 'testAcc', test_loss: 'testLoss', train_loss: 'trainLoss', params: 'params', epochs: 'epochsUsed' };

/**
 * Starting config for a lab: the one saved last time, keeping only keys of the lab's config whose type still matches
 * (configs can change between versions), with locked keys always taken from the lab.
 */
function restoreConfig(lab: MetricLab): MetricLab['initialConfig'] {
  const base = lab.initialConfig as Record<string, unknown>;
  const saved = loadConfig<Record<string, unknown>>(lab.id);
  if (!saved || typeof saved !== 'object') return lab.initialConfig;
  const locked = new Set<string>(lab.locked as string[]);
  const merged = { ...base };
  for (const key of Object.keys(base)) {
    if (!locked.has(key) && key in saved && typeof saved[key] === typeof base[key] && Array.isArray(saved[key]) === Array.isArray(base[key])) merged[key] = saved[key];
  }
  return merged as MetricLab['initialConfig'];
}

/** Lab scored on the final metrics of a playground run: challenge checklist plus the lab's playground. */
export function LabView({ lab, prev, next }: { lab: MetricLab; prev: Neighbor; next: Neighbor }) {
  const tc = useTranslations('Lab');
  const [result, setResult] = useState<Metrics | null>(null);
  const { best, record } = useBestStars(lab.id);
  const { help, infoLabel } = useHelp();

  const onFinish = useCallback((m: Metrics) => {
    setResult(m);
    record(scoreStars(lab, m));
  }, [lab, record]);

  const stars = result ? scoreStars(lab, result) : 0;
  // Live playgrounds report on every change, so "no stars yet" would show before the learner did anything.
  const live = ['regression', 'classic', 'matrix', 'sampling'].includes(lab.playground);
  const ready = useProgressReady();
  // Read the saved config once IndexedDB is loaded; the playground mounts only then, so it starts from it.
  // Bumped by the reset button: the playground remounts from the lab's starting config and saves that over the old one.
  const [resets, setResets] = useState(0);
  const initialConfig = useMemo(() => (ready && resets === 0 ? restoreConfig(lab) : lab.initialConfig), [ready, resets, lab]);
  // "Worked on" means stars earned or a config changed from the start; just opening the lab saves the start config.
  const done = useMemo(() => best > 0 || (ready && JSON.stringify(restoreConfig(lab)) !== JSON.stringify(lab.initialConfig)), [best, ready, lab]);
  const reset = useCallback(() => {
    setResult(null);
    setResets((n) => n + 1);
  }, []);
  const onConfigChange = useCallback((cfg: unknown) => saveConfig(lab.id, cfg), [lab.id]);
  const props = { seed: lab.seed, onFinish, onConfigChange } as const;
  // The generic lab schema loses the key type of `locked`; each playground narrows it back below.

  const side = (
    <>
      <ol className="flex flex-wrap gap-2">
        {lab.stars.map((tier, i) => (
          <StarTier key={i} tier={i + 1} ok={result ? tier.every((c) => passes(c, result)) && stars > i : null}>
            {tier.map((c) => (
              <span key={c.metric} className="flex flex-wrap items-center gap-1">
                {tc(`metric.${c.metric}`)}
                <InfoTip help={help('metrics', legacyHelpKey[c.metric] ?? c.metric)} label={infoLabel(tc(`metric.${c.metric}`))} />
                <span className="font-mono">{c.op === '>=' ? '≥' : '≤'} {c.value}</span>
                {result && <span className={`ml-2 font-mono text-xs ${passes(c, result) ? 'text-train' : 'text-test'}`}>({fmtMetric(result[c.metric])})</span>}
              </span>
            ))}
          </StarTier>
        ))}
      </ol>
      {result && (stars > 0 || !live) && (
        <p className={`rounded-lg px-3 py-1.5 text-sm font-medium ${stars ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>
          {stars ? tc('result', { stars, total: lab.stars.length }) : tc('tryAgain')}
        </p>
      )}
    </>
  );

  return (
    <LabShell lab={lab} totalStars={lab.stars.length} best={best} side={side} prev={prev} next={next} done={done} onReset={reset}>
      {!ready && placeholder()}
      {ready && <Fragment key={resets}>
      {lab.playground === 'nn2d' && <NNPlayground {...props} initialConfig={initialConfig as NN2DConfig} locked={lab.locked as (keyof NN2DConfig)[]} />}
      {lab.playground === 'regression' && <RegressionPlayground {...props} initialConfig={initialConfig as RegressionConfig} locked={lab.locked as (keyof RegressionConfig)[]} />}
      {lab.playground === 'descent' && <DescentPlayground {...props} initialConfig={initialConfig as DescentLabConfig} locked={lab.locked as (keyof DescentLabConfig)[]} />}
      {lab.playground === 'classic' && <ClassicPlayground {...props} initialConfig={initialConfig as ClassicConfig} locked={lab.locked as (keyof ClassicConfig)[]} models={lab.models} />}
      {lab.playground === 'matrix' && <MatrixPlayground {...props} initialConfig={initialConfig as MatrixConfig} locked={lab.locked as (keyof MatrixConfig)[]} />}
      {lab.playground === 'derivative' && <DerivativePlayground {...props} initialConfig={initialConfig as DerivativeConfig} locked={lab.locked as (keyof DerivativeConfig)[]} />}
      {lab.playground === 'sampling' && <SamplingPlayground {...props} initialConfig={initialConfig as SamplingConfig} locked={lab.locked as (keyof SamplingConfig)[]} />}
      {lab.playground === 'explore' && <ExplorePlayground {...props} initialConfig={initialConfig as ExploreConfig} locked={lab.locked as (keyof ExploreConfig)[]} />}
      </Fragment>}
    </LabShell>
  );
}
