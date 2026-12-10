'use client';
import dynamic from 'next/dynamic';
import { useTranslations } from 'next-intl';
import { Fragment, useCallback, useMemo, useRef, useState } from 'react';
import type { ClassicConfig } from '@/engine/classic';
import type { NN2DConfig } from '@/engine/config';
import type { DescentLabConfig } from '@/engine/descent';
import type { DerivativeConfig, ExploreConfig, MatrixConfig, SamplingConfig } from '@/engine/foundations';
import type { RegressionConfig } from '@/engine/regression';
import type { AttentionConfig, TokenizeConfig } from '@/engine/language';
import type { DecomposeConfig, ForecastConfig } from '@/engine/timeseries';
import type { AnomalyConfig, ClusterConfig, EmbedConfig, PcaConfig } from '@/engine/unsupervised';
import type { AdversarialConfig, CnnConfig, ConvolveConfig, DetectConfig, PixelsConfig, TransferConfig } from '@/engine/vision';
import type { KeywordConfig, SpectroConfig, WaveConfig } from '@/engine/audio';
import type { CharLmConfig } from '@/engine/charlm';
import type { EmbedLabConfig, SpamConfig } from '@/engine/nlp';
import type { GestureConfig, PoseConfig } from '@/engine/mediapipe';
import type { SquatConfig } from '@/engine/pose';
import type { SentimentConfig, WhisperConfig } from '@/engine/transformers';
import type { AeConfig } from '@/engine/autoencoder';
import type { AlignmentConfig } from '@/engine/alignment';
import type { FinetuneConfig, GptConfig } from '@/engine/gpt';
import type { QuantConfig, TextSamplingConfig as TextSamplingConfig } from '@/engine/llm';
import type { PromptConfig } from '@/engine/prompting';
import type { RagConfig } from '@/engine/rag';
import type { DiffusionConfig, GanConfig } from '@/engine/generative2d';
import type { MotionConfig } from '@/engine/video';
import type { BanditConfig, PgConfig, QlearnConfig } from '@/engine/rl';
import type { DriftConfig, ExportConfig, ReproConfig } from '@/engine/mlops';
import { type Metrics, passes, scoreStars } from '@/labs/evaluate';
import type { MetricLab } from '@/labs/schema';
import { DescentPlayground } from '../playground/DescentPlayground';
import { DerivativePlayground } from '../playground/foundations/DerivativePlayground';
import { NNPlayground } from '../playground/NNPlayground';
import { InfoTip } from '../ui/InfoTip';
import { HintPanel } from './HintPanel';
import { fmtMetric } from '../ui/MetricTile';
import { useHelp } from '../ui/useHelp';
import { LabShell, type Neighbor, StarTier, useBestStars } from './LabShell';
import { recordRun, restoreConfig, type Run, saveConfig, useProgressReady } from './progress';

// Live playgrounds train their model while rendering. Server (Node) and browser floating-point math can differ in
// the last digit, enough to change an SVM or a tree and break hydration, so they render on the client only.
const placeholder = () => <div className="h-[420px] animate-pulse rounded-xl border border-line bg-surface" />;
const ClassicPlayground = dynamic(() => import('../playground/ClassicPlayground').then((m) => m.ClassicPlayground), { ssr: false, loading: placeholder });
const MatrixPlayground = dynamic(() => import('../playground/foundations/MatrixPlayground').then((m) => m.MatrixPlayground), { ssr: false, loading: placeholder });
const SamplingPlayground = dynamic(() => import('../playground/foundations/SamplingPlayground').then((m) => m.SamplingPlayground), { ssr: false, loading: placeholder });
const ExplorePlayground = dynamic(() => import('../playground/foundations/ExplorePlayground').then((m) => m.ExplorePlayground), { ssr: false, loading: placeholder });
const ClusterPlayground = dynamic(() => import('../playground/UnsupervisedPlayground').then((m) => m.ClusterPlayground), { ssr: false, loading: placeholder });
const PcaPlayground = dynamic(() => import('../playground/UnsupervisedPlayground').then((m) => m.PcaPlayground), { ssr: false, loading: placeholder });
const EmbedPlayground = dynamic(() => import('../playground/UnsupervisedPlayground').then((m) => m.EmbedPlayground), { ssr: false, loading: placeholder });
const AnomalyPlayground = dynamic(() => import('../playground/UnsupervisedPlayground').then((m) => m.AnomalyPlayground), { ssr: false, loading: placeholder });
const DecomposePlayground = dynamic(() => import('../playground/TimeSeriesPlayground').then((m) => m.DecomposePlayground), { ssr: false, loading: placeholder });
const ForecastPlayground = dynamic(() => import('../playground/TimeSeriesPlayground').then((m) => m.ForecastPlayground), { ssr: false, loading: placeholder });
const TokenizePlayground = dynamic(() => import('../playground/LanguagePlayground').then((m) => m.TokenizePlayground), { ssr: false, loading: placeholder });
const AttentionPlayground = dynamic(() => import('../playground/LanguagePlayground').then((m) => m.AttentionPlayground), { ssr: false, loading: placeholder });
const PixelsPlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.PixelsPlayground), { ssr: false, loading: placeholder });
const ConvolvePlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.ConvolvePlayground), { ssr: false, loading: placeholder });
const CnnPlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.CnnPlayground), { ssr: false, loading: placeholder });
const InspectPlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.InspectPlayground), { ssr: false, loading: placeholder });
const TransferPlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.TransferPlayground), { ssr: false, loading: placeholder });
const DetectPlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.DetectPlayground), { ssr: false, loading: placeholder });
const AdversarialPlayground = dynamic(() => import('../playground/VisionPlayground').then((m) => m.AdversarialPlayground), { ssr: false, loading: placeholder });
const WavePlayground = dynamic(() => import('../playground/AudioPlayground').then((m) => m.WavePlayground), { ssr: false, loading: placeholder });
const SpectroPlayground = dynamic(() => import('../playground/AudioPlayground').then((m) => m.SpectroPlayground), { ssr: false, loading: placeholder });
const MotionPlayground = dynamic(() => import('../playground/VideoPlayground').then((m) => m.MotionPlayground), { ssr: false, loading: placeholder });
const SpamPlayground = dynamic(() => import('../playground/NlpPlayground').then((m) => m.SpamPlayground), { ssr: false, loading: placeholder });
const WordVecPlayground = dynamic(() => import('../playground/NlpPlayground').then((m) => m.WordVecPlayground), { ssr: false, loading: placeholder });
const CharLmPlayground = dynamic(() => import('../playground/NlpPlayground').then((m) => m.CharLmPlayground), { ssr: false, loading: placeholder });
const PoseCamPlayground = dynamic(() => import('../playground/PosePlayground').then((m) => m.PoseCamPlayground), { ssr: false, loading: placeholder });
const SquatPlayground = dynamic(() => import('../playground/PosePlayground').then((m) => m.SquatPlayground), { ssr: false, loading: placeholder });
const GesturePlayground = dynamic(() => import('../playground/PosePlayground').then((m) => m.GesturePlayground), { ssr: false, loading: placeholder });
const KeywordPlayground = dynamic(() => import('../playground/AudioPlayground').then((m) => m.KeywordPlayground), { ssr: false, loading: placeholder });
const WhisperPlayground = dynamic(() => import('../playground/AudioPlayground').then((m) => m.WhisperPlayground), { ssr: false, loading: placeholder });
const SentimentPlayground = dynamic(() => import('../playground/NlpPlayground').then((m) => m.SentimentPlayground), { ssr: false, loading: placeholder });
const LlmGptPlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.GptPlayground), { ssr: false, loading: placeholder });
const LlmSamplingPlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.SamplingPlayground), { ssr: false, loading: placeholder });
const LlmFinetunePlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.FinetunePlayground), { ssr: false, loading: placeholder });
const LlmQuantPlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.QuantPlayground), { ssr: false, loading: placeholder });
const LlmPromptPlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.PromptPlayground), { ssr: false, loading: placeholder });
const LlmRagPlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.RagPlayground), { ssr: false, loading: placeholder });
const LlmAlignmentPlayground = dynamic(() => import('../playground/LlmPlayground').then((m) => m.AlignmentPlayground), { ssr: false, loading: placeholder });
const AePlayground = dynamic(() => import('../playground/GenerativePlayground').then((m) => m.AePlayground), { ssr: false, loading: placeholder });
const GanPlayground = dynamic(() => import('../playground/GenerativePlayground').then((m) => m.GanPlayground), { ssr: false, loading: placeholder });
const DiffusionPlayground = dynamic(() => import('../playground/GenerativePlayground').then((m) => m.DiffusionPlayground), { ssr: false, loading: placeholder });
const BanditPlayground = dynamic(() => import('../playground/RlPlayground').then((m) => m.BanditPlayground), { ssr: false, loading: placeholder });
const QlearnPlayground = dynamic(() => import('../playground/RlPlayground').then((m) => m.QlearnPlayground), { ssr: false, loading: placeholder });
const PgPlayground = dynamic(() => import('../playground/RlPlayground').then((m) => m.PgPlayground), { ssr: false, loading: placeholder });
const ReproPlayground = dynamic(() => import('../playground/MlopsPlayground').then((m) => m.ReproPlayground), { ssr: false, loading: placeholder });
const DriftPlayground = dynamic(() => import('../playground/MlopsPlayground').then((m) => m.DriftPlayground), { ssr: false, loading: placeholder });
const ExportPlayground = dynamic(() => import('../playground/MlopsPlayground').then((m) => m.ExportPlayground), { ssr: false, loading: placeholder });
const RegressionPlayground = dynamic(() => import('../playground/RegressionPlayground').then((m) => m.RegressionPlayground), { ssr: false, loading: placeholder });

/** Help keys for the NN metrics predate the generic naming; every other metric uses its own name. */
const legacyHelpKey: Record<string, string> = { test_accuracy: 'testAcc', test_loss: 'testLoss', train_loss: 'trainLoss', params: 'params', epochs: 'epochsUsed' };

/** Lab scored on the final metrics of a playground run: challenge checklist plus the lab's playground. */
export function LabView({ lab, prev, next }: { lab: MetricLab; prev: Neighbor; next: Neighbor }) {
  const tc = useTranslations('Lab');
  const [result, setResult] = useState<Metrics | null>(null);
  const { best, record } = useBestStars(lab.id);
  const { help, infoLabel } = useHelp();

  // Live playgrounds report on every change, so "no stars yet" would show before the learner did anything, and
  // their runs are saved with a button instead of on every slider move.
  const live = ['regression', 'classic', 'matrix', 'sampling', 'cluster', 'pca', 'embed', 'anomaly', 'decompose', 'forecast', 'pixels', 'convolve', 'inspect', 'detect', 'adversarial', 'wave', 'motion', 'spam', 'squat', 'quant', 'drift', 'export'].includes(lab.playground);
  const configRef = useRef<unknown>(null);
  const [saved, setSaved] = useState(false);
  const save = useCallback((m: Metrics, curve?: Run['curve']) => {
    recordRun({ labId: lab.id, config: (configRef.current ?? lab.initialConfig) as Record<string, unknown>, metrics: m as Record<string, number>, stars: scoreStars(lab, m), curve });
  }, [lab]);
  const onFinish = useCallback((m: Metrics, curve?: Run['curve']) => {
    setResult(m);
    setSaved(false);
    record(scoreStars(lab, m));
    if (!live) save(m, curve);
  }, [lab, record, live, save]);

  const stars = result ? scoreStars(lab, result) : 0;
  const ready = useProgressReady();
  // Read the saved config once IndexedDB is loaded; the playground mounts only then, so it starts from it.
  // Bumped by the reset button: the playground remounts from the lab's starting config and saves that over the old one.
  const [resets, setResets] = useState(0);
  // Set when the learner loads the model solution from the hints; the playground then remounts with it.
  const [useSolution, setUseSolution] = useState(false);
  const initialConfig = useMemo(() => (useSolution ? lab.solution : ready && resets === 0 ? restoreConfig(lab.id, lab.initialConfig, lab.locked as string[]) : lab.initialConfig), [ready, resets, lab, useSolution]);
  // "Worked on" means stars earned or a config changed from the start; just opening the lab saves the start config.
  const done = useMemo(() => best > 0 || (ready && JSON.stringify(restoreConfig(lab.id, lab.initialConfig, lab.locked as string[])) !== JSON.stringify(lab.initialConfig)), [best, ready, lab]);
  const reset = useCallback(() => {
    setResult(null);
    setUseSolution(false);
    setResets((n) => n + 1);
  }, []);
  const loadSolution = useCallback(() => {
    setResult(null);
    setUseSolution(true);
    setResets((n) => n + 1);
  }, []);
  const onConfigChange = useCallback((cfg: unknown) => { configRef.current = cfg; saveConfig(lab.id, cfg); }, [lab.id]);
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
      {result && live && (
        <button type="button" disabled={saved} onClick={() => { save(result); setSaved(true); }}
          className="self-start rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-50">
          {saved ? tc('runSaved') : tc('saveRun')}
        </button>
      )}
      <HintPanel lab={lab} onSolution={loadSolution} />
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
      {lab.playground === 'cluster' && <ClusterPlayground {...props} initialConfig={initialConfig as ClusterConfig} locked={lab.locked as (keyof ClusterConfig)[]} algorithms={lab.algorithms} />}
      {lab.playground === 'pca' && <PcaPlayground {...props} initialConfig={initialConfig as PcaConfig} locked={lab.locked as (keyof PcaConfig)[]} />}
      {lab.playground === 'embed' && <EmbedPlayground {...props} initialConfig={initialConfig as EmbedConfig} locked={lab.locked as (keyof EmbedConfig)[]} />}
      {lab.playground === 'anomaly' && <AnomalyPlayground {...props} initialConfig={initialConfig as AnomalyConfig} locked={lab.locked as (keyof AnomalyConfig)[]} />}
      {lab.playground === 'decompose' && <DecomposePlayground {...props} initialConfig={initialConfig as DecomposeConfig} locked={lab.locked as (keyof DecomposeConfig)[]} />}
      {lab.playground === 'forecast' && <ForecastPlayground {...props} initialConfig={initialConfig as ForecastConfig} locked={lab.locked as (keyof ForecastConfig)[]} models={lab.models} />}
      {lab.playground === 'tokenize' && <TokenizePlayground {...props} initialConfig={initialConfig as TokenizeConfig} locked={lab.locked as (keyof TokenizeConfig)[]} />}
      {lab.playground === 'attention' && <AttentionPlayground {...props} initialConfig={initialConfig as AttentionConfig} locked={lab.locked as (keyof AttentionConfig)[]} />}
      {lab.playground === 'pixels' && <PixelsPlayground {...props} initialConfig={initialConfig as PixelsConfig} locked={lab.locked as (keyof PixelsConfig)[]} />}
      {lab.playground === 'convolve' && <ConvolvePlayground {...props} initialConfig={initialConfig as ConvolveConfig} locked={lab.locked as (keyof ConvolveConfig)[]} />}
      {lab.playground === 'cnn' && <CnnPlayground {...props} initialConfig={initialConfig as CnnConfig} locked={lab.locked as (keyof CnnConfig)[]} />}
      {lab.playground === 'inspect' && <InspectPlayground {...props} initialConfig={initialConfig as CnnConfig} locked={lab.locked as (keyof CnnConfig)[]} />}
      {lab.playground === 'transfer' && <TransferPlayground {...props} initialConfig={initialConfig as TransferConfig} locked={lab.locked as (keyof TransferConfig)[]} />}
      {lab.playground === 'detect' && <DetectPlayground {...props} initialConfig={initialConfig as DetectConfig} locked={lab.locked as (keyof DetectConfig)[]} />}
      {lab.playground === 'adversarial' && <AdversarialPlayground {...props} initialConfig={initialConfig as AdversarialConfig} locked={lab.locked as (keyof AdversarialConfig)[]} />}
      {lab.playground === 'wave' && <WavePlayground {...props} initialConfig={initialConfig as WaveConfig} locked={lab.locked as (keyof WaveConfig)[]} />}
      {lab.playground === 'spectro' && <SpectroPlayground {...props} initialConfig={initialConfig as SpectroConfig} locked={lab.locked as (keyof SpectroConfig)[]} />}
      {lab.playground === 'motion' && <MotionPlayground {...props} initialConfig={initialConfig as MotionConfig} locked={lab.locked as (keyof MotionConfig)[]} />}
      {lab.playground === 'spam' && <SpamPlayground {...props} initialConfig={initialConfig as SpamConfig} locked={lab.locked as (keyof SpamConfig)[]} />}
      {lab.playground === 'wordvec' && <WordVecPlayground {...props} initialConfig={initialConfig as EmbedLabConfig} locked={lab.locked as (keyof EmbedLabConfig)[]} />}
      {lab.playground === 'charlm' && <CharLmPlayground {...props} initialConfig={initialConfig as CharLmConfig} locked={lab.locked as (keyof CharLmConfig)[]} />}
      {lab.playground === 'posecam' && <PoseCamPlayground {...props} initialConfig={initialConfig as PoseConfig} locked={lab.locked as (keyof PoseConfig)[]} />}
      {lab.playground === 'squat' && <SquatPlayground {...props} initialConfig={initialConfig as SquatConfig} locked={lab.locked as (keyof SquatConfig)[]} />}
      {lab.playground === 'gesture' && <GesturePlayground {...props} initialConfig={initialConfig as GestureConfig} locked={lab.locked as (keyof GestureConfig)[]} />}
      {lab.playground === 'keyword' && <KeywordPlayground {...props} initialConfig={initialConfig as KeywordConfig} locked={lab.locked as (keyof KeywordConfig)[]} />}
      {lab.playground === 'whisper' && <WhisperPlayground {...props} initialConfig={initialConfig as WhisperConfig} locked={lab.locked as (keyof WhisperConfig)[]} />}
      {lab.playground === 'sentiment' && <SentimentPlayground {...props} initialConfig={initialConfig as SentimentConfig} locked={lab.locked as (keyof SentimentConfig)[]} />}
      {(lab.playground === 'gptarch' || lab.playground === 'gpttrain' || lab.playground === 'gptscale') && <LlmGptPlayground {...props} mode={lab.playground === 'gptarch' ? 'architecture' : lab.playground === 'gptscale' ? 'scaling' : 'train'} initialConfig={initialConfig as GptConfig} locked={lab.locked as (keyof GptConfig)[]} />}
      {lab.playground === 'textsampling' && <LlmSamplingPlayground {...props} initialConfig={initialConfig as TextSamplingConfig} locked={lab.locked as (keyof TextSamplingConfig)[]} />}
      {(lab.playground === 'finetune' || lab.playground === 'lora') && <LlmFinetunePlayground {...props} lora={lab.playground === 'lora'} initialConfig={initialConfig as FinetuneConfig} locked={lab.locked as (keyof FinetuneConfig)[]} />}
      {lab.playground === 'quant' && <LlmQuantPlayground {...props} initialConfig={initialConfig as QuantConfig} locked={lab.locked as (keyof QuantConfig)[]} />}
      {lab.playground === 'prompting' && <LlmPromptPlayground {...props} initialConfig={initialConfig as PromptConfig} locked={lab.locked as (keyof PromptConfig)[]} />}
      {lab.playground === 'rag' && <LlmRagPlayground {...props} initialConfig={initialConfig as RagConfig} locked={lab.locked as (keyof RagConfig)[]} />}
      {lab.playground === 'alignment' && <LlmAlignmentPlayground {...props} initialConfig={initialConfig as AlignmentConfig} locked={lab.locked as (keyof AlignmentConfig)[]} />}
      {lab.playground === 'autoencoder' && <AePlayground {...props} initialConfig={initialConfig as AeConfig} locked={lab.locked as (keyof AeConfig)[]} />}
      {lab.playground === 'gan' && <GanPlayground {...props} initialConfig={initialConfig as GanConfig} locked={lab.locked as (keyof GanConfig)[]} />}
      {lab.playground === 'diffusion' && <DiffusionPlayground {...props} initialConfig={initialConfig as DiffusionConfig} locked={lab.locked as (keyof DiffusionConfig)[]} />}
      {lab.playground === 'bandit' && <BanditPlayground {...props} initialConfig={initialConfig as BanditConfig} locked={lab.locked as (keyof BanditConfig)[]} />}
      {lab.playground === 'qlearn' && <QlearnPlayground {...props} initialConfig={initialConfig as QlearnConfig} locked={lab.locked as (keyof QlearnConfig)[]} />}
      {lab.playground === 'pg' && <PgPlayground {...props} initialConfig={initialConfig as PgConfig} locked={lab.locked as (keyof PgConfig)[]} />}
      {lab.playground === 'repro' && <ReproPlayground {...props} initialConfig={initialConfig as ReproConfig} locked={lab.locked as (keyof ReproConfig)[]} />}
      {lab.playground === 'drift' && <DriftPlayground {...props} initialConfig={initialConfig as DriftConfig} locked={lab.locked as (keyof DriftConfig)[]} />}
      {lab.playground === 'export' && <ExportPlayground {...props} initialConfig={initialConfig as ExportConfig} locked={lab.locked as (keyof ExportConfig)[]} />}
      </Fragment>}
    </LabShell>
  );
}
