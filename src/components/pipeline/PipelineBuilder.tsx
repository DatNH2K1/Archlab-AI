'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import { datasetNames, defaultStep, type ModelSpec, type Pipeline, pipelineSchema, runPipeline, type Step, type StepKind } from '@/engine/pipeline';
import { downloadNotebook } from '@/labs/code/notebook';
import { sklearnNotebook } from '@/labs/code/sklearn';
import { loadConfig, saveConfig, useProgressReady } from '../learn/progress';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';

const SLOT = 'sandbox:pipeline';
const MAX_STEPS = 6;
const stepKinds: StepKind[] = ['impute', 'onehot', 'scale', 'select'];
const start: Pipeline = { dataset: 'customers', steps: [], model: { kind: 'logistic' } };
const defaultModel = (kind: ModelSpec['kind']): ModelSpec => (kind === 'knn' ? { kind, k: 7 } : kind === 'tree' ? { kind, depth: 4 } : { kind });

const smallBtn = 'rounded-md border border-line px-2 py-0.5 text-xs text-muted transition hover:border-accent/50 hover:text-ink disabled:opacity-30';

/** Pipeline Builder: order preprocessing steps and a model, see what each step does, export it as an sklearn notebook. */
export function PipelineBuilder() {
  const t = useTranslations('Pipeline');
  const ready = useProgressReady();
  const [p, setP] = useState<Pipeline | null>(null);

  // Restore the last pipeline once saved state is loaded; fall back to the start if it no longer parses.
  useEffect(() => {
    if (!ready || p) return;
    const saved = pipelineSchema.safeParse(loadConfig(SLOT));
    setP(saved.success ? saved.data : start);
  }, [ready, p]);
  useEffect(() => { if (p) saveConfig(SLOT, p); }, [p]);

  const run = useMemo(() => (p ? runPipeline(p) : null), [p]);
  if (!p || !run) return <div className="h-96 animate-pulse rounded-xl border border-line bg-surface" />;

  const setSteps = (steps: Step[]) => setP({ ...p, steps });
  const update = (i: number, s: Step) => setSteps(p.steps.map((x, j) => (j === i ? s : x)));
  const move = (i: number, d: -1 | 1) => { const s = p.steps.slice(); [s[i], s[i + d]] = [s[i + d]!, s[i]!]; setSteps(s); };

  const download = () => {
    const nb = sklearnNotebook(p, run, { title: t('nbTitle'), intro: t('nbIntro'), data: t('nbData'), pipeline: t('nbPipeline'), evaluate: t('nbEvaluate') });
    downloadNotebook(nb, `archlab-pipeline-${p.dataset}.ipynb`);
  };

  return (
    <main className="mx-auto flex max-w-7xl flex-col gap-4 px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <h1 className="text-3xl font-semibold tracking-tight">{t('title')}</h1>
          <p className="max-w-3xl text-muted">{t('intro')}</p>
        </div>
        <div className="flex gap-2">
          <button type="button" onClick={() => window.confirm(t('resetConfirm')) && setP(start)} className="rounded-lg border border-line px-3 py-1.5 text-sm hover:border-accent/50">{t('reset')}</button>
          <button type="button" onClick={download} title={t('downloadHint')} className="rounded-lg bg-accent px-4 py-1.5 text-sm font-medium text-white hover:opacity-90">{t('download')}</button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_280px]">
        <div className="flex flex-col gap-3">
          <Card title={t('data')}>
            <div className="grid gap-3 sm:grid-cols-[220px_minmax(0,1fr)]">
              <Select label={t('dataset')} value={p.dataset} options={datasetNames} format={(d) => t(`datasets.${d}.name`)} onChange={(dataset) => setP({ ...p, dataset })} />
              <p className="text-sm text-muted">{t(`datasets.${p.dataset}.desc`)}</p>
            </div>
            <Columns cols={run.stages[0]!.cols} />
          </Card>

          {p.steps.map((s, i) => (
            <Card key={i} title={<span className="flex items-center gap-2"><span className="font-mono text-xs text-muted">{i + 1}</span>{t(`steps.${s.kind}.name`)}</span>}
              aside={
                <span className="flex gap-1">
                  <button type="button" className={smallBtn} disabled={i === 0} onClick={() => move(i, -1)} aria-label={t('moveUp')} title={t('moveUp')}>↑</button>
                  <button type="button" className={smallBtn} disabled={i === p.steps.length - 1} onClick={() => move(i, 1)} aria-label={t('moveDown')} title={t('moveDown')}>↓</button>
                  <button type="button" className={smallBtn} onClick={() => setSteps(p.steps.filter((_, j) => j !== i))} aria-label={t('remove')} title={t('remove')}>✕</button>
                </span>
              }>
              <div className="flex flex-col gap-3">
                <p className="text-sm text-muted">{t(`steps.${s.kind}.desc`)}</p>
                {s.kind === 'impute' && <Select label={t('strategy')} value={s.strategy} options={['mean', 'median'] as const} format={(v) => t(`strategies.${v}`)} onChange={(strategy) => update(i, { ...s, strategy })} />}
                {s.kind === 'scale' && <Select label={t('method')} value={s.method} options={['standard', 'minmax'] as const} format={(v) => t(`methods.${v}`)} onChange={(method) => update(i, { ...s, method })} />}
                {s.kind === 'select' && <Slider label={t('k')} value={s.k} min={1} max={10} step={1} onChange={(k) => update(i, { ...s, k })} />}
                <Columns cols={run.stages[i + 1]!.cols} before={run.stages[i]!.cols} />
              </div>
            </Card>
          ))}

          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-dashed border-line p-3">
            <span className="text-sm text-muted">{t('addStep')}</span>
            {stepKinds.map((k) => (
              <button key={k} type="button" disabled={p.steps.length >= MAX_STEPS} onClick={() => setSteps([...p.steps, defaultStep(k)])}
                className="rounded-lg border border-line bg-surface px-3 py-1 text-sm hover:border-accent/50 disabled:opacity-40">+ {t(`steps.${k}.name`)}</button>
            ))}
          </div>

          <Card title={t('model')}>
            <div className="grid gap-3 sm:grid-cols-2">
              <Select label={t('model')} value={p.model.kind} options={['logistic', 'knn', 'tree'] as const} format={(v) => t(`models.${v}`)} onChange={(kind) => setP({ ...p, model: defaultModel(kind) })} />
              {p.model.kind === 'knn' && <Slider label="k" value={p.model.k} min={1} max={25} step={1} onChange={(k) => setP({ ...p, model: { kind: 'knn', k } })} />}
              {p.model.kind === 'tree' && <Slider label={t('depth')} value={p.model.depth} min={1} max={8} step={1} onChange={(depth) => setP({ ...p, model: { kind: 'tree', depth } })} />}
            </div>
            <p className="mt-3 text-xs text-muted">{t('modelInput', { cols: run.finalCols.join(', ') || '—' })}</p>
          </Card>
        </div>

        <div className="flex flex-col gap-3 lg:sticky lg:top-20 lg:self-start">
          <Card title={t('results')}>
            <div className="flex flex-col gap-2">
              <MetricTile label={t('accuracy')} value={fmtMetric(run.metrics.test_accuracy)} />
              <MetricTile label="F1" value={fmtMetric(run.metrics.f1)} />
              <MetricTile label={t('features')} value={String(run.metrics.features)} />
              <MetricTile label={t('rowsDropped')} value={String(run.metrics.rows_dropped)} tone={run.metrics.rows_dropped ? 'test' : undefined} />
            </div>
          </Card>
          <Card title={t('tipsTitle')}>
            <ul className="flex list-disc flex-col gap-1.5 pl-4 text-xs leading-relaxed text-muted">
              {(['tip1', 'tip2', 'tip3', 'tip4'] as const).map((k) => <li key={k}>{t(k)}</li>)}
            </ul>
          </Card>
        </div>
      </div>
    </main>
  );
}

/** Column chips; with `before`, new columns are highlighted. */
function Columns({ cols, before }: { cols: string[]; before?: string[] }) {
  return (
    <div className="mt-3 flex flex-wrap gap-1">
      {cols.map((c) => (
        <span key={c} className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${before && !before.includes(c) ? 'bg-train/15 text-train' : 'bg-canvas text-muted'}`}>{c}</span>
      ))}
    </div>
  );
}
