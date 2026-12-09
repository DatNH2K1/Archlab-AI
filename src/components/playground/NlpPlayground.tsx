'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import {
  analogy, analogyQuestions, type EmbedLabConfig, type EmbedLabMetrics, nearest, runSpam, runWordVectors, type SpamConfig, type SpamMetrics, vocabulary,
} from '@/engine/nlp';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const btn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';

// ---------------------------------------------------------------- 9.2

export function SpamPlayground(props: Base<SpamConfig, SpamMetrics>) {
  const t = useTranslations('Nlp');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runSpam(cfg, props.seed), [cfg, props.seed]);
  const { onFinish } = props;
  useEffect(() => onFinish?.(run.metrics), [run, onFinish]);
  // Mistakes first, so the learner sees what the filter gets wrong.
  const rows = run.test.map((m, i) => ({ ...m, pred: run.pred[i]!, score: run.scores[i]! })).sort((a, b) => Number(a.pred === a.spam) - Number(b.pred === b.spam));
  const top = [...run.weights].sort((a, b) => b.weight - a.weight).slice(0, 12);

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_260px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Switch checked={cfg.lowercase} onChange={(v) => set('lowercase', v)} label={t('lowercase')} />
          <Switch checked={cfg.stopwords} onChange={(v) => set('stopwords', v)} label={t('stopwords')} />
          <Select label={t('weighting')} value={cfg.weighting} options={['binary', 'count', 'tfidf'] as const} format={(v) => t(`weightings.${v}`)} onChange={(v) => set('weighting', v)} locked={isLocked('weighting')} help={help('fields', 'weighting')} />
          <Select label={t('model')} value={cfg.model} options={['centroid', 'nb'] as const} format={(v) => t(`models.${v}`)} onChange={(v) => set('model', v)} locked={isLocked('model')} help={help('fields', 'textModel')} />
          <Slider label={t('threshold')} value={cfg.threshold} min={-5} max={5} step={0.5} format={(v) => v.toFixed(1)} onChange={(v) => set('threshold', v)} locked={isLocked('threshold')} help={help('fields', 'threshold')} />
          <p className="text-xs leading-relaxed text-muted">{t(`hints.${cfg.model}`)}</p>
        </div>
      </Card>
      <Card title={t('testMessages', { n: rows.length })}>
        <ul className="flex max-h-[420px] flex-col gap-1 overflow-y-auto pr-1 text-sm">
          {rows.map((m, i) => (
            <li key={i} className={`flex items-start gap-2 rounded px-2 py-1 ${m.pred === m.spam ? '' : 'bg-test/10'}`}>
              <span className={`mt-0.5 shrink-0 rounded px-1.5 text-[10px] font-medium uppercase ${m.pred ? 'bg-test/15 text-test' : 'bg-train/15 text-train'}`}>{m.pred ? t('spam') : t('ham')}</span>
              <span className="flex-1">{m.text}</span>
              {m.pred !== m.spam && <span className="shrink-0 text-[10px] text-test">{t(m.spam ? 'missed' : 'falseAlarm')}</span>}
            </li>
          ))}
        </ul>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-2 gap-2">
            <MetricTile label="F1" value={fmtMetric(run.metrics.f1)} help={help('metrics', 'f1')} />
            <MetricTile label={t('vocab')} value={String(run.metrics.vocab_size)} help={help('metrics', 'vocab_size')} />
            <MetricTile label={t('precision')} value={fmtMetric(run.metrics.precision)} />
            <MetricTile label={t('recall')} value={fmtMetric(run.metrics.recall)} />
          </div>
          <div>
            <p className="mb-1 text-xs font-medium text-muted">{t('topWords')}</p>
            <div className="flex flex-wrap gap-1 font-mono text-xs">
              {top.map((w) => <span key={w.word} className="rounded bg-test/10 px-1.5 py-0.5">{w.word}</span>)}
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 9.3

export function WordVecPlayground(props: Base<EmbedLabConfig, EmbedLabMetrics>) {
  const t = useTranslations('Nlp');
  const { cfg, set } = usePlayground(props);
  const run = useMemo(() => runWordVectors(cfg), [cfg]);
  const [focus, setFocus] = useState('king');
  const [abc, setAbc] = useState<[string, string, string]>(['cat', 'cats', 'dog']);
  const [revealed, setRevealed] = useState(false);
  const near = useMemo(() => nearest(run.E, focus), [run.E, focus]);
  const result = useMemo(() => analogy(run.E, ...abc), [run.E, abc]);
  const answer = (i: number, w: string) => { set('answers', cfg.answers.map((a, k) => (k === i ? w : a))); setRevealed(false); };
  const check = () => { setRevealed(true); props.onFinish?.(run.metrics); };

  const W = 420, H = 320;
  const xs = run.map.map((p) => p[0]!), ys = run.map.map((p) => p[1]!);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const px = (v: number) => 30 + ((v - x0) / (x1 - x0 || 1)) * (W - 60);
  const py = (v: number) => 20 + ((v - y0) / (y1 - y0 || 1)) * (H - 40);
  const highlight = new Set([focus, ...near.map((n) => n.word)]);

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_300px_300px]">
      <Card title={t('map')}>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={t('map')}>
          {vocabulary.map((w, i) => (
            <g key={w} onClick={() => setFocus(w)} className="cursor-pointer">
              <circle cx={px(run.map[i]![0]!)} cy={py(run.map[i]![1]!)} r={w === focus ? 5 : 3} className={highlight.has(w) ? 'fill-accent' : 'fill-muted'} />
              <text x={px(run.map[i]![0]!) + 5} y={py(run.map[i]![1]!) - 4} className={`text-[10px] ${highlight.has(w) ? 'fill-ink font-medium' : 'fill-muted'}`}>{w}</text>
            </g>
          ))}
        </svg>
        <p className="mt-2 text-xs text-muted">{t('mapHint')}</p>
      </Card>
      <Card title={t('tools')}>
        <div className="flex flex-col gap-4">
          <Select label={t('nearestTo')} value={focus} options={vocabulary} onChange={setFocus} />
          <ol className="flex flex-col gap-0.5 font-mono text-xs">
            {near.map((n) => <li key={n.word} className="flex justify-between"><span>{n.word}</span><span className="text-muted">{n.sim.toFixed(2)}</span></li>)}
          </ol>
          <p className="text-xs text-muted">{t('analogyHint')}</p>
          <div className="grid grid-cols-3 gap-1.5">
            {abc.map((w, i) => <Select key={i} label={['a', 'b', 'c'][i]!} value={w} options={vocabulary} onChange={(v) => setAbc((cur) => cur.map((x, k) => (k === i ? v : x)) as [string, string, string])} />)}
          </div>
          <p className="font-mono text-xs">{t('analogyLine', { a: abc[0], b: abc[1], c: abc[2] })}</p>
          <ol className="flex flex-col gap-0.5 font-mono text-xs">
            {result.map((n, i) => <li key={n.word} className={`flex justify-between ${i === 0 ? 'font-semibold text-accent' : ''}`}><span>{n.word}</span><span className="text-muted">{n.sim.toFixed(2)}</span></li>)}
          </ol>
        </div>
      </Card>
      <Card title={t('challenge')}>
        <div className="flex flex-col gap-4">
          <p className="text-sm text-muted">{t('analogyPrompt')}</p>
          {analogyQuestions.map(([a, b, c], i) => (
            <div key={i} className="flex flex-col gap-1.5">
              <Select label={t('question', { a, b, c })} value={cfg.answers[i]!} options={['', ...vocabulary]} format={(w) => w || t('pick')} onChange={(v) => answer(i, v)} />
              {revealed && <span className={`text-xs ${cfg.answers[i] === run.truth[i] ? 'text-train' : 'text-test'}`}>{cfg.answers[i] === run.truth[i] ? t('right') : t('wrong')}</span>}
            </div>
          ))}
          <button type="button" onClick={check} disabled={cfg.answers.some((a) => !a)} className={btn}>{t('check')}</button>
        </div>
      </Card>
    </div>
  );
}
