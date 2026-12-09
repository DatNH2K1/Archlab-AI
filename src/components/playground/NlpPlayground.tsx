'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useRef, useState } from 'react';
import { sample } from '@/core/charmodel';
import { createRng } from '@/core/random';
import { bowSentiment, loadPipeline, reviewTest, SENTIMENT_MODEL, type SentimentConfig, type SentimentMetrics } from '@/engine/transformers';
import { type CharLmConfig, type CharLmMetrics, charTrainer, decode, encode } from '@/engine/charlm';
import {
  analogy, analogyQuestions, type EmbedLabConfig, type EmbedLabMetrics, nearest, runSpam, runWordVectors, type SpamConfig, type SpamMetrics, vocabulary,
} from '@/engine/nlp';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';
import { useHelp } from '../ui/useHelp';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M, curve?: { metric: string; values: number[] }) => void; onConfigChange?: (cfg: C) => void };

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

// ---------------------------------------------------------------- 9.4

const PROMPT = 'the ';

/** Validation bits per character after each epoch, with the n-gram reference line when the model is an RNN. */
function BpcChart({ values, label }: { values: number[]; label: string }) {
  const W = 320, H = 140, lo = 1.5, hi = 4.5;
  const x = (i: number) => 24 + (i / Math.max(1, values.length - 1)) * (W - 32);
  const y = (v: number) => 8 + ((hi - Math.min(hi, Math.max(lo, v))) / (hi - lo)) * (H - 24);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
      {[2, 3, 4].map((v) => <g key={v}><line x1={24} x2={W - 8} y1={y(v)} y2={y(v)} className="stroke-line" /><text x={2} y={y(v) + 3} className="fill-muted text-[9px]">{v}</text></g>)}
      {values.length > 1 && <path d={values.map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join('')} fill="none" className="stroke-accent" strokeWidth={2} />}
    </svg>
  );
}

export function CharLmPlayground(props: Base<CharLmConfig, CharLmMetrics>) {
  const t = useTranslations('Nlp');
  const { help } = useHelp();
  const { cfg, set, isLocked } = usePlayground(props);
  const [metrics, setMetrics] = useState<CharLmMetrics | null>(null);
  const [curve, setCurve] = useState<number[]>([]);
  const [running, setRunning] = useState(false);
  const [text, setText] = useState('');
  const model = useRef<ReturnType<typeof charTrainer>['model'] | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const seed = useRef(0);
  const { onFinish } = props;
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const generate = (m = model.current, temperature = cfg.temperature) => {
    if (!m) return;
    seed.current++;
    setText(PROMPT + decode(sample(m, encode(PROMPT), 160, temperature, createRng(seed.current))));
  };

  const train = () => {
    if (timer.current) clearTimeout(timer.current);
    const tr = charTrainer(cfg, props.seed);
    model.current = tr.model;
    setCurve([]);
    setText('');
    if (tr.done()) {
      const m = tr.metrics();
      setMetrics(m);
      generate(tr.model);
      onFinish?.(m);
      return;
    }
    setRunning(true);
    // One epoch per tick keeps the page responsive and draws the curve as it trains.
    const tick = () => {
      const m = tr.step();
      setMetrics(m);
      setCurve([...tr.curve]);
      if (tr.done()) {
        setRunning(false);
        generate(tr.model);
        onFinish?.(m, { metric: 'val_bpc', values: [...tr.curve] });
      } else timer.current = setTimeout(tick, 0);
    };
    timer.current = setTimeout(tick, 0);
  };
  const stop = () => { if (timer.current) clearTimeout(timer.current); setRunning(false); };
  const change = <K extends keyof CharLmConfig>(k: K, v: CharLmConfig[K]) => { set(k, v); if (k !== 'temperature') { stop(); setMetrics(null); model.current = null; setText(''); setCurve([]); } };
  const rnn = cfg.model === 'rnn';

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_280px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('model')} value={cfg.model} options={['ngram', 'rnn'] as const} format={(v) => t(`charModels.${v}`)} onChange={(v) => change('model', v)} locked={isLocked('model')} />
          {!rnn && <Slider label={t('order')} value={cfg.order} min={1} max={8} step={1} format={(v) => t('orderValue', { n: v, context: v - 1 })} onChange={(v) => change('order', v)} locked={isLocked('order')} help={help('fields', 'order')} />}
          {rnn && <>
            <Slider label={t('hidden')} value={cfg.hidden} min={4} max={64} step={4} onChange={(v) => change('hidden', v)} locked={isLocked('hidden')} />
            <Slider label={t('seqLen')} value={cfg.seqLen} min={2} max={48} step={1} onChange={(v) => change('seqLen', v)} locked={isLocked('seqLen')} help={help('fields', 'seqLen')} />
            <Slider label={t('epochs')} value={cfg.epochs} min={1} max={30} step={1} onChange={(v) => change('epochs', v)} locked={isLocked('epochs')} />
            <Slider label={t('learningRate')} value={cfg.learningRate} min={0.001} max={0.05} step={0.001} format={(v) => v.toFixed(3)} onChange={(v) => change('learningRate', v)} locked={isLocked('learningRate')} />
          </>}
          <p className="text-xs leading-relaxed text-muted">{t(`charHints.${cfg.model}`)}</p>
          <button type="button" onClick={running ? stop : train} className={btn}>{running ? t('stop') : t('train')}</button>
        </div>
      </Card>
      <Card title={t('generated')}>
        <div className="flex flex-col gap-3">
          <p className="min-h-32 rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-sm whitespace-pre-wrap">{text || <span className="text-muted">{t('generatedHint')}</span>}</p>
          <Slider label={t('temperature')} value={cfg.temperature} min={0.1} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => { set('temperature', v); generate(model.current, v); }} help={help('fields', 'samplingTemperature')} />
          <button type="button" disabled={!model.current || running} onClick={() => generate()} className="self-start rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40">{t('regenerate')}</button>
        </div>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-2 gap-2">
            <MetricTile label={t('valBpc')} value={fmtMetric(metrics?.val_bpc)} help={help('metrics', 'val_bpc')} />
            <MetricTile label={t('trainBpc')} value={fmtMetric(metrics?.train_bpc)} help={help('metrics', 'train_bpc')} />
            <MetricTile label={t('params')} value={metrics ? String(metrics.params) : undefined} />
          </div>
          {rnn && <><p className="text-xs font-medium text-muted">{t('curveTitle')}</p><BpcChart values={curve} label={t('curveTitle')} /></>}
          <p className="text-xs leading-relaxed text-muted">{t('bpcHint')}</p>
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 9.5

type Label = { label: string; score: number };

export function SentimentPlayground(props: Base<SentimentConfig, SentimentMetrics>) {
  const t = useTranslations('Nlp');
  const { cfg, set, isLocked } = usePlayground(props);
  const bow = useMemo(() => bowSentiment(), []);
  const [state, setState] = useState<'idle' | 'loading' | 'running' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [probs, setProbs] = useState<number[] | null>(null);
  const [own, setOwn] = useState('Not bad at all.');
  const [ownResult, setOwnResult] = useState<{ bow: number; bert: number | null } | null>(null);
  useEffect(() => { setProbs(null); }, [cfg]);

  const bert = async (texts: string[]) => {
    const clf = await loadPipeline('sentiment-analysis', SENTIMENT_MODEL, setProgress);
    const out: number[] = [];
    for (const s of texts) {
      const [r] = (await clf(s)) as Label[];
      out.push(r!.label === 'POSITIVE' ? r!.score : 1 - r!.score);
    }
    return out;
  };
  const evaluate = async () => {
    try {
      let p: number[];
      if (cfg.model === 'bow') p = reviewTest.map(([s]) => bow(s));
      else { setState('loading'); p = await bert(reviewTest.map(([s]) => s)); }
      setState('idle');
      setProbs(p);
      props.onFinish?.({ test_accuracy: p.filter((v, i) => (v > 0.5 ? 1 : 0) === reviewTest[i]![1]).length / reviewTest.length });
    } catch { setState('error'); }
  };
  const tryOwn = async () => {
    setOwnResult({ bow: bow(own), bert: null });
    try { const [b] = await bert([own]); setOwnResult({ bow: bow(own), bert: b! }); } catch { setState('error'); }
  };
  const acc = probs ? probs.filter((v, i) => (v > 0.5 ? 1 : 0) === reviewTest[i]![1]).length / reviewTest.length : null;
  const pct = (v: number) => `${Math.round(v * 100)}%`;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('model')} value={cfg.model} options={['bow', 'distilbert'] as const} format={(v) => t(`sentimentModels.${v}`)} onChange={(v) => set('model', v)} locked={isLocked('model')} />
          <p className="text-xs leading-relaxed text-muted">{t(`sentimentHints.${cfg.model}`)}</p>
          <button type="button" className={btn} disabled={state === 'loading'} onClick={evaluate}>{t('evaluateReviews')}</button>
          {state === 'loading' && <p className="text-xs text-muted">{t('downloadingModel', { pct: Math.round(progress * 100) })}</p>}
          {state === 'error' && <p className="text-xs text-test">{t('modelError')}</p>}
        </div>
      </Card>
      <Card title={t('testReviews', { n: reviewTest.length })}>
        <ul className="flex max-h-[420px] flex-col gap-1 overflow-y-auto pr-1 text-sm">
          {reviewTest.map(([s, y], i) => {
            const p = probs?.[i];
            const wrong = p !== undefined && (p > 0.5 ? 1 : 0) !== y;
            return (
              <li key={i} className={`flex items-start gap-2 rounded px-2 py-1 ${wrong ? 'bg-test/10' : ''}`}>
                <span className={`mt-0.5 shrink-0 rounded px-1.5 text-[10px] font-medium uppercase ${y ? 'bg-train/15 text-train' : 'bg-test/15 text-test'}`}>{t(y ? 'positive' : 'negative')}</span>
                <span className="flex-1">{s}</span>
                {p !== undefined && <span className={`shrink-0 font-mono text-[10px] ${wrong ? 'text-test' : 'text-muted'}`}>{pct(p)}</span>}
              </li>
            );
          })}
        </ul>
      </Card>
      <Card title={t('results')}>
        <div className="flex flex-col gap-3">
          <MetricTile label={t('testAcc')} value={acc === null ? undefined : fmtMetric(acc)} />
          <p className="text-xs text-muted">{t('probHint')}</p>
          <label className="flex flex-col gap-1 text-xs font-medium text-muted">{t('ownSentence')}
            <textarea value={own} onChange={(e) => setOwn(e.target.value)} rows={2} className="rounded border border-line bg-canvas px-2 py-1 text-sm text-ink outline-none focus:border-accent" />
          </label>
          <button type="button" className="self-start rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas disabled:opacity-40" disabled={!own.trim()} onClick={tryOwn}>{t('compare')}</button>
          {ownResult && <div className="grid grid-cols-2 gap-2">
            <MetricTile label={t('sentimentModels.bow')} value={pct(ownResult.bow)} />
            <MetricTile label={t('sentimentModels.distilbert')} value={ownResult.bert === null ? '…' : pct(ownResult.bert)} />
          </div>}
        </div>
      </Card>
    </div>
  );
}
