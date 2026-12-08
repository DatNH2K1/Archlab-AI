'use client';
import { useTranslations } from 'next-intl';
import { useEffect, useMemo, useState } from 'react';
import {
  type AttentionConfig, type AttentionMetrics, attentionQuestions, runAttention, runTokenize, samples, sentence, tokenize,
  type TokenizeConfig, type TokenizeMetrics,
} from '@/engine/language';
import { Card } from '../ui/Card';
import { Select, Slider } from '../ui/Controls';
import { fmtMetric, MetricTile } from '../ui/MetricTile';
import { Switch } from '../ui/Switch';

type Base<C, M> = { initialConfig: C; seed: number; locked?: (keyof C)[]; onFinish?: (m: M) => void; onConfigChange?: (cfg: C) => void };

function usePlayground<C extends object, M>({ initialConfig, onConfigChange, locked = [] }: Base<C, M>) {
  const [cfg, setCfg] = useState(initialConfig);
  useEffect(() => onConfigChange?.(cfg), [cfg, onConfigChange]);
  const set = <K extends keyof C>(k: K, v: C[K]) => setCfg((c) => ({ ...c, [k]: v }));
  return { cfg, set, isLocked: (k: keyof C) => locked.includes(k) };
}

const methods = ['char', 'word', 'byte', 'bpe'] as const;
const tokenColors = ['bg-accent/15', 'bg-train/15', 'bg-star/20', 'bg-test/15', 'bg-pos/15'];
const checkBtn = 'rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-40';

// ---------------------------------------------------------------- 9.1

export function TokenizePlayground(props: Base<TokenizeConfig, TokenizeMetrics>) {
  const t = useTranslations('Language');
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runTokenize(cfg), [cfg]);
  // The Vietnamese BPE count is the answer, so it stays hidden until the learner checks a guess.
  const [revealed, setRevealed] = useState(false);
  const hidden = (text: TokenizeConfig['text'], method: TokenizeConfig['method']) => text === 'vi' && method === 'bpe' && !revealed;
  const counts = useMemo(() => Object.fromEntries((['en', 'vi'] as const).map((tx) => [tx, methods.map((m) => tokenize(samples[tx], m, cfg.merges).length)])), [cfg.merges]);
  const check = () => {
    setRevealed(true);
    props.onFinish?.(run.metrics);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Select label={t('text')} value={cfg.text} options={['en', 'vi'] as const} format={(v) => t(`texts.${v}`)} onChange={(v) => set('text', v)} locked={isLocked('text')} />
          <Select label={t('method')} value={cfg.method} options={methods} format={(v) => t(`methods.${v}`)} onChange={(v) => set('method', v)} locked={isLocked('method')} />
          <p className="text-xs leading-relaxed text-muted">{t(`hints.${cfg.method}`, { merges: cfg.merges })}</p>
        </div>
      </Card>
      <Card title={t('tokens')}>
        <div className="flex flex-col gap-3">
          <p className="rounded-lg border border-line bg-canvas px-3 py-2 text-sm">{samples[cfg.text]}</p>
          {hidden(cfg.text, cfg.method) ? (
            <p className="rounded-lg border border-dashed border-line px-3 py-6 text-center text-sm text-muted">{t('hiddenTokens')}</p>
          ) : (
            <div className="flex flex-wrap gap-0.5 font-mono text-sm">
              {run.tokens.map((tok, i) => (
                <span key={i} className={`rounded px-1 py-0.5 whitespace-pre ${tokenColors[i % tokenColors.length]}`}>{tok === ' ' ? '␣' : tok.replace(/^ /, '␣')}</span>
              ))}
            </div>
          )}
          <table className="mt-2 w-full text-sm">
            <thead><tr><th />{methods.map((m) => <th key={m} className="px-2 py-1 text-right text-xs font-medium text-muted">{t(`methodsShort.${m}`)}</th>)}</tr></thead>
            <tbody>
              {(['en', 'vi'] as const).map((tx) => (
                <tr key={tx} className="border-t border-line">
                  <td className="py-1 text-xs text-muted">{t(`texts.${tx}`)}</td>
                  {methods.map((m, i) => <td key={m} className="px-2 py-1 text-right font-mono">{hidden(tx, m) ? '?' : counts[tx]![i]}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      <Card title={t('challenge')}>
        <div className="flex flex-col gap-3">
          <p className="text-sm text-muted">{t('guessPrompt', { merges: cfg.merges })}</p>
          <Slider label={t('guess')} value={cfg.guess} min={0} max={150} step={1} onChange={(v) => { set('guess', v); setRevealed(false); }} locked={isLocked('guess')} />
          <button type="button" onClick={check} disabled={cfg.guess === 0} className={checkBtn}>{t('check')}</button>
          {revealed && (
            <div className="grid grid-cols-2 gap-2">
              <MetricTile label={t('actual')} value={String(run.target)} />
              <MetricTile label={t('error')} value={`${Math.round(run.metrics.guess_error * 100)}%`} tone={run.metrics.guess_error <= 0.05 ? 'train' : 'test'} />
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}

// ---------------------------------------------------------------- 10.1

export function AttentionPlayground(props: Base<AttentionConfig, AttentionMetrics>) {
  const t = useTranslations('Language');
  const { cfg, set, isLocked } = usePlayground(props);
  const run = useMemo(() => runAttention(cfg), [cfg]);
  const [revealed, setRevealed] = useState(false);
  const [focus, setFocus] = useState(attentionQuestions[0]!);
  const answered = cfg.predictions.every((p) => p >= 0);
  const predict = (qi: number, key: number) => {
    set('predictions', cfg.predictions.map((p, i) => (i === qi ? key : p)));
    setRevealed(false);
  };
  const check = () => {
    setRevealed(true);
    props.onFinish?.(run.metrics);
  };
  // Challenge rows stay hidden until checked, so the heatmap does not give the answers away.
  const rowHidden = (q: number) => !revealed && attentionQuestions.includes(q);
  const weights = run.weights[focus]!;

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)_320px]">
      <Card title={t('controls')}>
        <div className="flex flex-col gap-4">
          <Switch checked={cfg.scale} onChange={(v) => set('scale', v)} label={t('scale')} />
          <Slider label={t('temperature')} value={cfg.temperature} min={0.1} max={5} step={0.1} format={(v) => v.toFixed(1)} onChange={(v) => set('temperature', v)} locked={isLocked('temperature')} />
          <Switch checked={cfg.causal} onChange={(v) => set('causal', v)} label={t('causal')} />
          <MetricTile label={t('entropy')} value={fmtMetric(run.metrics.mean_entropy)} />
          <p className="text-xs leading-relaxed text-muted">{t('attentionHint')}</p>
        </div>
      </Card>
      <Card title={t('heatmap')}>
        <div className="flex flex-col gap-3 overflow-x-auto">
          <table className="w-full table-fixed border-separate border-spacing-0.5 text-[10px]">
            <thead>
              <tr><th className="w-16 text-right text-[9px] font-normal text-muted">{t('queryKey')}</th>{sentence.map((w, j) => <th key={j} className="h-14 overflow-visible align-bottom font-normal text-muted"><span className="inline-block origin-bottom-left translate-x-2 -rotate-45 whitespace-nowrap">{w}</span></th>)}</tr>
            </thead>
            <tbody>
              {sentence.map((w, i) => (
                <tr key={i} onClick={() => !rowHidden(i) && setFocus(i)} className={rowHidden(i) ? '' : 'cursor-pointer'}>
                  <th className={`truncate pr-1 text-right font-normal ${focus === i ? 'font-semibold text-accent' : 'text-muted'}`}>{w}</th>
                  {run.weights[i]!.map((v, j) => (
                    <td key={j} className="h-7 rounded text-center font-mono text-[9px]"
                      style={{ background: rowHidden(i) ? 'var(--color-line)' : `color-mix(in oklab, var(--color-accent) ${Math.round(v * 100)}%, transparent)` }}>
                      {rowHidden(i) ? '' : Math.round(v * 100)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {!rowHidden(focus) && (
            <p className="text-sm">
              {t('focusLine', { word: sentence[focus]! })}{' '}
              <span className="font-medium text-accent">{sentence[weights.indexOf(Math.max(...weights))]}</span>
            </p>
          )}
        </div>
      </Card>
      <Card title={t('challenge')}>
        <div className="flex flex-col gap-4">
          <p className="text-sm text-muted">{t('attentionPrompt')}</p>
          {attentionQuestions.map((q, qi) => (
            <div key={q} className="flex flex-col gap-1.5">
              <Select label={t('question', { word: sentence[q]! })} value={cfg.predictions[qi]!}
                options={[-1, ...sentence.map((_, j) => j)]} format={(j) => (j < 0 ? t('pick') : sentence[j]!)} onChange={(v) => predict(qi, v)} />
              {revealed && (
                <span className={`text-xs ${cfg.predictions[qi] === run.answers[qi] ? 'text-train' : 'text-test'}`}>
                  {cfg.predictions[qi] === run.answers[qi] ? t('right') : t('wrong', { word: sentence[run.answers[qi]!]! })}
                </span>
              )}
            </div>
          ))}
          <button type="button" onClick={check} disabled={!answered} className={checkBtn}>{t('check')}</button>
        </div>
      </Card>
    </div>
  );
}
