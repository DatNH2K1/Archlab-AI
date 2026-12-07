'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { useEffect, useState } from 'react';
import type { z } from 'zod';
import type { FinalMetrics } from '@/engine/train';
import { passes, scoreStars } from '@/labs/evaluate';
import type { labSchema } from '@/labs/schema';
import { NNPlayground } from '../playground/NNPlayground';
import { InfoTip } from '../ui/InfoTip';
import { useHelp } from '../ui/useHelp';

const metricHelpKey = { test_accuracy: 'testAcc', test_loss: 'testLoss', train_loss: 'trainLoss', params: 'params', epochs: 'epochsUsed' } as const;

type Lab = z.output<typeof labSchema>;
const storageKey = 'archlab-ai.progress';

function Stars({ value, total, size = 'size-5' }: { value: number; total: number; size?: string }) {
  const t = useTranslations('Lab');
  return (
    <span className="flex gap-0.5" role="img" aria-label={t('starsAria', { value, total })}>
      {Array.from({ length: total }, (_, i) => (
        <svg key={i} viewBox="0 0 20 20" className={`${size} ${i < value ? 'fill-star' : 'fill-line'}`}>
          <path d="M10 1.8l2.5 5.2 5.7.8-4.1 4 1 5.6L10 14.7l-5.1 2.7 1-5.6-4.1-4 5.7-.8z" />
        </svg>
      ))}
    </span>
  );
}

/** Lab screen: explanation, challenge checklist and playground; best stars are saved to localStorage (FR-S-02). */
export function LabView({ lab }: { lab: Lab }) {
  const t = useTranslations(`Labs.${lab.id.replace('.', '_')}`);
  const tc = useTranslations('Lab');
  const locale = useLocale();
  const [result, setResult] = useState<FinalMetrics | null>(null);
  const [best, setBest] = useState(0);
  const [showExplain, setShowExplain] = useState(true);
  const { help, infoLabel } = useHelp();

  useEffect(() => {
    const p = JSON.parse(localStorage.getItem(storageKey) ?? '{}');
    setBest(p[lab.id]?.stars ?? 0);
  }, [lab.id]);

  const onFinish = (m: FinalMetrics) => {
    setResult(m);
    const stars = scoreStars(lab, m);
    if (stars > best) {
      const p = JSON.parse(localStorage.getItem(storageKey) ?? '{}');
      p[lab.id] = { stars };
      localStorage.setItem(storageKey, JSON.stringify(p));
      setBest(stars);
    }
  };

  const stars = result ? scoreStars(lab, result) : 0;
  const paragraphs = t('explain').split('\n\n');

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <nav className="flex items-center gap-1.5 text-xs text-muted">
            <Link href={`/${locale}/`} className="hover:text-ink">{tc('home')}</Link>
            <span>/</span>
            <span>{tc(`chapter.${lab.chapter}`)}</span>
          </nav>
          <h1 className="text-2xl font-semibold tracking-tight">{t('title')}</h1>
        </div>
        <div className="flex items-center gap-3 rounded-lg border border-line bg-surface px-3 py-2">
          <span className="text-xs text-muted">{tc('best')}</span>
          <Stars value={best} total={lab.stars.length} />
        </div>
      </div>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
        <section className="rounded-xl border border-line bg-surface">
          <button type="button" onClick={() => setShowExplain((v) => !v)} className="flex w-full items-center justify-between px-5 py-3 text-left">
            <span className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('explain')}</span>
            <svg viewBox="0 0 20 20" className={`size-4 fill-muted transition ${showExplain ? 'rotate-180' : ''}`}><path d="M5 7.5l5 5 5-5z" /></svg>
          </button>
          {showExplain && (
            <div className="flex flex-col gap-3 px-5 pb-5 text-[15px] leading-relaxed text-ink/85">
              {paragraphs.map((p, i) => <p key={i}>{p}</p>)}
            </div>
          )}
        </section>

        <section className="flex flex-col gap-3 rounded-xl border border-line bg-surface p-4">
          <h2 className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('challenge')}</h2>
          <ol className="flex flex-col gap-2">
            {lab.stars.map((tier, i) => {
              const ok = result ? tier.every((c) => passes(c, result)) && stars > i : null;
              return (
                <li key={i} className={`flex items-start gap-3 rounded-lg border px-3 py-2 ${ok ? 'border-train/40 bg-train/5' : ok === false ? 'border-test/30 bg-test/5' : 'border-line'}`}>
                  <Stars value={i + 1} total={i + 1} size="size-3.5" />
                  <div className="flex flex-col gap-0.5 text-sm">
                    {tier.map((c) => (
                      <span key={c.metric} className="flex flex-wrap items-center gap-1">
                        {tc(`metric.${c.metric}`)}
                        <InfoTip help={help('metrics', metricHelpKey[c.metric])} label={infoLabel(tc(`metric.${c.metric}`))} />
                        <span className="font-mono">{c.op === '>=' ? '≥' : '≤'} {c.value}</span>
                        {result && <span className={`ml-2 font-mono text-xs ${passes(c, result) ? 'text-train' : 'text-test'}`}>({Number(result[c.metric].toFixed(3))})</span>}
                      </span>
                    ))}
                  </div>
                </li>
              );
            })}
          </ol>
          {result && (
            <p className={`rounded-lg px-3 py-2 text-sm font-medium ${stars ? 'bg-train/10 text-train' : 'bg-test/10 text-test'}`}>
              {stars ? tc('result', { stars, total: lab.stars.length }) : tc('tryAgain')}
            </p>
          )}
        </section>
      </div>

      <NNPlayground initialConfig={lab.initialConfig} seed={lab.seed} locked={lab.locked} onFinish={onFinish} />
    </div>
  );
}
