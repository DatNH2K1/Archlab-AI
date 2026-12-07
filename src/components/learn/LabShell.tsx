'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { type ReactNode, useCallback, useEffect, useState } from 'react';
import type { ChapterId } from '@/labs/chapters';
import { Stars, progressKey, readProgress } from './Stars';

export type Neighbor = { id: string; path: string } | null;

const titleKey = (id: string) => `${id.replace('.', '_')}.title`;

/** Best stars for a lab, kept in localStorage (FR-S-02). `record` only ever raises the stored value. */
export function useBestStars(labId: string) {
  const [best, setBest] = useState(0);
  useEffect(() => setBest(readProgress()[labId]?.stars ?? 0), [labId]);
  const record = useCallback(
    (stars: number) => {
      const p = readProgress();
      if (stars <= (p[labId]?.stars ?? 0)) return;
      p[labId] = { stars };
      localStorage.setItem(progressKey, JSON.stringify(p));
      setBest(stars);
    },
    [labId],
  );
  return { best, record };
}

type Props = {
  lab: { id: string; chapter: ChapterId };
  totalStars: number;
  best: number;
  /** Right-hand panel next to the explanation, usually the challenge. */
  side: ReactNode;
  children: ReactNode;
  prev: Neighbor;
  next: Neighbor;
};

/** Common lab layout: breadcrumb and title, collapsible explanation, side panel, the lab body, then prev/next links. */
export function LabShell({ lab, totalStars, best, side, children, prev, next }: Props) {
  const tl = useTranslations('Labs');
  const t = useTranslations(`Labs.${lab.id.replace('.', '_')}`);
  const tc = useTranslations('Lab');
  const locale = useLocale();
  const [showExplain, setShowExplain] = useState(false);
  const paragraphs = t('explain').split('\n\n');

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-1">
          <nav className="flex items-center gap-1.5 text-xs text-muted">
            <Link href={`/${locale}/`} className="hover:text-ink">{tc('home')}</Link>
            <span>/</span>
            <Link href={`/${locale}/learn/`} className="hover:text-ink">{tc(`chapter.${lab.chapter}`)}</Link>
          </nav>
          <h1 className="text-2xl font-semibold tracking-tight">{t('title')}</h1>
        </div>
        <div className="flex items-center gap-3 rounded-lg border border-line bg-surface px-3 py-2">
          <span className="text-xs text-muted">{tc('best')}</span>
          <Stars value={best} total={totalStars} />
        </div>
      </div>

      {/* Explanation and challenge share one compact card so the playground stays near the top. */}
      <section className="grid gap-4 rounded-xl border border-line bg-surface p-4 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="flex flex-col gap-2">
          <h2 className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('explain')}</h2>
          <div className={`flex flex-col gap-2 text-sm leading-relaxed text-ink/85 ${showExplain ? '' : 'line-clamp-3'}`}>
            {(showExplain ? paragraphs : paragraphs.slice(0, 1)).map((p, i) => <p key={i}>{p}</p>)}
          </div>
          {paragraphs.length > 1 || paragraphs[0]!.length > 220 ? (
            <button type="button" onClick={() => setShowExplain((v) => !v)} className="self-start text-xs font-medium text-accent hover:underline">
              {showExplain ? tc('less') : tc('more')}
            </button>
          ) : null}
        </div>
        <div className="flex flex-col gap-2 border-line lg:border-l lg:pl-4">
          <h2 className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('challenge')}</h2>
          {side}
        </div>
      </section>

      {children}

      <nav className="flex items-center justify-between gap-3 border-t border-line pt-5 text-sm">
        {prev ? (
          <Link href={`/${locale}${prev.path}`} className="flex flex-col rounded-lg border border-line bg-surface px-4 py-2.5 hover:border-accent/50">
            <span className="text-xs text-muted">← {tc('prev')}</span>
            <span className="font-medium">{tl(titleKey(prev.id))}</span>
          </Link>
        ) : <span />}
        {next ? (
          <Link href={`/${locale}${next.path}`} className="flex flex-col items-end rounded-lg border border-line bg-surface px-4 py-2.5 text-right hover:border-accent/50">
            <span className="text-xs text-muted">{tc('next')} →</span>
            <span className="font-medium">{tl(titleKey(next.id))}</span>
          </Link>
        ) : (
          <Link href={`/${locale}/learn/`} className="rounded-lg border border-line bg-surface px-4 py-2.5 hover:border-accent/50">{tc('backToCourse')} →</Link>
        )}
      </nav>
    </div>
  );
}

/** One star tier row in a challenge list; `ok` is null before the first attempt. */
export function StarTier({ tier, ok, children }: { tier: number; ok: boolean | null; children: ReactNode }) {
  return (
    <li className={`flex items-start gap-2.5 rounded-lg border px-2.5 py-1.5 ${ok ? 'border-train/40 bg-train/5' : ok === false ? 'border-test/30 bg-test/5' : 'border-line'}`}>
      <Stars value={tier} total={tier} size="size-3.5" />
      <div className="flex flex-col gap-0.5 text-[13px]">{children}</div>
    </li>
  );
}
