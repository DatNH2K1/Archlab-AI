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
  const [showExplain, setShowExplain] = useState(true);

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

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
        <section className="rounded-xl border border-line bg-surface">
          <button type="button" onClick={() => setShowExplain((v) => !v)} className="flex w-full items-center justify-between px-5 py-3 text-left">
            <span className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('explain')}</span>
            <svg viewBox="0 0 20 20" className={`size-4 fill-muted transition ${showExplain ? 'rotate-180' : ''}`}><path d="M5 7.5l5 5 5-5z" /></svg>
          </button>
          {showExplain && (
            <div className="flex flex-col gap-3 px-5 pb-5 text-[15px] leading-relaxed text-ink/85">
              {t('explain').split('\n\n').map((p, i) => <p key={i}>{p}</p>)}
            </div>
          )}
        </section>
        <section className="flex flex-col gap-3 rounded-xl border border-line bg-surface p-4">
          <h2 className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('challenge')}</h2>
          {side}
        </section>
      </div>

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
    <li className={`flex items-start gap-3 rounded-lg border px-3 py-2 ${ok ? 'border-train/40 bg-train/5' : ok === false ? 'border-test/30 bg-test/5' : 'border-line'}`}>
      <Stars value={tier} total={tier} size="size-3.5" />
      <div className="flex flex-col gap-0.5 text-sm">{children}</div>
    </li>
  );
}
