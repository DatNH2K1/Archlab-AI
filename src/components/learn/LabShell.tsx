'use client';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { type ReactNode, useCallback, useEffect, useState } from 'react';
import type { ChapterId } from '@/labs/chapters';
import type { CodeExercise } from '@/labs/code/schema';
import { RichText } from '../ui/RichText';
import { GlossaryLinks } from './GlossaryLinks';
import { recordStars, useProgress, useProgressReady } from './progress';
import { Stars } from './Stars';

// CodeMirror and the Python runner load only when the learner opens Code mode.
const CodePanel = dynamic(() => import('../code/CodePanel').then((m) => m.CodePanel), { ssr: false });

export type Neighbor = { id: string; path: string } | null;

const titleKey = (id: string) => `${id.replace('.', '_')}.title`;

/** Best stars for a lab, kept in IndexedDB (FR-S-02). `record` only ever raises the stored value. */
export function useBestStars(labId: string) {
  const best = useProgress()[labId]?.stars ?? 0;
  const record = useCallback((stars: number) => recordStars(labId, stars), [labId]);
  return { best, record };
}

type Props = {
  lab: { id: string; chapter: ChapterId; code?: CodeExercise };
  totalStars: number;
  best: number;
  /** Challenge checklist, shown on the title row. */
  side: ReactNode;
  children: ReactNode;
  prev: Neighbor;
  next: Neighbor;
  /** True when the learner already worked on this lab; the brief then stays closed on arrival. */
  done?: boolean;
  /** Puts the playground back to the lab's starting config; the button is hidden without it. */
  onReset?: () => void;
};

const iconBtn = 'flex size-8 items-center justify-center rounded-lg border border-line bg-surface text-muted transition hover:border-accent/50 hover:text-ink';
const chevron = (d: string) => <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d={d} /></svg>;

/**
 * Full-screen lab workspace: a slim top bar (course link, title, reset, brief, best stars, prev/next),
 * the brief as a dialog that opens on arrival (unless the lab was already worked on), and the playground filling the rest of the screen.
 */
export function LabShell({ lab, totalStars, best, side, children, prev, next, done = false, onReset }: Props) {
  const tl = useTranslations('Labs');
  const t = useTranslations(`Labs.${lab.id.replace('.', '_')}`);
  const tc = useTranslations('Lab');
  const locale = useLocale();
  const ready = useProgressReady();
  // Decided once saved progress is read: open the brief on arrival only for a lab not worked on yet.
  const [mode, setMode] = useState<'play' | 'code'>('play');
  const coded = useProgress()[lab.id]?.coded ?? false;
  const [briefChoice, setShowBrief] = useState<boolean | null>(null);
  const showBrief = briefChoice ?? (ready && !done);
  // Titles start with the lesson number ("3.1 Perceptron…"); the bar shows it as a small label above the name.
  const [, num = '', name = t('title')] = t('title').match(/^(\d+\.\d+)\s+(.*)$/) ?? [];

  useEffect(() => {
    if (!showBrief) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setShowBrief(false);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showBrief]);

  return (
    <div className="fixed inset-0 z-40 flex flex-col bg-canvas">
      <header className="flex h-14 shrink-0 items-center gap-4 border-b border-line bg-surface/80 px-4 backdrop-blur">
        <Link href={`/${locale}/learn/`} className="flex items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 text-sm hover:border-accent/50">
          {chevron('M12 5l-5 5 5 5')}
          <span className="hidden text-muted md:inline">{tc(`chapter.${lab.chapter}`).split(' · ')[0]}</span>
        </Link>
        <div className="flex min-w-0 flex-col leading-tight">
          <span className="text-[10px] font-semibold tracking-wider text-muted uppercase">{tc('lab')} {num}</span>
          <h1 className="truncate text-sm font-semibold">{name}</h1>
        </div>

        {/* The challenge tiers live in the brief only; the bar keeps just the best stars. */}
        <div className="flex-1" />

        {lab.code && (
          <div role="tablist" className="flex shrink-0 rounded-lg border border-line p-0.5 text-sm">
            {(['play', 'code'] as const).map((m) => (
              <button key={m} type="button" role="tab" aria-selected={mode === m} onClick={() => setMode(m)}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1 transition ${mode === m ? 'bg-accent-soft font-medium text-accent' : 'text-muted hover:text-ink'}`}>
                {tc(m === 'play' ? 'modeInteractive' : 'modeCode')}
                {m === 'code' && coded && <span className="text-train" title={tc('codedBadge')}>✓</span>}
              </button>
            ))}
          </div>
        )}

        <div className="flex shrink-0 items-center gap-2">
          {onReset && mode === 'play' && (
            <button type="button" onClick={() => window.confirm(tc('resetConfirm')) && onReset()} className={iconBtn} title={tc('reset')} aria-label={tc('reset')}>
              <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M4 10a6 6 0 1 0 1.8-4.3M4 3v3.5h3.5" /></svg>
            </button>
          )}
          <button type="button" onClick={() => setShowBrief(true)} className="rounded-lg border border-line px-3 py-1.5 text-sm hover:border-accent/50">{tc('brief')}</button>
          <div className="flex items-center gap-2 rounded-lg border border-line px-2.5 py-1.5" title={tc('best')}>
            <Stars value={best} total={totalStars} />
          </div>
          {prev
            ? <Link href={`/${locale}${prev.path}`} className={iconBtn} title={`${tc('prev')}: ${tl(titleKey(prev.id))}`}>{chevron('M12 5l-5 5 5 5')}</Link>
            : <span className={`${iconBtn} opacity-40`}>{chevron('M12 5l-5 5 5 5')}</span>}
          <Link href={`/${locale}${next ? next.path : '/learn/'}`} className={iconBtn} title={next ? `${tc('next')}: ${tl(titleKey(next.id))}` : tc('backToCourse')}>{chevron('M8 5l5 5-5 5')}</Link>
        </div>
      </header>

      <div className="flex min-h-0 flex-1 flex-col overflow-auto">
        {/* Playgrounds may grow with h-full to fill the remaining screen height. */}
        <div className={`flex-1 flex-col p-4 *:flex-1 ${mode === 'play' ? 'flex' : 'hidden'}`}>{children}</div>
        {lab.code && mode === 'code' && ready && <div className="flex flex-1 flex-col p-4 *:flex-1"><CodePanel labId={lab.id} exercise={lab.code} /></div>}
      </div>

      {showBrief && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm" onClick={() => setShowBrief(false)}>
          <div role="dialog" aria-modal aria-labelledby="lab-brief-title" onClick={(e) => e.stopPropagation()}
            className="flex max-h-[85vh] w-full max-w-xl flex-col gap-4 overflow-auto rounded-2xl border border-line bg-raised p-6 shadow-2xl shadow-black/40">
            <div className="flex flex-col gap-1">
              <span className="text-[11px] font-semibold tracking-wider text-accent uppercase">{tc(`chapter.${lab.chapter}`)}</span>
              <h2 id="lab-brief-title" className="text-xl font-semibold tracking-tight">{t('title')}</h2>
            </div>
            {/* raw: KaTeX braces are not ICU placeholders. */}
            <RichText text={t.raw('explain') as string} className="text-[15px] leading-relaxed text-ink/85" />
            <div className="flex flex-col gap-2 rounded-xl border border-line bg-canvas/60 p-3">
              <span className="text-[11px] font-semibold tracking-wider text-muted uppercase">{tc('challenge')}</span>
              {side}
            </div>
            <GlossaryLinks labId={lab.id} />
            <button type="button" onClick={() => setShowBrief(false)} autoFocus
              className="rounded-xl bg-accent px-4 py-2.5 text-sm font-semibold text-white transition hover:opacity-90">{tc('start')}</button>
          </div>
        </div>
      )}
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
