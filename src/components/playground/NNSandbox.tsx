'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { Fragment, useCallback, useMemo, useState } from 'react';
import type { NN2DConfig } from '@/engine/config';
import { restoreConfig, saveConfig, useProgressReady } from '../learn/progress';
import { NNPlayground } from './NNPlayground';

/** Saved-config slot of the free playground, next to the per-lab slots. */
const SLOT = 'sandbox:nn';

const iconBtn = 'flex size-8 items-center justify-center rounded-lg border border-line bg-surface text-muted transition hover:border-accent/50 hover:text-ink';

/** Free neural-net playground in the same full-screen workspace as the labs; its config is saved and can be reset. */
export function NNSandbox({ defaultConfig }: { defaultConfig: NN2DConfig }) {
  const t = useTranslations('Playground');
  const tc = useTranslations('Lab');
  const locale = useLocale();
  const ready = useProgressReady();
  // Bumped by the reset button: the playground remounts from the default config and saves that over the old one.
  const [resets, setResets] = useState(0);
  const initialConfig = useMemo(() => (ready && resets === 0 ? restoreConfig(SLOT, defaultConfig) : defaultConfig), [ready, resets, defaultConfig]);
  const onConfigChange = useCallback((cfg: NN2DConfig) => saveConfig(SLOT, cfg), []);

  return (
    <div className="fixed inset-0 z-40 flex flex-col bg-canvas">
      <header className="flex h-14 shrink-0 items-center gap-4 border-b border-line bg-surface/80 px-4 backdrop-blur">
        <Link href={`/${locale}/`} className={iconBtn} aria-label={tc('home')} title={tc('home')}>
          <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M12 5l-5 5 5 5" /></svg>
        </Link>
        <div className="flex min-w-0 flex-col leading-tight">
          <h1 className="truncate text-sm font-semibold">{t('title')}</h1>
          <span className="hidden truncate text-xs text-muted md:block">{t('subtitle')}</span>
        </div>
        <div className="flex-1" />
        <button type="button" onClick={() => window.confirm(t('resetConfirm')) && setResets((n) => n + 1)} className={iconBtn} title={tc('reset')} aria-label={tc('reset')}>
          <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M4 10a6 6 0 1 0 1.8-4.3M4 3v3.5h3.5" /></svg>
        </button>
      </header>
      <div className="flex min-h-0 flex-1 flex-col overflow-auto">
        <div className="flex flex-1 flex-col p-4 *:flex-1">
          {ready
            ? <Fragment key={resets}><NNPlayground initialConfig={initialConfig} seed={1} onConfigChange={onConfigChange} /></Fragment>
            : <div className="animate-pulse rounded-xl border border-line bg-surface" />}
        </div>
      </div>
    </div>
  );
}
