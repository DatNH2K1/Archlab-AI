'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { outline } from '@/labs/registry';
import { BackupButtons } from './BackupButtons';
import { useProgress } from './progress';
import { Stars } from './Stars';

/** Course outline: built labs link to their page with the learner's best stars; planned ones show "coming soon". */
export function LearnIndex() {
  const t = useTranslations('Learn');
  const tl = useTranslations('Labs');
  const tc = useTranslations('Lab');
  const locale = useLocale();
  const progress = useProgress();

  return (
    <div className="flex flex-col gap-8">
      <div className="flex flex-col gap-2">
        <h1 className="text-2xl font-semibold tracking-tight">{t('title')}</h1>
        <p className="max-w-2xl text-muted">{t('subtitle')}</p>
        <div className="flex flex-col gap-1">
          <BackupButtons />
          <p className="text-xs text-subtle">{t('backupHint')}</p>
        </div>
      </div>
      {outline.map(({ chapter, labs }) => (
        <section key={chapter} id={chapter} className="flex scroll-mt-20 flex-col gap-3">
          <div className="flex items-center gap-3">
            <h2 className="text-lg font-semibold tracking-tight">{tc(`chapter.${chapter}`)}</h2>
            {labs.length === 0 && <span className="rounded-full bg-canvas px-2 py-0.5 text-[10px] font-medium text-subtle">{t('soon')}</span>}
          </div>
          {labs.length > 0 ? (
            <ol className="grid gap-2 md:grid-cols-2">
              {labs.map((item) => (
                <li key={item.id}>
                  <Link href={`/${locale}${item.path}`} className="flex items-center justify-between gap-3 rounded-lg border border-line bg-surface px-4 py-3 text-sm transition hover:border-accent/50 hover:bg-accent-soft/40">
                    <span className="font-medium">{tl(`${item.id.replace('.', '_')}.title`)}</span>
                    <Stars value={progress[item.id]?.stars ?? 0} total={item.stars} size="size-4" />
                  </Link>
                </li>
              ))}
            </ol>
          ) : (
            <p className="rounded-lg border border-dashed border-line px-4 py-3 text-sm text-subtle">{t(`chapterDesc.${chapter}`)}</p>
          )}
        </section>
      ))}
    </div>
  );
}
