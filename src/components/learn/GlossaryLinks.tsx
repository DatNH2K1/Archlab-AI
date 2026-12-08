'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { termsForLab } from '@/content/glossary';

/** Glossary terms used by a lab, shown in its brief (FR-R-04). */
export function GlossaryLinks({ labId }: { labId: string }) {
  const t = useTranslations('Glossary');
  const locale = useLocale();
  const keys = termsForLab(labId);
  if (!keys.length) return null;
  return (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-semibold tracking-wider text-muted uppercase">{t('inThisLesson')}</span>
      <div className="flex flex-wrap gap-1.5">
        {keys.map((k) => (
          <Link key={k} href={`/${locale}/glossary/#${k}`} target="_blank" className="rounded-full border border-line px-2.5 py-0.5 text-xs hover:border-accent/50 hover:text-accent">
            {t(`terms.${k}.name`)}
          </Link>
        ))}
      </div>
    </div>
  );
}
