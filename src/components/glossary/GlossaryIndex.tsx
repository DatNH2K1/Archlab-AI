'use client';
import Link from 'next/link';
import { useLocale, useTranslations } from 'next-intl';
import { useState } from 'react';
import { glossary } from '@/content/glossary';
import { labPath, labs } from '@/labs/registry';

const fold = (s: string) => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/\u0111/g, 'd').toLowerCase();

/** Searchable Vietnamese–English glossary; each entry links back to the labs that use it (FR-R-04). */
export function GlossaryIndex() {
  const t = useTranslations('Glossary');
  const tl = useTranslations('Labs');
  const locale = useLocale();
  const [q, setQ] = useState('');
  const entries = glossary
    .map((g) => ({ ...g, name: t(`terms.${g.key}.name`), en: t(`terms.${g.key}.en`), def: t(`terms.${g.key}.def`) }))
    .sort((a, b) => a.name.localeCompare(b.name, locale));
  const shown = entries.filter((e) => fold(`${e.name} ${e.en} ${e.def}`).includes(fold(q.trim())));

  return (
    <main className="mx-auto flex max-w-4xl flex-col gap-6 px-6 py-10">
      <div className="flex flex-col gap-2">
        <h1 className="text-3xl font-semibold tracking-tight">{t('title')}</h1>
        <p className="text-muted">{t('intro', { n: entries.length })}</p>
      </div>
      <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder={t('search')} aria-label={t('search')}
        className="rounded-xl border border-line bg-surface px-4 py-2.5 text-sm outline-none focus:border-accent" />
      {shown.length === 0 && <p className="text-muted">{t('empty')}</p>}
      <dl className="flex flex-col gap-3">
        {shown.map((e) => (
          <div key={e.key} id={e.key} className="scroll-mt-20 rounded-xl border border-line bg-surface p-4 target:border-accent target:ring-2 target:ring-accent/30">
            <dt className="flex flex-wrap items-baseline gap-2">
              <span className="font-semibold">{e.name}</span>
              {e.en !== e.name && <span className="text-sm text-muted italic">{e.en}</span>}
            </dt>
            <dd className="mt-1.5 flex flex-col gap-2 text-sm leading-relaxed text-ink/85">
              <p>{e.def}</p>
              <span className="flex flex-wrap gap-1.5">
                {e.labs.map((id) => {
                  const lab = labs.find((l) => l.id === id);
                  return lab && (
                    <Link key={id} href={`/${locale}${labPath(lab)}`} className="rounded-full border border-line px-2.5 py-0.5 text-xs text-muted hover:border-accent/50 hover:text-accent">
                      {tl(`${id.replace('.', '_')}.title`)}
                    </Link>
                  );
                })}
              </span>
            </dd>
          </div>
        ))}
      </dl>
    </main>
  );
}
