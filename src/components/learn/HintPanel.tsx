'use client';
import { useTranslations } from 'next-intl';
import { useState } from 'react';
import { labHints } from '@/labs/hints';
import type { MetricLab } from '@/labs/schema';

const btn = 'self-start rounded-lg border border-line bg-surface px-3 py-1.5 text-xs font-medium text-ink transition hover:bg-canvas';

/** Tiered hints (FR-L-05): which settings matter, which way to move them, then the model solution. */
export function HintPanel({ lab, onSolution }: { lab: MetricLab; onSolution: () => void }) {
  const t = useTranslations('Hints');
  const [level, setLevel] = useState(0);
  const { moves, hasAnswers } = labHints(lab);
  if (!moves.length && !hasAnswers) return null;
  const field = (k: string) => t(`fields.${k}` as 'fields.k');
  const list = (items: string[]) => items.join(', ');

  return (
    <div className="flex flex-col gap-2 rounded-xl border border-line bg-canvas/60 p-3 text-[13px]">
      <span className="text-[11px] font-semibold tracking-wider text-muted uppercase">{t('title')}</span>
      {level >= 1 && <p>{moves.length ? t('hint1', { fields: list(moves.map((m) => field(m.key))) }) : t('answerHint')}</p>}
      {level >= 2 && moves.length > 0 && <p>{t('hint2', { moves: list(moves.map((m) => t(m.kind, { field: field(m.key) }))) })}</p>}
      {level >= 2 && moves.length > 0 && hasAnswers && <p>{t('answerHint')}</p>}
      {level >= 3 && <p className="text-train">{t('solutionLoaded')}</p>}
      {level === 0 && <button type="button" className={btn} onClick={() => setLevel(1)}>{t('show1')}</button>}
      {level === 1 && <button type="button" className={btn} onClick={() => setLevel(2)}>{t('show2')}</button>}
      {level === 2 && (
        <button type="button" className={btn} onClick={() => { if (window.confirm(t('solutionConfirm'))) { onSolution(); setLevel(3); } }}>{t('showSolution')}</button>
      )}
    </div>
  );
}
