'use client';
import { useTranslations } from 'next-intl';
import type { Help } from './InfoTip';

/** Builds tooltip content from the Help namespace plus the English term from Playground.terms. */
export function useHelp() {
  const t = useTranslations('Help');
  const terms = useTranslations('Playground.terms');
  return {
    help: (group: 'fields' | 'metrics', key: string): Help => ({
      term: terms.has(key as 'learningRate') ? terms(key as 'learningRate') : undefined,
      text: t(`${group}.${key}.text` as 'fields.dataset.text'),
      tip: t.has(`${group}.${key}.tip` as 'fields.dataset.tip') ? t(`${group}.${key}.tip` as 'fields.dataset.tip') : undefined,
    }),
    infoLabel: (name: string) => t('infoLabel', { name }),
  };
}
