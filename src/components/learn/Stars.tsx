'use client';
import { useTranslations } from 'next-intl';

export const progressKey = 'archlab-ai.progress';

export function readProgress(): Record<string, { stars: number }> {
  try {
    return JSON.parse(localStorage.getItem(progressKey) ?? '{}');
  } catch {
    return {};
  }
}

export function Stars({ value, total, size = 'size-5' }: { value: number; total: number; size?: string }) {
  const t = useTranslations('Lab');
  return (
    <span className="flex shrink-0 gap-0.5" role="img" aria-label={t('starsAria', { value, total })}>
      {Array.from({ length: total }, (_, i) => (
        <svg key={i} viewBox="0 0 20 20" className={`${size} ${i < value ? 'fill-star' : 'fill-line'}`}>
          <path d="M10 1.8l2.5 5.2 5.7.8-4.1 4 1 5.6L10 14.7l-5.1 2.7 1-5.6-4.1-4 5.7-.8z" />
        </svg>
      ))}
    </span>
  );
}
