'use client';
import { useTranslations } from 'next-intl';
import { type ThemePreference, useTheme } from './ThemeProvider';

const icons: Record<ThemePreference, string> = {
  light: 'M10 3v1.5M10 15.5V17M3 10h1.5M15.5 10H17M5 5l1 1M14 14l1 1M5 15l1-1M14 6l1-1M10 13.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7Z',
  dark: 'M16 12.5A6.5 6.5 0 0 1 7.5 4a6.5 6.5 0 1 0 8.5 8.5Z',
  system: 'M3 4.5h14v9H3zM7.5 16.5h5M10 13.5v3',
};

/** Segmented light / dark / system switch. */
export function ThemeToggle() {
  const t = useTranslations('Theme');
  const { preference, setPreference } = useTheme();
  return (
    <div role="radiogroup" aria-label={t('label')} className="flex rounded-lg border border-line bg-canvas p-0.5">
      {(['light', 'dark', 'system'] as const).map((p) => {
        const active = preference === p;
        return (
          <button key={p} type="button" role="radio" aria-checked={active} title={t(p)} onClick={() => setPreference(p)}
            className={`grid size-7 place-items-center rounded-md transition ${active ? 'bg-surface text-accent shadow-sm' : 'text-muted hover:text-ink'}`}>
            <svg viewBox="0 0 20 20" className="size-4 fill-none stroke-current" strokeWidth={1.6} strokeLinecap="round" strokeLinejoin="round"><path d={icons[p]} /></svg>
          </button>
        );
      })}
    </div>
  );
}
