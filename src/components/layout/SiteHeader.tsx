'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useLocale, useTranslations } from 'next-intl';
import { ThemeToggle } from '../theme/ThemeToggle';

export function SiteHeader() {
  const t = useTranslations('Nav');
  const locale = useLocale();
  const pathname = usePathname();
  const other = locale === 'vi' ? 'en' : 'vi';
  const switchHref = pathname.replace(new RegExp(`^/${locale}(?=/|$)`), `/${other}`);
  const links = [
    { href: `/${locale}/learn/`, label: t('learn'), match: '/learn' },
    { href: `/${locale}/play/nn/`, label: t('playground'), match: '/play' },
    { href: `/${locale}/data/`, label: t('data'), match: '/data' },
    { href: `/${locale}/experiments/`, label: t('experiments'), match: '/experiments' },
    { href: `/${locale}/glossary/`, label: t('glossary'), match: '/glossary' },
  ];
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-surface/85 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-7xl items-center gap-8 px-6">
        <Link href={`/${locale}/`} className="flex items-center gap-2.5 font-semibold tracking-tight">
          <span className="grid size-7 place-items-center rounded-lg bg-gradient-to-br from-accent to-pos text-[11px] font-bold text-white">AL</span>
          ArchLab <span className="text-accent">AI</span>
        </Link>
        <nav className="flex gap-1 text-sm">
          {links.map((l) => {
            const active = pathname.includes(l.match);
            return (
              <Link key={l.href} href={l.href} className={`rounded-md px-3 py-1.5 transition ${active ? 'bg-accent-soft font-medium text-accent' : 'text-muted hover:text-ink'}`}>
                {l.label}
              </Link>
            );
          })}
        </nav>
        <div className="ml-auto" />
        <ThemeToggle />
        <Link href={switchHref} className="rounded-md border border-line px-2.5 py-1 text-xs font-medium text-muted uppercase hover:text-ink">
          {other}
        </Link>
      </div>
    </header>
  );
}
