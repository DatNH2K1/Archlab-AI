import Link from 'next/link';
import { getTranslations, setRequestLocale } from 'next-intl/server';
import { HeroArt } from '@/components/layout/HeroArt';
import type { ChapterId } from '@/labs/chapters';
import { firstLab, labCount, labPath, totalLabs } from '@/labs/registry';

const modalities: { key: string; icon: string; ready: boolean }[] = ([
  { key: 'tabular', icon: 'M3 5h18M3 12h18M3 19h18M9 5v14M15 5v14', chapters: ['ch01', 'ch02', 'ch03', 'ch04', 'ch13'] },
  { key: 'timeseries', icon: 'M3 17l5-6 4 4 8-10', chapters: ['ch05'] },
  { key: 'image', icon: 'M4 5h16v14H4zM4 15l5-5 4 4 3-3 4 4', chapters: ['ch06'] },
  { key: 'audio', icon: 'M4 12h2M8 8v8M12 4v16M16 8v8M20 11v2', chapters: ['ch07'] },
  { key: 'video', icon: 'M4 6h11v12H4zM15 10l5-3v10l-5-3', chapters: ['ch08'] },
  { key: 'text', icon: 'M5 6h14M5 10h14M5 14h9M5 18h6', chapters: ['ch09', 'ch10'] },
  { key: 'generative', icon: 'M12 3l2.5 5.5L20 11l-5.5 2.5L12 19l-2.5-5.5L4 11l5.5-2.5z', chapters: ['ch11'] },
  { key: 'rl', icon: 'M5 19V5h14v14zM9 9h2v2H9zM13 13h2v2h-2z', chapters: ['ch12'] },
] satisfies { key: string; icon: string; chapters: ChapterId[] }[]).map((m) => ({ ...m, ready: m.chapters.some((c) => labCount(c) > 0) }));

const chapters = ['ch00', 'ch01', 'ch02', 'ch03', 'ch04', 'ch05', 'ch06', 'ch07', 'ch08', 'ch09', 'ch10', 'ch11', 'ch12', 'ch13'] as const;

export default async function Home({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  const t = await getTranslations('Home');
  return (
    <div className="flex flex-col gap-16">
      <section className="grid items-center gap-10 md:grid-cols-[1.2fr_1fr]">
        <div className="flex flex-col gap-6">
          <span className="w-fit rounded-full bg-accent-soft px-3 py-1 text-xs font-medium text-accent">{t('badge')}</span>
          <h1 className="text-4xl leading-tight font-semibold tracking-tight md:text-5xl">{t('title')}</h1>
          <p className="max-w-xl text-lg leading-relaxed text-muted">{t('subtitle')}</p>
          <div className="flex flex-wrap gap-3">
            <Link className="rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-white shadow-md shadow-accent/25 transition hover:bg-accent/90" href={`/${locale}${labPath(firstLab)}`}>{t('startLab')} →</Link>
            <Link className="rounded-lg border border-line bg-surface px-5 py-2.5 text-sm font-medium transition hover:bg-canvas" href={`/${locale}/play/nn/`}>{t('openPlayground')}</Link>
          </div>
          <ul className="flex flex-wrap gap-x-6 gap-y-2 text-sm text-muted">
            {(['p1', 'p2', 'p3'] as const).map((k) => (
              <li key={k} className="flex items-center gap-2"><span className="size-1.5 rounded-full bg-train" />{t(`points.${k}`, { count: totalLabs })}</li>
            ))}
          </ul>
        </div>
        <div className="mx-auto aspect-square w-full max-w-sm rounded-3xl border border-line bg-surface p-3 shadow-xl shadow-black/5 dark:shadow-black/40">
          <HeroArt />
        </div>
      </section>

      <section className="flex flex-col gap-5">
        <h2 className="text-xl font-semibold tracking-tight">{t('modalitiesTitle')}</h2>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {modalities.map((m) => (
            <div key={m.key} className={`flex flex-col gap-3 rounded-xl border border-line bg-surface p-4 ${m.ready ? '' : 'opacity-70'}`}>
              <div className="flex items-center justify-between">
                <span className="grid size-9 place-items-center rounded-lg bg-accent-soft">
                  <svg viewBox="0 0 24 24" className="size-5 fill-none stroke-accent" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round"><path d={m.icon} /></svg>
                </span>
                <span className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${m.ready ? 'bg-train/10 text-train' : 'bg-canvas text-subtle'}`}>{m.ready ? t('ready') : t('soon')}</span>
              </div>
              <div>
                <h3 className="font-medium">{t(`modalities.${m.key}.title`)}</h3>
                <p className="mt-1 text-sm leading-snug text-muted">{t(`modalities.${m.key}.desc`)}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="flex flex-col gap-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-xl font-semibold tracking-tight">{t('roadmapTitle')}</h2>
          <Link href={`/${locale}/learn/`} className="text-sm text-accent hover:underline">{t('roadmapAll', { count: totalLabs })} →</Link>
        </div>
        <ol className="grid gap-2 md:grid-cols-3">
          {chapters.map((c, i) => {
            const n = labCount(c);
            const body = (
              <>
                <span className="font-mono text-xs text-subtle">{String(i).padStart(2, '0')}</span>
                <span className={n ? 'font-medium' : 'text-muted'}>{t(`chapters.${c}`)}</span>
                <span className={`ml-auto shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium ${n ? 'bg-train/10 text-train' : 'bg-canvas text-subtle'}`}>{n ? t('labCount', { count: n }) : t('soon')}</span>
              </>
            );
            return (
              <li key={c}>
                {n ? (
                  <Link href={`/${locale}/learn/#${c}`} className="flex items-center gap-3 rounded-lg border border-line bg-surface px-4 py-3 text-sm transition hover:border-accent/50 hover:bg-accent-soft/40">{body}</Link>
                ) : (
                  <div className="flex items-center gap-3 rounded-lg border border-dashed border-line px-4 py-3 text-sm">{body}</div>
                )}
              </li>
            );
          })}
        </ol>
      </section>
    </div>
  );
}
