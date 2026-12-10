import { notFound } from 'next/navigation';
import Script from 'next/script';
import { Inter, JetBrains_Mono } from 'next/font/google';
import { NextIntlClientProvider } from 'next-intl';
import { getMessages, setRequestLocale } from 'next-intl/server';
import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { SiteHeader } from '@/components/layout/SiteHeader';
import { ThemeProvider, themeInitScript } from '@/components/theme/ThemeProvider';
import { isLocale, locales } from '@/i18n/routing';

const inter = Inter({ subsets: ['latin', 'vietnamese'], variable: '--font-inter' });
const mono = JetBrains_Mono({ subsets: ['latin', 'vietnamese'], variable: '--font-jetbrains' });

export const metadata: Metadata = {
  title: { default: 'ArchLab AI', template: '%s · ArchLab AI' },
};

export const generateStaticParams = () => locales.map((locale) => ({ locale }));

export default async function LocaleLayout({ children, params }: { children: ReactNode; params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  if (!isLocale(locale)) notFound();
  setRequestLocale(locale);
  const messages = await getMessages();
  return (
    // suppressHydrationWarning: the init script adds the `dark` class before React hydrates.
    <html lang={locale} className={`${inter.variable} ${mono.variable}`} suppressHydrationWarning>
      {/* Browser extensions (e.g. ColorZilla) inject attributes on <body>. */}
      <body className="min-h-screen font-sans" suppressHydrationWarning>
        {/* beforeInteractive is hoisted into <head> and runs before hydration, avoiding a theme flash. */}
        <Script id="theme-init" strategy="beforeInteractive">
          {themeInitScript}
        </Script>
        <NextIntlClientProvider locale={locale} messages={messages}>
          <ThemeProvider>
            <SiteHeader />
            <main className="mx-auto max-w-7xl px-6 py-8">{children}</main>
          </ThemeProvider>
        </NextIntlClientProvider>
      </body>
    </html>
  );
}
