import { notFound } from 'next/navigation';
import { setRequestLocale } from 'next-intl/server';
import { LabView } from '@/components/learn/LabView';
import { locales } from '@/i18n/routing';
import { findLab, labRouteParams } from '@/labs/registry';

export const generateStaticParams = () => locales.flatMap((locale) => labRouteParams().map((p) => ({ locale, ...p })));

export default async function LabPage({ params }: { params: Promise<{ locale: string; chapter: string; lab: string }> }) {
  const { locale, chapter, lab: slug } = await params;
  setRequestLocale(locale);
  const lab = findLab(chapter, slug);
  if (!lab) notFound();
  return <LabView lab={lab} />;
}
