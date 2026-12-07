import { notFound } from 'next/navigation';
import { setRequestLocale } from 'next-intl/server';
import { BackpropLabView } from '@/components/learn/BackpropLabView';
import { LabView } from '@/components/learn/LabView';
import { locales } from '@/i18n/routing';
import { findLab, labNeighbors, labRouteParams } from '@/labs/registry';

export const generateStaticParams = () => locales.flatMap((locale) => labRouteParams().map((p) => ({ locale, ...p })));

export default async function LabPage({ params }: { params: Promise<{ locale: string; chapter: string; lab: string }> }) {
  const { locale, chapter, lab: slug } = await params;
  setRequestLocale(locale);
  const lab = findLab(chapter, slug);
  if (!lab) notFound();
  const nav = labNeighbors(lab.id);
  return lab.playground === 'backprop' ? <BackpropLabView key={lab.id} lab={lab} {...nav} /> : <LabView key={lab.id} lab={lab} {...nav} />;
}
