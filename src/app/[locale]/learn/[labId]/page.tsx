import { notFound } from 'next/navigation';
import { setRequestLocale } from 'next-intl/server';
import { LabView } from '@/components/learn/LabView';
import { locales } from '@/i18n/routing';
import { labs, labsById } from '@/labs/registry';

export const generateStaticParams = () => locales.flatMap((locale) => labs.map((l) => ({ locale, labId: l.id })));

export default async function LabPage({ params }: { params: Promise<{ locale: string; labId: string }> }) {
  const { locale, labId } = await params;
  setRequestLocale(locale);
  const lab = labsById.get(labId);
  if (!lab) notFound();
  return <LabView lab={lab} />;
}
