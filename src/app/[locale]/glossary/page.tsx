import { setRequestLocale } from 'next-intl/server';
import { GlossaryIndex } from '@/components/glossary/GlossaryIndex';

export default async function GlossaryPage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  return <GlossaryIndex />;
}
