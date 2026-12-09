import { setRequestLocale } from 'next-intl/server';
import { ExperimentsView } from '@/components/experiments/ExperimentsView';

export default async function ExperimentsPage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  return <ExperimentsView />;
}
