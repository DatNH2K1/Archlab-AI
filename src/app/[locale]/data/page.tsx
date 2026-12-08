import { setRequestLocale } from 'next-intl/server';
import { DataLab } from '@/components/data/DataLab';

export default async function DataPage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  return <DataLab />;
}
