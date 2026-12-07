import { setRequestLocale } from 'next-intl/server';
import { SpikeRunner } from '@/spike/SpikeRunner';

export default async function SpikePage({ params }: { params: Promise<{ locale: string }> }) {
  setRequestLocale((await params).locale);
  return <SpikeRunner />;
}
