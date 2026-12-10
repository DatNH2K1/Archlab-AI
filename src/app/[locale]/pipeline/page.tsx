import { setRequestLocale } from 'next-intl/server';
import { PipelineBuilder } from '@/components/pipeline/PipelineBuilder';

export default async function PipelinePage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  return <PipelineBuilder />;
}
