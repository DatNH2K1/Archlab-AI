import { setRequestLocale } from 'next-intl/server';
import { ReviewHub } from '@/components/review/ReviewHub';

export default async function ReviewPage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  return <ReviewHub />;
}
