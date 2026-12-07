import { getTranslations, setRequestLocale } from 'next-intl/server';
import { NNPlayground } from '@/components/playground/NNPlayground';
import type { NN2DConfig } from '@/engine/config';

const defaultConfig: NN2DConfig = {
  dataset: 'circle', numPoints: 300, noise: 0.1, trainRatio: 0.5, features: ['x1', 'x2'],
  hiddenLayers: [4, 2], activation: 'tanh', optimizer: 'adam', learningRate: 0.03,
  regularization: 'none', regRate: 0, batchSize: 10, epochs: 200, init: 'auto',
};

export default async function NNPage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  const t = await getTranslations('Playground');
  return (
    <div className="flex flex-col gap-5">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{t('title')}</h1>
        <p className="mt-1 text-muted">{t('subtitle')}</p>
      </div>
      <NNPlayground initialConfig={defaultConfig} seed={1} />
    </div>
  );
}
