import { setRequestLocale } from 'next-intl/server';
import { NNSandbox } from '@/components/playground/NNSandbox';
import type { NN2DConfig } from '@/engine/config';

const defaultConfig: NN2DConfig = {
  dataset: 'circle', numPoints: 300, noise: 0.1, trainRatio: 0.5, features: ['x1', 'x2'],
  hiddenLayers: [4, 2], activation: 'tanh', optimizer: 'adam', learningRate: 0.03,
  regularization: 'none', regRate: 0, batchSize: 10, epochs: 200, init: 'auto',
};

export default async function NNPage({ params }: { params: Promise<{ locale: string }> }) {
  const { locale } = await params;
  setRequestLocale(locale);
  return <NNSandbox defaultConfig={defaultConfig} />;
}
