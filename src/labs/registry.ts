import { vectorsMatricesLab } from './ch00-foundations/vectors-matrices';
import { derivativesLab } from './ch00-foundations/derivatives';
import { probabilityLab } from './ch00-foundations/probability';
import { dataExplorationLab } from './ch00-foundations/data-exploration';
import { linearRegressionLab } from './ch01-regression/linear-regression';
import { gradientDescentLab } from './ch01-regression/gradient-descent';
import { optimizersLab } from './ch01-regression/optimizers';
import { polynomialLab } from './ch01-regression/polynomial';
import { biasVarianceLab } from './ch01-regression/bias-variance';
import { logisticRegressionLab } from './ch02-classification/logistic-regression';
import { precisionRecallLab } from './ch02-classification/precision-recall';
import { knnLab } from './ch02-classification/knn';
import { treesLab } from './ch02-classification/trees';
import { svmLab } from './ch02-classification/svm';
import { imbalancedLab } from './ch02-classification/imbalanced';
import { backpropLab } from './ch03-neural-networks/backprop';
import { hiddenActivationLab } from './ch03-neural-networks/hidden-activation';
import { initializationLab } from './ch03-neural-networks/initialization';
import { overfittingLab } from './ch03-neural-networks/overfitting';
import { spiralLab } from './ch03-neural-networks/spiral';
import { tuningLab } from './ch03-neural-networks/tuning';
import { xorLab } from './ch03-neural-networks/xor';
import { kmeansLab } from './ch04-unsupervised/kmeans';
import { dbscanLab } from './ch04-unsupervised/dbscan';
import { pcaLab } from './ch04-unsupervised/pca';
import { tsneLab } from './ch04-unsupervised/tsne';
import { anomalyLab } from './ch04-unsupervised/anomaly';
import { decompositionLab } from './ch05-time-series/decomposition';
import { baselineLab } from './ch05-time-series/baselines';
import { slidingWindowLab } from './ch05-time-series/sliding-window';
import { rnnLab } from './ch05-time-series/rnn';
import { intervalsLab } from './ch05-time-series/intervals';
import { pixelsLab } from './ch06-vision/pixels';
import { convolutionLab } from './ch06-vision/convolution';
import { mnistCnnLab } from './ch06-vision/mnist-cnn';
import { fashionLab } from './ch06-vision/fashion-augment';
import { inspectLab } from './ch06-vision/what-model-sees';
import { transferLab } from './ch06-vision/transfer';
import { detectionLab } from './ch06-vision/detection';
import { adversarialLab } from './ch06-vision/adversarial';
import { samplingAudioLab } from './ch07-audio/sampling';
import { spectrogramLab } from './ch07-audio/spectrogram';
import { keywordLab } from './ch07-audio/keyword-spotting';
import { speechToTextLab } from './ch07-audio/speech-to-text';
import { framesLab } from './ch08-video/frames';
import { poseEstimationLab } from './ch08-video/pose-estimation';
import { squatLab } from './ch08-video/squat-classifier';
import { handGestureLab } from './ch08-video/hand-gesture';
import { tfidfLab } from './ch09-nlp/tfidf';
import { wordEmbeddingsLab } from './ch09-nlp/word-embeddings';
import { textRnnLab } from './ch09-nlp/text-rnn';
import { sentimentLab } from './ch09-nlp/sentiment';
import { tokenizationLab } from './ch09-nlp/tokenization';
import { autoencoderLab } from './ch11-generative/autoencoder';
import { vaeLab } from './ch11-generative/vae';
import { ganLab } from './ch11-generative/gan';
import { diffusionLab } from './ch11-generative/diffusion';
import { attentionLab } from './ch10-llm/attention';
import { transformerLab } from './ch10-llm/transformer-architecture';
import { miniGptLab } from './ch10-llm/mini-gpt';
import { textSamplingLab } from './ch10-llm/sampling';
import { scalingLab } from './ch10-llm/scaling';
import { promptingLab } from './ch10-llm/prompting';
import { fineTuningLab } from './ch10-llm/fine-tuning';
import { loraLab } from './ch10-llm/lora';
import { ragLab } from './ch10-llm/rag';
import { quantizationLab } from './ch10-llm/quantization';
import { alignmentLab } from './ch10-llm/alignment';
import { banditLab } from './ch12-rl/bandit';
import { gridworldLab } from './ch12-rl/gridworld';
import { cartpoleLab } from './ch12-rl/cartpole';
import { trackingLab } from './ch13-mlops/tracking';
import { driftLab } from './ch13-mlops/drift';
import { exportLab } from './ch13-mlops/export';
import { type ChapterId, chapterSlugs } from './chapters';
import { type LabDefinition, labSchema, starCount } from './schema';

/** In course order; the lab page links each lab to its neighbours. */
export const labs: LabDefinition[] = [
  vectorsMatricesLab, derivativesLab, probabilityLab, dataExplorationLab,
  linearRegressionLab, gradientDescentLab, optimizersLab, polynomialLab, biasVarianceLab,
  logisticRegressionLab, precisionRecallLab, knnLab, treesLab, svmLab, imbalancedLab,
  xorLab, hiddenActivationLab, backpropLab, spiralLab, overfittingLab, initializationLab, tuningLab,
  kmeansLab, dbscanLab, pcaLab, tsneLab, anomalyLab,
  decompositionLab, baselineLab, slidingWindowLab, rnnLab, intervalsLab,
  pixelsLab, convolutionLab, mnistCnnLab, fashionLab, inspectLab, transferLab, detectionLab, adversarialLab,
  samplingAudioLab, spectrogramLab, keywordLab, speechToTextLab,
  framesLab, poseEstimationLab, squatLab, handGestureLab,
  tokenizationLab, tfidfLab, wordEmbeddingsLab, textRnnLab, sentimentLab,
  attentionLab, transformerLab, miniGptLab, textSamplingLab, scalingLab, promptingLab, fineTuningLab, loraLab, ragLab, quantizationLab, alignmentLab,
  autoencoderLab, vaeLab, ganLab, diffusionLab,
  banditLab, gridworldLab, cartpoleLab,
  trackingLab, driftLab, exportLab];

const parsed = labs.map((l) => labSchema.parse(l));

/** Path of a lab without locale, e.g. /learn/neural-networks/perceptron-xor/ */
export const labPath = (lab: Pick<LabDefinition, 'chapter' | 'slug'>) => `/learn/${chapterSlugs[lab.chapter]}/${lab.slug}/`;

export const labRouteParams = () => parsed.map((l) => ({ chapter: chapterSlugs[l.chapter], lab: l.slug }));

export const findLab = (chapter: string, slug: string) => parsed.find((l) => chapterSlugs[l.chapter] === chapter && l.slug === slug);

export const firstLab = parsed[0]!;

/** Previous and next lab in course order, for the links at the bottom of a lab. */
export function labNeighbors(id: string) {
  const i = parsed.findIndex((l) => l.id === id);
  const pick = (l: (typeof parsed)[number] | undefined) => (l ? { id: l.id, path: labPath(l) } : null);
  return { prev: pick(parsed[i - 1]), next: pick(parsed[i + 1]) };
}

/** Chapter outlines for the Learn index; a chapter with no labs yet is shown as coming soon. */
export type OutlineLab = { id: string; path: string; stars: number };
export const outline: { chapter: ChapterId; labs: OutlineLab[] }[] = (['ch00', 'ch01', 'ch02', 'ch03', 'ch04', 'ch05', 'ch06', 'ch07', 'ch08', 'ch09', 'ch10', 'ch11', 'ch12', 'ch13'] as const).map((chapter) => ({
  chapter,
  labs: parsed.filter((l) => l.chapter === chapter).map((l) => ({ id: l.id, path: labPath(l), stars: starCount(l) })),
}));

/** Number of built labs per chapter, for the home page roadmap. */
export const labCount = (chapter: ChapterId) => parsed.filter((l) => l.chapter === chapter).length;
export const totalLabs = parsed.length;
