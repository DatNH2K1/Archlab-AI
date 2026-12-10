import { z } from 'zod';
import { classicConfigSchema } from '@/engine/classic';
import { nn2dConfigSchema } from '@/engine/config';
import { descentConfigSchema } from '@/engine/descent';
import { derivativeConfigSchema, exploreConfigSchema, matrixConfigSchema, samplingConfigSchema } from '@/engine/foundations';
import { regressionConfigSchema } from '@/engine/regression';
import { attentionConfigSchema, tokenizeConfigSchema } from '@/engine/language';
import { decomposeConfigSchema, forecastConfigSchema } from '@/engine/timeseries';
import { anomalyConfigSchema, clusterConfigSchema, embedConfigSchema, pcaConfigSchema } from '@/engine/unsupervised';
import { adversarialConfigSchema, cnnConfigSchema, convolveConfigSchema, detectConfigSchema, pixelsConfigSchema, transferConfigSchema } from '@/engine/vision';
import { keywordConfigSchema, spectroConfigSchema, waveConfigSchema } from '@/engine/audio';
import { embedLabConfigSchema, spamConfigSchema } from '@/engine/nlp';
import { charLmConfigSchema } from '@/engine/charlm';
import { gestureConfigSchema, poseConfigSchema } from '@/engine/mediapipe';
import { squatConfigSchema } from '@/engine/pose';
import { sentimentConfigSchema, whisperConfigSchema } from '@/engine/transformers';
import { aeConfigSchema } from '@/engine/autoencoder';
import { alignmentConfigSchema } from '@/engine/alignment';
import { finetuneConfigSchema, gptConfigSchema } from '@/engine/gpt';
import { quantConfigSchema, textSamplingConfigSchema } from '@/engine/llm';
import { promptConfigSchema } from '@/engine/prompting';
import { ragConfigSchema } from '@/engine/rag';
import { diffusionConfigSchema, ganConfigSchema } from '@/engine/generative2d';
import { motionConfigSchema } from '@/engine/video';
import { banditConfigSchema, pgConfigSchema, qlearnConfigSchema } from '@/engine/rl';
import { driftConfigSchema, exportConfigSchema, reproConfigSchema } from '@/engine/mlops';
import { codeExerciseSchema } from './code/schema';
import { type ChapterId, chapterSlugs } from './chapters';

/** Metrics each playground reports; a challenge may only use its playground's metrics. */
export const playgroundMetrics = {
  nn2d: ['test_accuracy', 'test_loss', 'train_loss', 'params', 'epochs'],
  regression: ['train_mse', 'test_mse', 'test_r2', 'degree'],
  descent: ['final_loss', 'converge_steps'],
  classic: ['test_accuracy', 'train_accuracy', 'precision', 'recall', 'f1', 'support_vectors', 'depth'],
  matrix: ['matrix_error', 'determinant'],
  derivative: ['converge_steps', 'gap', 'slope'],
  sampling: ['abs_skew', 'std_error'],
  explore: ['correct_picks'],
  cluster: ['ari', 'n_clusters', 'noise_ratio'],
  pca: ['explained_variance', 'components'],
  embed: ['neighbour_accuracy'],
  anomaly: ['precision', 'recall', 'f1'],
  decompose: ['season_error', 'resid_std'],
  forecast: ['mae', 'mase', 'leak', 'coverage', 'width'],
  tokenize: ['guess_error'],
  attention: ['attention_correct', 'mean_entropy'],
  pixels: ['max_value', 'abs_mean', 'std_dev'],
  convolve: ['selectivity', 'kernel_sum'],
  cnn: ['test_accuracy', 'params'],
  inspect: ['mistakes_found', 'test_accuracy'],
  transfer: ['test_accuracy', 'images_per_class'],
  detect: ['precision', 'recall', 'f1'],
  adversarial: ['fooled_ratio', 'epsilon'],
  wave: ['alias_error', 'sample_rate', 'snr_db', 'bits'],
  spectro: ['notes_correct', 'freq_resolution'],
  motion: ['motion_iou', 'fps'],
  spam: ['f1', 'precision', 'recall', 'vocab_size'],
  wordvec: ['analogies_correct'],
  charlm: ['val_bpc', 'train_bpc', 'params'],
  posecam: ['angle_error', 'angle_jitter'],
  keyword: ['test_accuracy', 'examples_per_class'],
  whisper: ['wer'],
  sentiment: ['test_accuracy'],
  gan: ['modes_covered', 'sample_quality'],
  gptarch: ['val_loss', 'perplexity', 'params', 'train_loss', 'compute'],
  gpttrain: ['val_loss', 'perplexity', 'params', 'train_loss', 'compute'],
  gptscale: ['val_loss', 'perplexity', 'params', 'train_loss', 'compute'],
  textsampling: ['valid_words', 'distinct'],
  prompting: ['tasks_correct'],
  finetune: ['style_loss', 'forgetting', 'trainable_pct'],
  lora: ['style_loss', 'forgetting', 'trainable_pct'],
  rag: ['answers_correct', 'context_chars'],
  quant: ['size_pct', 'loss_increase', 'size_kb'],
  alignment: ['quiz_correct'],
  autoencoder: ['recon_mse', 'latent_dim', 'latent_mismatch'],
  diffusion: ['chamfer', 'T'],
  squat: ['test_accuracy', 'n_features'],
  gesture: ['test_accuracy', 'examples_per_class'],
  bandit: ['best_arm_pct', 'avg_reward'],
  qlearn: ['success_rate', 'path_length', 'avg_return', 'episodes'],
  pg: ['mean_reward', 'episodes'],
  repro: ['runs_logged', 'run_spread', 'mean_accuracy'],
  drift: ['avg_accuracy', 'retrains'],
  export: ['test_accuracy', 'size_bytes', 'export_error'],
} as const;
export type MetricName = (typeof playgroundMetrics)[keyof typeof playgroundMetrics][number];

export const challengeSchema = z.object({
  metric: z.string() as z.ZodType<MetricName>,
  op: z.enum(['>=', '<=']),
  value: z.number(),
});

const labBase = {
  id: z.string().regex(/^ch\d{2}\.[a-z0-9-]+$/),
  /** URL segment, unique within its chapter: /learn/<chapter slug>/<slug>/ */
  slug: z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/),
  chapter: z.enum(Object.keys(chapterSlugs) as [ChapterId, ...ChapterId[]]),
  modality: z.enum(['tabular', 'timeseries', 'image', 'audio', 'video', 'text', 'generative', 'rl']),
  seed: z.number().int(),
  /** Optional Python exercise, downloadable as a Jupyter notebook (FR-C-09). */
  code: codeExerciseSchema.optional(),
};

/**
 * A lab scored on the final metrics of one playground run. Entry i of `stars` is star i+1; a star requires all of
 * its conditions plus those of every earlier star. `solution` must earn every star and each `naive` config none
 * (checked by the balance tests).
 */
function metricLab<K extends keyof typeof playgroundMetrics, S extends z.ZodObject>(kind: K, config: S) {
  return z.object({
    ...labBase,
    playground: z.literal(kind),
    initialConfig: config,
    locked: z.array(config.keyof()).default([]),
    stars: z.array(z.array(challengeSchema).min(1)).min(1).max(3),
    solution: config,
    naive: z.array(config).min(1),
  }).refine((l) => l.stars.flat().every((c) => (playgroundMetrics[kind] as readonly string[]).includes(c.metric)), { message: `challenge metric not reported by ${kind}` });
}

export const nn2dLabSchema = metricLab('nn2d', nn2dConfigSchema);
export const regressionLabSchema = metricLab('regression', regressionConfigSchema);
export const descentLabSchema = metricLab('descent', descentConfigSchema);
export const matrixLabSchema = metricLab('matrix', matrixConfigSchema);
export const derivativeLabSchema = metricLab('derivative', derivativeConfigSchema);
export const samplingLabSchema = metricLab('sampling', samplingConfigSchema);
export const exploreLabSchema = metricLab('explore', exploreConfigSchema);
export const pcaLabSchema = metricLab('pca', pcaConfigSchema);
export const embedLabSchema = metricLab('embed', embedConfigSchema);
export const anomalyLabSchema = metricLab('anomaly', anomalyConfigSchema);
/** Clustering labs list the algorithms the learner may pick, like classic labs list models. */
export const tokenizeLabSchema = metricLab('tokenize', tokenizeConfigSchema);
export const attentionLabSchema = metricLab('attention', attentionConfigSchema);
export const pixelsLabSchema = metricLab('pixels', pixelsConfigSchema);
export const convolveLabSchema = metricLab('convolve', convolveConfigSchema);
/** CNN labs train with TF.js in the browser; the balance tests check only their static metrics. */
export const cnnLabSchema = metricLab('cnn', cnnConfigSchema);
export const inspectLabSchema = metricLab('inspect', cnnConfigSchema);
export const transferLabSchema = metricLab('transfer', transferConfigSchema);
export const detectLabSchema = metricLab('detect', detectConfigSchema);
export const adversarialLabSchema = metricLab('adversarial', adversarialConfigSchema);
export const waveLabSchema = metricLab('wave', waveConfigSchema);
export const spectroLabSchema = metricLab('spectro', spectroConfigSchema);
export const motionLabSchema = metricLab('motion', motionConfigSchema);
export const spamLabSchema = metricLab('spam', spamConfigSchema);
export const wordvecLabSchema = metricLab('wordvec', embedLabConfigSchema);
export const charLmLabSchema = metricLab('charlm', charLmConfigSchema);
export const poseCamLabSchema = metricLab('posecam', poseConfigSchema);
export const squatLabSchema = metricLab('squat', squatConfigSchema);
export const gestureLabSchema = metricLab('gesture', gestureConfigSchema);
export const keywordLabSchema = metricLab('keyword', keywordConfigSchema);
export const whisperLabSchema = metricLab('whisper', whisperConfigSchema);
export const sentimentLabSchema = metricLab('sentiment', sentimentConfigSchema);
export const gptArchLabSchema = metricLab('gptarch', gptConfigSchema);
export const gptTrainLabSchema = metricLab('gpttrain', gptConfigSchema);
export const gptScaleLabSchema = metricLab('gptscale', gptConfigSchema);
export const textSamplingLabSchema = metricLab('textsampling', textSamplingConfigSchema);
export const promptingLabSchema = metricLab('prompting', promptConfigSchema);
export const finetuneLabSchema = metricLab('finetune', finetuneConfigSchema);
export const loraLabSchema = metricLab('lora', finetuneConfigSchema);
export const ragLabSchema = metricLab('rag', ragConfigSchema);
export const quantLabSchema = metricLab('quant', quantConfigSchema);
export const alignmentLabSchema = metricLab('alignment', alignmentConfigSchema);
export const aeLabSchema = metricLab('autoencoder', aeConfigSchema);
export const ganLabSchema = metricLab('gan', ganConfigSchema);
export const diffusionLabSchema = metricLab('diffusion', diffusionConfigSchema);
export const banditLabSchema = metricLab('bandit', banditConfigSchema);
export const qlearnLabSchema = metricLab('qlearn', qlearnConfigSchema);
export const pgLabSchema = metricLab('pg', pgConfigSchema);
export const reproLabSchema = metricLab('repro', reproConfigSchema);
export const driftLabSchema = metricLab('drift', driftConfigSchema);
export const exportLabSchema = metricLab('export', exportConfigSchema);
export const decomposeLabSchema = metricLab('decompose', decomposeConfigSchema);
/** Forecasting labs list the models the learner may pick. */
export const forecastLabSchema = metricLab('forecast', forecastConfigSchema).and(z.object({ models: z.array(forecastConfigSchema.shape.model).min(1) }));
export const clusterLabSchema = metricLab('cluster', clusterConfigSchema).and(z.object({ algorithms: z.array(clusterConfigSchema.shape.algorithm).min(1) }));

/** Classic labs also list which models the learner may pick (the lesson is about those, not any model that scores). */
export const classicLabSchema = metricLab('classic', classicConfigSchema).and(z.object({ models: z.array(classicConfigSchema.shape.model).min(1) }));

/**
 * Step-through backpropagation lab on a 2-2-1 network. The learner predicts the sign of each weight gradient
 * before it is revealed. Stars: finish the walkthrough, then reach `goodPredictions`, then all predictions right.
 */
export const backpropLabSchema = z.object({
  ...labBase,
  playground: z.literal('backprop'),
  goodPredictions: z.number().int().min(1),
});

export const labSchema = z.union([
  nn2dLabSchema, regressionLabSchema, descentLabSchema, classicLabSchema,
  matrixLabSchema, derivativeLabSchema, samplingLabSchema, exploreLabSchema, backpropLabSchema,
  clusterLabSchema, pcaLabSchema, embedLabSchema, anomalyLabSchema, decomposeLabSchema, forecastLabSchema,
  tokenizeLabSchema, attentionLabSchema, pixelsLabSchema, convolveLabSchema, cnnLabSchema, inspectLabSchema,
  transferLabSchema, detectLabSchema, adversarialLabSchema,
  waveLabSchema, spectroLabSchema, motionLabSchema, spamLabSchema, wordvecLabSchema, charLmLabSchema,
  poseCamLabSchema, squatLabSchema, gestureLabSchema, keywordLabSchema, whisperLabSchema, sentimentLabSchema,
  aeLabSchema, ganLabSchema, diffusionLabSchema,
  gptArchLabSchema, gptTrainLabSchema, gptScaleLabSchema, textSamplingLabSchema, promptingLabSchema, finetuneLabSchema,
  loraLabSchema, ragLabSchema, quantLabSchema, alignmentLabSchema,
  banditLabSchema, qlearnLabSchema, pgLabSchema,
  reproLabSchema, driftLabSchema, exportLabSchema,
]);

/** Playgrounds whose metrics need a browser (TF.js training), so a headless run reports only static metrics. */
export const browserOnly = ['cnn', 'inspect', 'transfer', 'adversarial', 'posecam', 'gesture', 'keyword', 'whisper', 'sentiment', 'autoencoder',
  'gptarch', 'gpttrain', 'gptscale', 'prompting', 'finetune', 'lora', 'rag'] as const;

export type LabDefinition = z.input<typeof labSchema>;
export type Lab = z.output<typeof labSchema>;
export type Nn2dLab = z.output<typeof nn2dLabSchema>;
export type RegressionLab = z.output<typeof regressionLabSchema>;
export type DescentLab = z.output<typeof descentLabSchema>;
export type ClassicLab = z.output<typeof classicLabSchema>;
export type MetricLab = Exclude<Lab, BackpropLab>;
export type BackpropLab = z.output<typeof backpropLabSchema>;
export type Challenge = z.infer<typeof challengeSchema>;
/** Number of star tiers a lab offers. */
export const starCount = (lab: Lab) => (lab.playground === 'backprop' ? 3 : lab.stars.length);
