import { trainClassic } from '@/engine/classic';
import { descentMetrics } from '@/engine/descent';
import { derivativeMetrics, matrixMetrics, runExplore, runSampling } from '@/engine/foundations';
import { runRegression } from '@/engine/regression';
import { runAttention, runTokenize } from '@/engine/language';
import { runDecompose, runForecast } from '@/engine/timeseries';
import { runToEnd } from '@/engine/train';
import { runAnomaly, runCluster, runEmbed, runPca } from '@/engine/unsupervised';
import { adversarialStaticMetrics, cnnStaticMetrics, runConvolve, runDetect, runPixels } from '@/engine/vision';
import { runSpectro, runWave } from '@/engine/audio';
import { runSpam, runWordVectors } from '@/engine/nlp';
import { runCharLm } from '@/engine/charlm';
import { runSquat } from '@/engine/pose';
import { runBowSentiment } from '@/engine/transformers';
import { aeStaticMetrics } from '@/engine/autoencoder';
import { runDiffusion, runGan } from '@/engine/generative2d';
import { alignmentMetrics } from '@/engine/alignment';
import { gptCompute, gptParams } from '@/engine/gpt';
import { pretrainedFrom, runQuant, runSampling as runTextSampling } from '@/engine/llm';
import { rankAndGrade } from '@/engine/rag';
import miniGpt from '@/content/mini-gpt.json';
import { runMotion } from '@/engine/video';
import { runBandit, runPg, runQlearn } from '@/engine/rl';
import { runDrift, runExport, runRepro } from '@/engine/mlops';
import type { Metrics } from './evaluate';
import type { MetricLab } from './schema';

let weights: ReturnType<typeof pretrainedFrom> | null = null;
const pretrained = () => (weights ??= pretrainedFrom(miniGpt as Parameters<typeof pretrainedFrom>[0]));

/** Headless run of a lab config to its final metrics, used by the balance tests. */
export function runLabConfig(lab: MetricLab, cfg: MetricLab['solution']): Metrics {
  switch (lab.playground) {
    case 'nn2d': return runToEnd(cfg as typeof lab.solution, lab.seed);
    case 'regression': return runRegression(cfg as typeof lab.solution, lab.seed).metrics;
    case 'descent': return descentMetrics(cfg as typeof lab.solution);
    case 'classic': return trainClassic(cfg as typeof lab.solution, lab.seed).metrics;
    case 'matrix': return matrixMetrics(cfg as typeof lab.solution);
    case 'derivative': return derivativeMetrics(cfg as typeof lab.solution);
    case 'sampling': return runSampling(cfg as typeof lab.solution, lab.seed).metrics;
    case 'explore': return runExplore(cfg as typeof lab.solution, lab.seed).metrics;
    case 'cluster': return runCluster(cfg as typeof lab.solution, lab.seed).metrics;
    case 'pca': return runPca(cfg as typeof lab.solution, lab.seed).metrics;
    case 'embed': return runEmbed(cfg as typeof lab.solution, lab.seed).metrics;
    case 'decompose': return runDecompose(cfg as typeof lab.solution, lab.seed).metrics;
    case 'forecast': return runForecast(cfg as typeof lab.solution, lab.seed).metrics;
    case 'tokenize': return runTokenize(cfg as typeof lab.solution).metrics;
    case 'attention': return runAttention(cfg as typeof lab.solution).metrics;
    case 'pixels': return runPixels(cfg as typeof lab.solution).metrics;
    case 'convolve': return runConvolve(cfg as typeof lab.solution).metrics;
    case 'cnn': case 'inspect': return cnnStaticMetrics(cfg as typeof lab.solution);
    case 'detect': return runDetect(cfg as typeof lab.solution, lab.seed).metrics;
    case 'transfer': return {};
    case 'adversarial': return adversarialStaticMetrics(cfg as typeof lab.solution);
    case 'wave': return runWave(cfg as typeof lab.solution).metrics;
    case 'spectro': return runSpectro(cfg as typeof lab.solution).metrics;
    case 'motion': return runMotion(cfg as typeof lab.solution, lab.seed).metrics;
    case 'spam': return runSpam(cfg as typeof lab.solution, lab.seed).metrics;
    case 'wordvec': return runWordVectors(cfg as typeof lab.solution).metrics;
    case 'charlm': return runCharLm(cfg as typeof lab.solution, lab.seed).metrics;
    case 'posecam': case 'gesture': case 'keyword': case 'whisper': return {};
    // Only the from-scratch model runs headless; DistilBERT needs the browser.
    case 'sentiment': return (cfg as typeof lab.solution).model === 'bow' ? runBowSentiment().metrics : {};
    case 'squat': return runSquat(cfg as typeof lab.solution, lab.seed).metrics;
    case 'autoencoder': return aeStaticMetrics(cfg as typeof lab.solution);
    case 'gptarch': case 'gpttrain': case 'gptscale': {
      const c = cfg as Parameters<typeof gptParams>[0];
      return { params: gptParams(c), compute: gptCompute(c) };
    }
    case 'textsampling': return runTextSampling(pretrained(), cfg as typeof lab.solution, lab.seed).metrics;
    case 'quant': return runQuant(pretrained(), cfg as typeof lab.solution).metrics;
    case 'rag': return (cfg as { method: string }).method === 'keyword' ? rankAndGrade(cfg as typeof lab.solution, null, null).metrics : {};
    case 'alignment': return alignmentMetrics(cfg as typeof lab.solution);
    case 'prompting': case 'finetune': case 'lora': return {};
    case 'gan': return runGan(cfg as typeof lab.solution, lab.seed).metrics;
    case 'diffusion': return runDiffusion(cfg as typeof lab.solution, lab.seed).metrics;
    case 'anomaly': return runAnomaly(cfg as typeof lab.solution, lab.seed).metrics;
    case 'bandit': return runBandit(cfg as typeof lab.solution, lab.seed).metrics;
    case 'qlearn': return runQlearn(cfg as typeof lab.solution, lab.seed).metrics;
    case 'pg': return runPg(cfg as typeof lab.solution, lab.seed).metrics;
    case 'repro': return runRepro(cfg as typeof lab.solution, lab.seed).metrics;
    case 'drift': return runDrift(cfg as typeof lab.solution, lab.seed).metrics;
    case 'export': return runExport(cfg as typeof lab.solution, lab.seed).metrics;
  }
}
