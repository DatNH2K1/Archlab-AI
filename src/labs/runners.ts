import { trainClassic } from '@/engine/classic';
import { descentMetrics } from '@/engine/descent';
import { derivativeMetrics, matrixMetrics, runExplore, runSampling } from '@/engine/foundations';
import { runRegression } from '@/engine/regression';
import { runToEnd } from '@/engine/train';
import type { Metrics } from './evaluate';
import type { MetricLab } from './schema';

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
  }
}
