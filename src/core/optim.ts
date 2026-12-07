import type { Gradients, MLP } from './nn';

export type OptimizerName = 'sgd' | 'momentum' | 'adam';
export type Regularization = 'none' | 'l1' | 'l2';

export type OptimizerConfig = {
  name: OptimizerName;
  learningRate: number;
  regularization: Regularization;
  regRate: number;
};

/** Returns a `step` function that updates weights in place from batch-averaged gradients. */
export function createOptimizer(net: MLP, cfg: OptimizerConfig) {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const params = net.layers.flatMap((l) => [l.W, l.b]);
  const m = params.map((p) => new Float64Array(p.length));
  const v = params.map((p) => new Float64Array(p.length));
  let t = 0;

  return function step(grads: Gradients) {
    t++;
    const gs = grads.dW.flatMap((dW, i) => [dW, grads.db[i]!]);
    params.forEach((p, k) => {
      const g = gs[k]!;
      const isWeight = k % 2 === 0; // biases are not regularized
      for (let i = 0; i < p.length; i++) {
        let gi = g[i]!;
        if (isWeight && cfg.regularization === 'l2') gi += cfg.regRate * p[i]!;
        if (isWeight && cfg.regularization === 'l1') gi += cfg.regRate * Math.sign(p[i]!);
        if (cfg.name === 'sgd') {
          p[i]! -= cfg.learningRate * gi;
        } else if (cfg.name === 'momentum') {
          m[k]![i] = beta1 * m[k]![i]! + gi;
          p[i]! -= cfg.learningRate * m[k]![i]!;
        } else {
          m[k]![i] = beta1 * m[k]![i]! + (1 - beta1) * gi;
          v[k]![i] = beta2 * v[k]![i]! + (1 - beta2) * gi * gi;
          const mh = m[k]![i]! / (1 - beta1 ** t);
          const vh = v[k]![i]! / (1 - beta2 ** t);
          p[i]! -= (cfg.learningRate * mh) / (Math.sqrt(vh) + eps);
        }
      }
    });
  };
}
