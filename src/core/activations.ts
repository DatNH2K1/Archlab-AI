export type ActivationName = 'relu' | 'tanh' | 'sigmoid' | 'linear';

export type Activation = { f: (x: number) => number; /** derivative given output y = f(x) and input x */ df: (y: number, x: number) => number };

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export const activations: Record<ActivationName, Activation> = {
  relu: { f: (x) => (x > 0 ? x : 0), df: (_y, x) => (x > 0 ? 1 : 0) },
  tanh: { f: Math.tanh, df: (y) => 1 - y * y },
  sigmoid: { f: sigmoid, df: (y) => y * (1 - y) },
  linear: { f: (x) => x, df: () => 1 },
};
