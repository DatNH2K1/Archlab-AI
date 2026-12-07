export type FeatureName = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2' | 'sinx1' | 'sinx2';

export const featureFns: Record<FeatureName, (x1: number, x2: number) => number> = {
  x1: (x1) => x1,
  x2: (_, x2) => x2,
  x1sq: (x1) => x1 * x1,
  x2sq: (_, x2) => x2 * x2,
  x1x2: (x1, x2) => x1 * x2,
  sinx1: (x1) => Math.sin(x1),
  sinx2: (_, x2) => Math.sin(x2),
};

export const allFeatures = Object.keys(featureFns) as FeatureName[];

export function toFeatures(features: FeatureName[], x1: number, x2: number): Float64Array {
  return Float64Array.from(features, (f) => featureFns[f](x1, x2));
}
