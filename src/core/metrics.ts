/** Binary classification metrics from scores (probability of class 1) and a decision threshold. */
export type Confusion = { tp: number; fp: number; tn: number; fn: number };

export function confusion(labels: number[], scores: number[], threshold: number): Confusion {
  const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
  labels.forEach((y, i) => {
    const p = scores[i]! >= threshold ? 1 : 0;
    if (p && y) c.tp++;
    else if (p) c.fp++;
    else if (y) c.fn++;
    else c.tn++;
  });
  return c;
}

const div = (a: number, b: number) => (b ? a / b : 0);
export const precision = (c: Confusion) => div(c.tp, c.tp + c.fp);
export const recall = (c: Confusion) => div(c.tp, c.tp + c.fn);
export const accuracy = (c: Confusion) => div(c.tp + c.tn, c.tp + c.tn + c.fp + c.fn);
export const f1 = (c: Confusion) => div(2 * precision(c) * recall(c), precision(c) + recall(c));
export const falsePositiveRate = (c: Confusion) => div(c.fp, c.fp + c.tn);

/** ROC curve points (FPR, TPR) from threshold 1 down to 0, and the area under it. */
export function roc(labels: number[], scores: number[]) {
  const order = scores.map((s, i) => [s, labels[i]!] as const).sort((a, b) => b[0] - a[0]);
  const P = labels.filter(Boolean).length;
  const N = labels.length - P;
  let tp = 0, fp = 0, auc = 0;
  const pts: [number, number][] = [[0, 0]];
  for (const [, y] of order) {
    if (y) tp++;
    else {
      fp++;
      auc += tp / (P || 1);
    }
    pts.push([fp / (N || 1), tp / (P || 1)]);
  }
  return { points: pts, auc: auc / (N || 1) };
}
