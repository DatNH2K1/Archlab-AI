import type { Point } from '../data';
import type { Rng } from '../random';

/** A trained 2D binary classifier: probability (or score in [0, 1]) of class 1. */
export type Classifier = { proba: (x1: number, x2: number) => number };

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

// ---------- k-nearest neighbours ----------

/** Share of class-1 points among the k nearest training points (Euclidean distance). */
export function knn(train: Point[], k: number): Classifier {
  const kk = Math.max(1, Math.min(k, train.length));
  return {
    proba(x1, x2) {
      const d = train.map((p) => [(p.x1 - x1) ** 2 + (p.x2 - x2) ** 2, p.y] as const).sort((a, b) => a[0] - b[0]);
      let s = 0;
      for (let i = 0; i < kk; i++) s += d[i]![1];
      return s / kk;
    },
  };
}

// ---------- decision tree (CART, Gini) ----------

export type TreeNode = { leaf: true; p: number } | { leaf: false; feature: 0 | 1; threshold: number; left: TreeNode; right: TreeNode };

const gini = (pos: number, n: number) => (n ? 1 - (pos / n) ** 2 - (1 - pos / n) ** 2 : 0);
const feat = (p: Point, f: 0 | 1) => (f ? p.x2 : p.x1);

/**
 * Grows a tree greedily: each split picks the feature/threshold with the lowest weighted Gini impurity.
 * `pickFeatures` lets a random forest restrict which features a split may use.
 */
export function buildTree(pts: Point[], maxDepth: number, minLeaf = 1, pickFeatures: () => (0 | 1)[] = () => [0, 1], depth = 0): TreeNode {
  const pos = pts.reduce((s, p) => s + p.y, 0);
  const leaf: TreeNode = { leaf: true, p: pts.length ? pos / pts.length : 0.5 };
  if (depth >= maxDepth || pos === 0 || pos === pts.length || pts.length < 2 * minLeaf) return leaf;
  let best: { f: 0 | 1; t: number; score: number } | null = null;
  for (const f of pickFeatures()) {
    const sorted = pts.slice().sort((a, b) => feat(a, f) - feat(b, f));
    let leftPos = 0;
    for (let i = 1; i < sorted.length; i++) {
      leftPos += sorted[i - 1]!.y;
      if (i < minLeaf || sorted.length - i < minLeaf) continue;
      const a = feat(sorted[i - 1]!, f), b = feat(sorted[i]!, f);
      if (a === b) continue;
      const score = (i * gini(leftPos, i) + (sorted.length - i) * gini(pos - leftPos, sorted.length - i)) / sorted.length;
      if (!best || score < best.score) best = { f, t: (a + b) / 2, score };
    }
  }
  if (!best || best.score >= gini(pos, pts.length) - 1e-12) return leaf;
  const { f, t } = best;
  return {
    leaf: false, feature: f, threshold: t,
    left: buildTree(pts.filter((p) => feat(p, f) <= t), maxDepth, minLeaf, pickFeatures, depth + 1),
    right: buildTree(pts.filter((p) => feat(p, f) > t), maxDepth, minLeaf, pickFeatures, depth + 1),
  };
}

export function treeProba(node: TreeNode, x1: number, x2: number): number {
  let n = node;
  while (!n.leaf) n = (n.feature ? x2 : x1) <= n.threshold ? n.left : n.right;
  return n.p;
}

export const treeDepth = (n: TreeNode): number => (n.leaf ? 0 : 1 + Math.max(treeDepth(n.left), treeDepth(n.right)));
export const treeLeaves = (n: TreeNode): number => (n.leaf ? 1 : treeLeaves(n.left) + treeLeaves(n.right));

export function decisionTree(train: Point[], maxDepth: number, minLeaf = 1): Classifier & { tree: TreeNode } {
  const tree = buildTree(train, maxDepth, minLeaf);
  return { tree, proba: (x1, x2) => treeProba(tree, x1, x2) };
}

/** Random forest: each tree sees a bootstrap sample and, at every split, one randomly chosen feature. */
export function randomForest(train: Point[], nTrees: number, maxDepth: number, rng: Rng): Classifier {
  const trees = Array.from({ length: nTrees }, () => {
    const sample = Array.from({ length: train.length }, () => train[Math.floor(rng.next() * train.length)]!);
    return buildTree(sample, maxDepth, 1, () => [rng.next() < 0.5 ? 0 : 1]);
  });
  return { proba: (x1, x2) => trees.reduce((s, t) => s + treeProba(t, x1, x2), 0) / trees.length };
}

// ---------- support vector machine (simplified SMO) ----------

export type Kernel = 'linear' | 'rbf';

/**
 * Soft-margin SVM trained with the simplified SMO algorithm (Platt). Labels are mapped to ±1.
 * The returned proba squashes the decision value f(x) with a sigmoid, for drawing only.
 */
export function svm(train: Point[], kernel: Kernel, C: number, gamma: number, rng: Rng, maxPasses = 5, maxIter = 3000): Classifier & { supportVectors: number } {
  const n = train.length;
  const y = train.map((p) => (p.y ? 1 : -1));
  const K = (a: Point | [number, number], b: Point) => {
    const [a1, a2] = Array.isArray(a) ? a : [a.x1, a.x2];
    return kernel === 'linear' ? a1 * b.x1 + a2 * b.x2 : Math.exp(-gamma * ((a1 - b.x1) ** 2 + (a2 - b.x2) ** 2));
  };
  const G = train.map((a) => train.map((b) => K(a, b)));
  const alpha = new Float64Array(n);
  let b = 0;
  const f = (i: number) => {
    let s = b;
    for (let j = 0; j < n; j++) if (alpha[j]) s += alpha[j]! * y[j]! * G[j]![i]!;
    return s;
  };
  const tol = 1e-3;
  let passes = 0, iter = 0;
  while (passes < maxPasses && iter++ < maxIter) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      const Ei = f(i) - y[i]!;
      if ((y[i]! * Ei < -tol && alpha[i]! < C) || (y[i]! * Ei > tol && alpha[i]! > 0)) {
        let j = Math.floor(rng.next() * (n - 1));
        if (j >= i) j++;
        const Ej = f(j) - y[j]!;
        const ai = alpha[i]!, aj = alpha[j]!;
        const [L, H] = y[i] !== y[j] ? [Math.max(0, aj - ai), Math.min(C, C + aj - ai)] : [Math.max(0, ai + aj - C), Math.min(C, ai + aj)];
        if (L >= H) continue;
        const eta = 2 * G[i]![j]! - G[i]![i]! - G[j]![j]!;
        if (eta >= 0) continue;
        let ajNew = aj - (y[j]! * (Ei - Ej)) / eta;
        ajNew = Math.min(H, Math.max(L, ajNew));
        if (Math.abs(ajNew - aj) < 1e-5) continue;
        const aiNew = ai + y[i]! * y[j]! * (aj - ajNew);
        const b1 = b - Ei - y[i]! * (aiNew - ai) * G[i]![i]! - y[j]! * (ajNew - aj) * G[i]![j]!;
        const b2 = b - Ej - y[i]! * (aiNew - ai) * G[i]![j]! - y[j]! * (ajNew - aj) * G[j]![j]!;
        alpha[i] = aiNew;
        alpha[j] = ajNew;
        b = aiNew > 0 && aiNew < C ? b1 : ajNew > 0 && ajNew < C ? b2 : (b1 + b2) / 2;
        changed++;
      }
    }
    passes = changed ? 0 : passes + 1;
  }
  const sv = train.map((p, i) => ({ p, w: alpha[i]! * y[i]! })).filter((s) => Math.abs(s.w) > 1e-6);
  return {
    supportVectors: sv.length,
    proba: (x1, x2) => sigmoid(2 * sv.reduce((s, v) => s + v.w * K([x1, x2], v.p), b)),
  };
}

// ---------- logistic regression ----------

/**
 * Linear logistic regression by full-batch gradient descent on (x1, x2).
 * `positiveWeight` scales the loss of class-1 samples: >1 makes the rare class count more.
 */
export function logistic(train: Point[], positiveWeight = 1, epochs = 400, lr = 0.1): Classifier & { w: [number, number, number] } {
  let w1 = 0, w2 = 0, b = 0;
  const totalW = train.reduce((s, p) => s + (p.y ? positiveWeight : 1), 0);
  for (let e = 0; e < epochs; e++) {
    let g1 = 0, g2 = 0, gb = 0;
    for (const p of train) {
      const err = (sigmoid(w1 * p.x1 + w2 * p.x2 + b) - p.y) * (p.y ? positiveWeight : 1);
      g1 += err * p.x1;
      g2 += err * p.x2;
      gb += err;
    }
    w1 -= (lr * g1) / totalW;
    w2 -= (lr * g2) / totalW;
    b -= (lr * gb) / totalW;
  }
  return { w: [w1, w2, b], proba: (x1, x2) => sigmoid(w1 * x1 + w2 * x2 + b) };
}
