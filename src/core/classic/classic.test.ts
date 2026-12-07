import { describe, expect, it } from 'vitest';
import { runDescent } from '../descent';
import { accuracy, confusion, f1, precision, recall, roc } from '../metrics';
import { createRng } from '../random';
import { evalPoly, fitPoly, r2 } from '../regression';
import { generateClassic } from './data';
import { decisionTree, knn, logistic, svm, treeDepth } from './models';

const acc = (m: { proba: (a: number, b: number) => number }, pts: { x1: number; x2: number; y: number }[]) => pts.filter((p) => (m.proba(p.x1, p.x2) >= 0.5 ? 1 : 0) === p.y).length / pts.length;

describe('regression', () => {
  it('TC-REG-01: recovers an exact cubic', () => {
    const pts = Array.from({ length: 20 }, (_, i) => {
      const x = -1 + i / 10;
      return { x, y: 1 - 2 * x + 0.5 * x ** 3 };
    });
    const c = fitPoly(pts, 3);
    expect(c[0]).toBeCloseTo(1, 4);
    expect(c[1]).toBeCloseTo(-2, 4);
    expect(c[3]).toBeCloseTo(0.5, 4);
    expect(r2(c, pts)).toBeCloseTo(1, 6);
    expect(evalPoly([1, 2, 3], 2)).toBe(17);
  });
  it('TC-REG-02: ridge shrinks coefficients', () => {
    const pts = Array.from({ length: 20 }, (_, i) => ({ x: -1 + i / 10, y: Math.sin(i) }));
    const norm = (c: number[]) => c.slice(1).reduce((s, v) => s + v * v, 0);
    expect(norm(fitPoly(pts, 8, 0.1))).toBeLessThan(norm(fitPoly(pts, 8, 0)));
  });
});

describe('descent', () => {
  it('TC-GD-01: bowl converges with a small step and diverges with a large one', () => {
    expect(runDescent({ surface: 'bowl', optimizer: 'gd', learningRate: 0.1, steps: 200 }).converged).not.toBeNull();
    expect(runDescent({ surface: 'bowl', optimizer: 'gd', learningRate: 1.1, steps: 200 }).diverged).toBe(true);
  });
});

describe('metrics', () => {
  it('TC-MET-01: confusion matrix and derived metrics', () => {
    const c = confusion([1, 1, 0, 0, 1], [0.9, 0.2, 0.8, 0.1, 0.6], 0.5);
    expect(c).toEqual({ tp: 2, fp: 1, tn: 1, fn: 1 });
    expect(precision(c)).toBeCloseTo(2 / 3);
    expect(recall(c)).toBeCloseTo(2 / 3);
    expect(f1(c)).toBeCloseTo(2 / 3);
    expect(accuracy(c)).toBeCloseTo(0.6);
  });
  it('TC-MET-02: ROC AUC is 1 for a perfect ranking and counts correctly ordered pairs', () => {
    expect(roc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]).auc).toBe(1);
    expect(roc([1, 0, 1, 0], [0.9, 0.8, 0.2, 0.1]).auc).toBe(0.75);
  });
});

describe('classic models', () => {
  const rng = createRng(1);
  const gauss = generateClassic('gauss', 200, 0, rng);
  const circle = generateClassic('circle', 200, 0, rng);
  it('TC-CL-01: 1-NN fits training data perfectly', () => {
    expect(acc(knn(circle, 1), circle)).toBe(1);
  });
  it('TC-CL-02: deep tree fits training data; depth is capped', () => {
    expect(acc(decisionTree(circle, 12), circle)).toBe(1);
    expect(treeDepth(decisionTree(circle, 3).tree)).toBeLessThanOrEqual(3);
  });
  it('TC-CL-03: linear models separate gaussian blobs, RBF SVM separates the circle', () => {
    expect(acc(logistic(gauss), gauss)).toBeGreaterThan(0.95);
    expect(acc(svm(gauss, 'linear', 1, 1, createRng(2)), gauss)).toBeGreaterThan(0.95);
    expect(acc(svm(circle, 'rbf', 1, 0.5, createRng(2)), circle)).toBeGreaterThan(0.95);
  });
  it('TC-CL-04: imbalanced set has 5% positives', () => {
    const pts = generateClassic('imbalanced', 400, 0, rng);
    expect(pts.filter((p) => p.y).length).toBe(20);
  });
});
