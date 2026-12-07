import { describe, expect, it } from 'vitest';
import { randomTinyExample, type TinyNet, tinyLoss, traceTiny } from './backprop';

/** Central-difference gradient of the loss w.r.t. one weight, selected by a setter. */
function numeric(net: TinyNet, x: [number, number], y: number, set: (n: TinyNet, d: number) => void) {
  const eps = 1e-6;
  const plus = structuredClone(net);
  const minus = structuredClone(net);
  set(plus, eps);
  set(minus, -eps);
  return (tinyLoss(plus, x, y) - tinyLoss(minus, x, y)) / (2 * eps);
}

describe('tiny backprop trace', () => {
  it.each([1, 2, 3, 4, 5])('TC-BP-01: analytic gradients match numeric ones (seed %i)', (seed) => {
    const ex = randomTinyExample(seed);
    const t = traceTiny(ex);
    const { net, x, y } = ex;
    for (const j of [0, 1] as const) {
      expect(t.dw2[j]).toBeCloseTo(numeric(net, x, y, (n, d) => (n.w2[j] += d)), 6);
      expect(t.db1[j]).toBeCloseTo(numeric(net, x, y, (n, d) => (n.b1[j] += d)), 6);
      for (const i of [0, 1] as const) expect(t.dW1[j][i]).toBeCloseTo(numeric(net, x, y, (n, d) => (n.W1[j][i] += d)), 6);
    }
    expect(t.db2).toBeCloseTo(numeric(net, x, y, (n, d) => (n.b2 += d)), 6);
  });

  it('TC-BP-02: one gradient step lowers the loss on the same sample', () => {
    for (let s = 1; s <= 20; s++) {
      const t = traceTiny(randomTinyExample(s));
      expect(t.nextLoss).toBeLessThan(t.loss);
    }
  });

  it('TC-BP-03: examples are deterministic and never have zero weights or inputs', () => {
    expect(randomTinyExample(9)).toEqual(randomTinyExample(9));
    for (let s = 1; s <= 50; s++) {
      const { net, x } = randomTinyExample(s);
      for (const v of [...net.W1.flat(), ...net.w2, ...x]) expect(Math.abs(v)).toBeGreaterThanOrEqual(0.2);
    }
  });
});
