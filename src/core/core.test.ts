import { describe, expect, it } from 'vitest';
import { Value } from './autograd';
import { lossAndGrad } from './loss';
import { backward, createMLP, forward, zeroGrads } from './nn';
import { createRng } from './random';

describe('autograd', () => {
  it('TC-CORE-01: d/dx (x³ + 2x) at x=2 equals 14', () => {
    const x = new Value(2);
    x.pow(3).add(x.mul(2)).backward();
    expect(x.grad).toBeCloseTo(14, 6);
  });

  it('gradient through tanh and relu', () => {
    const a = new Value(0.5);
    const b = new Value(-1.5);
    a.mul(b).tanh().add(b.relu()).backward();
    const t = Math.tanh(-0.75);
    expect(a.grad).toBeCloseTo((1 - t * t) * -1.5, 10);
  });
});

describe('MLP backprop', () => {
  for (const act of ['tanh', 'sigmoid', 'relu'] as const) {
    it(`TC-CORE-02: numerical gradient check (${act})`, () => {
      const net = createMLP([2, 4, 3, 1], act, 'sigmoid', createRng(7));
      const x = [0.3, -0.8];
      const y = 1;
      const lossAt = () => lossAndGrad('bce', forward(net, x).post.at(-1)![0]!, y)[0];
      const grads = zeroGrads(net);
      const c = forward(net, x);
      backward(net, c, lossAndGrad('bce', c.post.at(-1)![0]!, y)[1], grads);
      const h = 1e-6;
      net.layers.forEach((layer, l) => {
        for (let i = 0; i < layer.W.length; i++) {
          const old = layer.W[i]!;
          layer.W[i] = old + h;
          const up = lossAt();
          layer.W[i] = old - h;
          const down = lossAt();
          layer.W[i] = old;
          const numeric = (up - down) / (2 * h);
          expect(Math.abs(numeric - grads.dW[l]![i]!)).toBeLessThan(1e-5 + 1e-4 * Math.abs(numeric));
        }
      });
    });
  }
});
