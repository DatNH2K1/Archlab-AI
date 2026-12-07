/**
 * Minimal scalar autograd (micrograd-style), used by the backpropagation lab.
 * Each Value keeps its children and a function that propagates its gradient backward.
 */
export class Value {
  grad = 0;
  private backwardFn: () => void = () => {};

  constructor(
    public data: number,
    private readonly children: Value[] = [],
    public readonly op = '',
  ) {}

  static of(v: number | Value): Value {
    return v instanceof Value ? v : new Value(v);
  }

  add(other: number | Value): Value {
    const o = Value.of(other);
    const out = new Value(this.data + o.data, [this, o], '+');
    out.backwardFn = () => {
      this.grad += out.grad;
      o.grad += out.grad;
    };
    return out;
  }

  mul(other: number | Value): Value {
    const o = Value.of(other);
    const out = new Value(this.data * o.data, [this, o], '*');
    out.backwardFn = () => {
      this.grad += o.data * out.grad;
      o.grad += this.data * out.grad;
    };
    return out;
  }

  pow(k: number): Value {
    const out = new Value(this.data ** k, [this], `^${k}`);
    out.backwardFn = () => {
      this.grad += k * this.data ** (k - 1) * out.grad;
    };
    return out;
  }

  neg(): Value {
    return this.mul(-1);
  }

  sub(other: number | Value): Value {
    return this.add(Value.of(other).neg());
  }

  tanh(): Value {
    const t = Math.tanh(this.data);
    const out = new Value(t, [this], 'tanh');
    out.backwardFn = () => {
      this.grad += (1 - t * t) * out.grad;
    };
    return out;
  }

  relu(): Value {
    const out = new Value(Math.max(0, this.data), [this], 'relu');
    out.backwardFn = () => {
      this.grad += (this.data > 0 ? 1 : 0) * out.grad;
    };
    return out;
  }

  /** Backpropagates in reverse topological order; returns that order so the UI can animate each step. */
  backward(): Value[] {
    const topo: Value[] = [];
    const seen = new Set<Value>();
    const build = (v: Value) => {
      if (seen.has(v)) return;
      seen.add(v);
      for (const c of v.children) build(c);
      topo.push(v);
    };
    build(this);
    for (const v of topo) v.grad = 0;
    this.grad = 1;
    const order = topo.reverse();
    for (const v of order) v.backwardFn();
    return order;
  }
}
