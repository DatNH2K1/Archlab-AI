import { z } from 'zod';
import { createRng, type Rng } from '@/core/random';

/** Reinforcement learning for chapter 12: a multi-armed bandit, tabular Q-learning and REINFORCE on CartPole. */

// ---------------------------------------------------------------- 12.1 bandit

export const banditConfigSchema = z.object({
  strategy: z.enum(['greedy', 'epsilon', 'ucb']),
  /** Exploration rate for ε-greedy. */
  epsilon: z.number().min(0).max(1),
  /** Exploration bonus c for UCB. */
  ucbC: z.number().min(0).max(5),
  /** Initial value estimate of every arm; a high value makes greedy explore ("optimism"). */
  initialValue: z.number().min(0).max(5),
  steps: z.number().int().min(50).max(2000),
});
export type BanditConfig = z.infer<typeof banditConfigSchema>;
export type BanditMetrics = { best_arm_pct: number; avg_reward: number };

export const ARMS = 10;
/** Arm means, fixed per seed: one clearly best arm and a few close ones. */
export function armMeans(seed: number) {
  const r = createRng(seed + 1);
  return Array.from({ length: ARMS }, () => r.normal());
}

/** Plays one bandit run; returns per-step reward and whether the best arm was pulled. */
export function playBandit(cfg: BanditConfig, means: number[], rng: Rng) {
  const best = means.indexOf(Math.max(...means));
  const q = new Array(ARMS).fill(cfg.initialValue), n = new Array(ARMS).fill(0);
  const rewards: number[] = [], optimal: boolean[] = [];
  for (let t = 1; t <= cfg.steps; t++) {
    let a: number;
    if (cfg.strategy === 'ucb') {
      const untried = n.findIndex((c) => c === 0);
      a = untried >= 0 ? untried : argmax(q.map((v, i) => v + cfg.ucbC * Math.sqrt(Math.log(t) / n[i]!)));
    } else if (cfg.strategy === 'epsilon' && rng.next() < cfg.epsilon) a = Math.floor(rng.next() * ARMS);
    else a = argmax(q);
    const r = means[a]! + rng.normal();
    n[a]++;
    q[a] += (r - q[a]) / n[a];
    rewards.push(r);
    optimal.push(a === best);
  }
  return { rewards, optimal, counts: n, estimates: q };
}

const argmax = (v: number[]) => v.reduce((b, x, i) => (x > v[b]! ? i : b), 0);

/** Averages many independent runs (fresh arm means each), as bandit results are noisy. */
export function runBandit(cfg: BanditConfig, seed: number, runs = 200) {
  const rng = createRng(seed);
  const reward = new Array(cfg.steps).fill(0), opt = new Array(cfg.steps).fill(0);
  for (let k = 0; k < runs; k++) {
    const { rewards, optimal } = playBandit(cfg, armMeans(seed * 1000 + k), rng);
    rewards.forEach((r, i) => { reward[i] += r / runs; opt[i] += (optimal[i] ? 1 : 0) / runs; });
  }
  const tail = Math.floor(cfg.steps / 2);
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const metrics: BanditMetrics = { best_arm_pct: mean(opt.slice(tail)), avg_reward: mean(reward) };
  return { metrics, reward, opt };
}

// ---------------------------------------------------------------- 12.2 Q-learning gridworld

export const qlearnConfigSchema = z.object({
  /** Discount factor γ. */
  gamma: z.number().min(0).max(1),
  /** Exploration rate ε while training. */
  epsilon: z.number().min(0).max(1),
  /** Step size α. */
  alpha: z.number().positive().max(1),
  episodes: z.number().int().min(10).max(2000),
  /** Starting value of every Q entry; a high value makes the agent try everything once ("optimism"). */
  initialQ: z.number().min(0).max(10),
  /** Wind pushes the agent one cell in a random direction with this probability. */
  slip: z.number().min(0).max(0.3),
});
export type QlearnConfig = z.infer<typeof qlearnConfigSchema>;
export type QlearnMetrics = { success_rate: number; path_length: number; avg_return: number; episodes: number };

/**
 * 6×8 grid. S start, G goal (+10), $ a small prize (+2) two steps away, X cliff (−10, back to start), # wall.
 * Steps cost nothing, so only the discount γ decides whether the far goal beats the near prize.
 */
export const GRID = [
  '........',
  '.##.....',
  '.#...#..',
  '$#.#.#..',
  '...#....',
  'SXXXXXXG',
];
export const ROWS = GRID.length, COLS = GRID[0]!.length;
const ACTIONS: [number, number][] = [[-1, 0], [0, 1], [1, 0], [0, -1]];
const cellAt = (s: number) => GRID[Math.floor(s / COLS)]![s % COLS]!;
export const START = GRID.findIndex((r) => r.includes('S')) * COLS + GRID.find((r) => r.includes('S'))!.indexOf('S');
const MAX_STEPS = 100;

export function gridStep(s: number, a: number, slip: number, rng: Rng) {
  const dir = slip > 0 && rng.next() < slip ? Math.floor(rng.next() * 4) : a;
  const [dr, dc] = ACTIONS[dir]!;
  const r = Math.floor(s / COLS) + dr, c = (s % COLS) + dc;
  let next = s;
  if (r >= 0 && r < ROWS && c >= 0 && c < COLS && GRID[r]![c] !== '#') next = r * COLS + c;
  const cell = cellAt(next);
  if (cell === 'G') return { next, reward: 10, done: true };
  if (cell === '$') return { next, reward: 2, done: true };
  if (cell === 'X') return { next: START, reward: -10, done: false };
  return { next, reward: 0, done: false };
}

/** Greedy rollout of a Q-table without slip: the path and whether it reaches the goal. */
export function greedyPath(Q: number[][]) {
  const path = [START];
  const dummy = createRng(0);
  let s = START;
  for (let k = 0; k < MAX_STEPS; k++) {
    const { next, done } = gridStep(s, argmax(Q[s]!), 0, dummy);
    path.push(next);
    s = next;
    if (done) return { path, reached: cellAt(next) === 'G' };
  }
  return { path, reached: false };
}

export function qlearnTrainer(cfg: QlearnConfig, seed: number) {
  const rng = createRng(seed);
  const Q = Array.from({ length: ROWS * COLS }, () => [cfg.initialQ, cfg.initialQ, cfg.initialQ, cfg.initialQ]);
  const returns: number[] = [];
  let ep = 0;
  const episode = () => {
    let s = START, total = 0;
    for (let k = 0; k < MAX_STEPS; k++) {
      const a = rng.next() < cfg.epsilon ? Math.floor(rng.next() * 4) : argmax(Q[s]!);
      const { next, reward, done } = gridStep(s, a, cfg.slip, rng);
      const target = reward + (done ? 0 : cfg.gamma * Math.max(...Q[next]!));
      Q[s]![a]! += cfg.alpha * (target - Q[s]![a]!);
      total += reward;
      s = next;
      if (done) break;
    }
    returns.push(total);
  };
  /** Evaluation: 50 greedy episodes with the configured slip. */
  const metrics = (): QlearnMetrics => {
    const r = createRng(seed + 17);
    let wins = 0, ret = 0;
    for (let e = 0; e < 50; e++) {
      let s = START;
      for (let k = 0; k < MAX_STEPS; k++) {
        const { next, reward, done } = gridStep(s, argmax(Q[s]!), cfg.slip, r);
        ret += reward / 50;
        s = next;
        if (done) { if (cellAt(next) === 'G') wins++; break; }
      }
    }
    const g = greedyPath(Q);
    return { success_rate: wins / 50, path_length: g.reached ? g.path.length - 1 : MAX_STEPS, avg_return: ret, episodes: cfg.episodes };
  };
  return {
    advance: (n: number) => { for (let i = 0; i < n && ep < cfg.episodes; i++, ep++) episode(); return ep; },
    done: () => ep >= cfg.episodes,
    Q, returns, metrics,
  };
}

export function runQlearn(cfg: QlearnConfig, seed: number) {
  const tr = qlearnTrainer(cfg, seed);
  tr.advance(cfg.episodes);
  return { metrics: tr.metrics(), Q: tr.Q, returns: tr.returns };
}

// ---------------------------------------------------------------- 12.3 policy gradient on CartPole

export const pgConfigSchema = z.object({
  learningRate: z.number().positive().max(0.5),
  gamma: z.number().min(0.5).max(1),
  /** Subtract a running mean of returns (baseline) to reduce variance. */
  baseline: z.boolean(),
  /** Normalize returns within each episode. */
  normalize: z.boolean(),
  episodes: z.number().int().min(10).max(1000),
});
export type PgConfig = z.infer<typeof pgConfigSchema>;
export type PgMetrics = { mean_reward: number; episodes: number };

export type CartState = [number, number, number, number];
export const CART_MAX = 200;

/** Classic CartPole dynamics (Barto, Sutton & Anderson 1983), Euler step of 0.02 s. */
export function cartStep([x, v, th, w]: CartState, action: number): { s: CartState; done: boolean } {
  const g = 9.8, mc = 1, mp = 0.1, l = 0.5, f = action === 1 ? 10 : -10, dt = 0.02;
  const cos = Math.cos(th), sin = Math.sin(th);
  const tmp = (f + mp * l * w * w * sin) / (mc + mp);
  const thAcc = (g * sin - cos * tmp) / (l * (4 / 3 - (mp * cos * cos) / (mc + mp)));
  const xAcc = tmp - (mp * l * thAcc * cos) / (mc + mp);
  const s: CartState = [x + dt * v, v + dt * xAcc, th + dt * w, w + dt * thAcc];
  return { s, done: Math.abs(s[0]) > 2.4 || Math.abs(s[2]) > 0.2095 };
}

/** Linear softmax policy over two actions: p(right) = σ(w·s + b). */
const features = (s: CartState) => [s[0], s[1], s[2], s[3], 1];
const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
export const pRight = (theta: number[], s: CartState) => sigmoid(features(s).reduce((acc, f, i) => acc + f * theta[i]!, 0));

export function rollout(theta: number[], rng: Rng, greedy = false) {
  let s: CartState = [0, 0, 0, 0].map(() => (rng.next() - 0.5) * 0.1) as CartState;
  const states: CartState[] = [], actions: number[] = [];
  for (let t = 0; t < CART_MAX; t++) {
    const p = pRight(theta, s);
    const a = greedy ? (p >= 0.5 ? 1 : 0) : rng.next() < p ? 1 : 0;
    states.push(s); actions.push(a);
    const r = cartStep(s, a);
    s = r.s;
    if (r.done) break;
  }
  return { states, actions, length: states.length };
}

export function pgTrainer(cfg: PgConfig, seed: number) {
  const rng = createRng(seed);
  const theta = [0, 0, 0, 0, 0];
  const lengths: number[] = [];
  let base = 0, ep = 0;
  const episode = () => {
    const { states, actions, length } = rollout(theta, rng);
    // Reward +1 per step survived; discounted return G_t from each step.
    const G = new Array(length).fill(0);
    let run = 0;
    for (let t = length - 1; t >= 0; t--) { run = 1 + cfg.gamma * run; G[t] = run; }
    let adv = G.slice();
    if (cfg.baseline) { adv = adv.map((g) => g - base); base = 0.9 * base + 0.1 * (G.reduce((a, b) => a + b, 0) / length); }
    if (cfg.normalize) {
      const m = adv.reduce((a, b) => a + b, 0) / length;
      const sd = Math.sqrt(adv.reduce((a, b) => a + (b - m) ** 2, 0) / length) || 1;
      adv = adv.map((v) => (v - m) / sd);
    }
    const grad = [0, 0, 0, 0, 0];
    states.forEach((s, t) => {
      // ∇ log π(a|s) for a Bernoulli policy is (a − p)·features.
      const d = (actions[t]! - pRight(theta, s)) * adv[t]!;
      features(s).forEach((f, i) => { grad[i]! += d * f; });
    });
    for (let i = 0; i < 5; i++) theta[i]! += cfg.learningRate * grad[i]!;
    lengths.push(length);
  };
  /**
   * Mean episode length of 20 evaluation rollouts taking the more likely action. Greedy evaluation is far less
   * sensitive than sampling to the last-digit float differences between JS engines, which CartPole amplifies.
   */
  const metrics = (): PgMetrics => {
    const r = createRng(seed + 31);
    let total = 0;
    for (let k = 0; k < 20; k++) total += rollout(theta, r, true).length;
    return { mean_reward: total / 20, episodes: cfg.episodes };
  };
  return {
    advance: (n: number) => { for (let i = 0; i < n && ep < cfg.episodes; i++, ep++) episode(); return ep; },
    done: () => ep >= cfg.episodes,
    theta, lengths, metrics,
  };
}

export function runPg(cfg: PgConfig, seed: number) {
  const tr = pgTrainer(cfg, seed);
  tr.advance(cfg.episodes);
  return { metrics: tr.metrics(), lengths: tr.lengths };
}
